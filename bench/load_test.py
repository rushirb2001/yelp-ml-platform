"""
load_test.py - async concurrent HTTP load driver.

MEASURES: the FULL REQUEST PATH (HTTP transport + FastAPI + in-process Spark
PipelineModel.transform per request). This is end-to-end serving latency and
sustained throughput as a client would experience it -- NOT model inference in
isolation (see latency_inference_only.py for that).

Approach:
  * A fixed pool of N persistent worker coroutines each loops
    `send -> record latency -> repeat` until a wall-clock deadline. This
    sustains exactly N requests in flight (true concurrency), as opposed to
    firing batches of N and awaiting all (which would measure batch latency).
  * A warmup window runs first and is NOT counted -- the first requests pay
    JVM JIT / Spark codegen warmup cost even though the model is preloaded at
    server startup.
  * httpx connection-pool limits are sized to the largest sweep level so the
    client never silently serializes behind a too-small keepalive pool.

Examples:
    .venv/bin/python bench/load_test.py
    .venv/bin/python bench/load_test.py --concurrency 1,4,8,16,32 --duration-seconds 20
    .venv/bin/python bench/load_test.py --endpoint /health --concurrency 16

Percentiles are nearest-rank (see bench/sysinfo.py::percentile).
"""
import argparse
import asyncio
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bench.sysinfo import collect_sysinfo, latency_stats_ms  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Rotating set of realistic review texts. Mixed sentiment so the model does
# real work across classes rather than caching a single hot path.
REVIEW_TEXTS = [
    "The food was absolutely amazing and the service was excellent. Highly recommend!",
    "Terrible experience. The waiter was rude and the food arrived cold.",
    "It was okay, nothing special. Decent food but a bit overpriced for what you get.",
    "Best brunch spot in town. The pancakes are fluffy and the coffee is strong.",
    "I waited 45 minutes for a table and the staff seemed completely overwhelmed.",
    "Solid neighborhood place. Consistent quality, friendly staff, fair prices.",
    "Disappointing. The menu looked promising but everything tasted bland.",
    "Wonderful atmosphere and the cocktails were creative. Will definitely return.",
    "Average at best. The portions were small and the seating was cramped.",
    "Outstanding! Every dish was perfectly seasoned and beautifully presented.",
]


class StopFlag:
    """Cooperative stop shared across all workers (set on deadline or Ctrl-C)."""

    def __init__(self):
        self.stop = False


async def _worker(client, method, url, texts, stop_flag, latencies, errors, counter):
    """Persistent worker: send -> record -> repeat until stop_flag is set."""
    i = counter["start"]
    while not stop_flag.stop:
        text = texts[i % len(texts)]
        i += 1
        t0 = time.perf_counter()
        try:
            if method == "POST":
                resp = await client.post(url, json={"text": text})
            else:
                resp = await client.get(url)
            elapsed = time.perf_counter() - t0
            if 200 <= resp.status_code < 300:
                latencies.append(elapsed)
            else:
                errors.append({"status": resp.status_code})
        except Exception as exc:  # noqa: BLE001 - any failure counts as an error
            errors.append({"error": type(exc).__name__, "detail": str(exc)})


async def _run_phase(client, method, url, concurrency, duration_s, stop_flag, count_results):
    """
    Run one phase (warmup or measurement) for `duration_s` with `concurrency`
    persistent workers. If `count_results` is False, latencies/errors are
    discarded (warmup). Returns (latencies, errors).
    """
    latencies = []
    errors = []
    phase_stop = StopFlag()

    # Bridge the outer stop flag (Ctrl-C) into this phase's flag.
    async def _deadline_watch():
        deadline = time.perf_counter() + duration_s
        while time.perf_counter() < deadline:
            if stop_flag.stop:
                break
            await asyncio.sleep(0.02)
        phase_stop.stop = True

    workers = [
        asyncio.create_task(
            _worker(client, method, url, REVIEW_TEXTS, phase_stop, latencies, errors, {"start": w})
        )
        for w in range(concurrency)
    ]
    watcher = asyncio.create_task(_deadline_watch())
    await watcher
    phase_stop.stop = True
    await asyncio.gather(*workers, return_exceptions=True)

    if not count_results:
        return [], []
    return latencies, errors


async def _bench_level(host, endpoint, concurrency, duration_s, warmup_s, stop_flag):
    """Benchmark a single concurrency level. Returns a result dict."""
    # POST endpoints take a JSON body; everything else is treated as GET.
    # Only /predict/sentiment is a supported load-test target whose body
    # ({"text": ...}) matches what the rotating review texts provide.
    # /business/info is intentionally NOT special-cased: it expects a
    # {"business_id": ...} body, which this driver does not generate.
    method = "POST" if endpoint.rstrip("/") == "/predict/sentiment" else "GET"
    url = host.rstrip("/") + endpoint

    # Size the connection pool to the requested concurrency with headroom so
    # the client never serializes behind a too-small keepalive pool.
    limits = httpx.Limits(
        max_connections=concurrency + 10,
        max_keepalive_connections=concurrency + 10,
    )
    timeout = httpx.Timeout(60.0, connect=10.0)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        if warmup_s > 0 and not stop_flag.stop:
            await _run_phase(client, method, url, concurrency, warmup_s, stop_flag, count_results=False)

        t_start = time.perf_counter()
        latencies, errors = await _run_phase(
            client, method, url, concurrency, duration_s, stop_flag, count_results=True
        )
        measured_wall = time.perf_counter() - t_start

    stats = latency_stats_ms(latencies)
    successful = stats["count"]
    throughput = successful / measured_wall if measured_wall > 0 else 0.0

    return {
        "concurrency": concurrency,
        "method": method,
        "measured_window_s": round(measured_wall, 3),
        "total_requests": successful + len(errors),
        "successful_requests": successful,
        "error_count": len(errors),
        "errors_sample": errors[:5],
        "throughput_req_per_s": round(throughput, 2),
        "latency_ms": {
            "p50": round(stats["p50_ms"], 2) if stats["p50_ms"] is not None else None,
            "p95": round(stats["p95_ms"], 2) if stats["p95_ms"] is not None else None,
            "p99": round(stats["p99_ms"], 2) if stats["p99_ms"] is not None else None,
            "max": round(stats["max_ms"], 2) if stats["max_ms"] is not None else None,
            "mean": round(stats["mean_ms"], 2) if stats["mean_ms"] is not None else None,
        },
    }


def _parse_concurrency(raw):
    levels = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not levels:
        raise argparse.ArgumentTypeError("concurrency must be a positive int or comma list")
    for lv in levels:
        if lv < 1:
            raise argparse.ArgumentTypeError("concurrency levels must be >= 1")
    return levels


def _print_summary(meta, levels):
    print()
    print("=" * 78)
    print("LOAD TEST -- FULL REQUEST PATH (HTTP transport + FastAPI + Spark inference)")
    print("=" * 78)
    print(f"host:            {meta['host']}")
    print(f"endpoint:        {meta['endpoint']}  ({levels[0]['method']})")
    print(f"duration/level:  {meta['duration_seconds']}s   warmup/level: {meta['warmup_seconds']}s")
    print(f"git commit:      {meta['sysinfo']['git_commit'][:12]}   cpus: {meta['sysinfo']['cpu_count']}")
    print("-" * 78)
    header = f"{'conc':>5} | {'thrpt req/s':>12} | {'p50 ms':>9} | {'p95 ms':>9} | {'p99 ms':>9} | {'errors':>6}"
    print(header)
    print("-" * 78)
    for lv in levels:
        lat = lv["latency_ms"]

        def fmt(v):
            return f"{v:.1f}" if isinstance(v, (int, float)) else "-"

        print(
            f"{lv['concurrency']:>5} | {lv['throughput_req_per_s']:>12.2f} | "
            f"{fmt(lat['p50']):>9} | {fmt(lat['p95']):>9} | {fmt(lat['p99']):>9} | {lv['error_count']:>6}"
        )
    print("=" * 78)
    print("Throughput = sustained SUCCESSFUL req/s over the measurement window")
    print("at the stated concurrency. Latency percentiles are nearest-rank.")
    print("=" * 78)


async def _amain(args, stop_flag):
    levels = []
    for conc in args.concurrency:
        if stop_flag.stop:
            break
        print(f"[load_test] benchmarking concurrency={conc} ...", flush=True)
        result = await _bench_level(
            args.host, args.endpoint, conc, args.duration_seconds, args.warmup_seconds, stop_flag
        )
        levels.append(result)
    return levels


def main():
    parser = argparse.ArgumentParser(description="Async HTTP load test (full request path).")
    parser.add_argument("--host", default=os.environ.get("BENCH_HOST", "http://localhost:8000"))
    parser.add_argument(
        "--concurrency",
        type=_parse_concurrency,
        default=os.environ.get("BENCH_CONCURRENCY", "8"),
        help="int or comma list, e.g. '1,4,8,16,32' for a latency-under-load curve",
    )
    parser.add_argument("--duration-seconds", type=float, default=float(os.environ.get("BENCH_DURATION", "30")))
    parser.add_argument("--warmup-seconds", type=float, default=float(os.environ.get("BENCH_WARMUP", "5")))
    parser.add_argument("--endpoint", default=os.environ.get("BENCH_ENDPOINT", "/predict/sentiment"))
    parser.add_argument("--output", default=None, help="JSON output path (default: bench/results/load_test_<ts>.json)")
    args = parser.parse_args()

    # _parse_concurrency may not have run if default came from env as a string.
    if not isinstance(args.concurrency, list):
        args.concurrency = _parse_concurrency(args.concurrency)

    stop_flag = StopFlag()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _handle_sigint(*_):
        print("\n[load_test] Ctrl-C received, stopping cleanly...", flush=True)
        stop_flag.stop = True

    try:
        loop.add_signal_handler(signal.SIGINT, _handle_sigint)
    except (NotImplementedError, RuntimeError):
        signal.signal(signal.SIGINT, lambda *_: _handle_sigint())

    try:
        levels = loop.run_until_complete(_amain(args, stop_flag))
    finally:
        loop.close()

    meta = {
        "benchmark": "load_test",
        "measures": "FULL REQUEST PATH (HTTP transport + FastAPI + in-process Spark inference)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": args.host,
        "endpoint": args.endpoint,
        "duration_seconds": args.duration_seconds,
        "warmup_seconds": args.warmup_seconds,
        "concurrency_levels": [lv["concurrency"] for lv in levels],
        "percentile_method": "nearest-rank",
        "sysinfo": collect_sysinfo(),
        "results": levels,
    }

    if levels:
        _print_summary(meta, levels)
    else:
        print("[load_test] no results (interrupted before any level completed).")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else RESULTS_DIR / f"load_test_{int(time.time())}.json"
    out_path.write_text(json.dumps(meta, indent=2))
    print(f"[load_test] results written to {out_path}")


if __name__ == "__main__":
    main()

"""
latency_sklearn.py - in-process latency of the pure-numpy sentiment path.

MEASURES: INFERENCE-ONLY, pure numpy, NO Spark, NO HTTP. It imports
src.serving.fast_sentiment.FastSentiment (which has zero pyspark imports),
warms up, then times N sequential predict() calls over a rotating set of
realistic review texts. This is the Spark-free counterpart of
bench/latency_inference_only.py (which measures the Spark PipelineModel.transform
path at ~hundreds of ms/call). Same model, same weights, sub-ms target.

Single-threaded by design: throughput is calls/s on one thread.

Example:
    .venv/bin/python bench/latency_sklearn.py --num-calls 2000 --warmup 50

Percentiles are nearest-rank (see bench/sysinfo.py::percentile).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bench.sysinfo import collect_sysinfo, latency_stats_ms  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Same rotating realistic texts as the Spark inference-only bench, so the numpy
# and Spark numbers exercise comparable input.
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


def main():
    parser = argparse.ArgumentParser(
        description="Pure-numpy sentiment inference latency (NO Spark, NO HTTP)."
    )
    parser.add_argument("--num-calls", type=int, default=int(os.environ.get("BENCH_NUM_CALLS", "2000")))
    parser.add_argument("--warmup", type=int, default=int(os.environ.get("BENCH_WARMUP_CALLS", "50")))
    parser.add_argument("--artifact-dir", default="data/processed/sentiment_fast",
                        help="Directory with the exported numpy artifact.")
    parser.add_argument("--output", default=None,
                        help="JSON output path (default: bench/results/latency_sklearn_<ts>.json)")
    args = parser.parse_args()

    # Import + construct INSIDE main() (after parse_args) so `--help` works even
    # when the artifact is absent; __init__ raises a clear error if it's missing.
    from src.serving.fast_sentiment import FastSentiment

    artifact_dir = Path(args.artifact_dir)
    if not artifact_dir.is_absolute():
        artifact_dir = PROJECT_ROOT / artifact_dir
    if not artifact_dir.is_dir():
        print("=" * 70)
        print("NUMPY LATENCY BENCHMARK -- CANNOT RUN")
        print(f"Artifact not found at: {artifact_dir}")
        print("Run eval/export_sentiment_sklearn.py first to produce it.")
        print("=" * 70)
        sys.exit(2)

    print("[numpy-latency] loading FastSentiment artifact...", flush=True)
    fast = FastSentiment(str(artifact_dir))

    # Warmup: pay numpy import / first-call allocation cost outside the measured region.
    print(f"[numpy-latency] warming up with {args.warmup} calls...", flush=True)
    for i in range(args.warmup):
        fast.predict(REVIEW_TEXTS[i % len(REVIEW_TEXTS)])

    # Measured: N sequential, single-threaded calls.
    print(f"[numpy-latency] timing {args.num_calls} sequential predict calls...", flush=True)
    latencies = []
    t_start = time.perf_counter()
    for i in range(args.num_calls):
        text = REVIEW_TEXTS[i % len(REVIEW_TEXTS)]
        t0 = time.perf_counter()
        fast.predict(text)
        latencies.append(time.perf_counter() - t0)
    total_wall = time.perf_counter() - t_start

    stats = latency_stats_ms(latencies)
    throughput = len(latencies) / total_wall if total_wall > 0 else 0.0

    meta = {
        "benchmark": "latency_sklearn",
        "measures": "INFERENCE-ONLY, pure numpy, NO Spark, NO HTTP",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_dir": str(artifact_dir),
        "num_calls": len(latencies),
        "warmup_calls": args.warmup,
        "single_thread_throughput_calls_per_s": round(throughput, 2),
        "total_wall_s": round(total_wall, 4),
        "percentile_method": "nearest-rank",
        "latency_ms": {
            "p50": round(stats["p50_ms"], 4) if stats["p50_ms"] is not None else None,
            "p95": round(stats["p95_ms"], 4) if stats["p95_ms"] is not None else None,
            "p99": round(stats["p99_ms"], 4) if stats["p99_ms"] is not None else None,
            "max": round(stats["max_ms"], 4) if stats["max_ms"] is not None else None,
            "mean": round(stats["mean_ms"], 4) if stats["mean_ms"] is not None else None,
        },
        "sysinfo": collect_sysinfo(),
    }

    print()
    print("=" * 70)
    print("NUMPY SENTIMENT LATENCY (INFERENCE-ONLY, pure numpy, NO Spark, NO HTTP)")
    print("=" * 70)
    print(f"calls measured:  {meta['num_calls']}  (warmup {meta['warmup_calls']})")
    print(f"throughput:      {meta['single_thread_throughput_calls_per_s']} calls/s (1 thread)")
    lat = meta["latency_ms"]
    print(f"p50 / p95 / p99: {lat['p50']} / {lat['p95']} / {lat['p99']} ms")
    print(f"mean / max:      {lat['mean']} / {lat['max']} ms")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else RESULTS_DIR / f"latency_sklearn_{int(time.time())}.json"
    out_path.write_text(json.dumps(meta, indent=2))
    print(f"[numpy-latency] results written to {out_path}")


if __name__ == "__main__":
    main()

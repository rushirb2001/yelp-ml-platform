"""
latency_inference_only.py - in-process MODEL INFERENCE latency.

MEASURES: INFERENCE-ONLY (no HTTP). It imports ModelService, builds a real
SparkSession via get_spark_session(), loads the sentiment model the exact same
way serving does, warms up, then times N sequential predict_sentiment(text)
calls. This isolates the cost of `Spark PipelineModel.transform` + result
collection per call, with NO HTTP transport / FastAPI overhead -- the
complement of load_test.py.

Single-threaded by design: throughput here is calls/s on one thread, a lower
bound that load_test.py's concurrent full-path numbers can be compared against.

We instantiate ModelService and call .load_sentiment_model() rather than
loading a PipelineModel from a hardcoded path -- this reuses the service's own
(correct) path logic and measures exactly what production serving runs.

Example:
    .venv/bin/python bench/latency_inference_only.py --num-calls 500 --warmup 20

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

# Same rotating realistic texts as the load test, so inference-only and
# full-path numbers exercise comparable input.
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
    parser = argparse.ArgumentParser(description="In-process sentiment inference latency (no HTTP).")
    parser.add_argument("--num-calls", type=int, default=int(os.environ.get("BENCH_NUM_CALLS", "500")))
    parser.add_argument("--warmup", type=int, default=int(os.environ.get("BENCH_WARMUP_CALLS", "20")))
    parser.add_argument("--output", default=None, help="JSON output path (default: bench/results/inference_only_<ts>.json)")
    args = parser.parse_args()

    from configs.config import PROCESSED_DATA_DIR

    # Guard: the model must exist. ModelService loads from
    # PROCESSED_DATA_DIR / "sentiment_model" -- check that exact path.
    model_path = PROCESSED_DATA_DIR / "sentiment_model"
    if not model_path.exists():
        print("=" * 70)
        print("INFERENCE-ONLY BENCHMARK -- CANNOT RUN")
        print(f"Sentiment model not found at: {model_path}")
        print("Train/produce the model first (e.g. via the training scripts),")
        print("then re-run this benchmark.")
        print("=" * 70)
        sys.exit(2)

    from src.api.model_service import ModelService
    from src.utils.spark_utils import get_spark_session, stop_spark_session

    print("[inference] starting Spark session...", flush=True)
    spark = get_spark_session("YelpMLPlatformBenchInference")

    try:
        service = ModelService(spark)
        print("[inference] loading sentiment model...", flush=True)
        service.load_sentiment_model()

        # Warmup: pay JIT / Spark codegen cost outside the measured region.
        print(f"[inference] warming up with {args.warmup} calls...", flush=True)
        for i in range(args.warmup):
            service.predict_sentiment(REVIEW_TEXTS[i % len(REVIEW_TEXTS)])

        # Measured: N sequential, single-threaded calls.
        print(f"[inference] timing {args.num_calls} sequential predict calls...", flush=True)
        latencies = []
        t_start = time.perf_counter()
        for i in range(args.num_calls):
            text = REVIEW_TEXTS[i % len(REVIEW_TEXTS)]
            t0 = time.perf_counter()
            service.predict_sentiment(text)
            latencies.append(time.perf_counter() - t0)
        total_wall = time.perf_counter() - t_start
    finally:
        stop_spark_session(spark)

    stats = latency_stats_ms(latencies)
    throughput = len(latencies) / total_wall if total_wall > 0 else 0.0

    meta = {
        "benchmark": "latency_inference_only",
        "measures": "INFERENCE-ONLY (in-process Spark PipelineModel.transform, no HTTP)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "num_calls": len(latencies),
        "warmup_calls": args.warmup,
        "single_thread_throughput_calls_per_s": round(throughput, 2),
        "total_wall_s": round(total_wall, 3),
        "percentile_method": "nearest-rank",
        "latency_ms": {
            "p50": round(stats["p50_ms"], 2) if stats["p50_ms"] is not None else None,
            "p95": round(stats["p95_ms"], 2) if stats["p95_ms"] is not None else None,
            "p99": round(stats["p99_ms"], 2) if stats["p99_ms"] is not None else None,
            "max": round(stats["max_ms"], 2) if stats["max_ms"] is not None else None,
            "mean": round(stats["mean_ms"], 2) if stats["mean_ms"] is not None else None,
        },
        "sysinfo": collect_sysinfo(),
    }

    print()
    print("=" * 70)
    print("INFERENCE-ONLY LATENCY (no HTTP, single thread)")
    print("=" * 70)
    print(f"calls measured:  {meta['num_calls']}  (warmup {meta['warmup_calls']})")
    print(f"throughput:      {meta['single_thread_throughput_calls_per_s']} calls/s (1 thread)")
    lat = meta["latency_ms"]
    print(f"p50 / p95 / p99: {lat['p50']} / {lat['p95']} / {lat['p99']} ms")
    print(f"mean / max:      {lat['mean']} / {lat['max']} ms")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else RESULTS_DIR / f"inference_only_{int(time.time())}.json"
    out_path.write_text(json.dumps(meta, indent=2))
    print(f"[inference] results written to {out_path}")


if __name__ == "__main__":
    main()

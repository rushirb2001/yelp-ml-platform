"""
pipeline_throughput.py - Spark ETL / aggregation throughput.

MEASURES: Spark DATA-PIPELINE throughput (rows/sec) for a representative
transform over a reviews dataset. This is the batch data-processing path, NOT
serving -- it answers "how fast can Spark chew through rows on this box".

Two ops:
  * --op etl    : read input (JSON or parquet) -> select/cast a stable set of
                  review columns -> write parquet. The write IS the action, so
                  the transform is materialized inside the timed region.
  * --op filter : read input -> filter positive reviews (stars >= 4) ->
                  groupBy stars -> count -> .collect(). Spark is lazy, so we
                  force a terminal action (.collect()) INSIDE the timer;
                  without it we would time ~0ms and report nonsense rows/sec.

rows/sec = input_row_count / elapsed_seconds, where:
  * input_row_count is counted in a SEPARATE pass OUTSIDE the timer.
  * elapsed_seconds covers only the transform + terminal action (write or
    collect), measured with time.perf_counter().

Output (incl. JSON) is written under bench/ -- never into data/processed/. The
default --output is a tempdir-style path inside bench/results/.

Examples:
    .venv/bin/python bench/pipeline_throughput.py \
        --input data/processed/arizona_reviews_sample.parquet --op filter
    .venv/bin/python bench/pipeline_throughput.py \
        --input data/processed/arizona_reviews_sample.parquet --op etl
"""
import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bench.sysinfo import collect_sysinfo  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _read_input(spark, input_path):
    """Read parquet or ndjson based on extension; default to parquet."""
    p = str(input_path)
    lower = p.lower()
    if lower.endswith(".json") or lower.endswith(".ndjson") or lower.endswith(".jsonl"):
        return spark.read.json(p), "json"
    # Parquet directory (Spark parquet output is a directory) or .parquet file.
    return spark.read.parquet(p), "parquet"


def _spark_runtime_config(spark):
    """Read the config ACTUALLY in effect (a preexisting JVM may differ from request)."""
    sc = spark.sparkContext
    conf = sc.getConf()

    def g(key, default=None):
        try:
            return conf.get(key, default)
        except Exception:  # noqa: BLE001
            return default

    return {
        "master": sc.master,
        "default_parallelism": sc.defaultParallelism,
        "driver_memory": g("spark.driver.memory"),
        "executor_memory": g("spark.executor.memory"),
        "sql_shuffle_partitions": g("spark.sql.shuffle.partitions"),
        "default_parallelism_conf": g("spark.default.parallelism"),
        "adaptive_enabled": g("spark.sql.adaptive.enabled"),
        "serializer": g("spark.serializer"),
        "app_id": sc.applicationId,
    }


def main():
    parser = argparse.ArgumentParser(description="Spark pipeline throughput (rows/sec).")
    parser.add_argument("--input", required=True, help="path to reviews ndjson or parquet")
    parser.add_argument(
        "--output",
        default=None,
        help="parquet output dir for --op etl (default: under bench/results/, NEVER data/)",
    )
    parser.add_argument("--op", choices=["etl", "filter"], default="etl")
    parser.add_argument("--json-output", default=None, help="results JSON path (default: bench/results/pipeline_<ts>.json)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print("=" * 70)
        print("PIPELINE THROUGHPUT BENCHMARK -- CANNOT RUN")
        print(f"Input path not found: {input_path}")
        print("=" * 70)
        sys.exit(2)

    from src.utils.spark_utils import get_spark_session, stop_spark_session

    # Default ETL output lands UNDER bench/ -- never in data/processed/.
    etl_output = None
    if args.op == "etl":
        etl_output = Path(args.output) if args.output else (RESULTS_DIR / f"_etl_out_{int(time.time())}.parquet")

    print("[pipeline] starting Spark session...", flush=True)
    spark = get_spark_session("YelpMLPlatformBenchPipeline")

    result = None
    try:
        runtime_cfg = _spark_runtime_config(spark)

        df, input_format = _read_input(spark, input_path)

        # Count rows in a SEPARATE pass, OUTSIDE the timed region.
        print("[pipeline] counting input rows (untimed)...", flush=True)
        input_rows = df.count()

        if args.op == "etl":
            # Stable subset of review columns, cast defensively. Columns that
            # are absent in the source are simply skipped.
            from pyspark.sql.functions import col

            available = set(df.columns)
            wanted = ["review_id", "business_id", "user_id", "stars", "useful", "funny", "cool", "text", "date"]
            select_cols = [c for c in wanted if c in available] or df.columns

            print(f"[pipeline] ETL: select {len(select_cols)} cols -> write parquet ...", flush=True)
            if etl_output.exists():
                shutil.rmtree(etl_output, ignore_errors=True)

            t0 = time.perf_counter()
            out = df.select(*[col(c) for c in select_cols])
            # .write IS the action -> materializes the transform inside the timer.
            out.write.mode("overwrite").parquet(str(etl_output))
            elapsed = time.perf_counter() - t0
            op_detail = {"op": "etl", "selected_columns": select_cols, "output": str(etl_output)}

        else:  # filter
            from pyspark.sql.functions import col

            print("[pipeline] FILTER: stars>=4 -> groupBy(stars).count() -> collect ...", flush=True)
            t0 = time.perf_counter()
            agg = df.filter(col("stars") >= 4).groupBy("stars").count()
            # Force a terminal action INSIDE the timer (Spark is lazy).
            rows = agg.collect()
            elapsed = time.perf_counter() - t0
            op_detail = {"op": "filter", "groups": [r.asDict() for r in rows]}

        rows_per_s = input_rows / elapsed if elapsed > 0 else None

        result = {
            "benchmark": "pipeline_throughput",
            "measures": "Spark data-pipeline throughput (rows/sec) -- batch ETL/aggregation, not serving",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "input_path": str(input_path),
            "input_format": input_format,
            "input_row_count": input_rows,
            "elapsed_seconds": round(elapsed, 4),
            "rows_per_second": round(rows_per_s, 2) if rows_per_s is not None else None,
            "operation": op_detail,
            "spark_runtime_config": runtime_cfg,
            "machine": {
                "cpu_count": os.cpu_count(),
            },
            "sysinfo": collect_sysinfo(),
        }
    finally:
        stop_spark_session(spark)
        # Clean up the temp ETL output unless the user explicitly chose --output.
        if args.op == "etl" and args.output is None and etl_output is not None:
            shutil.rmtree(etl_output, ignore_errors=True)

    print()
    print("=" * 70)
    print("PIPELINE THROUGHPUT (Spark batch ETL/aggregation)")
    print("=" * 70)
    print(f"op:              {args.op}")
    print(f"input:           {result['input_path']} ({result['input_format']})")
    print(f"input rows:      {result['input_row_count']:,}")
    print(f"elapsed:         {result['elapsed_seconds']} s")
    print(f"throughput:      {result['rows_per_second']:,} rows/sec" if result["rows_per_second"] else "throughput: n/a")
    cfg = result["spark_runtime_config"]
    print(f"master:          {cfg['master']}   defaultParallelism: {cfg['default_parallelism']}")
    print(f"driver.memory:   {cfg['driver_memory']}   shuffle.partitions: {cfg['sql_shuffle_partitions']}")
    print(f"cpus:            {result['machine']['cpu_count']}")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.json_output) if args.json_output else RESULTS_DIR / f"pipeline_{args.op}_{int(time.time())}.json"
    out_json.write_text(json.dumps(result, indent=2))
    print(f"[pipeline] results written to {out_json}")


if __name__ == "__main__":
    main()

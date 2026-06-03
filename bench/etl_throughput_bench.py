#!/usr/bin/env python3
"""
Stable ETL-throughput benchmark: run the full review JSON->Parquet pipeline N times
and report per-run + median rows/sec. Each run's timed region is read(JSON, explicit
schema) + write(Parquet) — the write is the terminal action that forces a full
single pass. Run 1 is cold-ish OS cache; later runs are warm. We report all + median.
Writes provenance-stamped JSON to bench/results/etl_throughput.json.
"""
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

from bench.sysinfo import collect_sysinfo

RAW = PROJECT_ROOT / "data" / "raw"
RESULTS = PROJECT_ROOT / "bench" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
REVIEW_JSON = str(RAW / "yelp_academic_dataset_review.json")
TMP_OUT = str(PROJECT_ROOT / "data" / "processed" / "_etl_bench_tmp.parquet")

SCHEMA = StructType([
    StructField("review_id", StringType(), True),
    StructField("user_id", StringType(), True),
    StructField("business_id", StringType(), True),
    StructField("stars", DoubleType(), True),
    StructField("useful", LongType(), True),
    StructField("funny", LongType(), True),
    StructField("cool", LongType(), True),
    StructField("text", StringType(), True),
    StructField("date", StringType(), True),
])

N_RUNS = int(os.environ.get("N_RUNS", "3"))


def main():
    spark = (
        SparkSession.builder.appName("ETLThroughputBench")
        .master("local[*]")
        .config("spark.driver.memory", "10g")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    in_bytes = os.path.getsize(REVIEW_JSON)
    runs = []
    for i in range(N_RUNS):
        if os.path.exists(TMP_OUT):
            shutil.rmtree(TMP_OUT)
        t0 = time.perf_counter()
        (spark.read.schema(SCHEMA).json(REVIEW_JSON)
            .select("review_id", "user_id", "business_id", "stars",
                    "useful", "funny", "cool", "text",
                    F.to_date("date").alias("date"))
            .write.mode("overwrite").parquet(TMP_OUT))
        secs = time.perf_counter() - t0
        runs.append(secs)
        print(f"run {i+1}/{N_RUNS}: {secs:.2f}s", flush=True)

    n_rows = spark.read.parquet(TMP_OUT).count()
    if os.path.exists(TMP_OUT):
        shutil.rmtree(TMP_OUT)

    rps = [n_rows / s for s in runs]
    out = {
        "sysinfo": collect_sysinfo(),
        "input": REVIEW_JSON,
        "input_size_bytes": in_bytes,
        "rows": n_rows,
        "n_runs": N_RUNS,
        "per_run_seconds": [round(s, 3) for s in runs],
        "per_run_rows_per_sec": [round(r, 1) for r in rps],
        "median_seconds": round(statistics.median(runs), 3),
        "median_rows_per_sec": round(statistics.median(rps), 1),
        "median_mb_per_sec": round(in_bytes / 1e6 / statistics.median(runs), 2),
        "spark_config": {"master": "local[*]", "driver.memory": "10g",
                         "shuffle.partitions": "64", "cores": os.cpu_count()},
        "note": "Timed region = read(JSON, explicit schema)+write(Parquet snappy). "
                "Run 1 cold-ish OS cache; later runs warm. Report median.",
    }
    with open(RESULTS / "etl_throughput.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in
          ["rows", "per_run_seconds", "median_rows_per_sec", "median_mb_per_sec"]}, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()

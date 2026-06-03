#!/usr/bin/env python3
"""
Full-dataset ETL throughput measurement + dataset profiling.

Phase A (TIMED): read raw review JSON (explicit schema, single pass) -> select/cast
  representative columns -> write Parquet. This is the data-pipeline throughput number
  (rows/sec) over the FULL Yelp Open Dataset review file.
Phase B (profiling, timed separately): star/sentiment distribution, per-user and
  per-business interaction density, k-core filtered sizes, Arizona-Restaurants subset
  size. These numbers drive defensible dataset-size reporting and the recommender
  k-core decision.

Self-contained: own SparkSession, explicit schemas (no inferSchema double-scan).
Writes a provenance-stamped JSON to bench/results/etl_profile.json.
"""
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Pin PySpark workers/driver to THIS interpreter (venv 3.11) to avoid version mismatch.
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from bench.sysinfo import collect_sysinfo

RAW = PROJECT_ROOT / "data" / "raw"
PROC = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "bench" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

REVIEW_JSON = str(RAW / "yelp_academic_dataset_review.json")
BUSINESS_JSON = str(RAW / "yelp_academic_dataset_business.json")
REVIEW_PARQUET = str(PROC / "reviews_full.parquet")

REVIEW_SCHEMA = StructType([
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

BUSINESS_SCHEMA = StructType([
    StructField("business_id", StringType(), True),
    StructField("name", StringType(), True),
    StructField("city", StringType(), True),
    StructField("state", StringType(), True),
    StructField("stars", DoubleType(), True),
    StructField("review_count", LongType(), True),
    StructField("is_open", LongType(), True),
    StructField("categories", StringType(), True),
])


def build_spark():
    return (
        SparkSession.builder.appName("FullETLProfile")
        .master("local[*]")
        .config("spark.driver.memory", "10g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.default.parallelism", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryoserializer.buffer.max", "512m")
        .getOrCreate()
    )


def main():
    out = {"sysinfo": collect_sysinfo(), "phases": {}}
    spark = build_spark()
    sc = spark.sparkContext
    out["spark_config"] = {
        "master": sc.master,
        "driver.memory": spark.conf.get("spark.driver.memory"),
        "sql.shuffle.partitions": spark.conf.get("spark.sql.shuffle.partitions"),
        "default.parallelism": spark.conf.get("spark.default.parallelism"),
        "defaultParallelism": sc.defaultParallelism,
    }
    print("Spark config:", json.dumps(out["spark_config"], indent=2), flush=True)

    # ---------- PHASE A: TIMED ETL (JSON -> Parquet) ----------
    print("\n[Phase A] Timed ETL: review JSON -> Parquet ...", flush=True)
    t0 = time.perf_counter()
    raw = spark.read.schema(REVIEW_SCHEMA).json(REVIEW_JSON)
    etl = raw.select(
        "review_id", "user_id", "business_id", "stars",
        "useful", "funny", "cool", "text",
        F.to_date("date").alias("date"),
    )
    etl.write.mode("overwrite").parquet(REVIEW_PARQUET)
    etl_secs = time.perf_counter() - t0

    # cheap parquet metadata count (separate, untimed)
    reviews = spark.read.parquet(REVIEW_PARQUET)
    n_rows = reviews.count()
    out["phases"]["etl"] = {
        "input": REVIEW_JSON,
        "input_size_bytes": os.path.getsize(REVIEW_JSON),
        "output": REVIEW_PARQUET,
        "rows": n_rows,
        "elapsed_seconds": round(etl_secs, 3),
        "rows_per_second": round(n_rows / etl_secs, 1),
        "mb_per_second": round(os.path.getsize(REVIEW_JSON) / 1e6 / etl_secs, 2),
        "note": "Timed region = read(JSON, explicit schema) + write(Parquet, snappy). "
                "Terminal write action forces full single-pass pipeline. local[*], 8 cores.",
    }
    print(f"[Phase A] {n_rows:,} rows in {etl_secs:.1f}s = "
          f"{n_rows/etl_secs:,.0f} rows/s", flush=True)

    reviews = reviews.cache()
    reviews.count()

    # ---------- PHASE B: PROFILING ----------
    print("\n[Phase B] Profiling ...", flush=True)
    tB = time.perf_counter()

    # star distribution
    star_rows = reviews.groupBy("stars").count().orderBy("stars").collect()
    star_dist = {str(r["stars"]): r["count"] for r in star_rows}

    # sentiment label distribution (1-2 -> 0 neg, 3 -> 1 neu, 4-5 -> 2 pos)
    sent = reviews.withColumn(
        "sentiment",
        F.when(F.col("stars") <= 2, 0).when(F.col("stars") == 3, 1).otherwise(2),
    )
    sent_rows = sent.groupBy("sentiment").count().orderBy("sentiment").collect()
    sent_dist = {str(int(r["sentiment"])): r["count"] for r in sent_rows}

    # interaction density
    n_users = reviews.select("user_id").distinct().count()
    n_items = reviews.select("business_id").distinct().count()

    # k-core sizes (users with >=k reviews AND businesses with >=k reviews, one pass each)
    def kcore_sizes(k):
        u_ok = reviews.groupBy("user_id").count().filter(F.col("count") >= k).select("user_id")
        b_ok = reviews.groupBy("business_id").count().filter(F.col("count") >= k).select("business_id")
        filt = (reviews.join(F.broadcast(u_ok), "user_id")
                       .join(b_ok, "business_id"))
        filt = filt.cache()
        inter = filt.count()
        uu = filt.select("user_id").distinct().count()
        ii = filt.select("business_id").distinct().count()
        filt.unpersist()
        return {"k": k, "interactions": inter, "users": uu, "items": ii}

    kcore5 = kcore_sizes(5)
    print("  kcore5:", kcore5, flush=True)
    kcore10 = kcore_sizes(10)
    print("  kcore10:", kcore10, flush=True)

    # Arizona Restaurants subset
    biz = spark.read.schema(BUSINESS_SCHEMA).json(BUSINESS_JSON)
    az_rest = biz.filter((F.col("state") == "AZ") & (F.col("categories").contains("Restaurants")))
    n_az_rest_biz = az_rest.count()
    az_reviews = reviews.join(F.broadcast(az_rest.select("business_id")), "business_id")
    n_az_rest_reviews = az_reviews.count()
    az_users = az_reviews.select("user_id").distinct().count()

    out["phases"]["profile"] = {
        "elapsed_seconds": round(time.perf_counter() - tB, 1),
        "total_reviews": n_rows,
        "distinct_users": n_users,
        "distinct_businesses": n_items,
        "star_distribution": star_dist,
        "sentiment_distribution": sent_dist,
        "kcore_user5_item5": kcore5,
        "kcore_user10_item10": kcore10,
        "arizona_restaurants_businesses": n_az_rest_biz,
        "arizona_restaurants_reviews": n_az_rest_reviews,
        "arizona_restaurants_distinct_users": az_users,
    }
    print("[Phase B] profile:", json.dumps(out["phases"]["profile"], indent=2), flush=True)

    with open(RESULTS / "etl_profile.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nWROTE", RESULTS / "etl_profile.json", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()

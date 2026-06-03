#!/usr/bin/env python3
"""
At-scale evaluation driver for the ALS collaborative-filtering recommender.

Produces DEFENSIBLE, fully provenance-stamped numbers:
  - RMSE / MAE with explicit cold-start accounting (n_test_total, n_eval, coverage,
    prediction distribution) via CollaborativeFilteringRecommender.evaluate().
  - Top-N ranking metrics Precision/Recall/MAP/NDCG @ {10,20} via
    src.models.ranking_eval.evaluate_ranking() (RankingMetrics + manual cross-check).

Reads from the full reviews Parquet (default data/processed/reviews_full.parquet),
does a SEEDED split, trains, evaluates, logs to MLflow (file:./mlruns), and writes a
provenance-stamped JSON to eval/results/.

ENVIRONMENT (DO NOT run from the agent; the orchestrator runs this):
  export JAVA_HOME=/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home
  .venv/bin/python eval/run_recommender_eval.py [args...]

This script builds its OWN SparkSession (NOT src.utils.get_spark_session, which hardcodes
4g/8 partitions) so --driver-memory and shuffle partitions are configurable.
NOTE: in local[*] mode, spark.driver.memory set via .config() may not resize the already
launched JVM heap; the orchestrator is expected to pass driver memory appropriately.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.models.ranking_eval import evaluate_popularity_baseline, evaluate_ranking
from src.models.recommender import CollaborativeFilteringRecommender
from src.utils.mlflow_utils import MLflowTracker


def parse_args():
    p = argparse.ArgumentParser(description="At-scale ALS recommender evaluation")
    p.add_argument("--parquet", default="data/processed/reviews_full.parquet")
    p.add_argument("--min-user-interactions", type=int, default=5)
    p.add_argument("--min-item-interactions", type=int, default=5)
    p.add_argument("--sample-fraction", type=float, default=1.0)
    p.add_argument("--rank", type=int, default=10)
    p.add_argument("--max-iter", type=int, default=10)
    p.add_argument("--reg-param", type=float, default=0.1)
    p.add_argument("--implicit-prefs", action="store_true",
                   help="Use implicit-feedback ALS (standard model for top-N RANKING). "
                        "Explicit ALS (default) is for rating RMSE; its top-N is near-random.")
    p.add_argument("--alpha", type=float, default=10.0, help="Implicit-feedback confidence scaling (implicit only)")
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--ranking-user-sample", type=int, default=50000)
    p.add_argument("--driver-memory", default="10g")
    p.add_argument("--shuffle-partitions", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-date", default=None, help="ISO timestamp override; defaults to runtime UTC now")
    p.add_argument("--output-dir", default="eval/results")
    return p.parse_args()


def build_spark(driver_memory: str, shuffle_partitions: int) -> SparkSession:
    """Build a fresh, configurable SparkSession (local[*], kryo, adaptive)."""
    py = sys.executable
    os.environ["PYSPARK_PYTHON"] = py
    os.environ["PYSPARK_DRIVER_PYTHON"] = py
    return (
        SparkSession.builder.appName("RecommenderEvalAtScale")
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryoserializer.buffer.max", "512m")
        .getOrCreate()
    )


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(project_root)).decode().strip()
    except Exception:
        return "unknown"


def git_tree_dirty() -> bool:
    """True if the working tree has uncommitted changes. If dirty, ``git_commit``
    (HEAD) does NOT fully describe the code that produced these numbers, so the
    provenance record flags it explicitly."""
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(project_root)).decode()
        return bool(out.strip())
    except Exception:
        return False


def reproduce_command(args) -> str:
    return (
        "export JAVA_HOME=/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home && "
        f".venv/bin/python eval/run_recommender_eval.py "
        f"--parquet {args.parquet} "
        f"--min-user-interactions {args.min_user_interactions} "
        f"--min-item-interactions {args.min_item_interactions} "
        f"--sample-fraction {args.sample_fraction} "
        f"--rank {args.rank} --max-iter {args.max_iter} --reg-param {args.reg_param} "
        f"{'--implicit-prefs --alpha ' + str(args.alpha) + ' ' if args.implicit_prefs else ''}"
        f"--test-fraction {args.test_fraction} "
        f"--ranking-user-sample {args.ranking_user_sample} "
        f"--driver-memory {args.driver_memory} "
        f"--shuffle-partitions {args.shuffle_partitions} "
        f"--seed {args.seed}"
    )


def main():
    args = parse_args()
    run_date = args.run_date or datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    spark = build_spark(args.driver_memory, args.shuffle_partitions)
    sc = spark.sparkContext

    print("=" * 70)
    print("AT-SCALE RECOMMENDER EVALUATION")
    print("=" * 70)
    print(f"Parquet: {args.parquet}")

    # --- Load + select interactions -------------------------------------------
    raw = spark.read.parquet(args.parquet)
    interactions = raw.select(
        F.col("user_id"), F.col("business_id"), F.col("stars").cast("double").alias("rating")
    ).filter(F.col("user_id").isNotNull() & F.col("business_id").isNotNull() & F.col("rating").isNotNull())

    n_raw = interactions.count()
    print(f"Raw interactions: {n_raw}")

    # --- Optional sample -------------------------------------------------------
    if args.sample_fraction < 1.0:
        interactions = interactions.sample(withReplacement=False, fraction=args.sample_fraction, seed=args.seed)

    # --- Single-pass (approximate) k-core filter -------------------------------
    # NOTE: This is a SINGLE-PASS k-core approximation: we compute per-user and
    # per-item counts ONCE and keep rows where user_count >= min_user AND
    # item_count >= min_item. A true k-core would iterate until convergence (removing
    # rows can drop other counts below threshold). Single-pass is documented and
    # acceptable for scale; it slightly over-includes borderline users/items.
    user_counts = interactions.groupBy("user_id").count().withColumnRenamed("count", "u_cnt")
    item_counts = interactions.groupBy("business_id").count().withColumnRenamed("count", "i_cnt")
    keep_users = user_counts.filter(F.col("u_cnt") >= args.min_user_interactions).select("user_id")
    keep_items = item_counts.filter(F.col("i_cnt") >= args.min_item_interactions).select("business_id")
    filtered = interactions.join(keep_users, "user_id").join(keep_items, "business_id")
    filtered = filtered.cache()

    n_interactions = filtered.count()
    n_users = filtered.select("user_id").distinct().count()
    n_items = filtered.select("business_id").distinct().count()
    print(f"After single-pass k-core (user>={args.min_user_interactions}, item>={args.min_item_interactions}): "
          f"interactions={n_interactions}, users={n_users}, items={n_items}")

    # --- Global StringIndexing (fit on the filtered set) -----------------------
    recommender = CollaborativeFilteringRecommender(
        rank=args.rank, max_iter=args.max_iter, reg_param=args.reg_param, cold_start_strategy="drop",
        implicit_prefs=args.implicit_prefs, alpha=args.alpha,
    )
    # prepare_data expects columns user_id, business_id, stars
    prepared = recommender.prepare_data(filtered.withColumnRenamed("rating", "stars"))
    prepared = prepared.cache()

    # --- Seeded random split ---------------------------------------------------
    train_df, test_df = prepared.randomSplit([1.0 - args.test_fraction, args.test_fraction], seed=args.seed)
    train_df = train_df.cache()
    test_df = test_df.cache()
    n_train = train_df.count()
    n_test = test_df.count()
    print(f"Split: train={n_train}, test={n_test} (test_fraction={args.test_fraction}, seed={args.seed})")

    # --- Train -----------------------------------------------------------------
    print("\nTraining ALS...")
    recommender.train(train_df)

    # --- RMSE/MAE with cold-start accounting -----------------------------------
    # RMSE is ONLY meaningful for explicit-feedback ALS. Implicit ALS predicts
    # preference scores (~0-1), not calibrated 1-5 ratings, so RMSE vs star labels
    # is meaningless and is explicitly marked N/A.
    if args.implicit_prefs:
        print("\nRegression metrics: N/A for implicit-feedback ALS (predicts preference, not 1-5 ratings).")
        reg_metrics = {"applicable": False,
                       "note": "RMSE/MAE not applicable to implicit-feedback ALS (preference scores, not 1-5 ratings)"}
    else:
        print("\nRegression metrics (RMSE/MAE) with cold-start accounting...")
        reg_metrics = recommender.evaluate(test_df)
        reg_metrics["applicable"] = True
        print(json.dumps(reg_metrics, indent=2, default=str))

    # --- Ranking metrics -------------------------------------------------------
    print("\nRanking metrics (Precision/Recall/MAP/NDCG @ 10,20)...")
    ranking_metrics = evaluate_ranking(
        recommender.model,
        train_df=train_df,
        test_df=test_df,
        k_values=[10, 20],
        user_sample=args.ranking_user_sample,
        seed=args.seed,
    )
    print(json.dumps(ranking_metrics, indent=2, default=str))

    # --- Most-popular-items ranking baseline (same protocol, same seeded users) -
    print("\nPopularity baseline (most-popular items, same protocol)...")
    popularity_baseline = evaluate_popularity_baseline(
        train_df=train_df,
        test_df=test_df,
        k_values=[10, 20],
        user_sample=args.ranking_user_sample,
        seed=args.seed,
    )
    print(json.dumps(popularity_baseline, indent=2, default=str))

    elapsed = time.time() - t0

    # --- Provenance record -----------------------------------------------------
    spark_conf = {
        "master": "local[*]",
        "driver.memory": args.driver_memory,
        "sql.shuffle.partitions": str(args.shuffle_partitions),
        "defaultParallelism": sc.defaultParallelism,
        "serializer": "KryoSerializer",
        "adaptive.enabled": "true",
    }
    record = {
        "task": "recommender_evaluation",
        "git_commit": git_commit(),
        "git_tree_dirty": git_tree_dirty(),
        "timestamp": run_date,
        "elapsed_seconds": round(elapsed, 3),
        "hardware": {
            "cpu_count": os.cpu_count(),
            "total_ram_bytes": _total_ram_bytes(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
        },
        "spark_config": spark_conf,
        "dataset": {
            "path": args.parquet,
            "raw_interactions": int(n_raw),
            "sample_fraction": args.sample_fraction,
            "kcore": {
                "method": "single-pass approximate k-core",
                "min_user_interactions": args.min_user_interactions,
                "min_item_interactions": args.min_item_interactions,
                "interactions": int(n_interactions),
                "users": int(n_users),
                "items": int(n_items),
            },
        },
        "split": {
            "method": "randomSplit (seeded)",
            "test_fraction": args.test_fraction,
            "seed": args.seed,
            "train_size": int(n_train),
            "test_size": int(n_test),
        },
        "hyperparameters": {
            "rank": args.rank,
            "max_iter": args.max_iter,
            "reg_param": args.reg_param,
            "cold_start_strategy": "drop",
            "implicit_prefs": bool(args.implicit_prefs),
            "alpha": args.alpha if args.implicit_prefs else None,
        },
        "metrics": {
            "regression": reg_metrics,
            "ranking": ranking_metrics,
            "ranking_popularity_baseline": popularity_baseline,
        },
        "reproduce_command": reproduce_command(args),
    }

    # --- Write JSON ------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = os.path.join(args.output_dir, f"recommender_eval_{stamp}.json")
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2, default=str)
    print(f"\nWrote provenance JSON: {out_path}")

    # --- MLflow ----------------------------------------------------------------
    try:
        tracker = MLflowTracker(experiment_name="yelp_recommender_eval")
        tracker.start_run(run_name=f"als_rank{args.rank}_reg{args.reg_param}")
        tracker.log_params(
            {
                "rank": args.rank,
                "max_iter": args.max_iter,
                "reg_param": args.reg_param,
                "min_user_interactions": args.min_user_interactions,
                "min_item_interactions": args.min_item_interactions,
                "sample_fraction": args.sample_fraction,
                "test_fraction": args.test_fraction,
                "ranking_user_sample": args.ranking_user_sample,
                "seed": args.seed,
            }
        )
        tracker.set_tags({"git_commit": record["git_commit"], "dataset": args.parquet})
        tracker.log_metrics(_flatten_metrics_for_mlflow(reg_metrics, ranking_metrics))
        tracker.log_text(json.dumps(record, indent=2, default=str), "provenance.json")
        tracker.end_run()
        print("Logged to MLflow (file:./mlruns).")
    except Exception as e:  # MLflow logging must never crash the eval
        print(f"WARNING: MLflow logging failed: {e}")

    spark.stop()
    print("=" * 70)
    print("RECOMMENDER EVALUATION COMPLETE")
    print("=" * 70)


def _total_ram_bytes():
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except Exception:
            return None


def _flatten_metrics_for_mlflow(reg_metrics: dict, ranking_metrics: dict) -> dict:
    """
    Flatten to a flat float dict with MLflow-legal keys (no '@'; use _at_).
    MLflow metric keys allow only alphanumerics / _ - . / and space.
    """
    flat = {}
    for key in ("rmse", "mae", "coverage", "n_eval", "n_test_total", "prediction_mean", "prediction_stddev"):
        v = reg_metrics.get(key)
        if isinstance(v, (int, float)):
            flat[f"reg_{key}"] = float(v)
    for k_str, m in ranking_metrics.items():
        if not isinstance(m, dict):
            continue
        for mk, mv in m.items():
            if isinstance(mv, (int, float)):
                flat[f"rank_{mk}_{k_str}"] = float(mv)  # e.g. rank_precision_at_k_10
    for top in ("n_eval_users", "n_qualifying_users"):
        if isinstance(ranking_metrics.get(top), (int, float)):
            flat[top] = float(ranking_metrics[top])
    return flat


if __name__ == "__main__":
    main()

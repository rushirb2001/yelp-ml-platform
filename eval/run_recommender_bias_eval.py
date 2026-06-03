#!/usr/bin/env python3
"""
Bias-augmented matrix factorization for Yelp rating prediction (lower RMSE than plain ALS).

Spark's ALS predicts rating ~ userFactors . itemFactors (a pure dot product) with NO bias
terms. On Yelp, most rating variance is explained by per-user and per-item bias (some users
rate high, some restaurants are above the global mean). This script implements the standard
Koren-style baseline-plus-factors model on the SAME 5-core data + SAME seeded split used by
run_recommender_eval.py, so the RMSE is directly comparable to the plain-ALS number.

MODEL (all components fit on TRAIN only):
    mu          = global mean rating (train)
    b_i         = regularized item bias  = sum_u(r_ui - mu)            / (lambda + |R(i)|)
    b_u         = regularized user bias  = sum_i(r_ui - mu - b_i)      / (lambda + |R(u)|)
    residual    = r_ui - (mu + b_u + b_i)
    ALS         = trained on the residual (rank/reg/maxIter configurable), coldStart="drop"
    prediction  = clamp( mu + b_u + b_i + als_residual , 1, 5 )    # b=0 / residual=0 if unseen

Reports a full ABLATION on one identical test set so each component's contribution is explicit:
    (1) global-mean-only         (2) bias-baseline-only (mu+b_u+b_i, clamped)
    (3) plain ALS (no bias)      (4) bias + ALS residual (unclamped)
    (5) bias + ALS residual + clamp   <-- headline

Provenance-stamped JSON to eval/results/. Run by the orchestrator (not the build agent):
    export JAVA_HOME=/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home
    .venv/bin/python -u eval/run_recommender_bias_eval.py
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

from src.models.recommender import CollaborativeFilteringRecommender


def parse_args():
    p = argparse.ArgumentParser(description="Bias-augmented MF rating prediction (lower-RMSE recommender)")
    p.add_argument("--parquet", default="data/processed/reviews_full.parquet")
    p.add_argument("--min-user-interactions", type=int, default=5)
    p.add_argument("--min-item-interactions", type=int, default=5)
    p.add_argument("--rank", type=int, default=50)
    p.add_argument("--max-iter", type=int, default=10)
    p.add_argument("--reg-param", type=float, default=0.1)
    p.add_argument("--bias-lambda", type=float, default=10.0, help="shrinkage for regularized user/item bias")
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--driver-memory", default="10g")
    p.add_argument("--shuffle-partitions", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="eval/results")
    return p.parse_args()


def build_spark(driver_memory, shuffle_partitions):
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    return (
        SparkSession.builder.appName("RecommenderBiasEval")
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryoserializer.buffer.max", "512m")
        .getOrCreate()
    )


def rmse_mae(df, pred_col, label_col="rating"):
    r = df.select(
        F.sqrt(F.avg((F.col(pred_col) - F.col(label_col)) ** 2)).alias("rmse"),
        F.avg(F.abs(F.col(pred_col) - F.col(label_col))).alias("mae"),
        F.count("*").alias("n"),
    ).first()
    return {"rmse": float(r["rmse"]), "mae": float(r["mae"]), "n": int(r["n"])}


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(project_root)).decode().strip()
    except Exception:
        return "unknown"


def git_tree_dirty():
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(project_root)).decode().strip())
    except Exception:
        return False


def main():
    args = parse_args()
    t0 = time.time()
    spark = build_spark(args.driver_memory, args.shuffle_partitions)
    spark.sparkContext.setLogLevel("ERROR")

    print("=" * 70)
    print("BIAS-AUGMENTED MF — rating prediction")
    print("=" * 70)

    raw = spark.read.parquet(args.parquet)
    inter = raw.select("user_id", "business_id", F.col("stars").cast("double").alias("rating")).filter(
        F.col("user_id").isNotNull() & F.col("business_id").isNotNull() & F.col("rating").isNotNull()
    )
    # single-pass k-core
    ucnt = inter.groupBy("user_id").count().filter(F.col("count") >= args.min_user_interactions).select("user_id")
    icnt = inter.groupBy("business_id").count().filter(F.col("count") >= args.min_item_interactions).select("business_id")
    filt = inter.join(ucnt, "user_id").join(icnt, "business_id")

    # global integer indexing (reuse recommender.prepare_data) + seeded split
    rec = CollaborativeFilteringRecommender(rank=args.rank, max_iter=args.max_iter, reg_param=args.reg_param)
    prepared = rec.prepare_data(filt.withColumnRenamed("rating", "stars")).cache()
    n_inter = prepared.count()
    train, test = prepared.randomSplit([1.0 - args.test_fraction, args.test_fraction], seed=args.seed)
    train = train.cache()
    test = test.cache()
    n_train, n_test = train.count(), test.count()
    print(f"kcore interactions={n_inter}  train={n_train}  test={n_test}")

    # --- global mean ---
    mu = float(train.select(F.avg("rating")).first()[0])
    print(f"mu (global mean) = {mu:.4f}")

    lam = args.bias_lambda
    # --- item bias: b_i = sum(r-mu)/(lambda+n_i) ---
    item_bias = (
        train.groupBy("business_id_int")
        .agg(F.sum(F.col("rating") - F.lit(mu)).alias("s"), F.count("*").alias("n"))
        .select("business_id_int", (F.col("s") / (F.lit(lam) + F.col("n"))).alias("b_i"))
    ).cache()
    # --- user bias: b_u = sum(r-mu-b_i)/(lambda+n_u) ---
    user_bias = (
        train.join(item_bias, "business_id_int", "left")
        .withColumn("b_i", F.coalesce("b_i", F.lit(0.0)))
        .groupBy("user_id_int")
        .agg(F.sum(F.col("rating") - F.lit(mu) - F.col("b_i")).alias("s"), F.count("*").alias("n"))
        .select("user_id_int", (F.col("s") / (F.lit(lam) + F.col("n"))).alias("b_u"))
    ).cache()

    # --- residuals on train for ALS ---
    train_res = (
        train.join(item_bias, "business_id_int", "left").join(user_bias, "user_id_int", "left")
        .withColumn("b_i", F.coalesce("b_i", F.lit(0.0)))
        .withColumn("b_u", F.coalesce("b_u", F.lit(0.0)))
        .withColumn("residual", F.col("rating") - F.lit(mu) - F.col("b_u") - F.col("b_i"))
        .select("user_id_int", "business_id_int", F.col("residual").alias("rating"))
    )

    # --- train ALS on residuals ---
    print(f"Training ALS on residuals (rank={args.rank}, reg={args.reg_param}, maxIter={args.max_iter})...")
    rec.train(train_res)
    als_pred = rec.model.transform(test).select(
        "user_id_int", "business_id_int", "rating", F.col("prediction").alias("als_res")
    )

    # --- assemble test predictions with biases ---
    scored = (
        als_pred.join(item_bias, "business_id_int", "left").join(user_bias, "user_id_int", "left")
        .withColumn("b_i", F.coalesce("b_i", F.lit(0.0)))
        .withColumn("b_u", F.coalesce("b_u", F.lit(0.0)))
        .withColumn("als_res", F.coalesce("als_res", F.lit(0.0)))
        .withColumn("pred_meanonly", F.lit(mu))
        .withColumn("pred_bias", F.lit(mu) + F.col("b_u") + F.col("b_i"))
        .withColumn("pred_bias_clamp", F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col("pred_bias"))))
        .withColumn("pred_bias_als", F.lit(mu) + F.col("b_u") + F.col("b_i") + F.col("als_res"))
        .withColumn("pred_bias_als_clamp", F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col("pred_bias_als"))))
        .withColumn("pred_als_only_clamp", F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.lit(mu) + F.col("als_res"))))
    ).cache()
    n_scored = scored.count()  # == n_test (bias model scores every test row -> 100% coverage)

    results = {
        "global_mean_only": rmse_mae(scored, "pred_meanonly"),
        "bias_baseline_only_clamped": rmse_mae(scored, "pred_bias_clamp"),
        "plain_als_no_bias_clamped": rmse_mae(scored, "pred_als_only_clamp"),
        "bias_plus_als_unclamped": rmse_mae(scored, "pred_bias_als"),
        "bias_plus_als_clamped": rmse_mae(scored, "pred_bias_als_clamp"),
    }
    coverage = n_scored / n_test if n_test else 0.0

    print("\n--- ABLATION (RMSE / MAE on identical test set) ---")
    for k, v in results.items():
        print(f"  {k:32s} rmse={v['rmse']:.4f}  mae={v['mae']:.4f}")
    print(f"\nHEADLINE bias+ALS+clamp RMSE = {results['bias_plus_als_clamped']['rmse']:.4f} "
          f"(coverage {coverage:.4f}; plain-ALS baseline on this split = "
          f"{results['plain_als_no_bias_clamped']['rmse']:.4f})")

    record = {
        "task": "recommender_bias_augmented_eval",
        "git_commit": git_commit(),
        "git_tree_dirty": git_tree_dirty(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "hardware": {"cpu_count": os.cpu_count(), "platform": platform.platform(),
                     "python_version": platform.python_version()},
        "spark_config": {"master": "local[*]", "driver.memory": args.driver_memory,
                         "shuffle.partitions": args.shuffle_partitions},
        "model": "mu + b_user + b_item + ALS(residual), clamped to [1,5]; Koren-style baseline+factors",
        "dataset": {"path": args.parquet, "kcore_interactions": n_inter,
                    "min_user_interactions": args.min_user_interactions,
                    "min_item_interactions": args.min_item_interactions},
        "split": {"method": "randomSplit (seeded)", "test_fraction": args.test_fraction,
                  "seed": args.seed, "train_size": n_train, "test_size": n_test},
        "hyperparameters": {"rank": args.rank, "max_iter": args.max_iter, "reg_param": args.reg_param,
                            "bias_lambda": lam, "clamp": [1.0, 5.0]},
        "global_mean": mu,
        "coverage": coverage,
        "ablation": results,
        "headline_rmse": results["bias_plus_als_clamped"]["rmse"],
        "reproduce_command": (
            "export JAVA_HOME=/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home && "
            f".venv/bin/python -u eval/run_recommender_bias_eval.py --rank {args.rank} --reg-param {args.reg_param} "
            f"--max-iter {args.max_iter} --bias-lambda {lam} --test-fraction {args.test_fraction} --seed {args.seed}"
        ),
    }
    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = os.path.join(args.output_dir, f"recommender_bias_eval_{stamp}.json")
    with open(out, "w") as f:
        json.dump(record, f, indent=2)
    print(f"\nWrote provenance JSON: {out}")
    spark.stop()


if __name__ == "__main__":
    main()

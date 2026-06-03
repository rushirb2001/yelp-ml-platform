#!/usr/bin/env python3
"""
At-scale evaluation driver for the multi-class sentiment classifier.

Produces DEFENSIBLE, fully provenance-stamped numbers:
  - Per-class precision/recall/F1 (classes 0=neg, 1=neu, 2=pos), macro-F1, and the
    backward-compatible weighted metrics, via SentimentClassifier.evaluate().
  - The trivial majority-class baseline (accuracy + macro-F1) via
    majority_class_baseline(), and the model_macroF1 - baseline_macroF1 DELTA the
    model must beat.
  - Test-set class distribution.

Reads from the full reviews Parquet (default data/processed/reviews_full.parquet),
maps stars -> sentiment (1-2->0, 3->1, 4-5->2), does a SEEDED split, trains,
evaluates, logs to MLflow (file:./mlruns), and writes a provenance-stamped JSON to
eval/results/.

ENVIRONMENT (DO NOT run from the agent; the orchestrator runs this):
  export JAVA_HOME=/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home
  .venv/bin/python eval/run_sentiment_eval.py [args...]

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

from src.models.sentiment_classifier import SENTIMENT_NAMES, SentimentClassifier, majority_class_baseline
from src.utils.mlflow_utils import MLflowTracker


def parse_args():
    p = argparse.ArgumentParser(description="At-scale sentiment classifier evaluation")
    p.add_argument("--parquet", default="data/processed/reviews_full.parquet")
    p.add_argument("--sample-fraction", type=float, default=0.2)
    p.add_argument("--max-iter", type=int, default=10)
    p.add_argument("--reg-param", type=float, default=0.01)
    p.add_argument(
        "--class-weighting",
        action="store_true",
        help="Train the LogisticRegression with balanced per-class weights "
        "(weightCol) to lift the weak minority (neutral) class. Default off "
        "preserves the original unweighted behavior exactly.",
    )
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--driver-memory", default="10g")
    p.add_argument("--shuffle-partitions", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-date", default=None, help="ISO timestamp override; defaults to runtime UTC now")
    p.add_argument("--output-dir", default="eval/results")
    p.add_argument("--save-model-path", default=None,
                   help="If set, save the trained PipelineModel here (e.g. data/processed/sentiment_model) "
                        "so the FastAPI serving layer can load it for the load test.")
    return p.parse_args()


def build_spark(driver_memory: str, shuffle_partitions: int) -> SparkSession:
    """Build a fresh, configurable SparkSession (local[*], kryo, adaptive)."""
    py = sys.executable
    os.environ["PYSPARK_PYTHON"] = py
    os.environ["PYSPARK_DRIVER_PYTHON"] = py
    return (
        SparkSession.builder.appName("SentimentEvalAtScale")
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
    cmd = (
        "export JAVA_HOME=/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home && "
        f".venv/bin/python eval/run_sentiment_eval.py "
        f"--parquet {args.parquet} "
        f"--sample-fraction {args.sample_fraction} "
        f"--max-iter {args.max_iter} --reg-param {args.reg_param} "
        f"--test-fraction {args.test_fraction} "
        f"--driver-memory {args.driver_memory} "
        f"--shuffle-partitions {args.shuffle_partitions} "
        f"--seed {args.seed}"
    )
    if args.class_weighting:
        cmd += " --class-weighting"
    return cmd


def main():
    args = parse_args()
    run_date = args.run_date or datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    spark = build_spark(args.driver_memory, args.shuffle_partitions)
    sc = spark.sparkContext

    print("=" * 70)
    print("AT-SCALE SENTIMENT EVALUATION")
    print("=" * 70)
    print(f"Parquet: {args.parquet}")

    # --- Load + select + label map --------------------------------------------
    raw = spark.read.parquet(args.parquet)
    base = raw.select(F.col("text"), F.col("stars").cast("double").alias("stars")).filter(F.col("text").isNotNull())
    n_raw = base.count()
    print(f"Raw reviews (non-null text): {n_raw}")

    # --- Optional sample (BEFORE prepare_data so split sizes are predictable) ---
    if args.sample_fraction < 1.0:
        base = base.sample(withReplacement=False, fraction=args.sample_fraction, seed=args.seed)

    # prepare_data applies the 1-2->0, 3->1, 4-5->2 label map (single source of truth)
    classifier = SentimentClassifier(
        max_iter=args.max_iter, reg_param=args.reg_param, class_weighting=args.class_weighting
    )
    prepared = classifier.prepare_data(base)
    prepared = prepared.cache()
    n_prepared = prepared.count()
    print(f"Prepared (labeled) reviews: {n_prepared}")

    # --- Seeded split ----------------------------------------------------------
    train_df, test_df = prepared.randomSplit([1.0 - args.test_fraction, args.test_fraction], seed=args.seed)
    train_df = train_df.cache()
    test_df = test_df.cache()
    n_train = train_df.count()
    n_test = test_df.count()
    print(f"Split: train={n_train}, test={n_test} (test_fraction={args.test_fraction}, seed={args.seed})")

    # --- Train -----------------------------------------------------------------
    print(f"\nTraining sentiment classifier... (class_weighting={args.class_weighting})")
    classifier.train(train_df)

    # Balanced per-class weights (populated only when class_weighting is on)
    class_weights = getattr(classifier, "class_weights_", None)
    if class_weights is not None:
        # Map int labels -> class names for readability in the printed output
        class_weights_named = {SENTIMENT_NAMES.get(int(c), str(c)): float(v) for c, v in class_weights.items()}
        print("\nComputed balanced class weights:")
        print(json.dumps(class_weights_named, indent=2))
    else:
        class_weights_named = None

    # --- Evaluate (per-class + macro + weighted + class distribution) ----------
    print("\nEvaluating model...")
    metrics = classifier.evaluate(test_df)

    print("\nTest-set class distribution:")
    print(json.dumps(metrics["class_distribution"], indent=2))
    print("\nPer-class precision/recall/F1:")
    print(json.dumps(metrics["per_class"], indent=2))
    print(f"\nmacro_f1 = {metrics['macro_f1']:.4f}")
    print(f"accuracy = {metrics['accuracy']:.4f}")
    print(f"weighted f1/precision/recall = {metrics['f1']:.4f} / {metrics['precision']:.4f} / {metrics['recall']:.4f}")

    # --- Majority-class baseline + delta ---------------------------------------
    print("\nMajority-class baseline...")
    baseline = majority_class_baseline(train_df, test_df)
    delta_macro_f1 = float(metrics["macro_f1"]) - float(baseline["macro_f1"])
    print(f"baseline majority_class = {baseline['majority_class']} ({baseline['majority_class_name']})")
    print(f"baseline accuracy = {baseline['accuracy']:.4f}")
    print(f"baseline macro_f1 = {baseline['macro_f1']:.4f}")
    print(f"DELTA (model_macroF1 - baseline_macroF1) = {delta_macro_f1:.4f}")

    # --- Optionally persist the trained model for serving / load testing -------
    if args.save_model_path:
        classifier.save_model(args.save_model_path)
        print(f"Saved trained sentiment PipelineModel to: {args.save_model_path}")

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
        "task": "sentiment_evaluation",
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
            "raw_reviews_nonnull_text": int(n_raw),
            "sample_fraction": args.sample_fraction,
            "prepared_labeled_reviews": int(n_prepared),
            "label_map": "1-2 stars -> 0 (neg), 3 -> 1 (neu), 4-5 -> 2 (pos)",
        },
        "split": {
            "method": "randomSplit (seeded)",
            "test_fraction": args.test_fraction,
            "seed": args.seed,
            "train_size": int(n_train),
            "test_size": int(n_test),
        },
        "hyperparameters": {
            "model_type": "LogisticRegression",
            "max_iter": args.max_iter,
            "reg_param": args.reg_param,
            "class_weighting": bool(args.class_weighting),
            "vocab_size": 5000,
            "min_df": 2.0,
            "features": "Tokenizer -> StopWordsRemover -> CountVectorizer -> IDF",
        },
        "metrics": {
            "model": metrics,
            "class_weights": class_weights_named,
            "baseline_majority_class": baseline,
            "delta_macro_f1_model_minus_baseline": delta_macro_f1,
        },
        "reproduce_command": reproduce_command(args),
    }

    # --- Write JSON ------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = os.path.join(args.output_dir, f"sentiment_eval_{stamp}.json")
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2, default=str)
    print(f"\nWrote provenance JSON: {out_path}")

    # --- MLflow ----------------------------------------------------------------
    try:
        tracker = MLflowTracker(experiment_name="yelp_sentiment_eval")
        run_suffix = "_weighted" if args.class_weighting else ""
        tracker.start_run(run_name=f"lr_maxiter{args.max_iter}_reg{args.reg_param}{run_suffix}")
        tracker.log_params(
            {
                "model_type": "LogisticRegression",
                "max_iter": args.max_iter,
                "reg_param": args.reg_param,
                "class_weighting": bool(args.class_weighting),
                "sample_fraction": args.sample_fraction,
                "test_fraction": args.test_fraction,
                "seed": args.seed,
                "vocab_size": 5000,
                "min_df": 2.0,
            }
        )
        tracker.set_tags({"git_commit": record["git_commit"], "dataset": args.parquet})
        tracker.log_metrics(_flatten_metrics_for_mlflow(metrics, baseline, delta_macro_f1))
        tracker.log_text(json.dumps(record, indent=2, default=str), "provenance.json")
        tracker.end_run()
        print("Logged to MLflow (file:./mlruns).")
    except Exception as e:  # MLflow logging must never crash the eval
        print(f"WARNING: MLflow logging failed: {e}")

    spark.stop()
    print("=" * 70)
    print("SENTIMENT EVALUATION COMPLETE")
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


def _flatten_metrics_for_mlflow(metrics: dict, baseline: dict, delta_macro_f1: float) -> dict:
    """Flatten to a flat float dict with MLflow-legal keys (no '@')."""
    flat = {
        "accuracy": float(metrics["accuracy"]),
        "weighted_f1": float(metrics["f1"]),
        "weighted_precision": float(metrics["precision"]),
        "weighted_recall": float(metrics["recall"]),
        "macro_f1": float(metrics["macro_f1"]),
        "baseline_accuracy": float(baseline["accuracy"]),
        "baseline_macro_f1": float(baseline["macro_f1"]),
        "delta_macro_f1": float(delta_macro_f1),
    }
    for cls, vals in metrics.get("per_class", {}).items():
        for m, v in vals.items():
            flat[f"{cls}_{m}"] = float(v)  # e.g. negative_precision
    return flat


if __name__ == "__main__":
    main()

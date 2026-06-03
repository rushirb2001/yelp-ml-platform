#!/usr/bin/env python3
"""
Explicit-feedback ALS hyperparameter search driver (rating-RMSE oriented).

GOAL
    Improve held-out rating RMSE over the untuned baseline (rank=10, regParam=0.1,
    which scored ~1.44 RMSE). This script performs a proper, defensible
    train/validation/test hyperparameter search and reports a single headline
    TEST RMSE computed on data that was NEVER touched during model selection.

WHY THIS IS DEFENSIBLE (methodology)
    1. DATA. Load the full reviews Parquet, select (user_id, business_id, stars),
       drop nulls, cast stars -> rating (double).
    2. K-CORE. Apply a SINGLE-PASS (approximate) k-core filter: keep rows whose
       user appears >= --min-user-interactions times AND whose item appears
       >= --min-item-interactions times. This is computed ONCE (per-user and
       per-item counts), so it is an APPROXIMATE k-core: a true k-core iterates to
       convergence because removing rows can push other counts below threshold.
       Single-pass is documented, cheap at scale, and only slightly over-includes
       borderline users/items. (Matches run_recommender_eval.py for comparability.)
    3. GLOBAL INDEXING. StringIndex user_id/business_id ONCE on the full filtered
       set (via CollaborativeFilteringRecommender.prepare_data) so the index space
       is identical across TRAIN, VALIDATION, and TEST. Indexing per-split would
       leak / misalign IDs.
    4. SPLIT. Seeded 3-way randomSplit([train, val, test], seed) of the globally
       indexed frame. The parent frame is cached AND materialized (.count()) BEFORE
       the split: Spark's randomSplit is only reproducible if its parent is stable,
       otherwise re-partitioning migrates rows between splits and the "seeded" split
       stops being reproducible. Exact split sizes are reported.
    5. SEARCH. For each (rank, regParam) in a bounded grid (<=12 configs), train a
       fresh ALS recommender on TRAIN and evaluate RMSE/MAE/COVERAGE on VALIDATION
       (recommender.evaluate reports cold-start coverage too). The full table of
       (rank, regParam, val_rmse, val_mae, val_coverage, n_eval, eligible) is kept.
    6. SELECTION. Among configs with val_coverage > --min-coverage (default 0.5,
       to reject degenerate / heavy cold-start picks) choose the LOWEST val_rmse.
       NaN val_rmse (n_eval==0) configs are excluded from selection. If NO config
       satisfies the coverage constraint, fall back to the lowest val_rmse overall
       and set "coverage_constraint_satisfied": false in the output so the caller
       knows the pick is flagged.
    7. RETRAIN + HEADLINE. Retrain the selected config on TRAIN union VALIDATION,
       then evaluate ONCE on the untouched TEST set. That TEST rmse/mae/coverage/
       prediction-stats is the headline number. The test set never influenced
       which hyperparameters were chosen, so this is an honest generalization
       estimate.

EXPLICIT vs IMPLICIT. This is EXPLICIT-feedback ALS (implicitPrefs=False). RMSE
    against 1-5 star labels is only meaningful for explicit ALS; implicit ALS
    predicts preference scores, not calibrated ratings. This search is therefore
    rating-RMSE oriented by construction.

OUTPUTS
    - Provenance-stamped JSON at eval/results/als_search_<stamp>.json containing:
      git commit + dirty flag, timestamp, hardware, spark config, k-core sizes,
      the three split sizes, the FULL search table, the selected config, the final
      TEST metrics, and the exact reproduce command.
    - MLflow logging (experiment "yelp_als_search"): one run per grid config plus a
      final run for the retrained/selected model. ALL MLflow calls are wrapped in
      try/except so MLflow can never crash the search; the JSON is the source of
      truth, MLflow is secondary.

ENVIRONMENT (DO NOT run from the agent; the orchestrator owns the Spark JVM):
    export JAVA_HOME=/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home
    .venv/bin/python -u eval/run_als_search.py [args...]

This script builds its OWN SparkSession (NOT src.utils.get_spark_session, which
hardcodes 4g/8 partitions) so --driver-memory and shuffle partitions are
configurable. SparkSession creation lives inside main() so `--help` never starts
Spark. NOTE: in local[*] mode, spark.driver.memory set via .config() may not resize
an already-launched JVM heap; the orchestrator is expected to launch a fresh JVM.
"""
import argparse
import json
import math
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
from src.utils.mlflow_utils import MLflowTracker

DEFAULT_RANKS = [10, 30, 50]
DEFAULT_REG_PARAMS = [0.01, 0.05, 0.1, 0.2]


def parse_args():
    p = argparse.ArgumentParser(
        description="Explicit-feedback ALS hyperparameter search (train/val/test) to improve rating RMSE.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--parquet", default="data/processed/reviews_full.parquet")
    p.add_argument("--min-user-interactions", type=int, default=5)
    p.add_argument("--min-item-interactions", type=int, default=5)
    p.add_argument("--sample-fraction", type=float, default=1.0,
                   help="Optional row subsample (<1.0) for a faster dry-run; 1.0 uses the full set.")
    p.add_argument("--ranks", type=int, nargs="+", default=DEFAULT_RANKS,
                   help="ALS rank grid (number of latent factors).")
    p.add_argument("--reg-params", type=float, nargs="+", default=DEFAULT_REG_PARAMS,
                   help="ALS regParam grid.")
    p.add_argument("--max-iter", type=int, default=10, help="ALS maxIter (fixed across the grid).")
    p.add_argument("--min-coverage", type=float, default=0.5,
                   help="Minimum validation coverage required for a config to be eligible for selection.")
    p.add_argument("--train-weight", type=float, default=0.7)
    p.add_argument("--val-weight", type=float, default=0.15)
    p.add_argument("--test-weight", type=float, default=0.15)
    p.add_argument("--driver-memory", default="10g")
    p.add_argument("--shuffle-partitions", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-date", default=None, help="ISO timestamp override; defaults to runtime UTC now.")
    p.add_argument("--output-dir", default="eval/results")
    return p.parse_args()


def build_spark(driver_memory: str, shuffle_partitions: int) -> SparkSession:
    """Build a fresh, configurable SparkSession (local[*], kryo, adaptive)."""
    py = sys.executable
    os.environ["PYSPARK_PYTHON"] = py
    os.environ["PYSPARK_DRIVER_PYTHON"] = py
    return (
        SparkSession.builder.appName("ALSHyperparameterSearch")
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
    """True if the working tree has uncommitted changes. If dirty, git_commit (HEAD)
    does NOT fully describe the code that produced these numbers, so the provenance
    record flags it explicitly."""
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(project_root)).decode()
        return bool(out.strip())
    except Exception:
        return False


def _total_ram_bytes():
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except Exception:
            return None


def reproduce_command(args) -> str:
    ranks = " ".join(str(r) for r in args.ranks)
    regs = " ".join(str(rp) for rp in args.reg_params)
    return (
        "export JAVA_HOME=/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home && "
        f".venv/bin/python -u eval/run_als_search.py "
        f"--parquet {args.parquet} "
        f"--min-user-interactions {args.min_user_interactions} "
        f"--min-item-interactions {args.min_item_interactions} "
        f"--sample-fraction {args.sample_fraction} "
        f"--ranks {ranks} "
        f"--reg-params {regs} "
        f"--max-iter {args.max_iter} "
        f"--min-coverage {args.min_coverage} "
        f"--train-weight {args.train_weight} --val-weight {args.val_weight} --test-weight {args.test_weight} "
        f"--driver-memory {args.driver_memory} "
        f"--shuffle-partitions {args.shuffle_partitions} "
        f"--seed {args.seed}"
    )


def _is_valid_rmse(v) -> bool:
    return isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))


def select_config(search_table, min_coverage):
    """
    Select the config with the lowest VALIDATION rmse, subject to a coverage
    constraint. Returns (selected_row, coverage_constraint_satisfied).

    Rules (documented, defensible):
      - Exclude rows with NaN/None val_rmse (n_eval == 0) from selection entirely;
        min() over NaN is undefined in Python.
      - Prefer rows with val_coverage > min_coverage; among those pick min val_rmse.
      - If NO row satisfies the coverage constraint, fall back to the lowest
        val_rmse among all rows with a valid rmse, and flag the fallback.
    """
    valid = [r for r in search_table if _is_valid_rmse(r["val_rmse"])]
    if not valid:
        return None, False

    eligible = [r for r in valid if r["val_coverage"] is not None and r["val_coverage"] > min_coverage]
    if eligible:
        return min(eligible, key=lambda r: r["val_rmse"]), True

    # Fallback: lowest val_rmse overall, flagged as not satisfying coverage.
    return min(valid, key=lambda r: r["val_rmse"]), False


def main():
    args = parse_args()
    run_date = args.run_date or datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    spark = build_spark(args.driver_memory, args.shuffle_partitions)
    sc = spark.sparkContext

    print("=" * 70, flush=True)
    print("EXPLICIT-ALS HYPERPARAMETER SEARCH (train/validation/test)", flush=True)
    print("=" * 70, flush=True)
    print(f"Parquet: {args.parquet}", flush=True)
    print(f"Grid: ranks={args.ranks} x reg_params={args.reg_params} "
          f"(maxIter={args.max_iter}) = {len(args.ranks) * len(args.reg_params)} configs", flush=True)

    # --- Load + select interactions -------------------------------------------
    raw = spark.read.parquet(args.parquet)
    interactions = raw.select(
        F.col("user_id"), F.col("business_id"), F.col("stars").cast("double").alias("rating")
    ).filter(F.col("user_id").isNotNull() & F.col("business_id").isNotNull() & F.col("rating").isNotNull())

    n_raw = interactions.count()
    print(f"Raw interactions: {n_raw}", flush=True)

    # --- Optional sample (dry-run convenience) ---------------------------------
    if args.sample_fraction < 1.0:
        interactions = interactions.sample(withReplacement=False, fraction=args.sample_fraction, seed=args.seed)

    # --- Single-pass (approximate) k-core filter -------------------------------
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
          f"interactions={n_interactions}, users={n_users}, items={n_items}", flush=True)

    # --- Global StringIndexing (fit ONCE on the filtered set) ------------------
    # An indexer-only recommender instance just to produce the globally indexed
    # frame. Per-config recommenders are fresh instances that train on this frame.
    indexer = CollaborativeFilteringRecommender(cold_start_strategy="drop", implicit_prefs=False)
    prepared = indexer.prepare_data(filtered.withColumnRenamed("rating", "stars"))
    prepared = prepared.cache()
    # CRITICAL for reproducibility: materialize the parent BEFORE randomSplit so the
    # split is stable/seeded (an uncached/unmaterialized parent re-partitions and
    # migrates rows between splits).
    n_prepared = prepared.count()
    print(f"Indexed interactions (materialized): {n_prepared}", flush=True)

    # filtered no longer needed once prepared is materialized
    filtered.unpersist()

    # --- Seeded 3-way split ----------------------------------------------------
    weights = [args.train_weight, args.val_weight, args.test_weight]
    train_df, val_df, test_df = prepared.randomSplit(weights, seed=args.seed)
    train_df = train_df.cache()   # reused for every grid config + retrain
    val_df = val_df.cache()       # reused for every grid config eval
    test_df = test_df.cache()     # used once (final headline)
    n_train = train_df.count()
    n_val = val_df.count()
    n_test = test_df.count()
    print(f"Split (seed={args.seed}, weights={weights}): "
          f"train={n_train}, val={n_val}, test={n_test}", flush=True)

    # --- Grid search over (rank, regParam), eval on VALIDATION -----------------
    search_table = []
    print("\n" + "-" * 70, flush=True)
    print("GRID SEARCH (train on TRAIN, evaluate on VALIDATION)", flush=True)
    print("-" * 70, flush=True)
    config_idx = 0
    n_configs = len(args.ranks) * len(args.reg_params)
    for rank in args.ranks:
        for reg in args.reg_params:
            config_idx += 1
            c_t0 = time.time()
            rec = CollaborativeFilteringRecommender(
                rank=rank, max_iter=args.max_iter, reg_param=reg,
                cold_start_strategy="drop", implicit_prefs=False,
            )
            rec.train(train_df)
            m = rec.evaluate(val_df)
            c_elapsed = time.time() - c_t0
            row = {
                "rank": rank,
                "reg_param": reg,
                "max_iter": args.max_iter,
                "val_rmse": m["rmse"],
                "val_mae": m["mae"],
                "val_coverage": m["coverage"],
                "val_n_eval": m["n_eval"],
                "val_n_test_total": m["n_test_total"],
                "eligible": (_is_valid_rmse(m["rmse"]) and m["coverage"] is not None
                             and m["coverage"] > args.min_coverage),
                "elapsed_seconds": round(c_elapsed, 3),
            }
            search_table.append(row)
            print(f"[{config_idx}/{n_configs}] rank={rank:<3} reg={reg:<5} "
                  f"val_rmse={_fmt(m['rmse'])} val_mae={_fmt(m['mae'])} "
                  f"val_coverage={_fmt(m['coverage'])} n_eval={m['n_eval']} "
                  f"eligible={row['eligible']} ({c_elapsed:.1f}s)", flush=True)

            # MLflow per-config run (secondary; never allowed to crash the search).
            _mlflow_log_config(args, row, record_git=git_commit())

    # --- Selection -------------------------------------------------------------
    selected, coverage_ok = select_config(search_table, args.min_coverage)
    if selected is None:
        # No config produced a valid (non-NaN) RMSE at all; cannot retrain meaningfully.
        print("\nERROR: no config produced a valid validation RMSE; aborting selection.", flush=True)
        _write_and_exit(args, run_date, t0, sc, n_raw, n_interactions, n_users, n_items, n_prepared,
                        n_train, n_val, n_test, weights, search_table, None, False, None)
        spark.stop()
        return

    print("\n" + "-" * 70, flush=True)
    print(f"SELECTED: rank={selected['rank']} reg_param={selected['reg_param']} "
          f"val_rmse={_fmt(selected['val_rmse'])} val_coverage={_fmt(selected['val_coverage'])} "
          f"(coverage_constraint_satisfied={coverage_ok})", flush=True)
    print("-" * 70, flush=True)

    # --- Retrain on TRAIN union VALIDATION, evaluate on untouched TEST ----------
    # Same schema (both derived from `prepared`), so positional union is safe.
    # Wrapped in try/except: retraining on TRAIN+VAL at the top rank is the single
    # largest allocation; if it OOMs we still want to persist the full grid table
    # (12 trainings of work) to the provenance JSON rather than lose everything.
    n_trainval = None
    test_metrics = None
    retrain_error = None
    try:
        trainval_df = train_df.union(val_df).cache()
        n_trainval = trainval_df.count()
        print(f"Retraining selected config on TRAIN+VAL ({n_trainval} rows), "
              f"evaluating on TEST ({n_test} rows)...", flush=True)
        final_rec = CollaborativeFilteringRecommender(
            rank=selected["rank"], max_iter=args.max_iter, reg_param=selected["reg_param"],
            cold_start_strategy="drop", implicit_prefs=False,
        )
        final_rec.train(trainval_df)
        test_metrics = final_rec.evaluate(test_df)
        print("\nFINAL TEST METRICS (headline; test set untouched during selection):", flush=True)
        print(json.dumps(test_metrics, indent=2, default=str), flush=True)
        trainval_df.unpersist()
    except Exception as e:
        retrain_error = repr(e)
        print(f"\nERROR: retrain/test on TRAIN+VAL failed: {retrain_error}", flush=True)
        print("Grid search results are preserved in the provenance JSON below; "
              "TEST metrics will be null.", flush=True)

    for df in (train_df, val_df, test_df, prepared):
        try:
            df.unpersist()
        except Exception:
            pass

    # --- Write provenance JSON -------------------------------------------------
    out_path = _write_and_exit(args, run_date, t0, sc, n_raw, n_interactions, n_users, n_items, n_prepared,
                               n_train, n_val, n_test, weights, search_table, selected, coverage_ok, test_metrics,
                               n_trainval=n_trainval, retrain_error=retrain_error)

    # --- MLflow final run (secondary) ------------------------------------------
    if test_metrics is not None:
        _mlflow_log_final(args, selected, coverage_ok, test_metrics, git_commit(), out_path)

    spark.stop()
    print("=" * 70, flush=True)
    print("ALS HYPERPARAMETER SEARCH COMPLETE", flush=True)
    print("=" * 70, flush=True)


def _fmt(v):
    if v is None:
        return "None"
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _build_record(args, run_date, t0, sc, n_raw, n_interactions, n_users, n_items, n_prepared,
                  n_train, n_val, n_test, weights, search_table, selected, coverage_ok, test_metrics,
                  n_trainval=None, retrain_error=None):
    elapsed = time.time() - t0
    spark_conf = {
        "master": "local[*]",
        "driver.memory": args.driver_memory,
        "sql.shuffle.partitions": str(args.shuffle_partitions),
        "defaultParallelism": sc.defaultParallelism,
        "serializer": "KryoSerializer",
        "adaptive.enabled": "true",
    }
    return {
        "task": "als_hyperparameter_search",
        "model_type": "explicit_als",
        "objective": "minimize validation rating RMSE; report untouched TEST RMSE as headline",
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
            "indexed_interactions": int(n_prepared),
        },
        "split": {
            "method": "randomSplit (seeded, parent cached+materialized before split)",
            "weights": {"train": weights[0], "validation": weights[1], "test": weights[2]},
            "seed": args.seed,
            "train_size": int(n_train),
            "validation_size": int(n_val),
            "test_size": int(n_test),
            "trainval_size": int(n_trainval) if n_trainval is not None else None,
        },
        "grid": {
            "ranks": args.ranks,
            "reg_params": args.reg_params,
            "max_iter": args.max_iter,
            "cold_start_strategy": "drop",
            "implicit_prefs": False,
            "n_configs": len(args.ranks) * len(args.reg_params),
        },
        "selection": {
            "criterion": "lowest validation rmse subject to val_coverage > min_coverage",
            "min_coverage": args.min_coverage,
            "coverage_constraint_satisfied": coverage_ok,
            "selected_config": selected,
        },
        "search_table": search_table,
        "final_test_metrics": test_metrics,
        "retrain_error": retrain_error,
        "baseline_reference": {
            "note": "Untuned baseline reported ~1.44 RMSE at rank=10, regParam=0.1.",
            "baseline_rmse": 1.44,
            "baseline_rank": 10,
            "baseline_reg_param": 0.1,
        },
        "reproduce_command": reproduce_command(args),
    }


def _write_and_exit(args, run_date, t0, sc, n_raw, n_interactions, n_users, n_items, n_prepared,
                    n_train, n_val, n_test, weights, search_table, selected, coverage_ok, test_metrics,
                    n_trainval=None, retrain_error=None):
    record = _build_record(args, run_date, t0, sc, n_raw, n_interactions, n_users, n_items, n_prepared,
                           n_train, n_val, n_test, weights, search_table, selected, coverage_ok, test_metrics,
                           n_trainval=n_trainval, retrain_error=retrain_error)
    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = os.path.join(args.output_dir, f"als_search_{stamp}.json")
    with open(out_path, "w") as f:
        # allow_nan=False as a hard guard; _json_sanitize already maps NaN/Inf -> None.
        json.dump(_json_sanitize(record), f, indent=2, default=str, allow_nan=False)
    print(f"\nWrote provenance JSON: {out_path}", flush=True)
    return out_path


def _mlflow_log_config(args, row, record_git):
    """Log a single grid config to MLflow. Secondary to the JSON; never crashes the
    search. end_run() in finally so a mid-run failure leaves no dangling run."""
    try:
        tracker = MLflowTracker(experiment_name="yelp_als_search")
        tracker.start_run(run_name=f"als_rank{row['rank']}_reg{row['reg_param']}")
        try:
            tracker.log_params({
                "rank": row["rank"],
                "reg_param": row["reg_param"],
                "max_iter": row["max_iter"],
                "phase": "grid_search",
                "seed": args.seed,
            })
            tracker.set_tags({"git_commit": record_git, "dataset": args.parquet, "phase": "grid_search"})
            tracker.log_metrics(_clean_metrics({
                "val_rmse": row["val_rmse"],
                "val_mae": row["val_mae"],
                "val_coverage": row["val_coverage"],
                "val_n_eval": row["val_n_eval"],
            }))
        finally:
            tracker.end_run()
    except Exception as e:
        print(f"WARNING: MLflow grid-config logging failed (rank={row['rank']}, reg={row['reg_param']}): {e}",
              flush=True)


def _mlflow_log_final(args, selected, coverage_ok, test_metrics, record_git, out_path):
    """Log the final retrained/selected run to MLflow. Secondary; never crashes."""
    try:
        tracker = MLflowTracker(experiment_name="yelp_als_search")
        tracker.start_run(run_name=f"FINAL_rank{selected['rank']}_reg{selected['reg_param']}")
        try:
            tracker.log_params({
                "rank": selected["rank"],
                "reg_param": selected["reg_param"],
                "max_iter": args.max_iter,
                "phase": "final_retrain_trainval",
                "coverage_constraint_satisfied": coverage_ok,
                "seed": args.seed,
            })
            tracker.set_tags({"git_commit": record_git, "dataset": args.parquet, "phase": "final"})
            tracker.log_metrics(_clean_metrics({
                "test_rmse": test_metrics.get("rmse"),
                "test_mae": test_metrics.get("mae"),
                "test_coverage": test_metrics.get("coverage"),
                "test_n_eval": test_metrics.get("n_eval"),
                "test_prediction_mean": test_metrics.get("prediction_mean"),
                "test_prediction_stddev": test_metrics.get("prediction_stddev"),
            }))
        finally:
            tracker.end_run()
        print("Logged search + final run to MLflow (experiment yelp_als_search).", flush=True)
    except Exception as e:
        print(f"WARNING: MLflow final logging failed: {e}", flush=True)


def _clean_metrics(d):
    """Keep only finite numeric metric values (MLflow rejects None/NaN)."""
    out = {}
    for k, v in d.items():
        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
            out[k] = float(v)
    return out


def _json_sanitize(obj):
    """Recursively replace non-finite floats (NaN/Inf) with None so the provenance
    JSON is strict RFC-8259 (jq-parseable). Python's json.dump defaults to
    allow_nan=True, which emits bare `NaN`/`Infinity` tokens that strict parsers
    reject. A degenerate config (n_eval==0 -> val_rmse=NaN) would otherwise poison
    the whole artifact for a reviewer running `jq`."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


if __name__ == "__main__":
    main()

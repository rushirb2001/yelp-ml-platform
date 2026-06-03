#!/usr/bin/env python3
"""
export_sentiment_sklearn.py - extract a portable, Spark-FREE artifact from the
trained Spark sentiment PipelineModel, and VALIDATE numpy/Spark parity.

This is the bridge between the Spark training world and the pure-numpy serving
path (src/serving/fast_sentiment.FastSentiment). It loads the on-disk
PipelineModel once, pulls out the three things inference actually needs --
CountVectorizer vocabulary, IDF weights, and LogisticRegression
coefficients/intercepts -- and writes them as plain JSON/npy/npz. Then it proves
the numpy path reproduces Spark's predictions on a real sample of reviews.

WHAT GETS WRITTEN (to data/processed/sentiment_fast/):
  * vocabulary.json - CountVectorizerModel.vocabulary (list[str]; index = feat id)
  * idf.npy         - IDFModel.idf as a float64 numpy array (len = vocab_size)
  * lr.npz          - coef (3 x vocab_size), intercept (len 3), classes (len 3)
  * meta.json       - vocab_size, num_classes, label_names, provenance, notes

PARITY (the deliverable that proves correctness): N rows of `text` are sampled
from reviews_full.parquet (seed 42); Spark predicts label + probability vector,
numpy FastSentiment predicts the same. We report % exact label agreement and the
mean absolute difference in positive-class (class 2) confidence, and write
eval/results/sentiment_parity.json.

ENVIRONMENT (DO NOT run from the agent; the orchestrator runs this):
  export JAVA_HOME=/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home
  .venv/bin/python eval/export_sentiment_sklearn.py \
      --model data/processed/sentiment_model \
      --parquet data/processed/reviews_full.parquet \
      --artifact-dir data/processed/sentiment_fast \
      --num-parity 2000 --seed 42

HOW THE STAGES ARE READ (orientation we assume):
  * We iterate model.stages and dispatch by class name (robust to the random
    UID suffix in stage names).
  * CountVectorizerModel.vocabulary -> list[str].
  * IDFModel.idf is a Spark Vector -> .toArray() -> numpy float64.
  * LogisticRegressionModel.coefficientMatrix is a Spark Matrix; .toArray()
    returns a LOGICAL (numClasses x numFeatures) numpy array already reshaped
    out of column-major storage -- we do NOT hand-transpose. interceptVector is
    a Spark Vector -> .toArray() (len numClasses). numClasses from .numClasses.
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

import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.serving.fast_sentiment import FastSentiment  # noqa: E402  (numpy-only)


def parse_args():
    p = argparse.ArgumentParser(description="Export Spark sentiment model to a numpy artifact + validate parity.")
    p.add_argument("--model", default="data/processed/sentiment_model",
                   help="Path to the trained Spark PipelineModel.")
    p.add_argument("--parquet", default="data/processed/reviews_full.parquet",
                   help="Parquet with a `text` column, used for parity validation.")
    p.add_argument("--artifact-dir", default="data/processed/sentiment_fast",
                   help="Output directory for the portable artifact.")
    p.add_argument("--num-parity", type=int, default=2000,
                   help="Number of review rows to sample for parity validation.")
    p.add_argument("--seed", type=int, default=42, help="Sampling seed for parity rows.")
    p.add_argument("--results-dir", default="eval/results",
                   help="Where to write sentiment_parity.json.")
    return p.parse_args()


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (project_root / p)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(project_root)).decode().strip()
    except Exception:
        return "unknown"


def git_tree_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(project_root)).decode()
        return bool(out.strip())
    except Exception:
        return False


def build_spark():
    """Minimal SparkSession for LOADING the model only (no heavy ETL here)."""
    py = sys.executable
    os.environ["PYSPARK_PYTHON"] = py
    os.environ["PYSPARK_DRIVER_PYTHON"] = py
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName("SentimentExportSklearn")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def extract_stages(model):
    """Pull (vocabulary, idf, coef, intercept, classes, num_classes) out of the
    PipelineModel by dispatching on stage class name.

    Returns a dict; raises if a required stage is absent.
    """
    vocabulary = None
    idf = None
    coef = None
    intercept = None
    num_classes = None

    for stage in model.stages:
        cls = type(stage).__name__
        if cls == "CountVectorizerModel":
            # .vocabulary: list[str], feature id == list index.
            vocabulary = list(stage.vocabulary)
        elif cls == "IDFModel":
            # .idf is a Spark Vector -> dense numpy float array.
            idf = np.asarray(stage.idf.toArray(), dtype=np.float64)
        elif cls == "LogisticRegressionModel":
            # coefficientMatrix.toArray() is LOGICAL (numClasses x numFeatures),
            # already de-column-majored by pyspark. Do NOT transpose.
            coef = np.asarray(stage.coefficientMatrix.toArray(), dtype=np.float64)
            intercept = np.asarray(stage.interceptVector.toArray(), dtype=np.float64)
            num_classes = int(stage.numClasses)

    missing = [n for n, v in
               [("CountVectorizerModel.vocabulary", vocabulary),
                ("IDFModel.idf", idf),
                ("LogisticRegressionModel.coefficientMatrix", coef)] if v is None]
    if missing:
        raise RuntimeError(f"Could not extract required stage outputs: {missing}")

    if num_classes is None:
        num_classes = coef.shape[0]
    # Spark labels for a 3-class sentiment model are 0/1/2 in coef row order.
    classes = np.arange(coef.shape[0], dtype=np.int64)
    return {
        "vocabulary": vocabulary,
        "idf": idf,
        "coef": coef,
        "intercept": intercept,
        "classes": classes,
        "num_classes": num_classes,
    }


def main():
    args = parse_args()
    t0 = time.time()
    run_date = datetime.now(timezone.utc).isoformat()

    model_path = _resolve(args.model)
    parquet_path = _resolve(args.parquet)
    artifact_dir = _resolve(args.artifact_dir)
    results_dir = _resolve(args.results_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        print(f"ERROR: Spark model not found at {model_path}", file=sys.stderr)
        sys.exit(2)

    print("=" * 72)
    print("EXPORT SPARK SENTIMENT MODEL -> NUMPY ARTIFACT (Spark-free serving)")
    print("=" * 72)
    print(f"model:        {model_path}")
    print(f"artifact_dir: {artifact_dir}")

    spark = build_spark()
    try:
        from pyspark.ml import PipelineModel
        from pyspark.sql import functions as F

        print("[export] loading Spark PipelineModel...", flush=True)
        model = PipelineModel.load(str(model_path))

        stages = extract_stages(model)
        vocabulary = stages["vocabulary"]
        idf = stages["idf"]
        coef = stages["coef"]
        intercept = stages["intercept"]
        classes = stages["classes"]
        num_classes = stages["num_classes"]
        vocab_size = len(vocabulary)

        print(f"[export] vocab_size={vocab_size}  num_classes={num_classes}  "
              f"coef.shape={coef.shape}  idf.len={idf.shape[0]}")

        # --- Document the empty-string-token decision (tokenizer parity) -------
        # Java split("\\s") preserves interior/leading empty tokens; Python
        # str.split() drops them. Only matters if "" is a vocab term. Report it.
        empty_in_vocab = "" in vocabulary
        whitespace_only_vocab = [t for t in vocabulary if t != "" and t.strip() == ""]
        print(f"[export] '' in vocabulary: {empty_in_vocab}  "
              f"whitespace-only vocab entries: {len(whitespace_only_vocab)}")

        # --- Write artifact ----------------------------------------------------
        (artifact_dir / "vocabulary.json").write_text(json.dumps(vocabulary))
        np.save(artifact_dir / "idf.npy", idf)
        # Plain numeric arrays only -> loadable without allow_pickle.
        np.savez(artifact_dir / "lr.npz", coef=coef, intercept=intercept, classes=classes)

        meta = {
            "source_model_path": str(model_path),
            "vocab_size": int(vocab_size),
            "num_classes": int(num_classes),
            "label_names": {"0": "negative", "1": "neutral", "2": "positive"},
            "label_map": "stars 1-2 -> 0 (neg), 3 -> 1 (neu), 4-5 -> 2 (pos)",
            "coef_orientation": "coefficientMatrix.toArray() == (num_classes, vocab_size); not transposed",
            "extraction_notes": [
                "vocabulary built AFTER StopWordsRemover; stopwords absent from vocab.",
                "CountVectorizer binary=false, minTF=1 -> raw term counts.",
                "IDF applied as elementwise count*idf (no normalization).",
                "LogisticRegression multinomial: probs = softmax(coef@tfidf + intercept).",
                "Tokenizer == lowercase + Java split('\\\\s'); numpy path uses re.split on "
                "ASCII whitespace and trims trailing empties to match.",
                f"empty_string_token_in_vocab={empty_in_vocab}",
            ],
            "git_commit": git_commit(),
            "exported_at": run_date,
            "spark_version": spark.version,
        }
        (artifact_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[export] wrote vocabulary.json, idf.npy, lr.npz, meta.json to {artifact_dir}")

        # --- PARITY VALIDATION -------------------------------------------------
        print(f"[parity] sampling {args.num_parity} rows from {parquet_path} (seed {args.seed})...", flush=True)
        df = spark.read.parquet(str(parquet_path)).select(F.col("text")).filter(F.col("text").isNotNull())
        n_total = df.count()
        frac = min(1.0, (args.num_parity * 3.0) / max(1, n_total))  # oversample, then limit
        sample = df.sample(withReplacement=False, fraction=frac, seed=args.seed).limit(args.num_parity)

        print("[parity] running Spark predictions...", flush=True)
        # Carry text + Spark prediction + probability together so numpy runs on
        # EXACTLY the same rows regardless of collect ordering.
        preds = model.transform(sample).select("text", "prediction", "probability")
        rows = preds.collect()
        n = len(rows)
        if n == 0:
            print("ERROR: parity sample is empty; cannot validate.", file=sys.stderr)
            sys.exit(3)
        print(f"[parity] collected {n} rows; running numpy FastSentiment...", flush=True)

        fast = FastSentiment(str(artifact_dir))

        agree = 0
        pos_abs_diffs = []
        disagreements = []
        name_to_label = {v: int(k) for k, v in {"0": "negative", "1": "neutral", "2": "positive"}.items()}
        for row in rows:
            text = row["text"]
            spark_label = int(row["prediction"])
            spark_probs = list(row["probability"])  # DenseVector -> list; index == class
            spark_pos = float(spark_probs[2]) if len(spark_probs) > 2 else float("nan")

            fast_probs = fast.predict_proba(text)
            fast_label = int(np.argmax(fast_probs))
            fast_pos = float(fast_probs[2]) if fast_probs.shape[0] > 2 else float("nan")

            if fast_label == spark_label:
                agree += 1
            elif len(disagreements) < 20:
                disagreements.append({
                    "text": (text[:160] + "...") if text and len(text) > 160 else text,
                    "spark_label": spark_label,
                    "numpy_label": fast_label,
                    "spark_probs": [round(p, 5) for p in spark_probs],
                    "numpy_probs": [round(float(p), 5) for p in fast_probs.tolist()],
                })
            pos_abs_diffs.append(abs(fast_pos - spark_pos))

        agreement_pct = 100.0 * agree / n
        mean_pos_abs_diff = float(np.mean(pos_abs_diffs)) if pos_abs_diffs else float("nan")
        max_pos_abs_diff = float(np.max(pos_abs_diffs)) if pos_abs_diffs else float("nan")

        print()
        print("=" * 72)
        print("PARITY: Spark PipelineModel  vs  numpy FastSentiment")
        print("=" * 72)
        print(f"rows compared:              {n}")
        print(f"exact label agreement:      {agreement_pct:.4f}%  ({agree}/{n})")
        print(f"mean |Δ positive-conf|:     {mean_pos_abs_diff:.6e}")
        print(f"max  |Δ positive-conf|:     {max_pos_abs_diff:.6e}")
        print(f"'' in vocabulary:           {empty_in_vocab}")
        target_ok = agreement_pct >= 99.0
        print(f"TARGET (>=99% agreement):   {'PASS' if target_ok else 'FAIL'}")
        print("=" * 72)

        parity_record = {
            "task": "sentiment_numpy_parity",
            "git_commit": git_commit(),
            "git_tree_dirty": git_tree_dirty(),
            "timestamp": run_date,
            "elapsed_seconds": round(time.time() - t0, 3),
            "model_path": str(model_path),
            "artifact_dir": str(artifact_dir),
            "parquet": str(parquet_path),
            "num_parity_requested": args.num_parity,
            "rows_compared": n,
            "seed": args.seed,
            "label_agreement_pct": round(agreement_pct, 6),
            "exact_agreements": agree,
            "mean_abs_diff_positive_confidence": mean_pos_abs_diff,
            "max_abs_diff_positive_confidence": max_pos_abs_diff,
            "target_agreement_pct": 99.0,
            "target_met": target_ok,
            "empty_string_token_in_vocab": empty_in_vocab,
            "whitespace_only_vocab_count": len(whitespace_only_vocab),
            "sample_disagreements": disagreements,
            "provenance": {
                "cpu_count": os.cpu_count(),
                "platform": platform.platform(),
                "python_version": platform.python_version(),
                "python_executable": sys.executable,
                "spark_version": spark.version,
            },
            "vocab_size": int(vocab_size),
            "num_classes": int(num_classes),
        }
        parity_path = results_dir / "sentiment_parity.json"
        parity_path.write_text(json.dumps(parity_record, indent=2))
        print(f"[parity] wrote {parity_path}")
    finally:
        spark.stop()

    if not (agreement_pct >= 99.0):
        sys.exit(1)


if __name__ == "__main__":
    main()

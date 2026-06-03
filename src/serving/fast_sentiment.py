"""
fast_sentiment.py - a pure-numpy, Spark-FREE inference path for the sentiment
classifier.

WHY THIS EXISTS
---------------
The production serving path (src/api/model_service.ModelService.predict_sentiment)
runs a Spark ML PipelineModel.transform per request. Even on a tiny single-row
DataFrame that costs ~hundreds of ms (JVM round-trip, Catalyst/codegen, task
scheduling). This module reproduces the SAME model with the SAME weights using
only numpy, taking inference to sub-millisecond latency.

It reads a portable artifact (vocabulary.json / idf.npy / lr.npz / meta.json)
produced by eval/export_sentiment_sklearn.py from the trained Spark
PipelineModel. There is NO pyspark import anywhere in this module.

THE SPARK PIPELINE WE REPRODUCE
-------------------------------
    Tokenizer -> StopWordsRemover -> CountVectorizer(vocabSize=5000, minDF=2,
    binary=false) -> IDF -> LogisticRegression(multinomial, 3 classes)

Each step below is annotated with the Spark stage it corresponds to.

KEY CORRECTNESS INSIGHT
-----------------------
CountVectorizer built its vocabulary AFTER StopWordsRemover ran, so stopwords
are NOT in the vocabulary. A token that is not in the vocabulary contributes a
count of 0 to every feature and therefore nothing to the logits. So this numpy
path can SKIP stopword removal entirely: we tokenize, then count only tokens
that hit the vocabulary. Non-vocab tokens (including stopwords) are ignored for
free.

TOKENIZER SEMANTICS (the subtle part)
-------------------------------------
Spark's ``Tokenizer`` transform is literally ``text.toLowerCase.split("\\s")``
-- Java ``String.split`` with a SINGLE ``\s`` and the default limit (0). That:
  * splits on each individual whitespace char (runs of whitespace produce
    interior empty-string tokens, e.g. "a  b" -> ["a", "", "b"]),
  * keeps leading empty strings (" a" -> ["", "a"]),
  * but DROPS trailing empty strings (limit-0 behavior).
Python's ``str.split()`` collapses all whitespace and drops every empty token,
so it diverges from Spark ONLY on empty-string ("") tokens. That only matters
if "" is itself a vocabulary entry. To be correct under every hypothesis we
mimic Java exactly: ``re.split(r"\s", text.lower())`` then trim trailing
empties. Because we only count tokens that are in the vocab:
  * if ""  IS in the vocab, our "" counts match Spark's;
  * if "" is NOT in the vocab, the extra empties contribute zero.
Either way the result is correct without relying on the parity run to catch it.

NOTE: Spark uses ``\s`` = ``[ \t\n\x0B\f\r]`` (the 6 ASCII whitespace chars).
Python ``re`` with the (default) UNICODE flag treats ``\s`` as a broader Unicode
whitespace class. We therefore pin an ASCII-only whitespace character class so
splitting matches the JVM byte-for-byte.
"""
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

# Java's \s in Tokenizer == these 6 ASCII whitespace chars. Pin them explicitly
# (do NOT use \s, which under Python's default re.UNICODE matches more).
_WS_SPLIT_RE = re.compile(r"[ \t\n\x0b\f\r]")

# Default location of the exported Spark-free artifact (relative to project root).
_DEFAULT_ARTIFACT_DIR = "data/processed/sentiment_fast"


def _project_root() -> Path:
    # src/serving/fast_sentiment.py -> project root is three parents up.
    return Path(__file__).resolve().parent.parent.parent


class FastSentiment:
    """Pure-numpy reimplementation of the Spark sentiment PipelineModel.

    Loads the exported artifact once, then serves ``predict(text)`` with no JVM
    and no Spark in the hot path.
    """

    def __init__(self, artifact_dir: str = _DEFAULT_ARTIFACT_DIR):
        """Load the portable artifact.

        Args:
            artifact_dir: directory containing vocabulary.json, idf.npy, lr.npz,
                meta.json. May be relative (resolved against the project root)
                or absolute.

        Raises:
            FileNotFoundError: if the artifact directory or any required file is
                missing. Constructed lazily inside callers (never at import) so
                tools like ``--help`` work without the artifact present.
        """
        adir = Path(artifact_dir)
        if not adir.is_absolute():
            adir = _project_root() / adir
        self.artifact_dir = adir

        if not adir.is_dir():
            raise FileNotFoundError(
                f"FastSentiment artifact dir not found: {adir}. "
                "Run eval/export_sentiment_sklearn.py to produce it from the "
                "trained Spark PipelineModel."
            )

        vocab_path = adir / "vocabulary.json"
        idf_path = adir / "idf.npy"
        lr_path = adir / "lr.npz"
        meta_path = adir / "meta.json"
        for p in (vocab_path, idf_path, lr_path, meta_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"FastSentiment artifact file missing: {p}. "
                    "Re-run eval/export_sentiment_sklearn.py."
                )

        # --- CountVectorizer vocabulary ---------------------------------------
        # vocabulary[i] is the term whose feature id is i. Build a token->index
        # dict so per-token lookup is O(1) (the sparse-count fast path).
        with open(vocab_path, "r") as f:
            self.vocabulary: List[str] = json.load(f)
        self.vocab_index: Dict[str, int] = {tok: i for i, tok in enumerate(self.vocabulary)}
        self.vocab_size = len(self.vocabulary)

        # --- IDF weights (IDFModel.idf) ---------------------------------------
        # Plain elementwise multiplier applied to term counts; len == vocab_size.
        self.idf = np.load(idf_path).astype(np.float64)
        if self.idf.shape[0] != self.vocab_size:
            raise ValueError(
                f"idf length ({self.idf.shape[0]}) != vocab size ({self.vocab_size})"
            )

        # --- LogisticRegression weights ---------------------------------------
        # coef: (num_classes, vocab_size); intercept: (num_classes,).
        # allow_pickle stays False (default): the .npz holds only plain numeric
        # arrays, so we never deserialize Python objects from disk.
        lr = np.load(lr_path)
        self.coef = lr["coef"].astype(np.float64)
        self.intercept = lr["intercept"].astype(np.float64)
        # class label ints, in the row order of coef (Spark labels 0/1/2).
        self.classes = lr["classes"].astype(int)
        self.num_classes = self.coef.shape[0]
        if self.coef.shape != (self.num_classes, self.vocab_size):
            raise ValueError(
                f"coef shape {self.coef.shape} != (num_classes, vocab_size) "
                f"({self.num_classes}, {self.vocab_size})"
            )
        if self.intercept.shape[0] != self.num_classes:
            raise ValueError(
                f"intercept length {self.intercept.shape[0]} != num_classes "
                f"{self.num_classes}"
            )
        # Transpose once so the sparse dot is coef_T[feature_id] -> (num_classes,)
        # contiguous row gather, which is the cheapest layout for "sum over a few
        # nonzero features" per request.
        self.coef_T = np.ascontiguousarray(self.coef.T)  # (vocab_size, num_classes)

        # --- Labels -----------------------------------------------------------
        with open(meta_path, "r") as f:
            self.meta = json.load(f)
        # meta label_names keys are JSON strings ("0","1","2"); normalize to int.
        raw_names = self.meta.get("label_names", {0: "negative", 1: "neutral", 2: "positive"})
        self.label_names: Dict[int, str] = {int(k): v for k, v in raw_names.items()}

    # ------------------------------------------------------------------------ #
    # Tokenize (Spark Tokenizer)
    # ------------------------------------------------------------------------ #
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Match Spark Tokenizer: lower-case then Java ``split("\\s")``.

        Lowercases, splits on each single ASCII whitespace char (interior/leading
        empties preserved), then drops trailing empty strings to mimic Java's
        limit-0 behavior. See module docstring for why "" tokens matter.
        """
        toks = _WS_SPLIT_RE.split(text.lower())
        # Drop trailing empty strings (Java String.split limit-0 trims them).
        end = len(toks)
        while end > 0 and toks[end - 1] == "":
            end -= 1
        return toks[:end]

    # ------------------------------------------------------------------------ #
    # Single-text inference
    # ------------------------------------------------------------------------ #
    def predict(self, text: str) -> Dict:
        """Predict sentiment for a single text.

        Returns:
            {"sentiment": <label name>, "confidence": <softmax prob of argmax>}

        Pipeline (each step == one Spark stage):
          1. Tokenizer        -> lowercase + Java-style whitespace split.
          2. StopWordsRemover -> SKIPPED (stopwords are not in the vocabulary; a
                                 non-vocab token contributes 0 to every feature).
          3. CountVectorizer  -> raw term counts (binary=false, minTF=1) for
                                 tokens that hit the vocabulary -> sparse {id:count}.
          4. IDF              -> tf-idf value = count * idf[id], elementwise.
          5. LogisticRegression (multinomial) ->
                                 logits = coef @ tfidf + intercept,
                                 probs  = softmax(logits),
                                 prediction = argmax(probs).
        """
        if text is None:
            text = ""

        # Steps 1-3: tokenize and count only vocabulary hits (sparse).
        counts: Dict[int, int] = {}
        get_idx = self.vocab_index.get
        for tok in self._tokenize(text):
            idx = get_idx(tok)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1

        # Steps 4-5 on the sparse feature set. Start logits at the intercept and
        # accumulate only the nonzero features. tf-idf = count * idf[idx].
        logits = self.intercept.copy()  # (num_classes,)
        if counts:
            ids = np.fromiter(counts.keys(), dtype=np.intp, count=len(counts))
            vals = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
            tfidf = vals * self.idf[ids]  # (nnz,)
            # coef_T[ids] is (nnz, num_classes); weight by tfidf and sum over nnz.
            logits = logits + tfidf @ self.coef_T[ids]

        probs = self._softmax(logits)
        best = int(np.argmax(probs))
        label = self.classes[best] if best < len(self.classes) else best
        return {
            "sentiment": self.label_names.get(int(label), "unknown"),
            "confidence": float(probs[best]),
        }

    def predict_proba(self, text: str) -> np.ndarray:
        """Return the full softmax probability vector (length num_classes).

        Useful for parity checks (e.g. comparing the positive-class confidence
        against Spark's ``probability`` vector).
        """
        if text is None:
            text = ""
        counts: Dict[int, int] = {}
        get_idx = self.vocab_index.get
        for tok in self._tokenize(text):
            idx = get_idx(tok)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        logits = self.intercept.copy()
        if counts:
            ids = np.fromiter(counts.keys(), dtype=np.intp, count=len(counts))
            vals = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
            tfidf = vals * self.idf[ids]
            logits = logits + tfidf @ self.coef_T[ids]
        return self._softmax(logits)

    def predict_batch(self, texts) -> List[Dict]:
        """Convenience helper: predict over an iterable of texts."""
        return [self.predict(t) for t in texts]

    # ------------------------------------------------------------------------ #
    # Numerically-stable softmax (matches Spark multinomial probability)
    # ------------------------------------------------------------------------ #
    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        # Subtract the max margin before exp for overflow safety; this is exactly
        # how Spark's multinomial classifier converts rawPrediction -> probability.
        m = np.max(logits)
        e = np.exp(logits - m)
        return e / np.sum(e)

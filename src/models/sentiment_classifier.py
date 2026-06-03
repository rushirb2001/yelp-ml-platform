"""
Sentiment classification model using Logistic Regression and NLP features
"""
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import IDF, CountVectorizer, StopWordsRemover, Tokenizer
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, lit, when

# Sentiment classes: 0 = negative (1-2 stars), 1 = neutral (3 stars), 2 = positive (4-5 stars)
SENTIMENT_LABELS = [0, 1, 2]
SENTIMENT_NAMES = {0: "negative", 1: "neutral", 2: "positive"}


def _per_class_and_macro(predictions: DataFrame) -> dict:
    """
    Compute per-class precision/recall/F1 (via MulticlassClassificationEvaluator
    with metricLabel) and macro-F1 (unweighted mean of per-class F1) for a
    predictions DataFrame that has `sentiment` (label) and `prediction` columns.

    Shared by both the trained-model evaluation and the majority-class baseline so
    the model-vs-baseline comparison goes through the IDENTICAL code path.
    """
    per_class = {}
    f1_values = []
    for label in SENTIMENT_LABELS:
        name = SENTIMENT_NAMES[label]
        p = MulticlassClassificationEvaluator(
            labelCol="sentiment", predictionCol="prediction", metricName="precisionByLabel", metricLabel=float(label)
        ).evaluate(predictions)
        r = MulticlassClassificationEvaluator(
            labelCol="sentiment", predictionCol="prediction", metricName="recallByLabel", metricLabel=float(label)
        ).evaluate(predictions)
        f = MulticlassClassificationEvaluator(
            labelCol="sentiment", predictionCol="prediction", metricName="fMeasureByLabel", metricLabel=float(label)
        ).evaluate(predictions)
        per_class[name] = {"precision": float(p), "recall": float(r), "f1": float(f)}
        f1_values.append(float(f))

    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    return {"per_class": per_class, "macro_f1": macro_f1}


class SentimentClassifier:
    """Sentiment classification using Spark ML"""

    def __init__(self, max_iter=10, reg_param=0.01, class_weighting=False):
        """
        Initialize sentiment classifier

        Args:
            max_iter: Maximum iterations for logistic regression
            reg_param: Regularization parameter
            class_weighting: If True, train the LogisticRegression with a per-row
                ``weight`` column derived from balanced per-class weights (computed
                from the TRAIN label counts). Default False preserves the original
                unweighted behavior exactly.
        """
        self.max_iter = max_iter
        self.reg_param = reg_param
        self.class_weighting = class_weighting
        # Populated in train() when class_weighting is on; remains None otherwise
        # so the driver can safely getattr it on the unweighted run.
        self.class_weights_ = None
        self.model = None
        self.pipeline = None

    def prepare_data(self, review_df: DataFrame) -> DataFrame:
        """
        Prepare review data for sentiment classification

        Args:
            review_df: Review dataframe with text and stars

        Returns:
            Prepared dataframe with sentiment labels
        """
        # Create sentiment labels from star ratings
        # 1-2 stars = negative (0), 3 stars = neutral (1), 4-5 stars = positive (2)
        prepared_df = review_df.withColumn(
            "sentiment", when(col("stars") <= 2, 0).when(col("stars") == 3, 1).otherwise(2)
        ).select("text", "sentiment", "stars")

        # Filter out null text
        prepared_df = prepared_df.filter(col("text").isNotNull())

        return prepared_df

    def build_pipeline(self) -> Pipeline:
        """
        Build ML pipeline for text processing and classification

        Returns:
            Spark ML Pipeline
        """
        # Tokenization
        tokenizer = Tokenizer(inputCol="text", outputCol="words")

        # Remove stop words
        remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")

        # Count vectorizer (bag of words)
        cv = CountVectorizer(
            inputCol="filtered_words",
            outputCol="raw_features",
            vocabSize=5000,  # Limit vocabulary size
            minDF=2.0,  # Minimum document frequency
        )

        # TF-IDF
        idf = IDF(inputCol="raw_features", outputCol="features")

        # Logistic Regression. When class_weighting is on, fit against a per-row
        # "weight" column (added to train_df in train()); weightCol is training-only
        # and is ignored by transform(), so evaluate/predict/save need no changes.
        lr_kwargs = dict(
            maxIter=self.max_iter,
            regParam=self.reg_param,
            elasticNetParam=0.0,
            labelCol="sentiment",
            featuresCol="features",
        )
        if self.class_weighting:
            lr_kwargs["weightCol"] = "weight"
        lr = LogisticRegression(**lr_kwargs)

        # Create pipeline
        pipeline = Pipeline(stages=[tokenizer, remover, cv, idf, lr])

        return pipeline

    def train(self, train_df: DataFrame):
        """
        Train the sentiment classification model

        Args:
            train_df: Training dataframe
        """
        print(
            f"Training sentiment classifier with maxIter={self.max_iter}, "
            f"regParam={self.reg_param}, class_weighting={self.class_weighting}"
        )

        # Balanced class weighting (training-only). Compute per-class weights from
        # the TRAIN label counts using the standard balanced formula
        #     w_c = n_total / (n_classes * count_c)
        # then attach a per-row "weight" column via a when/otherwise chain keyed on
        # the 0/1/2 sentiment label (no join). The weighted mean of these weights is
        # 1.0, so regParam stays comparable to the unweighted run.
        if self.class_weighting:
            counts = {int(r["sentiment"]): int(r["count"]) for r in train_df.groupBy("sentiment").count().collect()}
            n_total = sum(counts.values())
            n_classes = len(SENTIMENT_LABELS)
            # Guard against an absent class in this train split (count 0 -> skip / weight 0).
            self.class_weights_ = {
                c: (n_total / (n_classes * counts[c]) if counts.get(c, 0) > 0 else 0.0) for c in SENTIMENT_LABELS
            }
            w = self.class_weights_
            train_df = train_df.withColumn(
                "weight",
                when(col("sentiment") == 0, lit(float(w[0])))
                .when(col("sentiment") == 1, lit(float(w[1])))
                .otherwise(lit(float(w[2]))),
            )
            print(f"Balanced class weights (by label 0/1/2): {self.class_weights_}")

        # Build pipeline (reads self.class_weighting to wire weightCol on the LR stage)
        self.pipeline = self.build_pipeline()

        # Train model
        self.model = self.pipeline.fit(train_df)
        print("Model training complete!")

    def evaluate(self, test_df: DataFrame) -> dict:
        """
        Evaluate model on test data with per-class, macro, and weighted metrics.

        Returns (all retained for backward compatibility plus new keys):
            - accuracy
            - f1, precision, recall  (WEIGHTED, Spark "f1"/"weightedPrecision"/"weightedRecall")
            - macro_f1               (unweighted mean of per-class F1)
            - per_class              ({negative/neutral/positive: {precision, recall, f1}})
            - class_distribution     (test-set count per sentiment label, by name)

        Args:
            test_df: Test dataframe (must contain `text` and `sentiment` columns)
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")

        # Make predictions
        predictions = self.model.transform(test_df).cache()

        # Weighted / overall metrics (backward compatible)
        accuracy = MulticlassClassificationEvaluator(
            labelCol="sentiment", predictionCol="prediction", metricName="accuracy"
        ).evaluate(predictions)
        f1 = MulticlassClassificationEvaluator(
            labelCol="sentiment", predictionCol="prediction", metricName="f1"
        ).evaluate(predictions)
        precision = MulticlassClassificationEvaluator(
            labelCol="sentiment", predictionCol="prediction", metricName="weightedPrecision"
        ).evaluate(predictions)
        recall = MulticlassClassificationEvaluator(
            labelCol="sentiment", predictionCol="prediction", metricName="weightedRecall"
        ).evaluate(predictions)

        # Per-class precision/recall/F1 + macro-F1 (shared code path with baseline)
        pcm = _per_class_and_macro(predictions)

        # Test-set class distribution (counts per label)
        dist_rows = predictions.groupBy("sentiment").count().collect()
        class_distribution = {SENTIMENT_NAMES.get(int(row["sentiment"]), str(row["sentiment"])): int(row["count"]) for row in dist_rows}
        # ensure every class present even if count is 0
        for label in SENTIMENT_LABELS:
            class_distribution.setdefault(SENTIMENT_NAMES[label], 0)

        predictions.unpersist()

        metrics = {
            "accuracy": float(accuracy),
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "macro_f1": float(pcm["macro_f1"]),
            "per_class": pcm["per_class"],
            "class_distribution": class_distribution,
        }

        return metrics

    def predict(self, text_df: DataFrame) -> DataFrame:
        """
        Predict sentiment for new text

        Args:
            text_df: Dataframe with text column

        Returns:
            Dataframe with predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")

        return self.model.transform(text_df)

    def save_model(self, path: str):
        """
        Save trained model

        Args:
            path: Path to save model
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")

        self.model.write().overwrite().save(path)
        print(f"Model saved to: {path}")

    def load_model(self, spark, path: str):
        """
        Load trained model

        Args:
            spark: SparkSession
            path: Path to load model from
        """
        from pyspark.ml import PipelineModel

        self.model = PipelineModel.load(path)
        print(f"Model loaded from: {path}")


def majority_class_baseline(train_df: DataFrame, test_df: DataFrame) -> dict:
    """
    Trivial majority-class baseline: predict the most frequent TRAIN `sentiment`
    label for every TEST row. This is the floor the trained model must beat.

    The baseline's accuracy and macro-F1 are computed through the EXACT SAME
    evaluator code path used for the real model (``_per_class_and_macro`` plus the
    Spark accuracy evaluator), so the model-vs-baseline macro-F1 delta is
    apples-to-apples.

    Args:
        train_df: training dataframe with a `sentiment` column
        test_df: test dataframe with a `sentiment` column

    Returns:
        dict with: majority_class (int label), majority_class_name,
        train_majority_count, accuracy, macro_f1, per_class.
    """
    # Most frequent TRAIN class
    train_counts = train_df.groupBy("sentiment").count().orderBy(col("count").desc()).collect()
    if not train_counts:
        raise ValueError("Training dataframe is empty; cannot compute majority baseline.")
    majority_label = int(train_counts[0]["sentiment"])
    majority_count = int(train_counts[0]["count"])

    # Predict majority for every test row, then evaluate via the shared path
    baseline_preds = test_df.withColumn("prediction", lit(float(majority_label))).cache()

    accuracy = MulticlassClassificationEvaluator(
        labelCol="sentiment", predictionCol="prediction", metricName="accuracy"
    ).evaluate(baseline_preds)
    pcm = _per_class_and_macro(baseline_preds)

    baseline_preds.unpersist()

    return {
        "majority_class": majority_label,
        "majority_class_name": SENTIMENT_NAMES.get(majority_label, str(majority_label)),
        "train_majority_count": majority_count,
        "accuracy": float(accuracy),
        "macro_f1": float(pcm["macro_f1"]),
        "per_class": pcm["per_class"],
    }

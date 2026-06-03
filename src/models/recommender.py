"""
Collaborative filtering recommendation system using ALS
"""
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from pyspark.sql import DataFrame
from pyspark.sql.functions import col
from pyspark.sql.functions import max as spark_max
from pyspark.sql.functions import mean as spark_mean
from pyspark.sql.functions import min as spark_min
from pyspark.sql.functions import stddev as spark_stddev


class CollaborativeFilteringRecommender:
    """ALS-based collaborative filtering recommender"""

    def __init__(self, rank=10, max_iter=10, reg_param=0.1, cold_start_strategy="drop",
                 implicit_prefs=False, alpha=1.0):
        """
        Initialize recommender

        Args:
            rank: Number of latent factors
            max_iter: Maximum number of iterations
            reg_param: Regularization parameter
            cold_start_strategy: Strategy for handling cold start
            implicit_prefs: If True, use implicit-feedback ALS (treats the rating
                column as interaction strength / confidence). Implicit ALS is the
                standard model for top-N RANKING; explicit ALS (False) optimizes
                rating RMSE but ranks poorly at top-N. RMSE is only meaningful for
                explicit ALS.
            alpha: Confidence scaling for implicit feedback (only used when
                implicit_prefs=True).
        """
        self.rank = rank
        self.max_iter = max_iter
        self.reg_param = reg_param
        self.cold_start_strategy = cold_start_strategy
        self.implicit_prefs = implicit_prefs
        self.alpha = alpha
        self.model = None
        self.user_indexer = None
        self.business_indexer = None

    def prepare_data(self, review_df: DataFrame) -> DataFrame:
        """
        Prepare review data for training - convert string IDs to numeric

        Args:
            review_df: Review dataframe

        Returns:
            Prepared dataframe with numeric user and business IDs
        """
        # Select relevant columns
        prepared_df = review_df.select(col("user_id"), col("business_id"), col("stars").alias("rating"))

        # Create indexers for string to integer conversion
        self.user_indexer = StringIndexer(inputCol="user_id", outputCol="user_id_int").fit(prepared_df)

        self.business_indexer = StringIndexer(inputCol="business_id", outputCol="business_id_int").fit(prepared_df)

        # Transform IDs to integers
        prepared_df = self.user_indexer.transform(prepared_df)
        prepared_df = self.business_indexer.transform(prepared_df)

        # Select final columns with integer IDs
        prepared_df = prepared_df.select(
            col("user_id_int").cast("int").alias("user_id_int"),
            col("business_id_int").cast("int").alias("business_id_int"),
            col("rating"),
        )

        return prepared_df

    def train(self, train_df: DataFrame):
        """
        Train the ALS model

        Args:
            train_df: Training dataframe with numeric IDs
        """
        print(f"Training ALS model with rank={self.rank}, maxIter={self.max_iter}, regParam={self.reg_param}")

        # Initialize ALS with integer column names
        als = ALS(
            rank=self.rank,
            maxIter=self.max_iter,
            regParam=self.reg_param,
            alpha=self.alpha,
            userCol="user_id_int",
            itemCol="business_id_int",
            ratingCol="rating",
            coldStartStrategy=self.cold_start_strategy,
            implicitPrefs=self.implicit_prefs,
        )

        # Train model
        self.model = als.fit(train_df)
        print("Model training complete!")

    def evaluate(self, test_df: DataFrame) -> dict:
        """
        Evaluate model on test data with explicit cold-start accounting.

        With ``coldStartStrategy="drop"`` (the default), ALS ``transform`` drops
        test rows whose user or item was unseen at train time, so RMSE/MAE are
        only computed over the surviving rows. The previous implementation
        reported those metrics without disclosing how many rows survived, which
        made the numbers indefensible. This version explicitly:

        - counts the total test rows (``n_test_total``),
        - filters out null predictions (cold-start survivors, ``n_eval``),
        - reports ``coverage = n_eval / n_test_total`` (the fraction of test
          interactions the model could actually score; ``1 - coverage`` is the
          dropped cold-start fraction),
        - reports the prediction distribution (min/max/mean/stddev).

        Args:
            test_df: Test dataframe with columns user_id_int, business_id_int, rating

        Returns:
            Dictionary with keys: rmse, mae, n_test_total, n_eval, coverage,
            prediction_min, prediction_max, prediction_mean, prediction_stddev.
            (rmse/mae are retained for backward compatibility.)
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")

        # Total rows offered for evaluation (before any cold-start drop)
        n_test_total = test_df.count()

        # Make predictions; coldStartStrategy="drop" removes unseen user/item rows.
        # We additionally filter null predictions explicitly so the count is correct
        # and robust even if coldStartStrategy is changed to "nan".
        predictions = self.model.transform(test_df).filter(col("prediction").isNotNull())
        predictions = predictions.cache()  # counted + aggregated + evaluated multiple times

        # Survivors after cold-start drop
        n_eval = predictions.count()
        coverage = (n_eval / n_test_total) if n_test_total > 0 else 0.0

        if n_eval == 0:
            predictions.unpersist()
            return {
                "rmse": float("nan"),
                "mae": float("nan"),
                "n_test_total": int(n_test_total),
                "n_eval": 0,
                "coverage": float(coverage),
                "prediction_min": None,
                "prediction_max": None,
                "prediction_mean": None,
                "prediction_stddev": None,
            }

        # Calculate RMSE / MAE over survivors only
        evaluator_rmse = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
        rmse = evaluator_rmse.evaluate(predictions)

        evaluator_mae = RegressionEvaluator(metricName="mae", labelCol="rating", predictionCol="prediction")
        mae = evaluator_mae.evaluate(predictions)

        # Prediction summary stats in a single aggregation pass
        stats_row = predictions.agg(
            spark_min(col("prediction")).alias("p_min"),
            spark_max(col("prediction")).alias("p_max"),
            spark_mean(col("prediction")).alias("p_mean"),
            spark_stddev(col("prediction")).alias("p_stddev"),
        ).first()

        predictions.unpersist()

        metrics = {
            "rmse": rmse,
            "mae": mae,
            "n_test_total": int(n_test_total),
            "n_eval": int(n_eval),
            "coverage": float(coverage),
            "prediction_min": float(stats_row["p_min"]) if stats_row["p_min"] is not None else None,
            "prediction_max": float(stats_row["p_max"]) if stats_row["p_max"] is not None else None,
            "prediction_mean": float(stats_row["p_mean"]) if stats_row["p_mean"] is not None else None,
            "prediction_stddev": float(stats_row["p_stddev"]) if stats_row["p_stddev"] is not None else None,
        }

        return metrics

    def recommend_for_user(self, user_id_int: int, n: int = 10) -> DataFrame:
        """
        Generate top N recommendations for a user

        Args:
            user_id_int: Integer user ID
            n: Number of recommendations

        Returns:
            Dataframe with recommendations
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")

        # Get recommendations for all users
        user_recs = self.model.recommendForAllUsers(n)
        user_recs = user_recs.filter(col("user_id_int") == user_id_int)

        return user_recs

    def recommend_for_all_users(self, n: int = 10) -> DataFrame:
        """
        Generate top N recommendations for all users

        Args:
            n: Number of recommendations per user

        Returns:
            Dataframe with recommendations for all users
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")

        return self.model.recommendForAllUsers(n)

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
        from pyspark.ml.recommendation import ALSModel

        self.model = ALSModel.load(path)
        print(f"Model loaded from: {path}")

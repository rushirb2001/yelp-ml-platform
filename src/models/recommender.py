"""
Collaborative filtering recommendation system using ALS
"""
from pyspark.sql import DataFrame
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer
from pyspark.sql.functions import col


class CollaborativeFilteringRecommender:
    """ALS-based collaborative filtering recommender"""
    
    def __init__(
        self,
        rank=10,
        max_iter=10,
        reg_param=0.1,
        cold_start_strategy="drop"
    ):
        """
        Initialize recommender
        
        Args:
            rank: Number of latent factors
            max_iter: Maximum number of iterations
            reg_param: Regularization parameter
            cold_start_strategy: Strategy for handling cold start
        """
        self.rank = rank
        self.max_iter = max_iter
        self.reg_param = reg_param
        self.cold_start_strategy = cold_start_strategy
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
        prepared_df = review_df.select(
            col("user_id"),
            col("business_id"),
            col("stars").alias("rating")
        )
        
        # Create indexers for string to integer conversion
        self.user_indexer = StringIndexer(
            inputCol="user_id", 
            outputCol="user_id_int"
        ).fit(prepared_df)
        
        self.business_indexer = StringIndexer(
            inputCol="business_id", 
            outputCol="business_id_int"
        ).fit(prepared_df)
        
        # Transform IDs to integers
        prepared_df = self.user_indexer.transform(prepared_df)
        prepared_df = self.business_indexer.transform(prepared_df)
        
        # Select final columns with integer IDs
        prepared_df = prepared_df.select(
            col("user_id_int").cast("int").alias("user_id_int"),
            col("business_id_int").cast("int").alias("business_id_int"),
            col("rating")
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
            userCol="user_id_int",
            itemCol="business_id_int",
            ratingCol="rating",
            coldStartStrategy=self.cold_start_strategy,
            implicitPrefs=False
        )
        
        # Train model
        self.model = als.fit(train_df)
        print("Model training complete!")
        
    def evaluate(self, test_df: DataFrame) -> dict:
        """
        Evaluate model on test data
        
        Args:
            test_df: Test dataframe
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Make predictions
        predictions = self.model.transform(test_df)
        
        # Calculate RMSE
        evaluator_rmse = RegressionEvaluator(
            metricName="rmse",
            labelCol="rating",
            predictionCol="prediction"
        )
        rmse = evaluator_rmse.evaluate(predictions)
        
        # Calculate MAE
        evaluator_mae = RegressionEvaluator(
            metricName="mae",
            labelCol="rating",
            predictionCol="prediction"
        )
        mae = evaluator_mae.evaluate(predictions)
        
        metrics = {
            "rmse": rmse,
            "mae": mae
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

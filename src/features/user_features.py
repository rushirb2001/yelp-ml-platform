"""
User feature engineering
"""
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, count, avg, stddev, min as spark_min, max as spark_max,
    datediff, current_date, sum as spark_sum, when
)


class UserFeatureGenerator:
    """Generate features for users"""
    
    def __init__(self):
        """Initialize user feature generator"""
        pass
    
    def generate_user_activity_features(self, user_df: DataFrame, review_df: DataFrame) -> DataFrame:
        """
        Generate user activity features
        
        Args:
            user_df: User dataframe
            review_df: Review dataframe
            
        Returns:
            Dataframe with user activity features
        """
        # Calculate review statistics per user
        user_review_stats = review_df.groupBy("user_id").agg(
            count("review_id").alias("total_reviews"),
            avg("stars").alias("avg_review_rating"),
            stddev("stars").alias("review_rating_std"),
            spark_min("stars").alias("min_review_rating"),
            spark_max("stars").alias("max_review_rating"),
            avg("useful").alias("avg_useful_votes"),
            avg("funny").alias("avg_funny_votes"),
            avg("cool").alias("avg_cool_votes")
        )
        
        # Join with user data
        user_features = user_df.join(user_review_stats, "user_id", "left")
        
        # Fill nulls for users with no reviews
        user_features = user_features.fillna({
            "total_reviews": 0,
            "avg_review_rating": 0.0,
            "review_rating_std": 0.0,
            "min_review_rating": 0.0,
            "max_review_rating": 0.0,
            "avg_useful_votes": 0.0,
            "avg_funny_votes": 0.0,
            "avg_cool_votes": 0.0
        })
        
        return user_features
    
    def generate_user_engagement_features(self, user_df: DataFrame) -> DataFrame:
        """
        Generate user engagement features from user profile
        
        Args:
            user_df: User dataframe
            
        Returns:
            Dataframe with engagement features
        """
        # Calculate engagement metrics
        engagement_features = user_df.withColumn(
            "total_social_engagement",
            col("useful") + col("funny") + col("cool")
        ).withColumn(
            "friend_count",
            col("friends").cast("string")  # Friends is stored as string
        ).withColumn(
            "is_elite",
            when(col("elite").isNotNull(), 1).otherwise(0)
        ).withColumn(
            "days_since_joining",
            datediff(current_date(), col("yelping_since"))
        )
        
        return engagement_features
    
    def generate_all_user_features(
        self, 
        user_df: DataFrame, 
        review_df: DataFrame
    ) -> DataFrame:
        """
        Generate all user features
        
        Args:
            user_df: User dataframe
            review_df: Review dataframe
            
        Returns:
            Dataframe with all user features
        """
        print("Generating user activity features...")
        features = self.generate_user_activity_features(user_df, review_df)
        
        print("Generating user engagement features...")
        features = self.generate_user_engagement_features(features)
        
        return features

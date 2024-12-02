"""
Business feature engineering
"""
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, count, avg, stddev, min as spark_min, max as spark_max,
    when, size, split, sum as spark_sum
)


class BusinessFeatureGenerator:
    """Generate features for businesses"""
    
    def __init__(self):
        """Initialize business feature generator"""
        pass
    
    def generate_business_rating_features(
        self, 
        business_df: DataFrame, 
        review_df: DataFrame
    ) -> DataFrame:
        """
        Generate business rating features
        
        Args:
            business_df: Business dataframe
            review_df: Review dataframe
            
        Returns:
            Dataframe with rating features
        """
        # Calculate detailed rating statistics
        rating_stats = review_df.groupBy("business_id").agg(
            count("review_id").alias("total_review_count"),
            avg("stars").alias("avg_rating_from_reviews"),
            stddev("stars").alias("rating_std"),
            spark_min("stars").alias("min_rating"),
            spark_max("stars").alias("max_rating"),
            
            # Count ratings by star level
            spark_sum(when(col("stars") == 5, 1).otherwise(0)).alias("five_star_count"),
            spark_sum(when(col("stars") == 4, 1).otherwise(0)).alias("four_star_count"),
            spark_sum(when(col("stars") == 3, 1).otherwise(0)).alias("three_star_count"),
            spark_sum(when(col("stars") == 2, 1).otherwise(0)).alias("two_star_count"),
            spark_sum(when(col("stars") == 1, 1).otherwise(0)).alias("one_star_count")
        )
        
        # Join with business data
        business_features = business_df.join(rating_stats, "business_id", "left")
        
        return business_features
    
    def generate_business_attribute_features(self, business_df: DataFrame) -> DataFrame:
        """
        Generate business attribute features
        
        Args:
            business_df: Business dataframe
            
        Returns:
            Dataframe with attribute features
        """
        # Extract features from business attributes
        attribute_features = business_df.withColumn(
            "is_open",
            col("is_open")
        ).withColumn(
            "category_count",
            when(col("categories").isNotNull(), 
                 size(split(col("categories"), ", "))).otherwise(0)
        ).withColumn(
            "has_high_rating",
            when(col("stars") >= 4.0, 1).otherwise(0)
        ).withColumn(
            "is_popular",
            when(col("review_count") >= 100, 1).otherwise(0)
        )
        
        return attribute_features
    
    def generate_all_business_features(
        self, 
        business_df: DataFrame, 
        review_df: DataFrame
    ) -> DataFrame:
        """
        Generate all business features
        
        Args:
            business_df: Business dataframe
            review_df: Review dataframe
            
        Returns:
            Dataframe with all business features
        """
        print("Generating business rating features...")
        features = self.generate_business_rating_features(business_df, review_df)
        
        print("Generating business attribute features...")
        features = self.generate_business_attribute_features(features)
        
        return features

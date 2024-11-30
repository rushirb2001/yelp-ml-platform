"""
Analysis utility functions
"""
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, count, avg, desc, explode, split
from pyspark.sql.types import ArrayType


def get_top_users_by_reviews(df: DataFrame, n: int = 10) -> DataFrame:
    """
    Get top N users by review count
    
    Args:
        df: Review dataframe with user information
        n: Number of top users to return
        
    Returns:
        Dataframe with top users
    """
    return df.groupBy("user_id", "name") \
        .agg(count("review_id").alias("review_count")) \
        .orderBy(desc("review_count")) \
        .limit(n)


def get_business_stats(df: DataFrame) -> DataFrame:
    """
    Calculate basic statistics for businesses
    
    Args:
        df: Business dataframe
        
    Returns:
        Dataframe with aggregated statistics
    """
    return df.agg(
        count("business_id").alias("total_businesses"),
        avg("stars").alias("avg_rating"),
        avg("review_count").alias("avg_review_count")
    )


def get_category_distribution(df: DataFrame) -> DataFrame:
    """
    Get distribution of business categories
    
    Args:
        df: Business dataframe with categories
        
    Returns:
        Dataframe with category counts
    """
    # Check if categories is array or string
    categories_type = df.schema["categories"].dataType
    
    if isinstance(categories_type, ArrayType):
        # Categories is already an array, explode it
        categories_df = df.select(explode(col("categories")).alias("category"))
    else:
        # Categories is a string, split by comma first
        categories_df = df.select(explode(split(col("categories"), ", ")).alias("category"))
    
    return categories_df \
        .groupBy("category") \
        .count() \
        .orderBy(desc("count"))

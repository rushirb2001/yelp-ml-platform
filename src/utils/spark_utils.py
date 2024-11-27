"""
Spark utility functions for Yelp ML Platform
"""
from pyspark.sql import SparkSession


def get_spark_session(app_name="YelpMLPlatform"):
    """
    Initialize and return a Spark session
    
    Args:
        app_name: Name for the Spark application
        
    Returns:
        SparkSession object
    """
    spark = SparkSession.builder \
        .appName(app_name) \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()
    
    return spark


def stop_spark_session(spark):
    """
    Stop the Spark session
    
    Args:
        spark: SparkSession object to stop
    """
    if spark:
        spark.stop()

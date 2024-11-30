"""
Spark utility functions for Yelp ML Platform
"""
import os
import sys
from pyspark.sql import SparkSession


def get_spark_session(app_name="YelpMLPlatform"):
    """
    Initialize and return a Spark session with performance optimizations
    
    Args:
        app_name: Name for the Spark application
        
    Returns:
        SparkSession object
    """
    # Set PYSPARK_PYTHON to current Python executable to avoid version mismatch
    python_path = sys.executable
    os.environ['PYSPARK_PYTHON'] = python_path
    os.environ['PYSPARK_DRIVER_PYTHON'] = python_path
    
    spark = SparkSession.builder \
        .appName(app_name) \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .config("spark.sql.shuffle.partitions", "8") \
        .config("spark.default.parallelism", "8") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .config("spark.kryoserializer.buffer.max", "512m") \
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

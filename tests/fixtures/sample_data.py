"""
Sample data fixtures for testing
"""
import pytest
import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType


@pytest.fixture(scope="session")
def spark():
    """Create a Spark session for testing"""
    # Set Python path to avoid version mismatch
    python_path = sys.executable
    os.environ['PYSPARK_PYTHON'] = python_path
    os.environ['PYSPARK_DRIVER_PYTHON'] = python_path
    
    spark = SparkSession.builder \
        .appName("YelpMLPlatformTest") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "2") \
        .getOrCreate()
    
    yield spark
    
    spark.stop()


@pytest.fixture
def sample_reviews_data():
    """Sample review data for testing"""
    return [
        ("review1", "user1", "business1", 5, "Great food and service!"),
        ("review2", "user2", "business1", 4, "Good experience overall"),
        ("review3", "user3", "business2", 2, "Terrible service, would not recommend"),
        ("review4", "user1", "business2", 3, "Average place, nothing special"),
        ("review5", "user2", "business3", 5, "Absolutely amazing!"),
    ]


@pytest.fixture
def sample_business_data():
    """Sample business data for testing"""
    return [
        ("business1", "Best Restaurant", "Phoenix", "AZ", 4.5, 100, "Restaurants, Italian"),
        ("business2", "Good Cafe", "Scottsdale", "AZ", 3.0, 50, "Cafes, Coffee"),
        ("business3", "Top Bar", "Tempe", "AZ", 4.8, 200, "Bars, Nightlife"),
    ]


@pytest.fixture
def sample_user_data():
    """Sample user data for testing"""
    return [
        ("user1", "Alice", 50, 100, 20, 10, "2020-01-01", ""),
        ("user2", "Bob", 30, 80, 15, 5, "2019-06-15", ""),
        ("user3", "Charlie", 10, 20, 5, 2, "2021-03-20", ""),
    ]

"""
Configuration settings for Yelp ML Platform
"""
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Spark configuration
SPARK_APP_NAME = "YelpMLPlatform"
SPARK_MASTER = "local[*]"

# Data files
BUSINESS_FILE = "yelp_academic_dataset_business.json"
REVIEW_FILE = "yelp_academic_dataset_review.json"
USER_FILE = "yelp_academic_dataset_user.json"

# Processed data files
ARIZONA_BUSINESSES_PARQUET = PROCESSED_DATA_DIR / "arizona_businesses.parquet"
RESTAURANT_BUSINESSES_PARQUET = PROCESSED_DATA_DIR / "restaurant_businesses.parquet"

# Analysis settings
DEFAULT_STATE = "AZ"
DEFAULT_CATEGORY = "Restaurants"
TOP_N_USERS = 10

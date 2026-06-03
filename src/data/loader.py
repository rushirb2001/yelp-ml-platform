"""
Data loading utilities for Yelp dataset
"""
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

# Explicit schemas avoid the inferSchema double-scan that schema-less
# spark.read.json() incurs (one pass to infer types, one to read). We declare
# only the flat top-level fields we use; an explicit schema simply drops any
# JSON field it does not list, so nested objects (business `attributes`/`hours`)
# are intentionally omitted rather than typed. `date` is kept as StringType to
# preserve prior behavior (inferSchema also read it as a string).

REVIEW_SCHEMA = StructType(
    [
        StructField("review_id", StringType(), True),
        StructField("user_id", StringType(), True),
        StructField("business_id", StringType(), True),
        StructField("stars", DoubleType(), True),
        StructField("useful", LongType(), True),
        StructField("funny", LongType(), True),
        StructField("cool", LongType(), True),
        StructField("text", StringType(), True),
        StructField("date", StringType(), True),
    ]
)

BUSINESS_SCHEMA = StructType(
    [
        StructField("business_id", StringType(), True),
        StructField("name", StringType(), True),
        StructField("address", StringType(), True),
        StructField("city", StringType(), True),
        StructField("state", StringType(), True),
        StructField("postal_code", StringType(), True),
        StructField("latitude", DoubleType(), True),
        StructField("longitude", DoubleType(), True),
        StructField("stars", DoubleType(), True),
        StructField("review_count", LongType(), True),
        StructField("is_open", LongType(), True),
        StructField("categories", StringType(), True),
        # nested `attributes` and `hours` objects intentionally omitted
    ]
)

USER_SCHEMA = StructType(
    [
        StructField("user_id", StringType(), True),
        StructField("name", StringType(), True),
        StructField("review_count", LongType(), True),
        StructField("yelping_since", StringType(), True),
        StructField("useful", LongType(), True),
        StructField("funny", LongType(), True),
        StructField("cool", LongType(), True),
        StructField("fans", LongType(), True),
        StructField("average_stars", DoubleType(), True),
    ]
)


class YelpDataLoader:
    """Load Yelp dataset files"""

    def __init__(self, spark: SparkSession, data_dir: str = "data/raw"):
        """
        Initialize data loader

        Args:
            spark: SparkSession object
            data_dir: Directory containing raw data files
        """
        self.spark = spark
        self.data_dir = Path(data_dir)

    def load_business_data(self) -> DataFrame:
        """Load business dataset (explicit schema, no inferSchema scan)"""
        file_path = str(self.data_dir / "yelp_academic_dataset_business.json")
        return self.spark.read.schema(BUSINESS_SCHEMA).json(file_path)

    def load_review_data(self) -> DataFrame:
        """Load review dataset (explicit schema, no inferSchema scan)"""
        file_path = str(self.data_dir / "yelp_academic_dataset_review.json")
        return self.spark.read.schema(REVIEW_SCHEMA).json(file_path)

    def load_user_data(self) -> DataFrame:
        """Load user dataset (explicit schema, no inferSchema scan)"""
        file_path = str(self.data_dir / "yelp_academic_dataset_user.json")
        return self.spark.read.schema(USER_SCHEMA).json(file_path)

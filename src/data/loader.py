"""
Data loading utilities for Yelp dataset
"""
from pyspark.sql import SparkSession, DataFrame
from pathlib import Path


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
        """Load business dataset"""
        file_path = str(self.data_dir / "yelp_academic_dataset_business.json")
        return self.spark.read.json(file_path)
    
    def load_review_data(self) -> DataFrame:
        """Load review dataset"""
        file_path = str(self.data_dir / "yelp_academic_dataset_review.json")
        return self.spark.read.json(file_path)
    
    def load_user_data(self) -> DataFrame:
        """Load user dataset"""
        file_path = str(self.data_dir / "yelp_academic_dataset_user.json")
        return self.spark.read.json(file_path)

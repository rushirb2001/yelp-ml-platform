#!/usr/bin/env python3
"""
Analyze processed Yelp data
"""
import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.spark_utils import get_spark_session, stop_spark_session
from src.data.preprocessing import YelpDataPreprocessor
from src.utils.analysis_utils import get_business_stats, get_category_distribution
from configs.config import PROCESSED_DATA_DIR


def main():
    """Analyze Arizona business data"""
    print("=" * 60)
    print("Analyzing Arizona Business Data")
    print("=" * 60)
    
    # Initialize Spark
    print("\n1. Initializing Spark session...")
    spark = get_spark_session("DataAnalysis")
    
    # Load data
    print("\n2. Loading processed data...")
    preprocessor = YelpDataPreprocessor()
    arizona_path = str(PROCESSED_DATA_DIR / "arizona_businesses.parquet")
    df = preprocessor.load_parquet(spark, arizona_path)
    
    # Business statistics
    print("\n3. Business Statistics:")
    stats = get_business_stats(df)
    stats.show()
    
    # Top categories
    print("\n4. Top 10 Business Categories:")
    categories = get_category_distribution(df)
    categories.show(10, truncate=False)
    
    # Cleanup
    print("\n5. Cleaning up...")
    stop_spark_session(spark)
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

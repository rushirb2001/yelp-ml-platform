#!/usr/bin/env python3
"""
Process Yelp data to extract Arizona businesses
"""
import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.spark_utils import get_spark_session, stop_spark_session
from src.data.loader import YelpDataLoader
from src.data.preprocessing import YelpDataPreprocessor
from configs.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, DEFAULT_STATE


def main():
    """Process and filter Arizona businesses"""
    print("=" * 60)
    print("Processing Yelp Dataset - Arizona Businesses")
    print("=" * 60)
    
    # Initialize Spark
    print("\n1. Initializing Spark session...")
    spark = get_spark_session("ArizonaDataProcessing")
    
    # Load data
    print("\n2. Loading business data...")
    loader = YelpDataLoader(spark, str(RAW_DATA_DIR))
    business_df = loader.load_business_data()
    print(f"   Total businesses loaded: {business_df.count()}")
    
    # Filter Arizona businesses
    print(f"\n3. Filtering businesses in {DEFAULT_STATE}...")
    preprocessor = YelpDataPreprocessor()
    arizona_df = preprocessor.filter_by_state(business_df, DEFAULT_STATE)
    print(f"   Arizona businesses found: {arizona_df.count()}")
    
    # Save to parquet
    print("\n4. Saving processed data...")
    output_path = str(PROCESSED_DATA_DIR / "arizona_businesses.parquet")
    preprocessor.save_as_parquet(arizona_df, output_path)
    
    # Display sample
    print("\n5. Sample data:")
    arizona_df.select("business_id", "name", "city", "state", "stars").show(5)
    
    # Cleanup
    print("\n6. Cleaning up...")
    stop_spark_session(spark)
    
    print("\n" + "=" * 60)
    print("Processing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Extract and process restaurant businesses from Arizona data
"""
import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.spark_utils import get_spark_session, stop_spark_session
from src.data.preprocessing import YelpDataPreprocessor
from configs.config import PROCESSED_DATA_DIR, DEFAULT_CATEGORY


def main():
    """Process and filter restaurant businesses"""
    print("=" * 60)
    print("Processing Arizona Restaurants")
    print("=" * 60)
    
    # Initialize Spark
    print("\n1. Initializing Spark session...")
    spark = get_spark_session("RestaurantProcessing")
    
    # Load Arizona businesses
    print("\n2. Loading Arizona businesses...")
    preprocessor = YelpDataPreprocessor()
    arizona_path = str(PROCESSED_DATA_DIR / "arizona_businesses.parquet")
    arizona_df = preprocessor.load_parquet(spark, arizona_path)
    print(f"   Total Arizona businesses: {arizona_df.count()}")
    
    # Filter restaurants
    print(f"\n3. Filtering {DEFAULT_CATEGORY}...")
    restaurant_df = preprocessor.filter_by_category(arizona_df, DEFAULT_CATEGORY)
    print(f"   Restaurants found: {restaurant_df.count()}")
    
    # Save to parquet
    print("\n4. Saving processed restaurant data...")
    output_path = str(PROCESSED_DATA_DIR / "arizona_restaurants.parquet")
    preprocessor.save_as_parquet(restaurant_df, output_path)
    
    # Display sample
    print("\n5. Sample restaurant data:")
    restaurant_df.select("business_id", "name", "city", "stars", "review_count").show(5)
    
    # Cleanup
    print("\n6. Cleaning up...")
    stop_spark_session(spark)
    
    print("\n" + "=" * 60)
    print("Restaurant processing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

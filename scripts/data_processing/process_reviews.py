#!/usr/bin/env python3
"""
Process Yelp reviews with NLP features - Optimized version
"""
import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from pyspark.sql.functions import broadcast

from src.utils.spark_utils import get_spark_session, stop_spark_session
from src.data.loader import YelpDataLoader
from src.data.review_processor import ReviewProcessor
from src.data.preprocessing import YelpDataPreprocessor
from configs.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def main():
    """Process reviews with NLP features"""
    print("=" * 60)
    print("Processing Yelp Reviews with NLP Features")
    print("=" * 60)
    
    # Initialize Spark
    print("\n1. Initializing Spark session...")
    spark = get_spark_session("ReviewProcessing")
    
    # Load Arizona businesses
    print("\n2. Loading Arizona businesses...")
    preprocessor = YelpDataPreprocessor()
    arizona_path = str(PROCESSED_DATA_DIR / "arizona_businesses.parquet")
    arizona_df = preprocessor.load_parquet(spark, arizona_path)
    
    # Distinct business_id keys for a broadcast join (avoids driver-side collect + .isin)
    arizona_biz_ids = arizona_df.select("business_id").distinct()
    print(f"   Arizona businesses: {arizona_biz_ids.count()}")

    # Load reviews
    print("\n3. Loading review data...")
    loader = YelpDataLoader(spark, str(RAW_DATA_DIR))
    reviews_df = loader.load_review_data()

    # Filter for Arizona business reviews via broadcast join (small side broadcast)
    print("\n4. Filtering Arizona business reviews...")
    arizona_reviews_df = reviews_df.join(broadcast(arizona_biz_ids), "business_id")
    
    # Sample for processing (start small for testing)
    print("\n5. Sampling reviews for NLP processing...")
    sample_size = 1000  # Reduced for testing
    sampled_reviews = arizona_reviews_df.limit(sample_size)
    print(f"   Processing {sample_size} reviews...")
    
    # Process with NLP
    print("\n6. Applying NLP processing (this may take a few minutes)...")
    processor = ReviewProcessor()
    processed_reviews = processor.process_reviews(sampled_reviews)
    
    # Cache the result before showing/saving
    processed_reviews = processed_reviews.cache()
    
    # Show sample results
    print("\n7. Sample processed reviews:")
    processed_reviews.select(
        "review_id", "stars", "word_count", "sentiment_label", "sentiment_score"
    ).show(10)
    
    # Sentiment distribution
    print("\n8. Sentiment distribution:")
    processed_reviews.groupBy("sentiment_label").count().show()
    
    # Save processed reviews
    print("\n9. Saving processed reviews...")
    output_path = str(PROCESSED_DATA_DIR / "arizona_reviews_sample.parquet")
    preprocessor.save_as_parquet(processed_reviews, output_path)
    
    # Cleanup
    print("\n10. Cleaning up...")
    stop_spark_session(spark)
    
    print("\n" + "=" * 60)
    print("Review processing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

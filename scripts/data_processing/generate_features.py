#!/usr/bin/env python3
"""
Generate features for users and businesses
"""
import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.spark_utils import get_spark_session, stop_spark_session
from src.data.loader import YelpDataLoader
from src.data.preprocessing import YelpDataPreprocessor
from src.features.user_features import UserFeatureGenerator
from src.features.business_features import BusinessFeatureGenerator
from configs.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def main():
    """Generate all features"""
    print("=" * 60)
    print("Feature Generation Pipeline")
    print("=" * 60)
    
    # Initialize Spark
    print("\n1. Initializing Spark session...")
    spark = get_spark_session("FeatureGeneration")
    
    # Load data
    print("\n2. Loading datasets...")
    loader = YelpDataLoader(spark, str(RAW_DATA_DIR))
    preprocessor = YelpDataPreprocessor()
    
    # Load Arizona businesses
    arizona_business_path = str(PROCESSED_DATA_DIR / "arizona_businesses.parquet")
    business_df = preprocessor.load_parquet(spark, arizona_business_path)
    print(f"   Businesses loaded: {business_df.count()}")
    
    # Load user data
    user_df = loader.load_user_data()
    print(f"   Users loaded: {user_df.count()}")
    
    # Load review data
    review_df = loader.load_review_data()
    print(f"   Reviews loaded: {review_df.count()}")
    
    # Filter reviews for Arizona businesses
    print("\n3. Filtering Arizona business reviews...")
    arizona_business_ids = [row[0] for row in business_df.select("business_id").collect()]
    arizona_reviews = review_df.filter(review_df.business_id.isin(arizona_business_ids))
    print(f"   Arizona reviews: {arizona_reviews.count()}")
    
    # Generate business features
    print("\n4. Generating business features...")
    business_feature_gen = BusinessFeatureGenerator()
    business_features = business_feature_gen.generate_all_business_features(
        business_df, 
        arizona_reviews
    )
    
    # Save business features
    print("\n5. Saving business features...")
    business_output = str(PROCESSED_DATA_DIR / "business_features.parquet")
    preprocessor.save_as_parquet(business_features, business_output)
    
    # Show sample business features
    print("\n6. Sample business features:")
    business_features.select(
        "business_id", "name", "stars", "total_review_count", 
        "avg_rating_from_reviews", "rating_std", "category_count", 
        "has_high_rating", "is_popular"
    ).show(5, truncate=False)
    
    # Generate user features (sample users for performance)
    print("\n7. Generating user features (sampling for performance)...")
    sampled_users = user_df.limit(10000)
    user_feature_gen = UserFeatureGenerator()
    user_features = user_feature_gen.generate_all_user_features(
        sampled_users,
        arizona_reviews
    )
    
    # Save user features
    print("\n8. Saving user features...")
    user_output = str(PROCESSED_DATA_DIR / "user_features.parquet")
    preprocessor.save_as_parquet(user_features, user_output)
    
    # Show sample user features
    print("\n9. Sample user features:")
    user_features.select(
        "user_id", "name", "review_count", "total_reviews",
        "avg_review_rating", "total_social_engagement", "is_elite"
    ).show(5, truncate=False)
    
    # Cleanup
    print("\n10. Cleaning up...")
    stop_spark_session(spark)
    
    print("\n" + "=" * 60)
    print("Feature generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Train collaborative filtering recommendation model
"""
import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from pyspark.sql.functions import broadcast

from src.utils.spark_utils import get_spark_session, stop_spark_session
from src.data.loader import YelpDataLoader
from src.data.preprocessing import YelpDataPreprocessor
from src.models.recommender import CollaborativeFilteringRecommender
from configs.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def main():
    """Train recommendation model"""
    print("=" * 60)
    print("Training Collaborative Filtering Recommender")
    print("=" * 60)
    
    # Initialize Spark
    print("\n1. Initializing Spark session...")
    spark = get_spark_session("RecommenderTraining")
    
    # Load data
    print("\n2. Loading datasets...")
    loader = YelpDataLoader(spark, str(RAW_DATA_DIR))
    preprocessor = YelpDataPreprocessor()
    
    # Load Arizona businesses
    arizona_business_path = str(PROCESSED_DATA_DIR / "arizona_businesses.parquet")
    business_df = preprocessor.load_parquet(spark, arizona_business_path)
    # Distinct business_id keys for a broadcast join (avoids driver-side collect + .isin)
    arizona_biz_ids = business_df.select("business_id").distinct()
    print(f"   Arizona businesses: {arizona_biz_ids.count()}")

    # Load reviews and filter for Arizona via broadcast join (small side broadcast)
    print("\n3. Loading and filtering reviews...")
    review_df = loader.load_review_data()
    arizona_reviews = review_df.join(broadcast(arizona_biz_ids), "business_id")
    print(f"   Arizona reviews: {arizona_reviews.count()}")
    
    # Sample for training (use subset for faster training)
    print("\n4. Sampling data for training...")
    sample_fraction = 0.1  # Use 10% of data
    sampled_reviews = arizona_reviews.sample(withReplacement=False, fraction=sample_fraction, seed=42)
    print(f"   Sampled reviews: {sampled_reviews.count()}")
    
    # Prepare data (converts string IDs to integers)
    print("\n5. Preparing data and indexing IDs...")
    recommender = CollaborativeFilteringRecommender(
        rank=10,
        max_iter=10,
        reg_param=0.1
    )
    prepared_data = recommender.prepare_data(sampled_reviews)
    prepared_data.cache()  # Cache for faster access
    
    # Split into train/test
    print("\n6. Splitting into train/test sets...")
    train_df, test_df = prepared_data.randomSplit([0.8, 0.2], seed=42)
    print(f"   Training set: {train_df.count()} reviews")
    print(f"   Test set: {test_df.count()} reviews")
    
    # Train model
    print("\n7. Training model (this may take a few minutes)...")
    recommender.train(train_df)
    
    # Evaluate model
    print("\n8. Evaluating model...")
    metrics = recommender.evaluate(test_df)
    print(f"   RMSE: {metrics['rmse']:.4f}")
    print(f"   MAE: {metrics['mae']:.4f}")
    
    # Generate sample recommendations
    print("\n9. Generating sample recommendations...")
    sample_user_id_int = train_df.select("user_id_int").first()[0]
    recommendations = recommender.recommend_for_user(sample_user_id_int, n=5)
    print(f"   Top 5 recommendations for user ID {sample_user_id_int}:")
    recommendations.show(truncate=False)
    
    # Save model
    print("\n10. Saving model...")
    model_path = str(PROCESSED_DATA_DIR / "recommender_model")
    recommender.save_model(model_path)
    
    # Cleanup
    print("\n11. Cleaning up...")
    stop_spark_session(spark)
    
    print("\n" + "=" * 60)
    print("Recommendation model training complete!")
    print(f"Model Performance - RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()

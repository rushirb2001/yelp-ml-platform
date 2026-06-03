#!/usr/bin/env python3
"""
Train sentiment classification model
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
from src.models.sentiment_classifier import SentimentClassifier
from configs.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def main():
    """Train sentiment classification model"""
    print("=" * 60)
    print("Training Sentiment Classification Model")
    print("=" * 60)
    
    # Initialize Spark
    print("\n1. Initializing Spark session...")
    spark = get_spark_session("SentimentTraining")
    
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
    sample_fraction = 0.05  # Use 5% of data
    sampled_reviews = arizona_reviews.sample(withReplacement=False, fraction=sample_fraction, seed=42)
    print(f"   Sampled reviews: {sampled_reviews.count()}")
    
    # Prepare data
    print("\n5. Preparing data with sentiment labels...")
    classifier = SentimentClassifier(max_iter=10, reg_param=0.01)
    prepared_data = classifier.prepare_data(sampled_reviews)
    
    # Show sentiment distribution
    print("\n   Sentiment distribution:")
    prepared_data.groupBy("sentiment").count().show()
    
    # Cache for faster access
    prepared_data.cache()
    
    # Split into train/test
    print("\n6. Splitting into train/test sets...")
    train_df, test_df = prepared_data.randomSplit([0.8, 0.2], seed=42)
    print(f"   Training set: {train_df.count()} reviews")
    print(f"   Test set: {test_df.count()} reviews")
    
    # Train model
    print("\n7. Training model (this may take a few minutes)...")
    classifier.train(train_df)
    
    # Evaluate model
    print("\n8. Evaluating model...")
    metrics = classifier.evaluate(test_df)
    print(f"   Accuracy:  {metrics['accuracy']:.4f}")
    print(f"   F1 Score:  {metrics['f1']:.4f}")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall:    {metrics['recall']:.4f}")
    
    # Show sample predictions
    print("\n9. Sample predictions:")
    predictions = classifier.predict(test_df.limit(10))
    predictions.select("text", "stars", "sentiment", "prediction").show(10, truncate=50)
    
    # Save model
    print("\n10. Saving model...")
    model_path = str(PROCESSED_DATA_DIR / "sentiment_model")
    classifier.save_model(model_path)
    
    # Cleanup
    print("\n11. Cleaning up...")
    stop_spark_session(spark)
    
    print("\n" + "=" * 60)
    print("Sentiment model training complete!")
    print(f"Model Performance - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Train sentiment model with MLflow tracking
"""
import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.spark_utils import get_spark_session, stop_spark_session
from src.utils.mlflow_utils import MLflowTracker
from src.data.loader import YelpDataLoader
from src.data.preprocessing import YelpDataPreprocessor
from src.models.sentiment_classifier import SentimentClassifier
from configs.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def main():
    """Train sentiment model with MLflow tracking"""
    print("=" * 60)
    print("Training Sentiment Classifier with MLflow Tracking")
    print("=" * 60)
    
    # Initialize MLflow
    print("\n1. Initializing MLflow...")
    mlflow_tracker = MLflowTracker(experiment_name="yelp_sentiment_analysis")
    
    # Start MLflow run
    mlflow_tracker.start_run(run_name="logistic_regression_v1")
    
    # Initialize Spark
    print("\n2. Initializing Spark session...")
    spark = get_spark_session("SentimentTrainingMLflow")
    
    # Load data
    print("\n3. Loading datasets...")
    loader = YelpDataLoader(spark, str(RAW_DATA_DIR))
    preprocessor = YelpDataPreprocessor()
    
    arizona_business_path = str(PROCESSED_DATA_DIR / "arizona_businesses.parquet")
    business_df = preprocessor.load_parquet(spark, arizona_business_path)
    arizona_business_ids = [row[0] for row in business_df.select("business_id").collect()]
    
    review_df = loader.load_review_data()
    arizona_reviews = review_df.filter(review_df.business_id.isin(arizona_business_ids))
    
    print("\n4. Sampling data...")
    sample_fraction = 0.05
    sampled_reviews = arizona_reviews.sample(withReplacement=False, fraction=sample_fraction, seed=42)
    
    # Model parameters
    max_iter = 10
    reg_param = 0.01
    
    # Log parameters to MLflow
    print("\n5. Logging parameters to MLflow...")
    mlflow_tracker.log_params({
        "model_type": "LogisticRegression",
        "max_iter": max_iter,
        "reg_param": reg_param,
        "sample_fraction": sample_fraction,
        "train_split": 0.8,
        "test_split": 0.2,
        "vocab_size": 5000,
        "min_df": 2.0
    })
    
    # Set tags
    mlflow_tracker.set_tags({
        "model_family": "text_classification",
        "dataset": "yelp_arizona",
        "framework": "spark_ml",
        "feature_type": "tfidf"
    })
    
    # Prepare data
    print("\n6. Preparing data...")
    classifier = SentimentClassifier(max_iter=max_iter, reg_param=reg_param)
    prepared_data = classifier.prepare_data(sampled_reviews)
    train_df, test_df = prepared_data.randomSplit([0.8, 0.2], seed=42)
    
    print(f"   Training set: {train_df.count()} reviews")
    print(f"   Test set: {test_df.count()} reviews")
    
    # Train model
    print("\n7. Training model...")
    classifier.train(train_df)
    
    # Evaluate model
    print("\n8. Evaluating model...")
    metrics = classifier.evaluate(test_df)
    
    print(f"   Accuracy:  {metrics['accuracy']:.4f}")
    print(f"   F1 Score:  {metrics['f1']:.4f}")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall:    {metrics['recall']:.4f}")
    
    # Log metrics to MLflow (evaluate() now returns nested per_class/class_distribution
    # dicts in addition to scalars; log only the scalar numeric metrics)
    print("\n9. Logging metrics to MLflow...")
    scalar_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    mlflow_tracker.log_metrics(scalar_metrics)
    
    # Save model
    print("\n10. Saving model...")
    model_path = str(PROCESSED_DATA_DIR / "sentiment_model_mlflow")
    classifier.save_model(model_path)
    
    # Log model summary
    model_summary = f"""
    Sentiment Classification Model Summary
    ======================================
    Model Type: Logistic Regression with TF-IDF
    Max Iterations: {max_iter}
    Regularization: {reg_param}
    
    Performance Metrics:
    - Accuracy: {metrics['accuracy']:.4f}
    - F1 Score: {metrics['f1']:.4f}
    - Precision: {metrics['precision']:.4f}
    - Recall: {metrics['recall']:.4f}
    
    Training Data: {train_df.count()} reviews
    Test Data: {test_df.count()} reviews
    
    Class Labels:
    - 0: Negative (1-2 stars)
    - 1: Neutral (3 stars)
    - 2: Positive (4-5 stars)
    """
    mlflow_tracker.log_text(model_summary, "model_summary.txt")
    
    # End MLflow run
    mlflow_tracker.end_run()
    
    # Cleanup
    print("\n11. Cleaning up...")
    stop_spark_session(spark)
    
    print("\n" + "=" * 60) 
    print("Training complete! Check MLflow UI:")
    print("  Run: mlflow ui")
    print("  Open: http://localhost:5000")
    print("=" * 60)


if __name__ == "__main__":
    main()

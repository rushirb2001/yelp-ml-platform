#!/usr/bin/env python3
"""
Train recommendation model with MLflow tracking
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
from src.models.recommender import CollaborativeFilteringRecommender
from configs.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def main():
    """Train recommendation model with MLflow tracking"""
    print("=" * 60)
    print("Training Recommender with MLflow Tracking")
    print("=" * 60)
    
    # Initialize MLflow
    print("\n1. Initializing MLflow...")
    mlflow_tracker = MLflowTracker(experiment_name="yelp_recommender_system")
    
    # Start MLflow run
    mlflow_tracker.start_run(run_name="als_recommender_v1")
    
    # Initialize Spark
    print("\n2. Initializing Spark session...")
    spark = get_spark_session("RecommenderTrainingMLflow")
    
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
    sample_fraction = 0.1
    sampled_reviews = arizona_reviews.sample(withReplacement=False, fraction=sample_fraction, seed=42)
    
    # Model parameters
    rank = 10
    max_iter = 10
    reg_param = 0.1
    
    # Log parameters to MLflow
    print("\n5. Logging parameters to MLflow...")
    mlflow_tracker.log_params({
        "model_type": "ALS",
        "rank": rank,
        "max_iter": max_iter,
        "reg_param": reg_param,
        "sample_fraction": sample_fraction,
        "train_split": 0.8,
        "test_split": 0.2
    })
    
    # Set tags
    mlflow_tracker.set_tags({
        "model_family": "collaborative_filtering",
        "dataset": "yelp_arizona",
        "framework": "spark_mllib"
    })
    
    # Prepare data
    print("\n6. Preparing data...")
    recommender = CollaborativeFilteringRecommender(
        rank=rank,
        max_iter=max_iter,
        reg_param=reg_param
    )
    prepared_data = recommender.prepare_data(sampled_reviews)
    train_df, test_df = prepared_data.randomSplit([0.8, 0.2], seed=42)
    
    print(f"   Training set: {train_df.count()} reviews")
    print(f"   Test set: {test_df.count()} reviews")
    
    # Train model
    print("\n7. Training model...")
    recommender.train(train_df)
    
    # Evaluate model
    print("\n8. Evaluating model...")
    metrics = recommender.evaluate(test_df)
    
    print(f"   RMSE: {metrics['rmse']:.4f}")
    print(f"   MAE:  {metrics['mae']:.4f}")
    
    # Log metrics to MLflow (evaluate() now returns extra provenance keys such as
    # n_test_total/coverage and nullable prediction stats; log only scalar numerics)
    print("\n9. Logging metrics to MLflow...")
    scalar_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    mlflow_tracker.log_metrics(scalar_metrics)
    
    # Save and log model
    print("\n10. Saving model...")
    model_path = str(PROCESSED_DATA_DIR / "recommender_model_mlflow")
    recommender.save_model(model_path)
    
    # Log model summary
    model_summary = f"""
    Recommendation Model Summary
    ============================
    Model Type: ALS Collaborative Filtering
    Rank: {rank}
    Max Iterations: {max_iter}
    Regularization: {reg_param}
    
    Performance Metrics:
    - RMSE: {metrics['rmse']:.4f}
    - MAE: {metrics['mae']:.4f}
    
    Training Data: {train_df.count()} reviews
    Test Data: {test_df.count()} reviews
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

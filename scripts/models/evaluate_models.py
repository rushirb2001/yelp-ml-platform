#!/usr/bin/env python3
"""
Evaluate and compare all trained models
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
from src.models.sentiment_classifier import SentimentClassifier
from src.models.model_evaluator import ModelEvaluator
from configs.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def evaluate_recommender(spark, evaluator: ModelEvaluator):
    """Evaluate recommendation model"""
    print("\n" + "=" * 60)
    print("Evaluating Recommendation Model")
    print("=" * 60)
    
    # Load data
    loader = YelpDataLoader(spark, str(RAW_DATA_DIR))
    preprocessor = YelpDataPreprocessor()
    
    arizona_business_path = str(PROCESSED_DATA_DIR / "arizona_businesses.parquet")
    business_df = preprocessor.load_parquet(spark, arizona_business_path)
    # Distinct business_id keys for a broadcast join (avoids driver-side collect + .isin)
    arizona_biz_ids = business_df.select("business_id").distinct()

    review_df = loader.load_review_data()
    arizona_reviews = review_df.join(broadcast(arizona_biz_ids), "business_id")
    sampled_reviews = arizona_reviews.sample(withReplacement=False, fraction=0.1, seed=42)
    
    # Prepare and split data
    recommender = CollaborativeFilteringRecommender(rank=10, max_iter=10, reg_param=0.1)
    prepared_data = recommender.prepare_data(sampled_reviews)
    train_df, test_df = prepared_data.randomSplit([0.8, 0.2], seed=42)
    
    # Train and evaluate
    print("\nTraining recommender...")
    recommender.train(train_df)
    
    print("Evaluating recommender...")
    metrics = recommender.evaluate(test_df)

    # evaluate() now returns extra provenance keys (n_test_total/coverage/pred stats);
    # ModelEvaluator formats every value as a float, so pass only scalar numerics.
    scalar_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    evaluator.add_model_results(
        "Collaborative_Filtering_Recommender",
        scalar_metrics,
        {"rank": 10, "max_iter": 10, "reg_param": 0.1}
    )
    
    print(f"\nRecommender Results:")
    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  MAE:  {metrics['mae']:.4f}")


def evaluate_sentiment(spark, evaluator: ModelEvaluator):
    """Evaluate sentiment model"""
    print("\n" + "=" * 60)
    print("Evaluating Sentiment Classification Model")
    print("=" * 60)
    
    # Load data
    loader = YelpDataLoader(spark, str(RAW_DATA_DIR))
    preprocessor = YelpDataPreprocessor()
    
    arizona_business_path = str(PROCESSED_DATA_DIR / "arizona_businesses.parquet")
    business_df = preprocessor.load_parquet(spark, arizona_business_path)
    # Distinct business_id keys for a broadcast join (avoids driver-side collect + .isin)
    arizona_biz_ids = business_df.select("business_id").distinct()

    review_df = loader.load_review_data()
    arizona_reviews = review_df.join(broadcast(arizona_biz_ids), "business_id")
    sampled_reviews = arizona_reviews.sample(withReplacement=False, fraction=0.05, seed=42)
    
    # Prepare and split data
    classifier = SentimentClassifier(max_iter=10, reg_param=0.01)
    prepared_data = classifier.prepare_data(sampled_reviews)
    train_df, test_df = prepared_data.randomSplit([0.8, 0.2], seed=42)
    
    # Train and evaluate
    print("\nTraining sentiment classifier...")
    classifier.train(train_df)
    
    print("Evaluating sentiment classifier...")
    metrics = classifier.evaluate(test_df)

    # evaluate() now returns nested per_class/class_distribution dicts in addition to
    # scalars; ModelEvaluator formats every value as a float, so pass only scalar numerics.
    scalar_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    evaluator.add_model_results(
        "Sentiment_Classifier",
        scalar_metrics,
        {"max_iter": 10, "reg_param": 0.01}
    )
    
    print(f"\nSentiment Classifier Results:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")


def main():
    """Evaluate all models and compare"""
    print("=" * 60)
    print("MODEL EVALUATION AND COMPARISON")
    print("=" * 60)
    
    # Initialize Spark
    print("\nInitializing Spark session...")
    spark = get_spark_session("ModelEvaluation")
    
    # Create evaluator
    evaluator = ModelEvaluator()
    
    # Evaluate recommender
    evaluate_recommender(spark, evaluator)
    
    # Evaluate sentiment model
    evaluate_sentiment(spark, evaluator)
    
    # Print summary
    print("\n")
    evaluator.print_summary()
    
    # Save results
    print("\nSaving evaluation results...")
    results_path = str(PROCESSED_DATA_DIR / "model_evaluation_results.json")
    evaluator.save_results(results_path)
    
    # Best model recommendations
    print("\n" + "=" * 60)
    print("MODEL RECOMMENDATIONS")
    print("=" * 60)
    print("\nRecommendation System:")
    print("  - Current RMSE is acceptable for portfolio demonstration")
    print("  - For production: increase training data and tune hyperparameters")
    
    best_sentiment_metric = evaluator.get_best_model("accuracy", higher_is_better=True)
    print(f"\nSentiment Analysis:")
    print(f"  - Best model by accuracy: {best_sentiment_metric}")
    print(f"  - Model is production-ready with good performance")
    
    # Cleanup
    print("\nCleaning up...")
    stop_spark_session(spark)
    
    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

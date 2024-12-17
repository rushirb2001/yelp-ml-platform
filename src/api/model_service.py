"""
Model service layer for loading and using ML models
"""
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from typing import Dict, List
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.sentiment_classifier import SentimentClassifier
from configs.config import PROCESSED_DATA_DIR


class ModelService:
    """Service for loading and using ML models"""
    
    def __init__(self, spark: SparkSession):
        """
        Initialize model service
        
        Args:
            spark: SparkSession instance
        """
        self.spark = spark
        self.sentiment_model = None
        self.business_data = None
        
    def load_sentiment_model(self):
        """Load sentiment classification model"""
        if self.sentiment_model is None:
            print("Loading sentiment model...")
            model_path = str(PROCESSED_DATA_DIR / "sentiment_model")
            classifier = SentimentClassifier()
            classifier.load_model(self.spark, model_path)
            self.sentiment_model = classifier
            print("Sentiment model loaded!")
    
    def load_business_data(self):
        """Load business data for lookups"""
        if self.business_data is None:
            print("Loading business data...")
            from src.data.preprocessing import YelpDataPreprocessor
            preprocessor = YelpDataPreprocessor()
            business_path = str(PROCESSED_DATA_DIR / "arizona_businesses.parquet")
            self.business_data = preprocessor.load_parquet(self.spark, business_path)
            self.business_data.cache()
            print("Business data loaded!")
    
    def predict_sentiment(self, text: str) -> Dict:
        """
        Predict sentiment for text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with sentiment and confidence
        """
        if self.sentiment_model is None:
            self.load_sentiment_model()
        
        # Create dataframe from text
        data = [(text,)]
        df = self.spark.createDataFrame(data, ["text"])
        
        # Predict
        predictions = self.sentiment_model.predict(df)
        result = predictions.select("prediction", "probability").first()
        
        # Map prediction to label
        sentiment_map = {0: "negative", 1: "neutral", 2: "positive"}
        sentiment = sentiment_map.get(int(result.prediction), "unknown")
        
        # Get confidence (max probability)
        confidence = float(max(result.probability))
        
        return {
            "sentiment": sentiment,
            "confidence": confidence
        }
    
    def get_business_info(self, business_id: str) -> Dict:
        """
        Get business information
        
        Args:
            business_id: Business ID
            
        Returns:
            Dictionary with business info
        """
        if self.business_data is None:
            self.load_business_data()
        
        # Query business
        business = self.business_data.filter(
            self.business_data.business_id == business_id
        ).first()
        
        if business is None:
            return None
        
        return {
            "business_id": business.business_id,
            "name": business.name,
            "city": business.city,
            "state": business.state,
            "stars": float(business.stars),
            "review_count": int(business.review_count),
            "categories": business.categories
        }

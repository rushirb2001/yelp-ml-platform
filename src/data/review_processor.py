"""
Review data processing with NLP features - Optimized with Pandas UDFs
"""
from pyspark.sql import DataFrame
from pyspark.sql.functions import pandas_udf, col
from pyspark.sql.types import StringType, FloatType, IntegerType
import pandas as pd
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.nlp_utils import TextProcessor, SentimentAnalyzer


class ReviewProcessor:
    """Process review data with NLP features using optimized Pandas UDFs"""
    
    def __init__(self):
        """Initialize review processor"""
        self.text_processor = TextProcessor()
        self.sentiment_analyzer = SentimentAnalyzer()
    
    def add_text_features(self, df: DataFrame) -> DataFrame:
        """
        Add text processing features to review dataframe
        
        Args:
            df: Review dataframe with 'text' column
            
        Returns:
            Dataframe with additional text features
        """
        # Filter out null text first
        df = df.filter(col("text").isNotNull())
        
        # Create Pandas UDFs (vectorized, much faster!)
        @pandas_udf(StringType())
        def clean_text_udf(texts: pd.Series) -> pd.Series:
            return texts.apply(lambda x: self.text_processor.clean_text(x) if x else "")
        
        @pandas_udf(IntegerType())
        def word_count_udf(texts: pd.Series) -> pd.Series:
            return texts.apply(lambda x: self.text_processor.get_word_count(x) if x else 0)
        
        # Add cleaned text and word count
        df = df.withColumn("cleaned_text", clean_text_udf(col("text")))
        df = df.withColumn("word_count", word_count_udf(col("text")))
        
        return df
    
    def add_sentiment_features(self, df: DataFrame) -> DataFrame:
        """
        Add sentiment analysis features to review dataframe
        
        Args:
            df: Review dataframe with 'text' column
            
        Returns:
            Dataframe with sentiment features
        """
        # Create Pandas UDFs for sentiment
        @pandas_udf(StringType())
        def sentiment_label_udf(texts: pd.Series) -> pd.Series:
            return texts.apply(
                lambda x: self.sentiment_analyzer.get_sentiment_label(x) if x else "neutral"
            )
        
        @pandas_udf(FloatType())
        def sentiment_score_udf(texts: pd.Series) -> pd.Series:
            def get_score(text):
                if not text:
                    return 0.0
                scores = self.sentiment_analyzer.get_sentiment_scores(text)
                return float(scores['compound'])
            return texts.apply(get_score)
        
        # Add sentiment features
        df = df.withColumn("sentiment_label", sentiment_label_udf(col("text")))
        df = df.withColumn("sentiment_score", sentiment_score_udf(col("text")))
        
        return df
    
    def process_reviews(self, df: DataFrame) -> DataFrame:
        """
        Process reviews with all NLP features
        
        Args:
            df: Review dataframe
            
        Returns:
            Processed dataframe with NLP features
        """
        print("Adding text features...")
        df = self.add_text_features(df)
        
        print("Adding sentiment features...")
        df = self.add_sentiment_features(df)
        
        return df

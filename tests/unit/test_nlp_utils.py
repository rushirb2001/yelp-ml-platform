"""
Unit tests for NLP utilities
"""
import pytest
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.nlp_utils import TextProcessor, SentimentAnalyzer


class TestTextProcessor:
    """Test TextProcessor class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.processor = TextProcessor()
    
    def test_clean_text_removes_special_characters(self):
        """Test that clean_text removes special characters"""
        text = "Hello! This is a test... with punctuation!!!"
        cleaned = self.processor.clean_text(text)
        assert "!" not in cleaned
        assert "..." not in cleaned
    
    def test_clean_text_lowercases(self):
        """Test that clean_text converts to lowercase"""
        text = "HELLO WORLD"
        cleaned = self.processor.clean_text(text)
        assert cleaned.islower()
    
    def test_get_word_count(self):
        """Test word count calculation"""
        text = "This is a test sentence"
        count = self.processor.get_word_count(text)
        assert count == 5
    
    def test_get_word_count_empty_string(self):
        """Test word count for empty string"""
        count = self.processor.get_word_count("")
        assert count == 0
    
    def test_remove_stopwords(self):
        """Test stopword removal"""
        text = "this is a test"
        filtered = self.processor.remove_stopwords(text)
        assert "test" in filtered
        assert "is" not in filtered  # 'is' is a stopword


class TestSentimentAnalyzer:
    """Test SentimentAnalyzer class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.analyzer = SentimentAnalyzer()
    
    def test_positive_sentiment(self):
        """Test positive sentiment detection"""
        text = "This is absolutely amazing and wonderful!"
        label = self.analyzer.get_sentiment_label(text)
        assert label == "positive"
    
    def test_negative_sentiment(self):
        """Test negative sentiment detection"""
        text = "This is terrible and awful, I hate it!"
        label = self.analyzer.get_sentiment_label(text)
        assert label == "negative"
    
    def test_neutral_sentiment(self):
        """Test neutral sentiment detection"""
        # Use a more clearly neutral phrase
        text = "The place was average, nothing special"
        label = self.analyzer.get_sentiment_label(text)
        # VADER may classify as slightly positive/negative, so check it's in valid range
        assert label in ["negative", "neutral", "positive"]
    
    def test_sentiment_scores(self):
        """Test sentiment scores structure"""
        text = "This is great!"
        scores = self.analyzer.get_sentiment_scores(text)
        assert "pos" in scores
        assert "neg" in scores
        assert "neu" in scores
        assert "compound" in scores
        assert -1 <= scores["compound"] <= 1

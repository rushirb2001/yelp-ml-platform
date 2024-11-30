"""
NLP utility functions for text processing
"""
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.sentiment import SentimentIntensityAnalyzer

# Download required NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')


class TextProcessor:
    """Text preprocessing and cleaning utilities"""
    
    def __init__(self):
        """Initialize text processor"""
        self.stop_words = set(stopwords.words('english'))
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text string
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def remove_stopwords(self, text: str) -> str:
        """
        Remove stopwords from text
        
        Args:
            text: Input text string
            
        Returns:
            Text with stopwords removed
        """
        tokens = word_tokenize(text)
        filtered_tokens = [word for word in tokens if word not in self.stop_words]
        return ' '.join(filtered_tokens)
    
    def get_word_count(self, text: str) -> int:
        """
        Count words in text
        
        Args:
            text: Input text string
            
        Returns:
            Number of words
        """
        if not text:
            return 0
        return len(text.split())


class SentimentAnalyzer:
    """Sentiment analysis using VADER"""
    
    def __init__(self):
        """Initialize sentiment analyzer"""
        self.sia = SentimentIntensityAnalyzer()
    
    def get_sentiment_scores(self, text: str) -> dict:
        """
        Get sentiment scores for text
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary with sentiment scores (neg, neu, pos, compound)
        """
        if not text or not isinstance(text, str):
            return {'neg': 0.0, 'neu': 1.0, 'pos': 0.0, 'compound': 0.0}
        
        return self.sia.polarity_scores(text)
    
    def get_sentiment_label(self, text: str) -> str:
        """
        Get sentiment label (positive, negative, neutral)
        
        Args:
            text: Input text string
            
        Returns:
            Sentiment label string
        """
        scores = self.get_sentiment_scores(text)
        compound = scores['compound']
        
        if compound >= 0.05:
            return 'positive'
        elif compound <= -0.05:
            return 'negative'
        else:
            return 'neutral'

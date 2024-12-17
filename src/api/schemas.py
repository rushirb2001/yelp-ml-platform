"""
Pydantic models for API request and response validation
"""
from pydantic import BaseModel, Field
from typing import List, Optional


# Health check
class HealthResponse(BaseModel):
    status: str
    message: str


# Sentiment prediction
class SentimentRequest(BaseModel):
    text: str = Field(..., description="Review text to analyze", min_length=1)
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "The food was amazing and the service was excellent!"
            }
        }


class SentimentResponse(BaseModel):
    text: str
    sentiment: str = Field(..., description="Predicted sentiment: positive, neutral, or negative")
    confidence: float = Field(..., description="Confidence score between 0 and 1")
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "The food was amazing and the service was excellent!",
                "sentiment": "positive",
                "confidence": 0.95
            }
        }


# Recommendation
class RecommendationRequest(BaseModel):
    user_id: str = Field(..., description="User ID to get recommendations for")
    n: int = Field(default=5, ge=1, le=20, description="Number of recommendations")
    
    class Config:
        json_schema_extra = {
            "example": {
                "user_id": "abc123",
                "n": 5
            }
        }


class BusinessRecommendation(BaseModel):
    business_id: str
    predicted_rating: float


class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: List[BusinessRecommendation]
    
    class Config:
        json_schema_extra = {
            "example": {
                "user_id": "abc123",
                "recommendations": [
                    {"business_id": "xyz789", "predicted_rating": 4.8},
                    {"business_id": "def456", "predicted_rating": 4.6}
                ]
            }
        }


# Business info
class BusinessInfoRequest(BaseModel):
    business_id: str = Field(..., description="Business ID to get info for")


class BusinessInfoResponse(BaseModel):
    business_id: str
    name: str
    city: str
    state: str
    stars: float
    review_count: int
    categories: Optional[str]
    
    class Config:
        json_schema_extra = {
            "example": {
                "business_id": "xyz789",
                "name": "Best Restaurant",
                "city": "Phoenix",
                "state": "AZ",
                "stars": 4.5,
                "review_count": 250,
                "categories": "Restaurants, Italian, Pizza"
            }
        }


# Error response
class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None

"""
FastAPI application for Yelp ML Platform
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.api.schemas import (
    HealthResponse,
    SentimentRequest,
    SentimentResponse,
    BusinessInfoRequest,
    BusinessInfoResponse,
    ErrorResponse
)
from src.api.model_service import ModelService
from src.utils.spark_utils import get_spark_session


# Global model service
model_service = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    global model_service
    print("Starting up Yelp ML Platform API...")
    
    # Initialize Spark
    spark = get_spark_session("YelpMLPlatformAPI")
    
    # Initialize model service
    model_service = ModelService(spark)
    
    # Preload models
    model_service.load_sentiment_model()
    model_service.load_business_data()
    
    print("API ready!")
    
    yield
    
    # Shutdown
    print("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Yelp ML Platform API",
    description="REST API for Yelp business recommendations and sentiment analysis",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return {
        "status": "healthy",
        "message": "Yelp ML Platform API is running"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "message": "All systems operational"
    }


@app.post("/predict/sentiment", response_model=SentimentResponse)
async def predict_sentiment(request: SentimentRequest):
    """
    Predict sentiment for review text
    
    - **text**: Review text to analyze
    
    Returns sentiment (positive/neutral/negative) and confidence score
    """
    try:
        result = model_service.predict_sentiment(request.text)
        
        return SentimentResponse(
            text=request.text,
            sentiment=result["sentiment"],
            confidence=result["confidence"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/business/info", response_model=BusinessInfoResponse)
async def get_business_info(request: BusinessInfoRequest):
    """
    Get business information
    
    - **business_id**: Business ID to look up
    
    Returns business details including name, location, rating, and categories
    """
    try:
        business = model_service.get_business_info(request.business_id)
        
        if business is None:
            raise HTTPException(status_code=404, detail="Business not found")
        
        return BusinessInfoResponse(**business)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lookup failed: {str(e)}")


@app.get("/models/info")
async def models_info():
    """Get information about loaded models"""
    return {
        "models": {
            "sentiment_classifier": {
                "type": "Logistic Regression with TF-IDF",
                "status": "loaded" if model_service.sentiment_model else "not loaded",
                "classes": ["negative", "neutral", "positive"]
            }
        },
        "data": {
            "businesses": {
                "status": "loaded" if model_service.business_data else "not loaded",
                "region": "Arizona"
            }
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

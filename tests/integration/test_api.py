"""
Integration tests for FastAPI endpoints
"""
import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import app without lifespan for testing
from fastapi import FastAPI
from src.api.schemas import HealthResponse


# Create a simple test app without Spark dependency
@pytest.fixture
def test_app():
    """Create test FastAPI app"""
    app = FastAPI(title="Test API")
    
    @app.get("/", response_model=HealthResponse)
    async def root():
        return {"status": "healthy", "message": "Test API is running"}
    
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        return {"status": "healthy", "message": "All systems operational"}
    
    return app


@pytest.fixture
def client(test_app):
    """Create test client"""
    return TestClient(test_app)


@pytest.mark.integration
class TestAPIEndpoints:
    """Test API endpoints"""
    
    def test_root_endpoint(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
    
    def test_health_check(self, client):
        """Test health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"


@pytest.mark.integration
@pytest.mark.api
class TestSchemaValidation:
    """Test Pydantic schema validation"""
    
    def test_sentiment_request_valid(self):
        """Test SentimentRequest with valid data"""
        from src.api.schemas import SentimentRequest
        
        request = SentimentRequest(text="This is a test")
        assert request.text == "This is a test"
    
    def test_sentiment_request_empty_text(self):
        """Test SentimentRequest with empty text"""
        from src.api.schemas import SentimentRequest
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            SentimentRequest(text="")
    
    def test_sentiment_response_structure(self):
        """Test SentimentResponse structure"""
        from src.api.schemas import SentimentResponse
        
        response = SentimentResponse(
            text="Test text",
            sentiment="positive",
            confidence=0.95
        )
        assert response.text == "Test text"
        assert response.sentiment == "positive"
        assert response.confidence == 0.95
    
    def test_business_info_response_structure(self):
        """Test BusinessInfoResponse structure"""
        from src.api.schemas import BusinessInfoResponse
        
        response = BusinessInfoResponse(
            business_id="123",
            name="Test Restaurant",
            city="Phoenix",
            state="AZ",
            stars=4.5,
            review_count=100,
            categories="Restaurants"
        )
        assert response.business_id == "123"
        assert response.stars == 4.5

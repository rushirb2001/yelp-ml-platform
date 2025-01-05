# API Documentation

## Base URL

Local: `http://localhost:8000`

Docker: `http://localhost:8000`

## Interactive Documentation

OpenAPI/Swagger UI: `http://localhost:8000/docs`

ReDoc: `http://localhost:8000/redoc`

## Endpoints

### Health Check

**GET** `/health`

Check API status.

**Response:**
```json
{
  "status": "healthy",
  "message": "All systems operational"
}
```

### Sentiment Prediction

**POST** `/predict/sentiment`

Analyze sentiment of review text.

**Request Body:**
```json
{
  "text": "The food was amazing and the service was excellent!"
}
```

**Response:**
```json
{
  "text": "The food was amazing and the service was excellent!",
  "sentiment": "positive",
  "confidence": 0.95
}
```

**Sentiment Classes:**
- `positive`: 4-5 stars
- `neutral`: 3 stars
- `negative`: 1-2 stars

### Business Information

**POST** `/business/info`

Get detailed business information.

**Request Body:**
```json
{
  "business_id": "abc123xyz"
}
```

**Response:**
```json
{
  "business_id": "abc123xyz",
  "name": "Best Restaurant",
  "city": "Phoenix",
  "state": "AZ",
  "stars": 4.5,
  "review_count": 250,
  "categories": "Restaurants, Italian, Pizza"
}
```

### Models Information

**GET** `/models/info`

Get information about loaded models.

**Response:**
```json
{
  "models": {
    "sentiment_classifier": {
      "type": "Logistic Regression with TF-IDF",
      "status": "loaded",
      "classes": ["negative", "neutral", "positive"]
    }
  },
  "data": {
    "businesses": {
      "status": "loaded",
      "region": "Arizona"
    }
  }
}
```

## Error Responses

All endpoints return standard error responses:
```json
{
  "error": "Error description",
  "detail": "Additional error details"
}
```

**Common Status Codes:**
- 200: Success
- 400: Bad Request
- 404: Not Found
- 422: Validation Error
- 500: Internal Server Error

## Rate Limiting

Currently no rate limiting is implemented. For production deployment, consider adding rate limiting middleware.

## Authentication

No authentication is currently required. For production deployment, implement OAuth2 or API key authentication.

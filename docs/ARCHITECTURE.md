# Architecture Documentation

## System Overview

The Yelp ML Platform is designed as a modular, scalable system with clear separation of concerns across data processing, model training, and API serving layers.

## Component Architecture

### Data Layer
- **Raw Data Storage**: JSON files from Yelp dataset
- **Processed Data**: Parquet format for efficient querying
- **Feature Store**: Engineered features for ML models

### Processing Layer
- **ETL Pipelines**: PySpark-based data transformation
- **Feature Engineering**: User and business feature generation
- **Data Quality**: Validation and cleaning processes

### Model Layer
- **Recommendation System**: Collaborative filtering with ALS
- **Sentiment Analysis**: NLP-based classification
- **Model Registry**: MLflow tracking and versioning

### API Layer
- **REST API**: FastAPI application
- **Model Service**: Inference pipeline
- **Request Validation**: Pydantic schemas

### Infrastructure Layer
- **Containerization**: Docker multi-service setup
- **CI/CD**: GitHub Actions automation
- **Testing**: Pytest framework with 24 tests

## Data Flow

1. Raw JSON data ingestion
2. PySpark ETL transformation
3. Feature engineering pipeline
4. Model training and evaluation
5. Model deployment to API
6. API request handling and inference
7. Response formatting and delivery

## Technology Decisions

### Why PySpark?
- Handle large-scale data (millions of reviews)
- Distributed processing capabilities
- Native ML library integration

### Why FastAPI?
- Automatic OpenAPI documentation
- Type validation with Pydantic
- High performance async support

### Why MLflow?
- Experiment tracking
- Model versioning
- Parameter and metric logging

## Scalability Considerations

- Spark can scale horizontally for data processing
- API can be deployed as multiple replicas
- Docker enables consistent deployment across environments
- Stateless design allows for easy scaling

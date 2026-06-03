# Yelp ML Platform

A production-ready machine learning platform for business recommendations and sentiment analysis using the Yelp dataset. Built with PySpark, FastAPI, and modern MLOps practices.

[![Tests](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/test.yml/badge.svg)](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/test.yml)
[![Lint](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/lint.yml/badge.svg)](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/lint.yml)
[![Docker Build](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/docker.yml/badge.svg)](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/docker.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)

---

## Overview

This project demonstrates end-to-end ML engineering capabilities including data processing, model training, API development, containerization, and CI/CD automation. The platform processes millions of Yelp reviews to provide business recommendations and sentiment analysis through a REST API.

---

## Key Features

**Machine Learning Models**
- Collaborative filtering recommendation system using ALS (Alternating Least Squares)
- Multi-class sentiment classification with TF-IDF and Logistic Regression
- MLflow experiment tracking and model versioning

**Data Engineering**
- Large-scale data processing with Apache Spark
- ETL pipelines for JSON to Parquet transformation
- Feature engineering for user and business analytics

**API & Services**
- RESTful API built with FastAPI
- Auto-generated OpenAPI documentation
- Docker containerization with multi-service orchestration

**MLOps & DevOps**
- CI/CD pipeline with GitHub Actions
- Automated testing (24 unit and integration tests)
- Code quality checks with Black, isort, and Flake8
- Docker image building and deployment automation

---

## Project Structure
```
yelp-ml-platform/
├── src/                    # Source code
│   ├── api/               # FastAPI application
│   ├── data/              # Data loading and preprocessing
│   ├── features/          # Feature engineering
│   ├── models/            # ML models
│   └── utils/             # Utility functions
├── tests/                 # Test suite
├── scripts/               # Execution scripts
├── configs/               # Configuration files
├── data/                  # Data storage
├── notebooks/             # Jupyter notebooks
└── .github/workflows/     # CI/CD workflows
```

For detailed project structure, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

---

## Quick Start

### Prerequisites

- Python 3.11
- Java 21 (for PySpark)
- Docker and Docker Compose (optional)

### Installation

1. Clone the repository
```bash
git clone https://github.com/rushirb2001/yelp-ml-platform.git
cd yelp-ml-platform
```

2. Set up environment
```bash
conda env create -f environment.yml
conda activate yelp-ml-platform
```

3. Download Yelp dataset
```bash
# Download from https://www.yelp.com/dataset
# Place JSON files in data/raw/
```

4. Run data processing pipeline
```bash
./scripts/run_pipeline.sh
```

For detailed setup instructions, see [docs/SETUP.md](docs/SETUP.md)

---

## Usage

### Running the API

**Local development:**
```bash
./scripts/run_api.sh
```

**Using Docker:**
```bash
./scripts/docker_run.sh
```

API will be available at `http://localhost:8000`

Interactive documentation: `http://localhost:8000/docs`

### API Examples

**Sentiment Analysis:**
```bash
curl -X POST "http://localhost:8000/predict/sentiment" \
  -H "Content-Type: application/json" \
  -d '{"text": "The food was amazing and the service was excellent!"}'
```

**Business Information:**
```bash
curl -X POST "http://localhost:8000/business/info" \
  -H "Content-Type: application/json" \
  -d '{"business_id": "your-business-id"}'
```

For complete API documentation, see [docs/API.md](docs/API.md)

## Model Performance

Measured end-to-end on the full Yelp Open Dataset (6,990,280 reviews). Full methodology,
held-out split sizes, resource config, and reproduce commands are in [RESULTS.md](RESULTS.md).

**Recommendation System (ALS, 4.39 M interactions / 287 K users / 148 K items, 5-core)**
- RMSE: **1.17** (bias-augmented matrix factorization; 1.33 tuned plain ALS) at 99.8% test coverage
- Top-N ranking (implicit ALS): **Recall@10 5.5% — 6.2× a most-popular baseline**; NDCG@10 3.7%, MAP@10 2.2%

**Sentiment Classifier (TF-IDF + Logistic Regression, 1.4 M labeled reviews, 3-class)**
- Accuracy: **86.3%** (vs 67.0% majority-class baseline); macro-F1: 0.70
- Class-weighted variant: macro-F1 **0.73**, neutral-class recall raised 0.24 → 0.65

**Serving** — numpy-exported inference path (100% prediction parity vs the Spark model):
- p99 **0.11 ms**, 34,000+ predictions/sec (in-process Spark path is ~290 ms/request)

For detailed model evaluation, see [docs/MODELS.md](docs/MODELS.md) and [RESULTS.md](RESULTS.md)

---

## Development

### Running Tests
```bash
# All tests
./scripts/run_tests.sh all

# Unit tests only
./scripts/run_tests.sh unit

# Integration tests only
./scripts/run_tests.sh integration

# With coverage report
./scripts/run_tests.sh coverage
```

### Code Quality
```bash
# Format code
black src/ tests/
isort src/ tests/

# Lint code
flake8 src/ tests/
```

### MLflow Tracking
```bash
# Start MLflow UI
mlflow ui --port 5001

# View experiments at http://localhost:5001
```

---

## Deployment

### Docker Deployment

Build and run with Docker Compose:
```bash
./scripts/docker_build.sh
./scripts/docker_run.sh
```

For detailed deployment instructions, see [docs/DOCKER.md](docs/DOCKER.md)

### CI/CD

The project includes automated workflows for:
- Running tests on every push
- Code quality checks
- Docker image building

All workflows are defined in `.github/workflows/`

---

## Technical Stack

**Core Technologies:**
- Python 3.11
- Apache Spark 3.5.0
- FastAPI 0.104.1
- MLflow 2.9.2

**Machine Learning:**
- PySpark ML (ALS, Logistic Regression)
- NLTK (NLP processing)
- Scikit-learn compatible APIs

**Infrastructure:**
- Docker & Docker Compose
- GitHub Actions
- Pytest

**Data Processing:**
- Pandas 2.1.0
- NumPy 1.26.0

---

## Project Timeline

This project was developed over 16 weeks (November 2024 - March 2025) following a structured development plan with distinct phases for data engineering, ML model development, API creation, testing, and deployment automation.

---

## License

This project is licensed under a **Custom Research and Educational License**. 

**Key Points:**
- View and study the code freely
- Use for educational purposes
- Reference in academic papers
- Copying/forking requires written permission
- Commercial use requires written permission
  - Modification and redistribution require written permission

**To request permission:** Contact rushirbhavsar@gmail.com

See the [LICENSE](LICENSE) file for complete terms.

---

## Acknowledgments

- Yelp for providing the open dataset
- Apache Spark and PySpark communities
- FastAPI and Uvicorn teams
- MLflow for experiment tracking capabilities
- Open-source contributors and maintainers

---

## References

1. Koren, Y., Bell, R., & Volinsky, C. (2009). "Matrix Factorization Techniques for Recommender Systems." *Computer*, 42(8), 30-37.

2. Zaharia, M., et al. (2016). "Apache Spark: A Unified Engine for Big Data Processing." *Communications of the ACM*, 59(11), 56-65.

3. Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). "Applied Logistic Regression." *Wiley Series in Probability and Statistics*.

4. Yelp Dataset. (2024). "Yelp Open Dataset." Retrieved from https://www.yelp.com/dataset

---

## Support

For questions, issues, or suggestions:

- Email: rushirbhavsar@gmail.com
- Issues: [GitHub Issues](https://github.com/rushirb2001/yelp-ml-platform/issues)
- Discussions: [GitHub Discussions](https://github.com/rushirb2001/yelp-ml-platform/discussions)

---

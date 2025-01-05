# Setup Guide

## System Requirements

- Python 3.11 or higher
- Java 21 (for PySpark)
- 8GB RAM minimum (16GB recommended)
- 50GB free disk space
- macOS, Linux, or Windows with WSL2

## Installation Steps

### 1. Clone Repository
```bash
git clone https://github.com/rushirb2001/yelp-ml-platform.git
cd yelp-ml-platform
```

### 2. Environment Setup

**Option A: Conda (Recommended)**
```bash
conda env create -f environment.yml
conda activate yelp-ml-platform
```

**Option B: pip + venv**
```bash
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Java Installation

**macOS:**
```bash
brew install openjdk@21
```

**Linux:**
```bash
sudo apt-get install openjdk-21-jre-headless
```

**Windows:**
Download from [OpenJDK](https://jdk.java.net/21/)

### 4. Download Yelp Dataset

1. Visit https://www.yelp.com/dataset
2. Download the dataset (requires academic email or application)
3. Extract JSON files to `data/raw/`

Expected files:
- yelp_academic_dataset_business.json
- yelp_academic_dataset_review.json
- yelp_academic_dataset_user.json
- yelp_academic_dataset_checkin.json
- yelp_academic_dataset_tip.json

### 5. Run Data Pipeline
```bash
# Process Arizona business data
python scripts/data_processing/process_arizona_data.py

# Process restaurants
python scripts/data_processing/process_restaurants.py

# Process reviews with NLP
python scripts/data_processing/process_reviews.py

# Generate features
python scripts/data_processing/generate_features.py
```

Or run all at once:
```bash
./scripts/run_pipeline.sh
```

### 6. Train Models
```bash
# Train recommendation model
python scripts/models/train_recommender_mlflow.py

# Train sentiment model
python scripts/models/train_sentiment_mlflow.py
```

### 7. Verify Installation
```bash
# Run tests
./scripts/run_tests.sh all

# Start API
./scripts/run_api.sh
```

## Troubleshooting

### Python Version Mismatch (PySpark)
If you see version mismatch errors:
```bash
export PYSPARK_PYTHON=$(which python)
export PYSPARK_DRIVER_PYTHON=$(which python)
```

### Java Not Found
Verify Java installation:
```bash
java -version
echo $JAVA_HOME
```

### Out of Memory Errors
Increase Spark memory in `src/utils/spark_utils.py`:
```python
.config("spark.driver.memory", "8g")
.config("spark.executor.memory", "8g")
```

### Port Already in Use
Change API port in `scripts/run_api.sh` or use Docker.

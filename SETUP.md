# Development Environment Setup

## Prerequisites
- Python 3.11+
- Conda or virtualenv
- Java 8 or 11 (for PySpark)

## Setup with Conda (Recommended)
```bash
# Create environment
conda env create -f environment.yml

# Activate environment
conda activate yelp-ml-platform

# Verify installation
python -c "import pyspark; print(pyspark.__version__)"
```

## Setup with pip
```bash
# Create virtual environment
python -m venv venv

# Activate environment
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Verify Setup
```bash
# Test PySpark
python -c "from pyspark.sql import SparkSession; spark = SparkSession.builder.getOrCreate(); print('PySpark OK')"

# Test imports
python -c "import pandas, numpy, nltk, matplotlib; print('All packages OK')"
```

## Download NLTK Data
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('vader_lexicon')"
```

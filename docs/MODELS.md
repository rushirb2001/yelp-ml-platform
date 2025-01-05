# Model Documentation

## Recommendation System

### Algorithm
Collaborative Filtering using Alternating Least Squares (ALS)

### Architecture
- Matrix factorization approach
- Implicit feedback modeling
- Handles cold start with drop strategy

### Hyperparameters
- Rank: 10 (latent factors)
- Max Iterations: 10
- Regularization: 0.1

### Performance Metrics
- RMSE: 3.32
- MAE: 2.79

### Interpretation
The model predicts ratings on a 1-5 scale. Current performance is acceptable for portfolio demonstration but could be improved with:
- Larger training dataset (currently using 10% sample)
- Hyperparameter tuning
- Hybrid approach (content + collaborative)

### Training
```bash
python scripts/models/train_recommender_mlflow.py
```

### Model Artifacts
- Location: `data/processed/recommender_model_mlflow/`
- Format: Spark ML Pipeline
- Size: ~50MB

## Sentiment Classifier

### Algorithm
Logistic Regression with TF-IDF features

### Architecture
1. Tokenization
2. Stop word removal
3. Count Vectorization (vocab size: 5000)
4. TF-IDF transformation
5. Logistic Regression classification

### Classes
- Negative (0): 1-2 stars
- Neutral (1): 3 stars
- Positive (2): 4-5 stars

### Hyperparameters
- Max Iterations: 10
- Regularization: 0.01
- Vocab Size: 5000
- Min Document Frequency: 2

### Performance Metrics
- Accuracy: 82.9%
- F1 Score: 82.3%
- Precision: 81.9%
- Recall: 82.9%

### Interpretation
The model shows strong performance across all metrics, indicating balanced classification. The high accuracy suggests the model generalizes well to unseen reviews.

### Training
```bash
python scripts/models/train_sentiment_mlflow.py
```

### Model Artifacts
- Location: `data/processed/sentiment_model_mlflow/`
- Format: Spark ML Pipeline
- Size: ~30MB

## Feature Engineering

### User Features
- Total reviews
- Average rating given
- Social engagement metrics
- Days since joining
- Elite status

### Business Features
- Average rating
- Review count
- Rating distribution by star level
- Category count
- Popularity indicators

## Model Evaluation

View detailed evaluation:
```bash
python scripts/models/evaluate_models.py
```

Results saved to: `data/processed/model_evaluation_results.json`

## MLflow Tracking

All experiments are tracked in MLflow:
```bash
mlflow ui --port 5001
```

View at: `http://localhost:5001`

## Future Improvements

1. **Recommendation System**
   - Train on full dataset
   - Grid search hyperparameter tuning
   - Add content-based features
   - Implement ensemble methods

2. **Sentiment Classifier**
   - Experiment with deep learning (BERT, RoBERTa)
   - Add aspect-based sentiment analysis
   - Fine-tune on domain-specific data

3. **General**
   - A/B testing framework
   - Online learning capabilities
   - Model monitoring and drift detection

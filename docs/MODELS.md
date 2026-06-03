# Model Documentation

## Recommendation System

### Algorithm
Collaborative Filtering using Alternating Least Squares (ALS)

### Architecture
- Matrix factorization (ALS): explicit feedback for rating prediction
- Implicit-feedback variant for top-N ranking
- Bias-augmented model (global mean + user bias + item bias + ALS residual, clamped to [1,5]) for best RMSE
- Handles cold start with drop strategy

### Dataset
Full Yelp Open Dataset (6,990,280 reviews), **5-core filtered** to 4,392,169 interactions /
287,116 users / 148,523 items. Random 80/20 split, seed 42 (train 3,514,044 / test 878,125).

### Hyperparameters
- Explicit ALS (RMSE): rank 10 baseline; **tuned rank 50, regParam 0.1** (selected by validation RMSE)
- Implicit ALS (ranking): rank 32, regParam 0.05, alpha 10
- Max Iterations: 10

### Performance Metrics
Rating prediction (test n=878,125, coverage 99.8%):
- **RMSE: 1.17** (bias-augmented MF); 1.33 tuned plain ALS; 1.44 baseline ALS
- MAE: 0.93 (bias-augmented MF)

Top-N ranking (implicit ALS; 50,000 held-out users; relevant = held-out ≥4★; seen items excluded):
- **Recall@10: 0.055 — 6.2× a most-popular baseline** (0.009)
- NDCG@10: 0.037 · MAP@10: 0.022 · Precision@10: 0.014 · Recall@20: 0.086

### Interpretation
On a 1–5 scale the bias-augmented model reaches RMSE 1.17. Notably, plain latent-factor ALS (1.44)
barely beats predicting the constant global mean (1.34) — **user/item bias terms carry most of the
rating signal on Yelp**, and adding factors to the de-biased residual slightly overfits. For
recommendation *quality*, the implicit-feedback model is the right tool: it beats a popularity
baseline 6.2× on recall@10. (The previously documented RMSE 3.32 came from a 10% Arizona-only
sub-sample and is superseded; see [RESULTS.md](../RESULTS.md) for full provenance.)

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

### Dataset
20% sample = **1,397,219 labeled reviews**; test 280,421. Class distribution: positive 67.0% /
negative 23.1% / neutral 9.9% (heavily imbalanced).

### Performance Metrics
Held-out test (n=280,421), vs a majority-class baseline (accuracy 67.0%, macro-F1 0.27):
- **Accuracy: 86.3%**  ·  **Macro-F1: 0.70**  ·  Weighted-F1: 0.85
- Per-class F1: positive 0.93 · negative 0.83 · **neutral 0.33**
- Class-weighted variant: **macro-F1 0.73**, neutral recall raised 0.24 → 0.65 (accuracy 82.4%)

### Serving
- In-process Spark path: ~290 ms/request (p99 339 ms), ~6 req/s sustained
- Exported NumPy path: **p99 0.11 ms, 34,000+ predictions/sec, 100% prediction parity**

### Interpretation
Accuracy (86.3%) beats the majority-class baseline by ~19 points, but **macro-F1 (0.70) is the honest
headline** given the 67% positive skew: the model is strong on positive/negative and weak on the
minority neutral class (F1 0.33). Class weighting trades 4 points of accuracy to **triple neutral
recall (0.24 → 0.65)** and lift macro-F1 to 0.73. The previously documented 82.9% accuracy came from a
5% sub-sample and is superseded; see [RESULTS.md](../RESULTS.md).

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

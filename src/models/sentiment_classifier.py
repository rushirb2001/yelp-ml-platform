"""
Sentiment classification model using Logistic Regression and NLP features
"""
from pyspark.sql import DataFrame
from pyspark.ml.feature import Tokenizer, StopWordsRemover, CountVectorizer, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql.functions import col, when


class SentimentClassifier:
    """Sentiment classification using Spark ML"""
    
    def __init__(self, max_iter=10, reg_param=0.01):
        """
        Initialize sentiment classifier
        
        Args:
            max_iter: Maximum iterations for logistic regression
            reg_param: Regularization parameter
        """
        self.max_iter = max_iter
        self.reg_param = reg_param
        self.model = None
        self.pipeline = None
        
    def prepare_data(self, review_df: DataFrame) -> DataFrame:
        """
        Prepare review data for sentiment classification
        
        Args:
            review_df: Review dataframe with text and stars
            
        Returns:
            Prepared dataframe with sentiment labels
        """
        # Create sentiment labels from star ratings
        # 1-2 stars = negative (0), 3 stars = neutral (1), 4-5 stars = positive (2)
        prepared_df = review_df.withColumn(
            "sentiment",
            when(col("stars") <= 2, 0)
            .when(col("stars") == 3, 1)
            .otherwise(2)
        ).select("text", "sentiment", "stars")
        
        # Filter out null text
        prepared_df = prepared_df.filter(col("text").isNotNull())
        
        return prepared_df
    
    def build_pipeline(self) -> Pipeline:
        """
        Build ML pipeline for text processing and classification
        
        Returns:
            Spark ML Pipeline
        """
        # Tokenization
        tokenizer = Tokenizer(inputCol="text", outputCol="words")
        
        # Remove stop words
        remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
        
        # Count vectorizer (bag of words)
        cv = CountVectorizer(
            inputCol="filtered_words", 
            outputCol="raw_features",
            vocabSize=5000,  # Limit vocabulary size
            minDF=2.0  # Minimum document frequency
        )
        
        # TF-IDF
        idf = IDF(inputCol="raw_features", outputCol="features")
        
        # Logistic Regression
        lr = LogisticRegression(
            maxIter=self.max_iter,
            regParam=self.reg_param,
            elasticNetParam=0.0,
            labelCol="sentiment",
            featuresCol="features"
        )
        
        # Create pipeline
        pipeline = Pipeline(stages=[tokenizer, remover, cv, idf, lr])
        
        return pipeline
    
    def train(self, train_df: DataFrame):
        """
        Train the sentiment classification model
        
        Args:
            train_df: Training dataframe
        """
        print(f"Training sentiment classifier with maxIter={self.max_iter}, regParam={self.reg_param}")
        
        # Build pipeline
        self.pipeline = self.build_pipeline()
        
        # Train model
        self.model = self.pipeline.fit(train_df)
        print("Model training complete!")
        
    def evaluate(self, test_df: DataFrame) -> dict:
        """
        Evaluate model on test data
        
        Args:
            test_df: Test dataframe
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Make predictions
        predictions = self.model.transform(test_df)
        
        # Calculate accuracy
        evaluator_accuracy = MulticlassClassificationEvaluator(
            labelCol="sentiment",
            predictionCol="prediction",
            metricName="accuracy"
        )
        accuracy = evaluator_accuracy.evaluate(predictions)
        
        # Calculate F1 score
        evaluator_f1 = MulticlassClassificationEvaluator(
            labelCol="sentiment",
            predictionCol="prediction",
            metricName="f1"
        )
        f1 = evaluator_f1.evaluate(predictions)
        
        # Calculate precision
        evaluator_precision = MulticlassClassificationEvaluator(
            labelCol="sentiment",
            predictionCol="prediction",
            metricName="weightedPrecision"
        )
        precision = evaluator_precision.evaluate(predictions)
        
        # Calculate recall
        evaluator_recall = MulticlassClassificationEvaluator(
            labelCol="sentiment",
            predictionCol="prediction",
            metricName="weightedRecall"
        )
        recall = evaluator_recall.evaluate(predictions)
        
        metrics = {
            "accuracy": accuracy,
            "f1": f1,
            "precision": precision,
            "recall": recall
        }
        
        return metrics
    
    def predict(self, text_df: DataFrame) -> DataFrame:
        """
        Predict sentiment for new text
        
        Args:
            text_df: Dataframe with text column
            
        Returns:
            Dataframe with predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        return self.model.transform(text_df)
    
    def save_model(self, path: str):
        """
        Save trained model
        
        Args:
            path: Path to save model
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        self.model.write().overwrite().save(path)
        print(f"Model saved to: {path}")
    
    def load_model(self, spark, path: str):
        """
        Load trained model
        
        Args:
            spark: SparkSession
            path: Path to load model from
        """
        from pyspark.ml import PipelineModel
        self.model = PipelineModel.load(path)
        print(f"Model loaded from: {path}")

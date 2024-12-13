"""
MLflow utilities for experiment tracking and model registry
"""
import mlflow
import mlflow.spark
from typing import Dict, Any
from pathlib import Path


class MLflowTracker:
    """MLflow experiment tracking utilities"""
    
    def __init__(self, experiment_name: str, tracking_uri: str = None):
        """
        Initialize MLflow tracker
        
        Args:
            experiment_name: Name of the MLflow experiment
            tracking_uri: MLflow tracking server URI (default: local)
        """
        self.experiment_name = experiment_name
        
        # Set tracking URI (default to local directory)
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        else:
            mlflow.set_tracking_uri("file:./mlruns")
        
        # Set or create experiment
        mlflow.set_experiment(experiment_name)
        
    def start_run(self, run_name: str = None):
        """
        Start a new MLflow run
        
        Args:
            run_name: Optional name for the run
        """
        mlflow.start_run(run_name=run_name)
        
    def end_run(self):
        """End the current MLflow run"""
        mlflow.end_run()
        
    def log_params(self, params: Dict[str, Any]):
        """
        Log parameters to MLflow
        
        Args:
            params: Dictionary of parameters
        """
        mlflow.log_params(params)
        
    def log_metrics(self, metrics: Dict[str, float]):
        """
        Log metrics to MLflow
        
        Args:
            metrics: Dictionary of metrics
        """
        mlflow.log_metrics(metrics)
        
    def log_model(self, model, artifact_path: str, model_type: str = "spark"):
        """
        Log model to MLflow
        
        Args:
            model: Trained model
            artifact_path: Path to save model artifact
            model_type: Type of model (spark, sklearn, etc.)
        """
        if model_type == "spark":
            mlflow.spark.log_model(model, artifact_path)
        else:
            mlflow.log_artifact(artifact_path)
            
    def log_artifact(self, local_path: str, artifact_path: str = None):
        """
        Log an artifact (file) to MLflow
        
        Args:
            local_path: Local file path
            artifact_path: Optional artifact path in MLflow
        """
        mlflow.log_artifact(local_path, artifact_path)
        
    def set_tags(self, tags: Dict[str, str]):
        """
        Set tags for the current run
        
        Args:
            tags: Dictionary of tags
        """
        mlflow.set_tags(tags)
        
    def log_text(self, text: str, artifact_file: str):
        """
        Log text content as an artifact
        
        Args:
            text: Text content
            artifact_file: Name of artifact file
        """
        mlflow.log_text(text, artifact_file)


def get_or_create_experiment(experiment_name: str) -> str:
    """
    Get or create MLflow experiment
    
    Args:
        experiment_name: Name of experiment
        
    Returns:
        Experiment ID
    """
    experiment = mlflow.get_experiment_by_name(experiment_name)
    
    if experiment is None:
        experiment_id = mlflow.create_experiment(experiment_name)
    else:
        experiment_id = experiment.experiment_id
    
    return experiment_id

"""
Model evaluation and comparison utilities
"""
from typing import Dict, List
import json
from pathlib import Path


class ModelEvaluator:
    """Evaluate and compare ML models"""
    
    def __init__(self):
        """Initialize model evaluator"""
        self.evaluation_results = {}
    
    def add_model_results(
        self, 
        model_name: str, 
        metrics: Dict[str, float],
        model_params: Dict = None
    ):
        """
        Add evaluation results for a model
        
        Args:
            model_name: Name of the model
            metrics: Dictionary of metric names and values
            model_params: Optional model parameters
        """
        self.evaluation_results[model_name] = {
            "metrics": metrics,
            "params": model_params or {}
        }
    
    def compare_models(self, metric_name: str) -> List[tuple]:
        """
        Compare models by a specific metric
        
        Args:
            metric_name: Name of metric to compare
            
        Returns:
            List of tuples (model_name, metric_value) sorted by performance
        """
        comparisons = []
        
        for model_name, results in self.evaluation_results.items():
            if metric_name in results["metrics"]:
                metric_value = results["metrics"][metric_name]
                comparisons.append((model_name, metric_value))
        
        # Sort by metric value (descending for accuracy-like metrics)
        comparisons.sort(key=lambda x: x[1], reverse=True)
        
        return comparisons
    
    def get_best_model(self, metric_name: str, higher_is_better: bool = True) -> str:
        """
        Get best performing model by metric
        
        Args:
            metric_name: Metric to optimize
            higher_is_better: True if higher values are better
            
        Returns:
            Name of best model
        """
        comparisons = self.compare_models(metric_name)
        
        if not comparisons:
            return None
        
        if higher_is_better:
            return comparisons[0][0]
        else:
            return comparisons[-1][0]
    
    def print_summary(self):
        """Print evaluation summary for all models"""
        print("=" * 70)
        print("MODEL EVALUATION SUMMARY")
        print("=" * 70)
        
        for model_name, results in self.evaluation_results.items():
            print(f"\n{model_name}:")
            print("-" * 70)
            
            # Print metrics
            print("Metrics:")
            for metric, value in results["metrics"].items():
                print(f"  {metric:20s}: {value:.4f}")
            
            # Print parameters
            if results["params"]:
                print("\nParameters:")
                for param, value in results["params"].items():
                    print(f"  {param:20s}: {value}")
        
        print("\n" + "=" * 70)
    
    def save_results(self, output_path: str):
        """
        Save evaluation results to JSON
        
        Args:
            output_path: Path to save results
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(self.evaluation_results, f, indent=2)
        
        print(f"Evaluation results saved to: {output_path}")
    
    def load_results(self, input_path: str):
        """
        Load evaluation results from JSON
        
        Args:
            input_path: Path to load results from
        """
        with open(input_path, 'r') as f:
            self.evaluation_results = json.load(f)
        
        print(f"Evaluation results loaded from: {input_path}")

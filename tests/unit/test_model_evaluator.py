"""
Unit tests for model evaluator
"""
import pytest
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.model_evaluator import ModelEvaluator


@pytest.mark.unit
class TestModelEvaluator:
    """Test ModelEvaluator class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.evaluator = ModelEvaluator()
    
    def test_add_model_results(self):
        """Test adding model results"""
        metrics = {"accuracy": 0.85, "f1": 0.82}
        params = {"max_iter": 10}
        
        self.evaluator.add_model_results("test_model", metrics, params)
        
        assert "test_model" in self.evaluator.evaluation_results
        assert self.evaluator.evaluation_results["test_model"]["metrics"] == metrics
        assert self.evaluator.evaluation_results["test_model"]["params"] == params
    
    def test_compare_models(self):
        """Test model comparison"""
        self.evaluator.add_model_results("model1", {"accuracy": 0.85}, {})
        self.evaluator.add_model_results("model2", {"accuracy": 0.90}, {})
        self.evaluator.add_model_results("model3", {"accuracy": 0.80}, {})
        
        comparisons = self.evaluator.compare_models("accuracy")
        
        assert len(comparisons) == 3
        assert comparisons[0][0] == "model2"  # Best model
        assert comparisons[0][1] == 0.90
    
    def test_get_best_model_higher_is_better(self):
        """Test getting best model when higher is better"""
        self.evaluator.add_model_results("model1", {"accuracy": 0.85}, {})
        self.evaluator.add_model_results("model2", {"accuracy": 0.90}, {})
        
        best = self.evaluator.get_best_model("accuracy", higher_is_better=True)
        
        assert best == "model2"
    
    def test_get_best_model_lower_is_better(self):
        """Test getting best model when lower is better"""
        self.evaluator.add_model_results("model1", {"rmse": 2.5}, {})
        self.evaluator.add_model_results("model2", {"rmse": 1.8}, {})
        
        best = self.evaluator.get_best_model("rmse", higher_is_better=False)
        
        assert best == "model2"
    
    def test_get_best_model_no_results(self):
        """Test getting best model with no results"""
        best = self.evaluator.get_best_model("accuracy")
        assert best is None

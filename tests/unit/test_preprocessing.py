"""
Unit tests for data preprocessing
"""
import pytest
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessing import YelpDataPreprocessor
from tests.fixtures.sample_data import spark, sample_business_data


@pytest.mark.unit
class TestYelpDataPreprocessor:
    """Test YelpDataPreprocessor class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.preprocessor = YelpDataPreprocessor()
    
    def test_filter_by_state(self, spark, sample_business_data):
        """Test filtering businesses by state"""
        # Create sample dataframe
        schema = ["business_id", "name", "city", "state", "stars", "review_count", "categories"]
        df = spark.createDataFrame(sample_business_data, schema)
        
        # Filter by Arizona
        filtered_df = self.preprocessor.filter_by_state(df, "AZ")
        
        # All results should be from AZ
        count = filtered_df.count()
        assert count == 3
        
        states = [row.state for row in filtered_df.collect()]
        assert all(state == "AZ" for state in states)
    
    def test_preprocessor_exists(self):
        """Test that preprocessor can be instantiated"""
        assert self.preprocessor is not None
    
    def test_load_parquet_method_exists(self):
        """Test that load_parquet method exists"""
        assert hasattr(self.preprocessor, 'load_parquet')
    
    def test_save_as_parquet_method_exists(self):
        """Test that save_as_parquet method exists"""
        assert hasattr(self.preprocessor, 'save_as_parquet')

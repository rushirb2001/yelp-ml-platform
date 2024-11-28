"""
Data preprocessing utilities for Yelp dataset
"""
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, explode, lower, trim


class YelpDataPreprocessor:
    """Preprocess Yelp dataset"""
    
    def __init__(self):
        """Initialize preprocessor"""
        pass
    
    def filter_by_state(self, df: DataFrame, state: str) -> DataFrame:
        """
        Filter businesses by state
        
        Args:
            df: Business dataframe
            state: State code (e.g., 'AZ', 'CA')
            
        Returns:
            Filtered dataframe
        """
        return df.filter(col("state") == state)
    
    def filter_by_category(self, df: DataFrame, category: str) -> DataFrame:
        """
        Filter businesses by category
        
        Args:
            df: Business dataframe
            category: Category name (e.g., 'Restaurants')
            
        Returns:
            Filtered dataframe containing businesses with the specified category
        """
        # Explode categories array and filter
        df_exploded = df.withColumn("category", explode(col("categories")))
        filtered = df_exploded.filter(
            lower(trim(col("category"))).contains(category.lower())
        )
        
        # Remove duplicate business_id entries
        return filtered.dropDuplicates(["business_id"])
    
    def save_as_parquet(self, df: DataFrame, output_path: str):
        """
        Save dataframe as parquet file
        
        Args:
            df: Dataframe to save
            output_path: Output file path
        """
        df.write.mode("overwrite").parquet(output_path)
        print(f"Data saved to: {output_path}")
    
    def load_parquet(self, spark, input_path: str) -> DataFrame:
        """
        Load parquet file
        
        Args:
            spark: SparkSession
            input_path: Input file path
            
        Returns:
            Loaded dataframe
        """
        return spark.read.parquet(input_path)

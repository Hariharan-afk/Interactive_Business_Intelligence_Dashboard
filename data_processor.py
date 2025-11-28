"""
Data processing module for Business Intelligence Dashboard.
Handles data loading, cleaning, filtering, and transformation.
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Union

class DataProcessor:
    """Handles all data operations including loading, cleaning, and filtering."""
    
    def __init__(self):
        """Initialize the DataProcessor."""
        self.supported_formats = ['.csv', '.xlsx', '.xls']
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load data from CSV or Excel file.
        
        Args:
            file_path: Path to the data file
            
        Returns:
            pandas DataFrame with loaded data
            
        Raises:
            ValueError: If file format is not supported
            Exception: If file cannot be read
        """
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file_path)
            else:
                raise ValueError(f"Unsupported file format. Supported: {self.supported_formats}")
            
            # Basic data cleaning
            df = self._clean_data(df)
            
            return df
        
        except Exception as e:
            raise Exception(f"Failed to load data: {str(e)}")
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform basic data cleaning operations.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        # Remove completely empty rows and columns
        df = df.dropna(how='all', axis=0)
        df = df.dropna(how='all', axis=1)
        
        # Strip whitespace from column names
        df.columns = df.columns.str.strip()
        
        # Try to convert date columns
        df = self._convert_date_columns(df)
        
        return df
    
    def _convert_date_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Attempt to identify and convert date columns to datetime.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with converted date columns
        """
        for col in df.columns:
            # Skip if already datetime
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                continue
            
            # Check if column name suggests it's a date
            date_keywords = ['date', 'time', 'day', 'month', 'year', 'timestamp']
            if any(keyword in col.lower() for keyword in date_keywords):
                try:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                except:
                    pass
        
        return df
    
    def get_dataset_info(self, df: pd.DataFrame) -> str:
        """
        Generate dataset information summary.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Formatted string with dataset information
        """
        info_lines = [
            f"Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns",
            f"\nMemory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB",
            f"\nColumn Information:",
            "-" * 50
        ]
        
        for col in df.columns:
            dtype = df[col].dtype
            null_count = df[col].isnull().sum()
            null_pct = (null_count / len(df)) * 100
            
            info_lines.append(
                f"{col}: {dtype} ({null_count} nulls, {null_pct:.1f}%)"
            )
        
        return "\n".join(info_lines)
    
    def get_missing_report(self, df: pd.DataFrame) -> str:
        """
        Generate missing values report.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Formatted string with missing values information
        """
        missing_counts = df.isnull().sum()
        missing_pcts = (missing_counts / len(df)) * 100
        
        missing_df = pd.DataFrame({
            'Missing Count': missing_counts,
            'Missing %': missing_pcts.round(2)
        })
        
        missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values(
            'Missing Count', ascending=False
        )
        
        if len(missing_df) == 0:
            return "✓ No missing values detected!"
        
        report = [
            f"Total Missing Values: {missing_counts.sum()}",
            f"Columns with Missing Data: {len(missing_df)}",
            "\nBreakdown:",
            "-" * 40
        ]
        
        for col, row in missing_df.iterrows():
            report.append(
                f"{col}: {int(row['Missing Count'])} ({row['Missing %']:.1f}%)"
            )
        
        return "\n".join(report)
    
    def get_numerical_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate summary statistics for numerical columns.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with statistical summary
        """
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) == 0:
            return pd.DataFrame({"Message": ["No numerical columns found"]})
        
        stats = df[numerical_cols].describe().T
        stats['missing'] = df[numerical_cols].isnull().sum()
        
        # Reorder columns for better readability
        cols = ['count', 'missing', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']
        stats = stats[[col for col in cols if col in stats.columns]]
        
        return stats.round(2)
    
    def get_categorical_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate summary statistics for categorical columns.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with categorical summary
        """
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        if len(categorical_cols) == 0:
            return pd.DataFrame({"Message": ["No categorical columns found"]})
        
        stats_list = []
        
        for col in categorical_cols:
            unique_count = df[col].nunique()
            missing = df[col].isnull().sum()
            mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else None
            mode_freq = df[col].value_counts().iloc[0] if len(df[col]) > 0 else 0
            
            stats_list.append({
                'Column': col,
                'Unique Values': unique_count,
                'Missing': missing,
                'Mode': mode_val,
                'Mode Frequency': mode_freq
            })
        
        return pd.DataFrame(stats_list)
    
    def get_column_type(self, df: pd.DataFrame, column: str) -> str:
        """
        Determine the type of a column for filtering purposes.
        
        Args:
            df: Input DataFrame
            column: Column name
            
        Returns:
            Column type: 'numerical', 'categorical', or 'datetime'
        """
        if column not in df.columns:
            return 'unknown'
        
        if pd.api.types.is_numeric_dtype(df[column]):
            return 'numerical'
        elif pd.api.types.is_datetime64_any_dtype(df[column]):
            return 'datetime'
        else:
            return 'categorical'
    
    def apply_filter(
        self,
        df: pd.DataFrame,
        column: str,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        cat_values: Optional[List[str]] = None,
        date_start: Optional[str] = None,
        date_end: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Apply filters to the DataFrame based on column type.
        
        Args:
            df: Input DataFrame
            column: Column to filter on
            min_val: Minimum value for numerical filter
            max_val: Maximum value for numerical filter
            cat_values: Selected values for categorical filter
            date_start: Start date for datetime filter
            date_end: End date for datetime filter
            
        Returns:
            Filtered DataFrame
        """
        if column not in df.columns:
            return df
        
        filtered_df = df.copy()
        col_type = self.get_column_type(df, column)
        
        try:
            if col_type == 'numerical':
                if min_val is not None:
                    filtered_df = filtered_df[filtered_df[column] >= min_val]
                if max_val is not None:
                    filtered_df = filtered_df[filtered_df[column] <= max_val]
            
            elif col_type == 'categorical':
                if cat_values and len(cat_values) > 0:
                    filtered_df = filtered_df[filtered_df[column].isin(cat_values)]
            
            elif col_type == 'datetime':
                if date_start:
                    start_dt = pd.to_datetime(date_start)
                    filtered_df = filtered_df[filtered_df[column] >= start_dt]
                if date_end:
                    end_dt = pd.to_datetime(date_end)
                    filtered_df = filtered_df[filtered_df[column] <= end_dt]
        
        except Exception as e:
            print(f"Filter error: {str(e)}")
            return df
        
        return filtered_df
    
    def aggregate_data(
        self,
        df: pd.DataFrame,
        group_col: str,
        value_col: str,
        agg_method: str = 'sum'
    ) -> pd.DataFrame:
        """
        Aggregate data by a grouping column.
        
        Args:
            df: Input DataFrame
            group_col: Column to group by
            value_col: Column to aggregate
            agg_method: Aggregation method (sum, mean, count, median, min, max)
            
        Returns:
            Aggregated DataFrame
        """
        try:
            if agg_method == 'count':
                result = df.groupby(group_col)[value_col].count().reset_index()
            else:
                result = df.groupby(group_col)[value_col].agg(agg_method).reset_index()
            
            result.columns = [group_col, f'{agg_method}_{value_col}']
            return result
        
        except Exception as e:
            print(f"Aggregation error: {str(e)}")
            return pd.DataFrame()
"""
Insights generation module for Business Intelligence Dashboard.
Generates automated insights including top performers, trends, and anomalies.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple

class InsightGenerator:
    """Generates automated insights from data."""
    
    def __init__(self):
        """Initialize the InsightGenerator."""
        self.insights = []
    
    def find_top_performers(self, df: pd.DataFrame, top_n: int = 5) -> str:
        """
        Identify top and bottom performers in the dataset.
        
        Args:
            df: Input DataFrame
            top_n: Number of top/bottom items to show
            
        Returns:
            Formatted string with top performers insights
        """
        insights = ["=" * 50, "TOP PERFORMERS ANALYSIS", "=" * 50, ""]
        
        if df is None or df.empty:
            return "No data available for analysis"
        
        # Analyze numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            if df[col].notna().sum() == 0:
                continue
            
            insights.append(f"\n📊 {col.upper()}")
            insights.append("-" * 40)
            
            # Basic statistics
            mean_val = df[col].mean()
            median_val = df[col].median()
            std_val = df[col].std()
            
            insights.append(f"Mean: {mean_val:.2f}")
            insights.append(f"Median: {median_val:.2f}")
            insights.append(f"Std Dev: {std_val:.2f}")
            
            # Top values
            top_values = df.nlargest(min(top_n, len(df)), col)[[col]]
            insights.append(f"\n🏆 Top {min(top_n, len(df))} Values:")
            for idx, row in top_values.iterrows():
                insights.append(f"  • {row[col]:.2f}")
            
            # Bottom values
            bottom_values = df.nsmallest(min(top_n, len(df)), col)[[col]]
            insights.append(f"\n📉 Bottom {min(top_n, len(df))} Values:")
            for idx, row in bottom_values.iterrows():
                insights.append(f"  • {row[col]:.2f}")
        
        # Analyze categorical columns - find most common values
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        if len(categorical_cols) > 0:
            insights.append("\n\n" + "=" * 50)
            insights.append("CATEGORICAL ANALYSIS")
            insights.append("=" * 50)
        
        for col in categorical_cols[:3]:  # Limit to first 3 categorical columns
            if df[col].notna().sum() == 0:
                continue
            
            insights.append(f"\n📋 {col.upper()}")
            insights.append("-" * 40)
            
            value_counts = df[col].value_counts().head(top_n)
            total = df[col].notna().sum()
            
            insights.append(f"Total unique values: {df[col].nunique()}")
            insights.append(f"\n🏅 Most Common:")
            
            for value, count in value_counts.items():
                percentage = (count / total) * 100
                insights.append(f"  • {value}: {count} ({percentage:.1f}%)")
        
        return "\n".join(insights)
    
    def detect_trends_anomalies(self, df: pd.DataFrame) -> str:
        """
        Detect trends and anomalies in the data.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Formatted string with trends and anomalies insights
        """
        insights = ["=" * 50, "TRENDS & ANOMALIES", "=" * 50, ""]
        
        if df is None or df.empty:
            return "No data available for analysis"
        
        # Check for time-based trends
        date_cols = df.select_dtypes(include=['datetime64']).columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(date_cols) > 0 and len(numerical_cols) > 0:
            insights.append("📅 TIME-BASED TRENDS")
            insights.append("-" * 40)
            
            date_col = date_cols[0]
            
            for num_col in numerical_cols[:3]:  # Analyze first 3 numerical columns
                if df[num_col].notna().sum() < 2:
                    continue
                
                try:
                    # Sort by date
                    sorted_df = df.sort_values(date_col)
                    
                    # Calculate trend
                    trend = self._calculate_trend(sorted_df[num_col].dropna())
                    
                    insights.append(f"\n{num_col}:")
                    if trend > 0.05:
                        insights.append(f"  ↗️ Increasing trend detected (+{trend*100:.1f}% change)")
                    elif trend < -0.05:
                        insights.append(f"  ↘️ Decreasing trend detected ({trend*100:.1f}% change)")
                    else:
                        insights.append(f"  ➡️ Relatively stable (±{abs(trend)*100:.1f}% change)")
                
                except Exception as e:
                    continue
        
        # Detect outliers using IQR method
        insights.append("\n\n🔍 OUTLIER DETECTION")
        insights.append("-" * 40)
        
        outliers_found = False
        
        for col in numerical_cols:
            if df[col].notna().sum() < 4:
                continue
            
            outliers = self._detect_outliers_iqr(df[col])
            
            if len(outliers) > 0:
                outliers_found = True
                outlier_pct = (len(outliers) / df[col].notna().sum()) * 100
                insights.append(f"\n{col}:")
                insights.append(f"  • Found {len(outliers)} outliers ({outlier_pct:.1f}%)")
                
                if len(outliers) <= 5:
                    insights.append(f"  • Values: {', '.join([f'{v:.2f}' for v in outliers[:5]])}")
                else:
                    insights.append(f"  • Sample values: {', '.join([f'{v:.2f}' for v in outliers[:5]])}...")
        
        if not outliers_found:
            insights.append("  ✓ No significant outliers detected")
        
        # Data quality insights
        insights.append("\n\n📊 DATA QUALITY")
        insights.append("-" * 40)
        
        # Missing data analysis
        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isnull().sum().sum()
        missing_pct = (missing_cells / total_cells) * 100
        
        insights.append(f"Missing data: {missing_cells} cells ({missing_pct:.2f}%)")
        
        if missing_pct > 10:
            insights.append("  ⚠️ High missing data percentage - consider data cleaning")
        elif missing_pct > 5:
            insights.append("  ⚠️ Moderate missing data - review affected columns")
        else:
            insights.append("  ✓ Low missing data percentage")
        
        # Check for duplicates
        duplicates = df.duplicated().sum()
        duplicate_pct = (duplicates / len(df)) * 100
        
        insights.append(f"\nDuplicate rows: {duplicates} ({duplicate_pct:.2f}%)")
        
        if duplicates > 0:
            insights.append("  ⚠️ Consider removing duplicate entries")
        else:
            insights.append("  ✓ No duplicate rows found")
        
        # Distribution analysis
        insights.append("\n\n📈 DISTRIBUTION INSIGHTS")
        insights.append("-" * 40)
        
        for col in numerical_cols[:3]:
            if df[col].notna().sum() < 2:
                continue
            
            skewness = df[col].skew()
            
            insights.append(f"\n{col}:")
            
            if abs(skewness) < 0.5:
                insights.append("  • Distribution: Nearly symmetric")
            elif skewness > 0.5:
                insights.append(f"  • Distribution: Right-skewed (skewness: {skewness:.2f})")
            else:
                insights.append(f"  • Distribution: Left-skewed (skewness: {skewness:.2f})")
        
        return "\n".join(insights)
    
    def _calculate_trend(self, series: pd.Series) -> float:
        """
        Calculate overall trend in a time series.
        
        Args:
            series: Time series data
            
        Returns:
            Trend percentage (positive for increasing, negative for decreasing)
        """
        if len(series) < 2:
            return 0.0
        
        try:
            first_val = series.iloc[0]
            last_val = series.iloc[-1]
            
            if first_val == 0:
                return 0.0
            
            trend = (last_val - first_val) / abs(first_val)
            return trend
        
        except:
            return 0.0
    
    def _detect_outliers_iqr(self, series: pd.Series) -> List[float]:
        """
        Detect outliers using the IQR (Interquartile Range) method.
        
        Args:
            series: Numerical series to analyze
            
        Returns:
            List of outlier values
        """
        clean_series = series.dropna()
        
        if len(clean_series) < 4:
            return []
        
        Q1 = clean_series.quantile(0.25)
        Q3 = clean_series.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = clean_series[(clean_series < lower_bound) | (clean_series > upper_bound)]
        
        return outliers.tolist()
    
    def generate_summary_report(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Generate a comprehensive summary report.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with different insight categories
        """
        return {
            'top_performers': self.find_top_performers(df),
            'trends_anomalies': self.detect_trends_anomalies(df)
        }
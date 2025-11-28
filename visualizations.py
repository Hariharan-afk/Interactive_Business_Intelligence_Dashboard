"""
Visualization module for Business Intelligence Dashboard.
Creates various chart types using matplotlib and seaborn.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional

class ChartGenerator:
    """Generates various types of charts for data visualization."""
    
    def __init__(self):
        """Initialize the ChartGenerator with default styling."""
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        self.last_fig = None
    
    def create_chart(
        self,
        df: pd.DataFrame,
        chart_type: str,
        x_col: Optional[str] = None,
        y_col: Optional[str] = None,
        agg_method: str = 'sum'
    ):
        """
        Create a chart based on the specified type.
        
        Args:
            df: Input DataFrame
            chart_type: Type of chart to create
            x_col: Column for x-axis or categories
            y_col: Column for y-axis or values
            agg_method: Aggregation method for grouped data
            
        Returns:
            Matplotlib figure object
        """
        if df is None or df.empty:
            return self._create_empty_chart("No data available")
        
        try:
            if chart_type == "Time Series":
                return self._create_time_series(df, x_col, y_col)
            elif chart_type == "Distribution (Histogram)":
                return self._create_histogram(df, x_col)
            elif chart_type == "Box Plot":
                return self._create_boxplot(df, x_col, y_col)
            elif chart_type == "Bar Chart":
                return self._create_bar_chart(df, x_col, y_col, agg_method)
            elif chart_type == "Pie Chart":
                return self._create_pie_chart(df, x_col, y_col, agg_method)
            elif chart_type == "Scatter Plot":
                return self._create_scatter_plot(df, x_col, y_col)
            elif chart_type == "Correlation Heatmap":
                return self.create_correlation_heatmap(df)
            else:
                return self._create_empty_chart(f"Chart type '{chart_type}' not implemented")
        
        except Exception as e:
            return self._create_empty_chart(f"Error creating chart: {str(e)}")
    
    def _create_empty_chart(self, message: str):
        """Create an empty chart with a message."""
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, message, ha='center', va='center', fontsize=14)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        self.last_fig = fig
        return fig
    
    def _create_time_series(self, df: pd.DataFrame, date_col: str, value_col: str):
        """Create a time series line plot."""
        if not date_col or not value_col:
            return self._create_empty_chart("Please select both date and value columns")
        
        if date_col not in df.columns or value_col not in df.columns:
            return self._create_empty_chart("Selected columns not found in data")
        
        # Try to convert to datetime if not already
        plot_df = df.copy()
        if not pd.api.types.is_datetime64_any_dtype(plot_df[date_col]):
            try:
                plot_df[date_col] = pd.to_datetime(plot_df[date_col])
            except:
                return self._create_empty_chart(f"Cannot convert '{date_col}' to datetime")
        
        # Sort by date and remove nulls
        plot_df = plot_df.sort_values(date_col)
        plot_df = plot_df.dropna(subset=[date_col, value_col])
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(plot_df[date_col], plot_df[value_col], marker='o', markersize=4, linewidth=2)
        
        ax.set_xlabel(date_col, fontsize=12)
        ax.set_ylabel(value_col, fontsize=12)
        ax.set_title(f'{value_col} Over Time', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        self.last_fig = fig
        return fig
    
    def _create_histogram(self, df: pd.DataFrame, column: str):
        """Create a histogram for distribution analysis."""
        if not column or column not in df.columns:
            return self._create_empty_chart("Please select a valid column")
        
        if not pd.api.types.is_numeric_dtype(df[column]):
            return self._create_empty_chart(f"Column '{column}' must be numerical")
        
        data = df[column].dropna()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        n, bins, patches = ax.hist(data, bins=30, edgecolor='black', alpha=0.7)
        
        # Color bars by height
        cm = plt.cm.viridis
        norm = plt.Normalize(vmin=n.min(), vmax=n.max())
        for i, patch in enumerate(patches):
            patch.set_facecolor(cm(norm(n[i])))
        
        ax.set_xlabel(column, fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(f'Distribution of {column}', fontsize=14, fontweight='bold')
        
        # Add statistics
        mean_val = data.mean()
        median_val = data.median()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
        ax.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
        ax.legend()
        
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        self.last_fig = fig
        return fig
    
    def _create_boxplot(self, df: pd.DataFrame, category_col: str, value_col: str):
        """Create a box plot for distribution analysis."""
        if not value_col or value_col not in df.columns:
            return self._create_empty_chart("Please select a valid value column")
        
        if not pd.api.types.is_numeric_dtype(df[value_col]):
            return self._create_empty_chart(f"Value column '{value_col}' must be numerical")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if category_col and category_col in df.columns:
            # Grouped box plot
            plot_df = df[[category_col, value_col]].dropna()
            
            # Limit categories if too many
            unique_cats = plot_df[category_col].nunique()
            if unique_cats > 20:
                top_cats = plot_df[category_col].value_counts().head(20).index
                plot_df = plot_df[plot_df[category_col].isin(top_cats)]
            
            sns.boxplot(data=plot_df, x=category_col, y=value_col, ax=ax)
            plt.xticks(rotation=45, ha='right')
            ax.set_title(f'{value_col} by {category_col}', fontsize=14, fontweight='bold')
        else:
            # Single box plot
            data = df[value_col].dropna()
            ax.boxplot(data, vert=True)
            ax.set_xticklabels([value_col])
            ax.set_title(f'Distribution of {value_col}', fontsize=14, fontweight='bold')
        
        ax.set_ylabel(value_col, fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        self.last_fig = fig
        return fig
    
    def _create_bar_chart(self, df: pd.DataFrame, x_col: str, y_col: str, agg_method: str):
        """Create a bar chart with aggregation."""
        if not x_col or not y_col:
            return self._create_empty_chart("Please select both X and Y columns")
        
        if x_col not in df.columns or y_col not in df.columns:
            return self._create_empty_chart("Selected columns not found in data")
        
        # Aggregate data
        if agg_method == 'count':
            agg_df = df.groupby(x_col)[y_col].count().reset_index()
        else:
            agg_df = df.groupby(x_col)[y_col].agg(agg_method).reset_index()
        
        agg_df.columns = [x_col, 'value']
        
        # Limit to top 20 categories
        if len(agg_df) > 20:
            agg_df = agg_df.nlargest(20, 'value')
        
        agg_df = agg_df.sort_values('value', ascending=False)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars = ax.bar(range(len(agg_df)), agg_df['value'], color=plt.cm.viridis(np.linspace(0, 1, len(agg_df))))
        
        ax.set_xticks(range(len(agg_df)))
        ax.set_xticklabels(agg_df[x_col], rotation=45, ha='right')
        ax.set_xlabel(x_col, fontsize=12)
        ax.set_ylabel(f'{agg_method}({y_col})', fontsize=12)
        ax.set_title(f'{agg_method.capitalize()} of {y_col} by {x_col}', fontsize=14, fontweight='bold')
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}',
                   ha='center', va='bottom', fontsize=9)
        
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        self.last_fig = fig
        return fig
    
    def _create_pie_chart(self, df: pd.DataFrame, category_col: str, value_col: str, agg_method: str):
        """Create a pie chart."""
        if not category_col:
            return self._create_empty_chart("Please select a category column")
        
        if category_col not in df.columns:
            return self._create_empty_chart("Selected column not found in data")
        
        # Aggregate data
        if value_col and value_col in df.columns:
            if agg_method == 'count':
                agg_df = df.groupby(category_col)[value_col].count().reset_index()
            else:
                agg_df = df.groupby(category_col)[value_col].agg(agg_method).reset_index()
            agg_df.columns = [category_col, 'value']
        else:
            # Just count occurrences
            agg_df = df[category_col].value_counts().reset_index()
            agg_df.columns = [category_col, 'value']
        
        # Limit to top 10 categories
        if len(agg_df) > 10:
            agg_df = agg_df.nlargest(10, 'value')
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(agg_df)))
        wedges, texts, autotexts = ax.pie(
            agg_df['value'],
            labels=agg_df[category_col],
            autopct='%1.1f%%',
            colors=colors,
            startangle=90
        )
        
        # Beautify text
        for text in texts:
            text.set_fontsize(10)
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontsize(9)
            autotext.set_weight('bold')
        
        ax.set_title(f'Distribution by {category_col}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        self.last_fig = fig
        return fig
    
    def _create_scatter_plot(self, df: pd.DataFrame, x_col: str, y_col: str):
        """Create a scatter plot."""
        if not x_col or not y_col:
            return self._create_empty_chart("Please select both X and Y columns")
        
        if x_col not in df.columns or y_col not in df.columns:
            return self._create_empty_chart("Selected columns not found in data")
        
        if not pd.api.types.is_numeric_dtype(df[x_col]) or not pd.api.types.is_numeric_dtype(df[y_col]):
            return self._create_empty_chart("Both columns must be numerical")
        
        plot_df = df[[x_col, y_col]].dropna()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        scatter = ax.scatter(plot_df[x_col], plot_df[y_col], alpha=0.6, s=50, c=range(len(plot_df)), cmap='viridis')
        
        # Add trend line
        z = np.polyfit(plot_df[x_col], plot_df[y_col], 1)
        p = np.poly1d(z)
        ax.plot(plot_df[x_col].sort_values(), p(plot_df[x_col].sort_values()), 
                "r--", linewidth=2, alpha=0.8, label='Trend')
        
        # Calculate correlation
        corr = plot_df[x_col].corr(plot_df[y_col])
        
        ax.set_xlabel(x_col, fontsize=12)
        ax.set_ylabel(y_col, fontsize=12)
        ax.set_title(f'{y_col} vs {x_col} (Correlation: {corr:.3f})', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.colorbar(scatter, label='Data Point Index')
        plt.tight_layout()
        
        self.last_fig = fig
        return fig
    
    def create_correlation_heatmap(self, df: pd.DataFrame):
        """Create a correlation heatmap for numerical columns."""
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) < 2:
            return self._create_empty_chart("Need at least 2 numerical columns for correlation")
        
        corr_matrix = df[numerical_cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=1,
            cbar_kws={"shrink": 0.8},
            ax=ax
        )
        
        ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        self.last_fig = fig
        return fig
    
    def export_chart(self, filename: str = 'chart_export.png'):
        """
        Export the last created chart to a file.
        
        Args:
            filename: Output filename
        """
        if self.last_fig is None:
            raise Exception("No chart to export")
        
        self.last_fig.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close(self.last_fig)
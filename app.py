import gradio as gr
import pandas as pd
from data_processor import DataProcessor
from visualizations import ChartGenerator
from insights import InsightGenerator

# Initialize processors
data_processor = DataProcessor()
chart_generator = ChartGenerator()
insight_generator = InsightGenerator()

# Global state to store uploaded data
current_data = {"df": None, "filtered_df": None}

def create_dashboard():
    """Create the main Business Intelligence Dashboard interface."""
    
    with gr.Blocks(title="BI Dashboard") as demo:
        demo.theme = gr.themes.Soft()
        gr.Markdown("# 📊 Business Intelligence Dashboard")
        gr.Markdown("Upload your data and explore insights with interactive visualizations")
        
        # ==================== DATA UPLOAD TAB ====================
        with gr.Tab("📁 Data Upload"):
            gr.Markdown("## Upload Your Dataset")
            
            with gr.Row():
                file_input = gr.File(
                    label="Upload CSV or Excel file",
                    file_types=[".csv", ".xlsx", ".xls"]
                )
            
            upload_btn = gr.Button("Load Data", variant="primary")
            
            with gr.Row():
                with gr.Column():
                    dataset_info = gr.Textbox(
                        label="Dataset Information",
                        lines=8,
                        interactive=False
                    )
                with gr.Column():
                    missing_info = gr.Textbox(
                        label="Missing Values Report",
                        lines=8,
                        interactive=False
                    )
            
            data_preview = gr.Dataframe(
                label="Data Preview (First 10 rows)",
                interactive=False
            )
        
        # ==================== STATISTICS TAB ====================
        with gr.Tab("📈 Statistics"):
            gr.Markdown("## Data Profiling & Summary Statistics")
            
            stats_btn = gr.Button("Generate Statistics", variant="primary")
            
            with gr.Row():
                numerical_stats = gr.Dataframe(
                    label="Numerical Statistics",
                    interactive=False
                )
                categorical_stats = gr.Dataframe(
                    label="Categorical Statistics",
                    interactive=False
                )
            
            correlation_plot = gr.Plot(label="Correlation Heatmap")
        
        # ==================== FILTER & EXPLORE TAB ====================
        with gr.Tab("🔍 Filter & Explore"):
            gr.Markdown("## Interactive Data Filtering")
            
            filter_column = gr.Dropdown(
                label="Select Column to Filter",
                choices=[],
                interactive=True
            )
            
            # Dynamic filter inputs (will be shown based on column type)
            with gr.Group(visible=False) as numerical_filter:
                gr.Markdown("### Numerical Filter")
                with gr.Row():
                    num_min = gr.Number(label="Minimum Value")
                    num_max = gr.Number(label="Maximum Value")
            
            with gr.Group(visible=False) as categorical_filter:
                gr.Markdown("### Categorical Filter")
                cat_values = gr.CheckboxGroup(
                    label="Select Values",
                    choices=[]
                )
            
            with gr.Group(visible=False) as date_filter:
                gr.Markdown("### Date Filter")
                with gr.Row():
                    date_start = gr.Textbox(label="Start Date (YYYY-MM-DD)")
                    date_end = gr.Textbox(label="End Date (YYYY-MM-DD)")
            
            apply_filter_btn = gr.Button("Apply Filter", variant="primary")
            reset_filter_btn = gr.Button("Reset Filters")
            
            filter_status = gr.Textbox(
                label="Filter Status",
                interactive=False
            )
            
            filtered_preview = gr.Dataframe(
                label="Filtered Data Preview",
                interactive=False
            )
        
        # ==================== VISUALIZATIONS TAB ====================
        with gr.Tab("📊 Visualizations"):
            gr.Markdown("## Interactive Charts")
            
            with gr.Row():
                viz_type = gr.Dropdown(
                    label="Chart Type",
                    choices=[
                        "Time Series",
                        "Distribution (Histogram)",
                        "Box Plot",
                        "Bar Chart",
                        "Pie Chart",
                        "Scatter Plot",
                        "Correlation Heatmap"
                    ],
                    value="Bar Chart"
                )
                
            with gr.Row():
                x_column = gr.Dropdown(label="X-axis / Category", choices=[])
                y_column = gr.Dropdown(label="Y-axis / Value", choices=[])
            
            with gr.Row():
                agg_method = gr.Dropdown(
                    label="Aggregation Method",
                    choices=["sum", "mean", "count", "median", "min", "max"],
                    value="sum"
                )
            
            plot_btn = gr.Button("Generate Chart", variant="primary")
            
            chart_output = gr.Plot(label="Visualization")
            
            export_chart_btn = gr.Button("Export Chart as PNG")
            export_status = gr.Textbox(label="Export Status", interactive=False)
        
        # ==================== INSIGHTS TAB ====================
        with gr.Tab("💡 Insights"):
            gr.Markdown("## Automated Insights & Analysis")
            
            generate_insights_btn = gr.Button("Generate Insights", variant="primary")
            
            with gr.Row():
                with gr.Column():
                    top_performers = gr.Textbox(
                        label="Top Performers",
                        lines=10,
                        interactive=False
                    )
                with gr.Column():
                    trends_anomalies = gr.Textbox(
                        label="Trends & Anomalies",
                        lines=10,
                        interactive=False
                    )
            
            export_data_btn = gr.Button("Export Filtered Data as CSV", variant="secondary")
            export_data_status = gr.Textbox(label="Export Status", interactive=False)
        
        # ==================== EVENT HANDLERS ====================
        
        def load_data(file):
            """Load and validate uploaded data."""
            if file is None:
                return "No file uploaded", "", None
            
            try:
                df = data_processor.load_data(file.name)
                current_data["df"] = df
                current_data["filtered_df"] = df.copy()
                
                info = data_processor.get_dataset_info(df)
                missing = data_processor.get_missing_report(df)
                preview = df.head(10)
                
                return info, missing, preview
            except Exception as e:
                return f"Error loading data: {str(e)}", "", None
        
        def generate_statistics():
            """Generate summary statistics."""
            df = current_data.get("df")
            if df is None:
                return None, None, None
            
            try:
                num_stats = data_processor.get_numerical_stats(df)
                cat_stats = data_processor.get_categorical_stats(df)
                corr_plot = chart_generator.create_correlation_heatmap(df)
                
                return num_stats, cat_stats, corr_plot
            except Exception as e:
                return None, None, None
        
        def update_filter_options(column):
            """Update filter interface based on selected column."""
            df = current_data.get("df")
            if df is None or column is None:
                return (
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    None, None, [], None, None
                )
            
            col_type = data_processor.get_column_type(df, column)
            
            if col_type == "numerical":
                min_val = float(df[column].min())
                max_val = float(df[column].max())
                return (
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    min_val, max_val, [], None, None
                )
            elif col_type == "categorical":
                unique_vals = df[column].dropna().unique().tolist()
                return (
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(visible=False),
                    None, None, unique_vals, None, None
                )
            elif col_type == "datetime":
                return (
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=True),
                    None, None, [], None, None
                )
            
            return (
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                None, None, [], None, None
            )
        
        def apply_filters(column, min_v, max_v, cat_vals, date_s, date_e):
            """Apply filters to the data."""
            df = current_data.get("df")
            if df is None:
                return "No data loaded", None
            
            try:
                filtered = data_processor.apply_filter(
                    df, column, min_v, max_v, cat_vals, date_s, date_e
                )
                current_data["filtered_df"] = filtered
                
                status = f"Filtered: {len(filtered)} rows (from {len(df)} total)"
                preview = filtered.head(20)
                
                return status, preview
            except Exception as e:
                return f"Error applying filter: {str(e)}", None
        
        def reset_filters():
            """Reset all filters."""
            df = current_data.get("df")
            if df is not None:
                current_data["filtered_df"] = df.copy()
                return f"Filters reset: {len(df)} rows", df.head(20)
            return "No data loaded", None
        
        def update_viz_columns():
            """Update available columns for visualization."""
            df = current_data.get("filtered_df")
            if df is None:
                return gr.update(choices=[]), gr.update(choices=[])
            
            columns = df.columns.tolist()
            return gr.update(choices=columns), gr.update(choices=columns)
        
        def create_chart(viz_type, x_col, y_col, agg):
            """Generate selected chart."""
            df = current_data.get("filtered_df")
            if df is None:
                return None
            
            try:
                return chart_generator.create_chart(df, viz_type, x_col, y_col, agg)
            except Exception as e:
                print(f"Chart error: {str(e)}")
                return None
        
        def export_chart():
            """Export chart as PNG."""
            try:
                chart_generator.export_chart()
                return "Chart exported as 'chart_export.png'"
            except Exception as e:
                return f"Export failed: {str(e)}"
        
        def generate_insights_display():
            """Generate automated insights."""
            df = current_data.get("filtered_df")
            if df is None:
                return "No data loaded", "No data loaded"
            
            try:
                top = insight_generator.find_top_performers(df)
                trends = insight_generator.detect_trends_anomalies(df)
                
                return top, trends
            except Exception as e:
                return f"Error: {str(e)}", f"Error: {str(e)}"
        
        def export_filtered_data():
            """Export filtered data to CSV."""
            df = current_data.get("filtered_df")
            if df is None:
                return "No data to export"
            
            try:
                filename = "filtered_data_export.csv"
                df.to_csv(filename, index=False)
                return f"Data exported as '{filename}' ({len(df)} rows)"
            except Exception as e:
                return f"Export failed: {str(e)}"
        
        # Connect event handlers
        upload_btn.click(
            fn=load_data,
            inputs=[file_input],
            outputs=[dataset_info, missing_info, data_preview]
        ).then(
            fn=lambda: gr.update(choices=current_data["df"].columns.tolist() if current_data["df"] is not None else []),
            outputs=[filter_column]
        ).then(
            fn=update_viz_columns,
            outputs=[x_column, y_column]
        )
        
        stats_btn.click(
            fn=generate_statistics,
            outputs=[numerical_stats, categorical_stats, correlation_plot]
        )
        
        filter_column.change(
            fn=update_filter_options,
            inputs=[filter_column],
            outputs=[
                numerical_filter, categorical_filter, date_filter,
                num_min, num_max, cat_values, date_start, date_end
            ]
        )
        
        apply_filter_btn.click(
            fn=apply_filters,
            inputs=[filter_column, num_min, num_max, cat_values, date_start, date_end],
            outputs=[filter_status, filtered_preview]
        ).then(
            fn=update_viz_columns,
            outputs=[x_column, y_column]
        )
        
        reset_filter_btn.click(
            fn=reset_filters,
            outputs=[filter_status, filtered_preview]
        ).then(
            fn=update_viz_columns,
            outputs=[x_column, y_column]
        )
        
        plot_btn.click(
            fn=create_chart,
            inputs=[viz_type, x_column, y_column, agg_method],
            outputs=[chart_output]
        )
        
        export_chart_btn.click(
            fn=export_chart,
            outputs=[export_status]
        )
        
        generate_insights_btn.click(
            fn=generate_insights_display,
            outputs=[top_performers, trends_anomalies]
        )
        
        export_data_btn.click(
            fn=export_filtered_data,
            outputs=[export_data_status]
        )
    
    return demo

if __name__ == "__main__":
    demo = create_dashboard()
    demo.launch(share=True)
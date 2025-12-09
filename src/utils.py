"""
Utility functions for Predictive Maintenance
"""
try:
    import pandas as pd
except Exception:
    pd = None
import numpy as np
import os
import json
from datetime import datetime

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    import seaborn as sns
except Exception:
    sns = None

def setup_visualization():
    """Setup matplotlib and seaborn styles"""
    if plt is None or sns is None:
        print("⚠️ matplotlib or seaborn not available; skipping visualization setup.")
        return
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = [12, 8]
    plt.rcParams['font.size'] = 12

def save_results(metrics, filename='results/reports/model_results.json'):
    """Save model results to JSON file"""
    os.makedirs(os.path.dirname(filename) or 'results/reports', exist_ok=True)
    
    # Convert numpy types to Python native types
    def convert_to_native(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        else:
            return obj
    
    metrics_native = convert_to_native(metrics)
    
    with open(filename, 'w') as f:
        json.dump(metrics_native, f, indent=4)
    
    print(f"✅ Results saved to {filename}")

def print_project_summary(df, metrics):
    """Print a comprehensive project summary"""
    print("\n" + "="*60)
    print("📋 PROJECT SUMMARY")
    print("="*60)
    
    if pd is not None and hasattr(df, "shape"):
        print(f"\n📊 Dataset Information:")
        print(f"   Total samples: {df.shape[0]:,}")
        print(f"   Total features: {df.shape[1]}")
        
        if hasattr(df, "columns") and 'Machine_failure' in df.columns:
            failures = df['Machine_failure'].sum()
            failure_rate = (failures / len(df)) * 100
            print(f"   Machine failures: {failures} ({failure_rate:.2f}%)")
    else:
        print("\n📊 Dataset Information: pandas not available or df not a pandas object; skipping detailed dataset info.")
    
    print(f"\n🤖 Model Performance:")
    for model_name, model_metrics in (metrics or {}).items():
        if isinstance(model_metrics, dict):
            print(f"\n   {model_name}:")
            for metric_name, value in model_metrics.items():
                if metric_name != 'model':
                    try:
                        print(f"     {metric_name}: {value:.4f}")
                    except Exception:
                        print(f"     {metric_name}: {value}")
    
    print("\n✅ Predictive Maintenance System Ready!")
    print("="*60)

def create_eda_report(df, save_path='results/reports/eda_report.txt'):
    """Create an exploratory data analysis report"""
    os.makedirs(os.path.dirname(save_path) or 'results/reports', exist_ok=True)
    
    with open(save_path, 'w') as f:
        f.write("Exploratory Data Analysis Report\n")
        f.write("="*50 + "\n\n")
        
        f.write(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        if pd is not None and hasattr(df, "shape"):
            f.write("1. DATASET OVERVIEW\n")
            f.write(f"   Total rows: {df.shape[0]}\n")
            f.write(f"   Total columns: {df.shape[1]}\n")
            try:
                f.write(f"   Memory usage: {df.memory_usage().sum() / 1024**2:.2f} MB\n\n")
            except Exception:
                f.write("   Memory usage: N/A\n\n")
            
            f.write("2. DATA TYPES\n")
            try:
                for dtype, count in df.dtypes.value_counts().items():
                    f.write(f"   {dtype}: {count} columns\n")
            except Exception:
                f.write("   Data types: N/A\n")
            
            f.write("\n3. MISSING VALUES\n")
            try:
                missing = df.isnull().sum()
                if missing.sum() == 0:
                    f.write("   No missing values found\n")
                else:
                    for col, count in missing[missing > 0].items():
                        f.write(f"   {col}: {count} missing ({count/len(df)*100:.2f}%)\n")
            except Exception:
                f.write("   Missing values: N/A\n")
            
            f.write("\n4. BASIC STATISTICS\n")
            try:
                f.write(df.describe().to_string())
            except Exception:
                f.write("   Basic statistics: N/A\n")
        else:
            f.write("Dataset not available or pandas not installed; cannot generate full EDA.\n")
    
    print(f"✅ EDA report saved to {save_path}")
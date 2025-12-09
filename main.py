"""
Main script for Predictive Maintenance Project
"""
import sys
try:
    import yaml  # type: ignore[import-not-found]
except ImportError:
    print("Error: required package 'PyYAML' is not installed. Install it with: pip install pyyaml")
    sys.exit(1)
try:
    import pandas as pd  # type: ignore[import-not-found]
except ImportError:
    print("Error: required package 'pandas' is not installed. Install it with: pip install pandas")
    sys.exit(1)
import numpy as np
from src.data_preprocessing import load_and_clean_data, preprocess_data, check_data_quality
from src.feature_engineering import create_features
from src.model_training import train_model
from src.utils import print_project_summary, save_results, create_eda_report
import warnings
warnings.filterwarnings('ignore')

def main():
    print("="*60)
    print("🚀 PREDICTIVE MAINTENANCE SYSTEM")
    print("="*60)
    
    # Load configuration
    try:
        with open('config.yaml', 'r') as file:
            config = yaml.safe_load(file)
        print("✅ Configuration loaded")
    except FileNotFoundError:
        print("⚠️  config.yaml not found, using default configuration")
        config = {
            'data': {
                'raw_path': 'data/raw/predictive_maintenance.csv',
                'processed_path': 'data/processed/cleaned_data.csv'
            },
            'model': {
                'test_size': 0.2,
                'random_state': 42,
                'target_column': 'Machine_failure'
            },
            'features': {
                'numeric_columns': ['Air_temperature_K', 'Process_temperature_K', 
                                   'Rotational_speed_rpm', 'Torque_Nm', 'Tool_wear_min'],
                'categorical_columns': ['Type']
            }
        }
    
    # Step 1: Load and clean data
    print("\n📊 STEP 1: Loading and cleaning data...")
    df = load_and_clean_data(config)
    df = check_data_quality(df)
    
    # Create EDA report
    create_eda_report(df)
    
    # Step 2: Preprocess data
    print("\n🔧 STEP 2: Preprocessing data...")
    df_processed = preprocess_data(df, config)
    
    # Save processed data
    df_processed.to_csv(config['data']['processed_path'], index=False)
    print(f"✅ Processed data saved to {config['data']['processed_path']}")
    
    # Step 3: Feature engineering
    print("\n⚙️ STEP 3: Feature engineering...")
    df_features = create_features(df_processed, config)
    
    # Step 4: Train model
    print("\n🤖 STEP 4: Training predictive model...")
    model, results = train_model(df_features, config)
    
    # Step 5: Save results and display summary
    print("\n💾 STEP 5: Saving results...")
    save_results(results)
    
    # Print project summary
    print_project_summary(df_features, results)
    
    print("\n🎉 Predictive Maintenance System completed successfully!")
    print("="*60)

if __name__ == "__main__":
    main()
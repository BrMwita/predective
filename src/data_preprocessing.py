"""
Data preprocessing module for Predictive Maintenance
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_and_clean_data(config):
    """
    Load and clean the predictive maintenance dataset
    """
    try:
        # Load dataset
        df = pd.read_csv(config['data']['raw_path'])
        print(f"✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Display basic info
        print("\n📋 Data Overview:")
        print(df.info())
        print("\n📊 First 5 rows:")
        print(df.head())
        
        return df
    except FileNotFoundError:
        print("❌ Dataset not found! Using synthetic data instead...")
        return create_synthetic_data()

def create_synthetic_data():
    """
    Create synthetic predictive maintenance data if real data is not available
    """
    np.random.seed(42)
    n_samples = 10000
    
    data = {
        'UID': range(1, n_samples + 1),
        'Product_ID': [f'M{i:05d}' for i in range(1, n_samples + 1)],
        'Type': np.random.choice(['L', 'M', 'H'], n_samples, p=[0.3, 0.5, 0.2]),
        'Air_temperature_K': np.random.normal(300, 10, n_samples),
        'Process_temperature_K': np.random.normal(310, 15, n_samples),
        'Rotational_speed_rpm': np.random.normal(1500, 300, n_samples),
        'Torque_Nm': np.random.normal(50, 15, n_samples),
        'Tool_wear_min': np.random.exponential(100, n_samples),
        'Machine_failure': np.random.binomial(1, 0.03, n_samples),  # 3% failure rate
    }
    
    # Create failure types
    failure_types = ['No Failure', 'Heat Dissipation Failure', 'Power Failure', 
                     'Overstrain Failure', 'Tool Wear Failure', 'Random Failures']
    
    data['Failure_Type'] = 'No Failure'
    failure_indices = np.where(data['Machine_failure'] == 1)[0]
    for idx in failure_indices:
        data['Failure_Type'][idx] = np.random.choice(failure_types[1:])
    
    df = pd.DataFrame(data)
    print("✅ Synthetic data created for demonstration")
    return df

def preprocess_data(df, config):
    """
    Preprocess the dataset for modeling
    """
    print("\n🔧 Preprocessing data...")
    
    # Create a copy
    df_processed = df.copy()
    
    # 1. Encode categorical variables
    print("   Step 1: Encoding categorical variables...")
    if 'Type' in df_processed.columns:
        df_processed['Type'] = df_processed['Type'].map({'L': 0, 'M': 1, 'H': 2})
    
    # 2. Create binary target if not exists
    if 'Machine_failure' not in df_processed.columns and 'Failure_Type' in df_processed.columns:
        df_processed['Machine_failure'] = (df_processed['Failure_Type'] != 'No Failure').astype(int)
    
    # 3. Handle missing values
    print("   Step 2: Handling missing values...")
    numeric_cols = config['features']['numeric_columns']
    for col in numeric_cols:
        if col in df_processed.columns:
            if df_processed[col].isnull().any():
                df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    # 4. Remove outliers (optional, based on IQR)
    print("   Step 3: Handling outliers...")
    for col in numeric_cols:
        if col in df_processed.columns:
            Q1 = df_processed[col].quantile(0.25)
            Q3 = df_processed[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df_processed = df_processed[(df_processed[col] >= lower_bound) & 
                                        (df_processed[col] <= upper_bound)]
    
    print(f"   Data shape after preprocessing: {df_processed.shape}")
    return df_processed

def check_data_quality(df):
    """
    Perform data quality checks
    """
    print("\n🔍 Data Quality Check:")
    print(f"   Total rows: {df.shape[0]}")
    print(f"   Total columns: {df.shape[1]}")
    print(f"   Missing values: {df.isnull().sum().sum()}")
    print(f"   Duplicate rows: {df.duplicated().sum()}")
    
    if 'Machine_failure' in df.columns:
        failure_rate = df['Machine_failure'].mean() * 100
        print(f"   Failure rate: {failure_rate:.2f}%")
    
    return df
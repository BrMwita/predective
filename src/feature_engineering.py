"""
Feature engineering module for Predictive Maintenance
"""
import pandas as pd
import numpy as np

def create_features(df, config):
    """
    Create engineered features for predictive maintenance
    """
    print("\n⚙️ Creating engineered features...")
    df_features = df.copy()
    
    # 1. Interaction features
    print("   Step 1: Creating interaction features...")
    numeric_cols = config['features']['numeric_columns']
    
    # Temperature difference
    if 'Air_temperature_K' in df_features.columns and 'Process_temperature_K' in df_features.columns:
        df_features['temp_difference'] = df_features['Process_temperature_K'] - df_features['Air_temperature_K']
    
    # Power-like feature (Rotational speed * Torque)
    if 'Rotational_speed_rpm' in df_features.columns and 'Torque_Nm' in df_features.columns:
        df_features['power_index'] = df_features['Rotational_speed_rpm'] * df_features['Torque_Nm']
    
    # 2. Ratio features
    if 'Tool_wear_min' in df_features.columns and 'Torque_Nm' in df_features.columns:
        df_features['wear_torque_ratio'] = df_features['Tool_wear_min'] / (df_features['Torque_Nm'] + 1)
    
    # 3. Stress indicator
    if all(col in df_features.columns for col in ['Process_temperature_K', 'Rotational_speed_rpm', 'Torque_Nm']):
        df_features['stress_indicator'] = (
            df_features['Process_temperature_K'] * 
            df_features['Rotational_speed_rpm'] * 
            df_features['Torque_Nm']
        ) / 1000000
    
    # 4. Tool wear stages
    if 'Tool_wear_min' in df_features.columns:
        df_features['tool_wear_stage'] = pd.cut(
            df_features['Tool_wear_min'],
            bins=[0, 50, 150, 250, float('inf')],
            labels=['New', 'Moderate', 'High', 'Critical']
        )
        # Encode stages
        df_features['tool_wear_stage_encoded'] = df_features['tool_wear_stage'].cat.codes
    
    # 5. Temperature anomaly
    if 'Air_temperature_K' in df_features.columns:
        temp_mean = df_features['Air_temperature_K'].mean()
        temp_std = df_features['Air_temperature_K'].std()
        df_features['temp_anomaly'] = abs(df_features['Air_temperature_K'] - temp_mean) / temp_std
    
    # 6. Create failure categories if we have Failure_Type
    if 'Failure_Type' in df_features.columns:
        print("   Step 2: Encoding failure types...")
        failure_mapping = {
            'No Failure': 0,
            'Heat Dissipation Failure': 1,
            'Power Failure': 2,
            'Overstrain Failure': 3,
            'Tool Wear Failure': 4,
            'Random Failures': 5
        }
        df_features['failure_type_encoded'] = df_features['Failure_Type'].map(failure_mapping)
    
    print(f"   Original features: {len(numeric_cols)}")
    print(f"   Engineered features: {len(df_features.columns) - len(numeric_cols)}")
    print(f"   Total features: {len(df_features.columns)}")
    
    return df_features

def select_features(df, config):
    """
    Select relevant features for modeling
    """
    # Basic features
    base_features = config['features']['numeric_columns'] + ['Type']
    
    # Engineered features (excluding original ones)
    all_features = list(df.columns)
    engineered_features = [f for f in all_features if f not in base_features and 
                          f not in ['UID', 'Product_ID', 'Machine_failure', 'Failure_Type', 
                                   'failure_type_encoded', 'tool_wear_stage']]
    
    # Combine base and engineered features
    selected_features = base_features + engineered_features
    
    # Ensure they exist in dataframe
    selected_features = [f for f in selected_features if f in df.columns]
    
    print(f"\n🎯 Selected {len(selected_features)} features for modeling:")
    print(f"   Base features: {len(base_features)}")
    print(f"   Engineered features: {len(selected_features) - len(base_features)}")
    
    return selected_features
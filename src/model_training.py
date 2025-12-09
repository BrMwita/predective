"""
Model training module for Predictive Maintenance
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report,
                           roc_auc_score, roc_curve)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

def prepare_data(df, features, target='Machine_failure', config=None):
    """
    Prepare data for training
    """
    print("\n📈 Preparing data for modeling...")
    
    # Ensure target exists
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataframe")
    
    # Prepare X and y
    X = df[features].copy()
    y = df[target].copy()
    
    print(f"   Features shape: {X.shape}")
    print(f"   Target distribution: {y.value_counts().to_dict()}")
    print(f"   Failure rate: {y.mean():.2%}")
    
    # Split data
    test_size = config['model']['test_size'] if config else 0.2
    random_state = config['model']['random_state'] if config else 42
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"   Train set: {X_train.shape}")
    print(f"   Test set: {X_test.shape}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def handle_imbalance(X_train, y_train, method='smote'):
    """
    Handle class imbalance in the training data
    """
    print(f"\n⚖️ Handling class imbalance using {method}...")
    
    print(f"   Before balancing - Class distribution: {pd.Series(y_train).value_counts().to_dict()}")
    
    if method == 'smote':
        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    elif method == 'undersample':
        rus = RandomUnderSampler(random_state=42)
        X_train_balanced, y_train_balanced = rus.fit_resample(X_train, y_train)
    elif method == 'class_weight':
        # Will be handled in model training
        return X_train, y_train
    else:
        return X_train, y_train
    
    print(f"   After balancing - Class distribution: {pd.Series(y_train_balanced).value_counts().to_dict()}")
    
    return X_train_balanced, y_train_balanced

def train_models(X_train, X_test, y_train, y_test, config):
    """
    Train multiple models and compare performance
    """
    print("\n🤖 Training multiple models...")
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(
            class_weight='balanced',
            random_state=config['model']['random_state'],
            max_iter=1000
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=config['model']['random_state'],
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100,
            random_state=config['model']['random_state']
        ),
        'XGBoost': XGBClassifier(
            n_estimators=100,
            random_state=config['model']['random_state'],
            eval_metric='logloss',
            use_label_encoder=False
        )
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n   Training {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'model': model
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
        
        results[name] = metrics
        
        print(f"     Accuracy: {metrics['accuracy']:.4f}")
        print(f"     Precision: {metrics['precision']:.4f}")
        print(f"     Recall: {metrics['recall']:.4f}")
        print(f"     F1-Score: {metrics['f1']:.4f}")
        if 'roc_auc' in metrics:
            print(f"     ROC-AUC: {metrics['roc_auc']:.4f}")
    
    return results

def evaluate_best_model(results, X_test, y_test, feature_names, config):
    """
    Evaluate the best model and create visualizations
    """
    print("\n📊 Evaluating best model...")
    
    # Find best model based on F1-score (balanced metric)
    best_model_name = max(results.keys(), key=lambda x: results[x]['f1'])
    best_model = results[best_model_name]['model']
    best_metrics = results[best_model_name]
    
    print(f"   Best model: {best_model_name}")
    print(f"   Best F1-Score: {best_metrics['f1']:.4f}")
    
    # Make predictions with best model
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None
    
    # Classification report
    print("\n   Classification Report:")
    print("   " + classification_report(y_test, y_pred).replace("\n", "\n   "))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Create visualizations
    create_visualizations(best_model, X_test, y_test, y_pred, y_pred_proba, 
                         cm, feature_names, best_model_name)
    
    # Feature importance
    if hasattr(best_model, 'feature_importances_'):
        print("\n   Top 10 Feature Importances:")
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(feature_importance.head(10).to_string())
        
        # Plot feature importance
        plt.figure(figsize=(10, 6))
        sns.barplot(x='importance', y='feature', data=feature_importance.head(15))
        plt.title(f'Top 15 Feature Importances - {best_model_name}')
        plt.tight_layout()
        plt.savefig('results/figures/feature_importance.png')
        plt.close()
    
    # Save the best model
    save_model(best_model, best_model_name, config)
    
    return best_model, best_metrics

def create_visualizations(model, X_test, y_test, y_pred, y_pred_proba, 
                         cm, feature_names, model_name):
    """
    Create evaluation visualizations
    """
    print("   Creating visualizations...")
    
    os.makedirs('results/figures', exist_ok=True)
    
    # 1. Confusion Matrix Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Failure', 'Failure'],
                yticklabels=['No Failure', 'Failure'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('results/figures/confusion_matrix.png')
    plt.close()
    
    # 2. ROC Curve
    if y_pred_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/figures/roc_curve.png')
        plt.close()
    
    # 3. Feature Importance (if available)
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        indices = np.argsort(importance)[::-1][:10]
        
        plt.figure(figsize=(10, 6))
        plt.title(f'Top 10 Feature Importances - {model_name}')
        plt.bar(range(10), importance[indices])
        plt.xticks(range(10), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('results/figures/top_features.png')
        plt.close()

def save_model(model, model_name, config):
    """
    Save the trained model
    """
    os.makedirs('models', exist_ok=True)
    
    # Create a safe filename
    safe_name = model_name.replace(' ', '_').lower()
    filename = f'models/{safe_name}_model.pkl'
    
    joblib.dump(model, filename)
    print(f"   Model saved as: {filename}")
    
    # Save model metadata
    metadata = {
        'model_name': model_name,
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'config': config
    }
    
    joblib.dump(metadata, f'models/{safe_name}_metadata.pkl')

def train_model(df, config):
    """
    Main training function
    """
    # Feature engineering
    from src.feature_engineering import select_features
    features = select_features(df, config)
    
    # Prepare data
    X_train, X_test, y_train, y_test, scaler = prepare_data(
        df, features, target='Machine_failure', config=config
    )
    
    # Handle imbalance
    X_train_balanced, y_train_balanced = handle_imbalance(
        X_train, y_train, method='smote'
    )
    
    # Train models
    results = train_models(
        X_train_balanced, X_test, y_train_balanced, y_test, config
    )
    
    # Evaluate best model
    best_model, best_metrics = evaluate_best_model(
        results, X_test, y_test, features, config
    )
    
    return best_model, best_metrics
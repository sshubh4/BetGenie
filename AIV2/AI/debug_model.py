import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
import xgboost as xgb

def debug_model_performance():
    print("🔍 DEBUGGING MODEL PERFORMANCE")
    print("="*50)
    
    # Load data
    print("Loading data...")
    start_time = time.time()
    df = pd.read_csv('merged_data.csv', low_memory=False)
    load_time = time.time() - start_time
    
    print(f"✅ Data loaded in {load_time:.2f} seconds")
    print(f"Dataset shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Check missing data
    print("\n🔍 MISSING DATA ANALYSIS:")
    missing_counts = df.isnull().sum()
    completely_missing = missing_counts[missing_counts == len(df)]
    print(f"Columns with ALL missing values: {len(completely_missing)}")
    if len(completely_missing) > 0:
        print("Completely missing columns:")
        for col in completely_missing.index[:10]:  # Show first 10
            print(f"  - {col}")
    
    # Check target variables
    print("\n🎯 TARGET VARIABLE ANALYSIS:")
    
    # Create targets like the model does
    df['total_runs'] = df['home_R'] + df['away_R']
    season_avg = df.groupby('Season')['total_runs'].mean()
    df['season_avg_runs'] = df['Season'].map(season_avg)
    df['over_under_target'] = (df['total_runs'] > df['season_avg_runs']).astype(int)
    df['moneyline_target'] = (df['home_R'] > df['away_R']).astype(int)
    
    print(f"Over/Under distribution: {df['over_under_target'].value_counts().to_dict()}")
    print(f"Moneyline distribution: {df['moneyline_target'].value_counts().to_dict()}")
    print(f"Average total runs: {df['total_runs'].mean():.2f}")
    print(f"Average season baseline: {df['season_avg_runs'].mean():.2f}")
    
    # Check feature quality
    print("\n🔧 FEATURE ANALYSIS:")
    
    # Create a few key features like the model does
    df['home_field_advantage'] = 0.54
    df['is_night_game'] = 1  # Assume all night games since D/N is missing
    df['is_weekend'] = (pd.to_datetime(df['Date']).dt.dayofweek >= 5).astype(int)
    df['month_encoded'] = pd.to_datetime(df['Date']).dt.month
    
    # Simple features for testing
    test_features = ['home_field_advantage', 'is_night_game', 'is_weekend', 'month_encoded']
    
    # Add some numeric features if they exist
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    available_features = [col for col in numeric_cols if col not in ['home_R', 'away_R', 'total_runs', 'over_under_target', 'moneyline_target']][:20]
    
    all_features = test_features + available_features
    print(f"Testing with {len(all_features)} features")
    
    # Check feature quality
    feature_stats = []
    for feature in all_features:
        if feature in df.columns:
            missing_pct = df[feature].isnull().sum() / len(df) * 100
            unique_vals = df[feature].nunique()
            feature_stats.append((feature, missing_pct, unique_vals))
    
    print("Feature quality (top 10):")
    for feature, missing_pct, unique_vals in feature_stats[:10]:
        print(f"  {feature:30s} | Missing: {missing_pct:5.1f}% | Unique: {unique_vals:6d}")
    
    # Test model training speed
    print("\n⚡ TRAINING SPEED TEST:")
    
    # Prepare data
    X = df[all_features].fillna(0)  # Simple fill for testing
    y = df['over_under_target']
    
    # Remove any infinite values
    X = X.replace([np.inf, -np.inf], 0)
    
    print(f"Training data shape: {X.shape}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    # Test different model sizes
    model_configs = [
        ("Tiny", {"n_estimators": 10, "max_depth": 3}),
        ("Small", {"n_estimators": 50, "max_depth": 4}),
        ("Medium", {"n_estimators": 100, "max_depth": 5}),
        ("Large", {"n_estimators": 200, "max_depth": 6}),
    ]
    
    for name, config in model_configs:
        print(f"\n{name} Model ({config}):")
        
        start_time = time.time()
        model = xgb.XGBClassifier(**config, random_state=42)
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        # Predict
        start_time = time.time()
        y_pred = model.predict(X_test)
        predict_time = time.time() - start_time
        
        # Score
        accuracy = (y_pred == y_test).mean()
        
        print(f"  Train time: {train_time:.2f}s")
        print(f"  Predict time: {predict_time:.3f}s")
        print(f"  Accuracy: {accuracy:.3f}")
        
        # Feature importance
        importance = model.feature_importances_
        top_features = sorted(zip(all_features, importance), key=lambda x: x[1], reverse=True)[:5]
        print("  Top features:")
        for feat, imp in top_features:
            print(f"    {feat}: {imp:.4f}")
    
    # Check for potential issues
    print("\n🚨 POTENTIAL ISSUES:")
    
    # 1. Check if data is too easy/obvious
    baseline_accuracy = max(y.value_counts()) / len(y)
    print(f"Baseline accuracy (majority class): {baseline_accuracy:.3f}")
    
    # 2. Check for class imbalance
    class_ratio = min(y.value_counts()) / max(y.value_counts())
    print(f"Class balance ratio: {class_ratio:.3f}")
    
    # 3. Check feature variance
    low_variance_features = []
    for feature in all_features:
        if feature in df.columns:
            variance = df[feature].var()
            if variance < 0.01:
                low_variance_features.append(feature)
    
    if low_variance_features:
        print(f"Low variance features ({len(low_variance_features)}): {low_variance_features[:5]}")
    
    # 4. Check for constant features
    constant_features = []
    for feature in all_features:
        if feature in df.columns:
            if df[feature].nunique() <= 1:
                constant_features.append(feature)
    
    if constant_features:
        print(f"Constant features: {constant_features}")
    
    print("\n" + "="*50)
    print("DEBUG ANALYSIS COMPLETE")
    print("="*50)

if __name__ == "__main__":
    debug_model_performance() 
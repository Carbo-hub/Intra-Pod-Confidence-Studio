import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import json
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# --- CONFIGURATION ---
# Specify the path to your isolated test dataset
TEST_DATA_FILE = 'data_train.csv'  # <--- Update this to your actual test file name
MODEL_DIR = 'models_production' 

def calculate_metrics():
    """
    Calculates and logs performance metrics (RMSE, MAE, MAPE) for the median 
    XGBoost model (q50) using an external test dataset.
    """
    print("Starting Metrics Calculation (External Test Set)...")

    # 1. Resource Verification
    model_path = os.path.join(MODEL_DIR, 'xgb_q50.json')
    if not os.path.exists(model_path):
        print(f"Error: Model '{model_path}' not found.")
        return
    
    if not os.path.exists(TEST_DATA_FILE):
        print(f"Error: Test data file '{TEST_DATA_FILE}' not found.")
        return

    # 2. Data Loading
    print(f"Reading test data from {TEST_DATA_FILE}...")
    try:
        if TEST_DATA_FILE.endswith('.parquet'):
            df = pd.read_parquet(TEST_DATA_FILE)
        else:
            df = pd.read_csv(TEST_DATA_FILE)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    df.columns = df.columns.str.strip()
    print(f"Loaded {len(df)} test samples.")
    
    # 3. Artifact Loading and Data Preparation
    try:
        features = joblib.load(os.path.join(MODEL_DIR, 'features.joblib'))
        cat_features = joblib.load(os.path.join(MODEL_DIR, 'cat_features.joblib'))
        encoder = joblib.load(os.path.join(MODEL_DIR, 'encoder.joblib'))
    except Exception as e:
        print(f"Error loading model artifacts: {e}")
        return

    # Handle missing values for categorical columns
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna('Unknown')
    
    # Verify feature completeness
    missing_cols = [c for c in features if c not in df.columns]
    if missing_cols:
        print(f"Warning: Missing columns in test set: {missing_cols}")
        print("Imputing missing columns with 0. This may affect accuracy.")
        for c in missing_cols: 
            df[c] = 0 

    # Ensure the target variable exists
    if 'spot_impressions' not in df.columns:
        print("Error: Target column 'spot_impressions' not found in the test dataset.")
        return

    X_test = df[features]
    y_test = df['spot_impressions']

    # Categorical Encoding
    if cat_features:
        X_test.loc[:, cat_features] = X_test[cat_features].astype(str)
        try:
            # Transform categorical columns based on the training encoder
            encoded_cols = encoder.transform(X_test[cat_features])
            X_test.loc[:, cat_features] = encoded_cols.astype(int)
        except Exception as e:
            print(f"Encoding Error: {e}")
            print("Tip: The test set likely contains unknown categories not present in the training set.")
            return

    # Convert to category dtype for XGBoost compatibility
    for col in cat_features:
        X_test.loc[:, col] = X_test[col].astype("category")

    # 4. Model Inference
    print("Loading Median Model (q0.50)...")
    model = xgb.XGBRegressor()
    model.load_model(model_path)

    print("Predicting on the full test dataset...")
    y_pred = model.predict(X_test)
    # Apply ReLU to prevent negative impression predictions
    y_pred = np.maximum(y_pred, 0)

    # 5. Metric Calculation
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)

    print("\nRESULTS (External Test Set):")
    print(f"  RMSE: {rmse:,.0f}")
    print(f"  MAE:  {mae:,.0f}")
    print(f"  MAPE: {mape:.2%}")

    # 6. Save Metrics
    metrics_data = {
        "rmse": float(rmse),
        "mae": float(mae),
        "mape": float(mape),
        "test_samples": len(y_test)
    }

    output_path = os.path.join(MODEL_DIR, 'model_metrics.json')
    with open(output_path, 'w') as f:
        json.dump(metrics_data, f)
    
    print(f"\nMetrics successfully saved to: {output_path}")

if __name__ == "__main__":
    calculate_metrics()
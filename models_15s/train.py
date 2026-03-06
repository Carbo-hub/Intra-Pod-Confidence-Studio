import pandas as pd
import xgboost as xgb
import joblib
import os
import numpy as np
from sklearn.preprocessing import OrdinalEncoder

# --- CONFIGURATION ---
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
TRAIN_FILE = 'data_train.csv'
MODEL_DIR = 'models_production'

# Final features for training (X)
FEATURES = [
    'weekday',
    'daypart',
    'network_family',
    'sm_name',
    'program_genre',
    'pod' 
]
TARGET = 'spot_impressions'

if not os.path.exists(MODEL_DIR): 
    os.makedirs(MODEL_DIR)

def train():
    """
    Executes the training pipeline for XGBoost quantile regression and a mean model.
    Handles data loading, categorical encoding, artifact saving, and model training
    with GPU acceleration (CUDA) and automated CPU fallback.
    """
    # --- 1. Data Loading ---
    if not os.path.exists(TRAIN_FILE):
        print(f"Error: {TRAIN_FILE} not found. Please run the data splitting script first.")
        return

    print(f"Loading data from {TRAIN_FILE}...")
    df = pd.read_csv(TRAIN_FILE)
    df.columns = df.columns.str.strip()

    # Validate required columns
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        print(f"Error: Missing columns in the dataset: {missing}")
        return

    # --- 2. Feature and Target Split ---
    X = df[FEATURES].copy()
    y = df[TARGET]

    # --- 3. Preprocessing ---
    print("Encoding categorical features...")
    
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    print(f"  Categorical features: {categorical_cols}")
    print(f"  Numeric features: {[c for c in X.columns if c not in categorical_cols]}")

    # Initialize encoder handling unknown categories safely
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    
    # 1. Cast input data to string for consistent encoding
    # 2. Fit and transform (returns a float array)
    encoded_data = encoder.fit_transform(X[categorical_cols].astype(str))
    
    # 3. CRITICAL FIX: Cast float array to integers. 
    # XGBoost requires integer codes for its native categorical support.
    X.loc[:, categorical_cols] = encoded_data.astype(int)

    # 4. Cast to pandas 'category' dtype for XGBoost
    for col in categorical_cols:
        X.loc[:, col] = X[col].astype("category")

    # --- 4. Save Artifacts ---
    joblib.dump(encoder, os.path.join(MODEL_DIR, 'encoder.joblib'))
    joblib.dump(FEATURES, os.path.join(MODEL_DIR, 'features.joblib'))
    joblib.dump(categorical_cols, os.path.join(MODEL_DIR, 'cat_features.joblib'))
    joblib.dump(QUANTILES, os.path.join(MODEL_DIR, 'quantiles_config.joblib'))
    print("Preprocessing artifacts saved successfully.")

    # --- 5. Training Quantile Models ---
    print(f"Starting training for quantiles: {QUANTILES}")
    
    params = {
        'n_estimators': 1500,       # High number of trees for model capacity
        'learning_rate': 0.03,      # Lower learning rate for better generalization
        'max_depth': 6,             # Tree depth optimized for current data complexity
        'min_child_weight': 5,      # Protection against overfitting on noisy leaves
        'subsample': 0.8,           # Row subsampling for variance reduction
        'colsample_bytree': 0.8,    # Column subsampling for variance reduction
        'tree_method': 'hist',      # Histogram-based algorithm (fast, memory-efficient)
        'device': 'cuda',           # Hardware acceleration
        'n_jobs': -1,
        'enable_categorical': True  # Enable native handling of categorical features
    }

    for q in QUANTILES:
        model_name = f"q{int(q*100):02d}"
        print(f"  Training {model_name}...")
        
        model = xgb.XGBRegressor(
            objective='reg:quantileerror', 
            quantile_alpha=q,
            **params
        )
        
        try:
            model.fit(X, y, verbose=False)
        except Exception as e:
            print(f"  GPU execution failed ({str(e)[:100]}...). Falling back to CPU for {model_name}.")
            model.set_params(device='cpu')
            model.fit(X, y, verbose=False)
            
        model.save_model(os.path.join(MODEL_DIR, f'xgb_{model_name}.json'))

    # --- 6. Training Mean Model (Log-Transformed) ---
    print("Training Mean model (Log-Transformed target)...")
    
    # Log1p transformation stabilizes variance and handles heavy-tailed distributions
    y_log = np.log1p(y) 
    
    mean_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        **params
    )
    
    try:
        mean_model.fit(X, y_log, verbose=False)
    except Exception as e:
        print(f"  GPU execution failed for Mean model ({str(e)[:100]}...). Falling back to CPU.")
        mean_model.set_params(device='cpu')
        mean_model.fit(X, y_log, verbose=False)
        
    mean_model.save_model(os.path.join(MODEL_DIR, 'xgb_mean.json'))

    print("\nSUCCESS: All models trained and saved to the production directory.")

if __name__ == "__main__":
    train()
import pandas as pd
import xgboost as xgb
import joblib
import os
import numpy as np
from sklearn.metrics import mean_absolute_error

# Config
TEST_FILE = 'data_test.csv'
MODEL_DIR = 'models_production/'

def pinball_loss(y_true, y_pred, quantile):
    delta = y_true - y_pred
    return np.mean(np.maximum(quantile * delta, (quantile - 1) * delta))

def evaluate():
    print("Statistical Model Evaluation (Impressions Only)")
    print("-" * 60)
    
    if not os.path.exists(TEST_FILE):
        print(f"Error: {TEST_FILE} not found.")
        return

    # 1. Load Artifacts
    try:
        features = joblib.load(f'{MODEL_DIR}features.joblib')
        cat_features = joblib.load(f'{MODEL_DIR}cat_features.joblib')
        encoder = joblib.load(f'{MODEL_DIR}encoder.joblib')
        quantiles = sorted(joblib.load(f'{MODEL_DIR}quantiles_config.joblib'))
    except Exception as e:
        print(f"Error loading artifacts: {e}")
        return

    # 2. Load Data
    df_test = pd.read_csv(TEST_FILE)
    df_test.columns = df_test.columns.str.strip()
    
    target_col = 'spot_impressions'
    if target_col not in df_test.columns:
        print(f"Error: Column '{target_col}' not found.")
        return

    y_true = df_test[target_col]

    # Preprocessing
    for col in features:
        if col not in df_test.columns: df_test[col] = -1
    
    X_test = df_test[features].copy()

    if cat_features:
        X_test[cat_features] = X_test[cat_features].astype(str)
        # Fix for XGBoost: Convert to int
        encoded_data = encoder.transform(X_test[cat_features])
        X_test[cat_features] = encoded_data.astype(int)
        for col in cat_features: X_test[col] = X_test[col].astype("category")

    print(f"Testing on {len(df_test)} examples...")

    # 3. Generate Predictions
    preds = {}
    for q in quantiles:
        try:
            m = xgb.XGBRegressor()
            m.load_model(f'{MODEL_DIR}xgb_q{int(q*100):02d}.json')
            preds[q] = np.maximum(m.predict(X_test), 0)
        except: pass

    pred_mean = None
    try:
        mm = xgb.XGBRegressor()
        mm.load_model(f'{MODEL_DIR}xgb_mean.json')
        pred_mean = np.maximum(np.expm1(mm.predict(X_test)), 0)
    except: pass

    # 4. Metrics Report
    print("\n" + "="*80)
    print(f"{'METRIC':<45} | {'VALUE':<15} | {'STATUS'}")
    print("="*80)

    # A. Accuracy & Bias
    if pred_mean is not None:
        mae = mean_absolute_error(y_true, pred_mean)
        wape = (mae / y_true.mean()) * 100
        
        bias = np.mean(pred_mean - y_true)
        bias_pct = (bias / y_true.mean()) * 100
        
        bias_status = "Neutral"
        if bias_pct > 5: bias_status = "Over-predicting"
        if bias_pct < -5: bias_status = "Under-predicting"

        print("POINT ACCURACY (Geometric Mean)")
        print(f"{'WAPE (Weighted Error)':<45} | {wape:.2f}% {' '*7} | Lower is better")
        print(f"{'Bias (Systematic Error)':<45} | {bias_pct:+.1f}% {' '*8} | {bias_status}")
        print("-" * 80)

    # B. Sharpness
    if 0.05 in preds and 0.95 in preds:
        widths = preds[0.95] - preds[0.05]
        mpiw = widths.mean() 
        dispersion = mpiw / y_true.median()
        
        status = "Excellent"
        if dispersion > 0.5: status = "Good"
        if dispersion > 1.0: status = "Vague (Wide Range)"
        
        print("SHARPNESS")
        print(f"{'MPIW (Avg 90% Width)':<45} | {mpiw:,.0f}")
        print(f"{'Dispersion Score (Width/Median)':<45} | {dispersion:.2f}x {' '*8} | {status}")
        print("-" * 80)

    # C. Pinball Loss
    losses = []
    for q in quantiles:
        if q in preds:
            losses.append(pinball_loss(y_true, preds[q], q))
    
    if losses:
        avg_pinball = np.mean(losses)
        print("QUANTILE QUALITY")
        print(f"{'Avg Pinball Loss':<45} | {avg_pinball:.2f}")
    
    print("-" * 80)
    
    # D. Calibration
    print("CALIBRATION")
    n = len(quantiles)
    for i in range(n // 2):
        low_q = quantiles[i]
        high_q = quantiles[-(i+1)]
        target_pct = (high_q - low_q) * 100

        if low_q in preds and high_q in preds:
            inside = (y_true >= preds[low_q]) & (y_true <= preds[high_q])
            actual_pct = inside.mean() * 100
            rel_dev = abs(actual_pct - target_pct) / target_pct * 100
            
            status = "Calibrated"
            if rel_dev > 10: status = "Miscalibrated"
            
            label = f"Range {target_pct:.0f}% ({low_q:.3f}-{high_q:.3f})"
            print(f"{label:<45} | {actual_pct:.3f}% (Dev: {rel_dev:.3f}%) | {status}")

    print("-" * 80)

    # E. Sanity Check
    print("SANITY CHECK")
    crossing_count = 0
    total_checks = 0
    sorted_q = sorted(preds.keys())
    
    for i in range(len(sorted_q) - 1):
        q_curr = sorted_q[i]
        q_next = sorted_q[i+1]
        bad_rows = (preds[q_curr] > preds[q_next]).sum()
        crossing_count += bad_rows
        total_checks += len(df_test)

    if total_checks > 0:
        fail_rate = (crossing_count / total_checks) * 100
    else:
        fail_rate = 0

    if crossing_count == 0:
        print(f"{'Crossing Fail Rate':<45} | 0.00% {' '*9} | CLEAN")
    else:
        status = "ACCEPTABLE" if fail_rate < 1.0 else "FAIL"
        print(f"{'Total Violations':<45} | {crossing_count}")
        print(f"{'Crossing Fail Rate':<45} | {fail_rate:.4f}% {' '*7} | {status}")

    print("="*80)

if __name__ == "__main__":
    evaluate()
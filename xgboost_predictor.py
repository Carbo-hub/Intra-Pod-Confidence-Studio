import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
import plotly.graph_objects as go
import json

class XGBoostPredictor:
    """
    A wrapper class for loading and serving XGBoost quantile regression models.
    Handles data preprocessing, categorical encoding, multi-quantile inference,
    and visualization for ad spot success prediction.
    """
    def __init__(self, model_dir):
        """
        Initializes the predictor by loading models and artifacts from the specified directory.
        
        Args:
            model_dir (str): Path to the directory containing saved models, encoders, and configs.
        """
        self.model_dir = model_dir
        self.models = {}
        self.features = []
        self.cat_features = []
        self.encoder = None
        self.quantiles = []
        self.market_stats = {}
        
        self._load_artifacts()

    def _load_artifacts(self):
        """Internal method to load configurations, encoders, and serialized XGBoost models."""
        # Load feature lists and categorical encoders
        self.quantiles = sorted(joblib.load(f'{self.model_dir}/quantiles_config.joblib'))
        self.features = joblib.load(f'{self.model_dir}/features.joblib')
        self.cat_features = joblib.load(f'{self.model_dir}/cat_features.joblib')
        self.encoder = joblib.load(f'{self.model_dir}/encoder.joblib')
        
        # Load baseline statistics (e.g., market median)
        market_stats_path = f'{self.model_dir}/market_stats.json'
        if os.path.exists(market_stats_path):
            with open(market_stats_path, 'r') as f:
                self.market_stats = json.load(f)

        # Load independent XGBoost models for each quantile
        for q in self.quantiles:
            m = xgb.XGBRegressor()
            m.load_model(f'{self.model_dir}/xgb_q{int(q*100):02d}.json')
            self.models[q] = m
            
        # Load the mean regression model (if available)
        mean_model_path = f'{self.model_dir}/xgb_mean.json'
        if os.path.exists(mean_model_path):
            self.mean_model = xgb.XGBRegressor()
            self.mean_model.load_model(mean_model_path)
        else:
            self.mean_model = None

    def predict(self, spot_dict):
        """
        Processes a single ad spot dictionary, runs inference, and returns prediction metrics.
        
        Args:
            spot_dict (dict): Raw input features for a single ad spot.
            
        Returns:
            dict: A dictionary containing the point forecasts, quantiles, and calculated risk metrics.
        """
        # --- 1. Data Preprocessing ---
        df = pd.DataFrame([spot_dict])
        
        # Standardize "Unknown" values
        for col in df.columns:
            if df[col].iloc[0] == "Unknown":
                df[col] = "unknown"

        # Ensure all expected features are present; impute missing ones
        for col in self.features:
            if col not in df.columns: 
                df[col] = 1 if col == 'pod' else 'unknown'
                
        df = df[self.features] 
        
        # Apply categorical encoding mapping
        if self.cat_features:
            df[self.cat_features] = df[self.cat_features].astype(str)
            encoded_cols = self.encoder.transform(df[self.cat_features]).astype(int)
            df[self.cat_features] = encoded_cols

        # Convert encoded columns to categorical types for native XGBoost support
        df_model = df.copy()
        if self.cat_features:
            for col in self.cat_features: 
                df_model[col] = df_model[col].astype("category")

        # --- 2. Model Inference ---
        preds = {}
        # Generate predictions for all quantiles and apply ReLU to prevent negative impressions
        for q in self.quantiles:
            pred = self.models[q].predict(df_model)[0]
            preds[q] = max(0, pred) 
        
        # Calculate mean prediction (reversing log1p transformation used during training)
        pred_mean = 0
        if self.mean_model:
            log_pred = self.mean_model.predict(df_model)[0]
            pred_mean = max(0, np.expm1(log_pred))

        # --- 3. Result Compilation ---
        # Use the 50th percentile (median) as the primary point forecast
        median_val = preds.get(0.50, 0)
        
        return {
            "model_type": "XGBoost",
            "median": median_val,
            "mean": pred_mean,
            "quantiles": preds,
            "baseline": self.market_stats.get('global_median', 0),
            "interval_width_90": preds.get(0.95, 0) - preds.get(0.05, 0),
            "risk_metric": (preds.get(0.95, 0) - preds.get(0.05, 0)) / median_val if median_val > 0 else 0
        }

    def create_figure(self, prediction_result):
        """
        Generates a Plotly Fan Chart illustrating the probability distribution of the forecast.
        
        Args:
            prediction_result (dict): The output dictionary from the `predict` method.
            
        Returns:
            plotly.graph_objects.Figure: The rendered distribution chart.
        """
        preds = prediction_result["quantiles"]
        median = prediction_result["median"]
        mean = prediction_result["mean"]
        baseline = prediction_result["baseline"]
        
        # Sort quantiles for plotting
        sorted_q = sorted(preds.keys())
        y_vals = sorted_q
        x_vals = [preds[q] for q in sorted_q]
        
        fig = go.Figure()
        
        # Add probability fan layers (90% and 50% confidence intervals)
        if 0.05 in preds and 0.95 in preds:
            fig.add_trace(go.Scatter(
                x=[preds[0.05], preds[0.95]], y=[0.05, 0.95],
                fill='toself', mode='none', fillcolor='rgba(173, 216, 230, 0.4)',
                name='90% Range'
            ))
        if 0.25 in preds and 0.75 in preds:
            fig.add_trace(go.Scatter(
                x=[preds[0.25], preds[0.75]], y=[0.25, 0.75],
                fill='toself', mode='none', fillcolor='rgba(0, 0, 139, 0.3)',
                name='50% Range'
            ))

        # Add the main distribution curve
        fig.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode='lines+markers', name='Distribution Curve',
            line=dict(color='#0052cc', width=3, shape='spline')
        ))
        
        # Add reference lines for the median and market baseline
        fig.add_vline(x=median, line_dash="dash", line_color="gray", annotation_text="Median")
        fig.add_vline(x=baseline, line_dash="dot", line_color="orange", annotation_text="Market Base")

        fig.update_layout(
            title="Forecast Distribution (Fan Chart)",
            xaxis_title="Predicted Impressions", 
            yaxis_title="Probability (Quantile)",
            height=400, margin=dict(l=20, r=20, t=30, b=20),
            hovermode="y unified"
        )
        return fig
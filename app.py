import streamlit as st
import pandas as pd
import xgboost as xgb
import joblib
import plotly.graph_objects as go
import os
import shap
import numpy as np
import json

# --- 1. CONFIGURATION & STYLING ---
st.set_page_config(
    page_title="Simulmedia Confidence Studio",
    layout="wide",
    page_icon="📺",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI elements
st.markdown("""
    <style>
    .block-container {padding-top: 1rem;}
    .metric-container {
        border: 1px solid #e0e0e0;
        padding: 15px;
        border-radius: 8px;
        background-color: #ffffff;
        text-align: center;
        height: 150px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }
    .metric-label { font-size: 14px; color: #555; margin-bottom: 5px; }
    .metric-value { font-size: 26px; font-weight: bold; color: #000000; }
    .metric-delta { font-size: 14px; margin-top: 5px; }
    .prob-badge { 
        padding: 5px 12px; 
        border-radius: 15px; 
        background-color: #f0f2f6;
        color: #333; 
        font-weight: bold; 
        display: inline-block; 
        margin-top: 10px;
        font-size: 14px;
        border: 1px solid #ccc;
    }
    .genre-tag {
        background-color: #f0f2f6;
        color: #333333;
        padding: 8px 15px;
        border-radius: 5px;
        border-left: 5px solid #0052cc;
        margin-bottom: 20px;
        font-family: monospace;
        font-weight: 500;
    }
    </style>
""", unsafe_allow_html=True)

# --- 2. CONSTANTS & GENRE MAPPING ---
# Categorizing detailed genres into broader groups for model input
SPORTS = ["Sports event", "Sports non-event", "Sports talk", "Soccer", "Football", "Basketball", "Baseball", "Hockey", "Tennis", "Golf", "Pro wrestling", "Mixed martial arts", "Boxing", "Auto racing", "Motorsports", "Olympics", "Action sports", "Wrestling", "Volleyball", "Gymnastics", "Skiing", "Speed skating", "Rowing", "Triathlon", "Rugby", "Diving", "Skateboarding", "Sailing", "Equestrian", "Motorcycle racing", "Motorcycle", "Horse", "Roller derby"]
NEWS_INFO = ["News", "Newsmagazine", "Public affairs", "Politics", "Consumer", "Interview", "Weather"]
MOVIES_DRAMA = ["Drama", "Crime drama", "Comedy-drama", "Historical drama", "Docudrama", "Miniseries", "Suspense", "Mystery", "Crime", "War", "Military", "Romance", "Romance-comedy", "Horror", "Fantasy", "Science fiction", "Adventure", "Action"]
REALITY_LIFESTYLE = ["Reality", "Cooking", "Home improvement", "House/garden", "Travel", "How-to", "Fashion", "Shopping", "Auction", "Collectibles", "Self improvement"]
KIDS_FAMILY = ["Children", "Family", "Educational", "Dog show", "Animals"]
ENTERTAINMENT_VARIETY = ["Comedy", "Sitcom", "Talk", "Game show", "Variety", "Musical", "Musical comedy", "Entertainment", "Art", "Dance", "Music"]
SPECIAL_OTHER = ["Special", "Event", "Community", "Fundraiser", "Religious", "Biography", "Health", "Nature", "Environment", "Agriculture", "Outdoors", "Fishing", "Hunting", "Aviation", "Auto", "Bus./financial", "Poker", "Card games", "Gaming", "Technology"]
UNKNOWN = ["None", "Unknown", "unknown"]

GENRE_GROUPS = {
    "SPORTS": SPORTS, "NEWS_INFO": NEWS_INFO, "MOVIES_DRAMA": MOVIES_DRAMA,
    "REALITY_LIFESTYLE": REALITY_LIFESTYLE, "KIDS_FAMILY": KIDS_FAMILY,
    "ENTERTAINMENT_VARIETY": ENTERTAINMENT_VARIETY, "SPECIAL_OTHER": SPECIAL_OTHER, "UNKNOWN": UNKNOWN
}
GENRE_TO_GROUP = {genre: group for group, genres in GENRE_GROUPS.items() for genre in genres}
ALL_DETAILED_GENRES = sorted(list(GENRE_TO_GROUP.keys()))

# --- 3. UTILITY FUNCTIONS ---
def human_format(num):
    """
    Formats a numeric value into a human-readable string with unit suffixes (e.g., 1.5K, 2M).
    """
    if num is None or np.isnan(num) or np.isinf(num): 
        return "N/A"
    num = float('{:.3g}'.format(num))
    magnitude = 0
    while abs(num) >= 1000:
        magnitude += 1
        num /= 1000.0
    return '{}{}'.format('{:f}'.format(num).rstrip('0').rstrip('.'), ['', 'K', 'M', 'B'][magnitude])

@st.cache_resource
def load_resources(duration_type):
    """
    Loads XGBoost models, encoders, and baseline lookup tables from the local directory.
    Results are cached by Streamlit to prevent reloading on every user interaction.
    """
    resources = {"error": None}
    xgb_folder = f'models_{duration_type}s/models_production/'
    
    if os.path.exists(xgb_folder):
        try:
            # Load configurations and transformers
            resources["quantiles"] = sorted(joblib.load(f'{xgb_folder}quantiles_config.joblib'))
            resources["features"] = joblib.load(f'{xgb_folder}features.joblib')
            resources["cat_features"] = joblib.load(f'{xgb_folder}cat_features.joblib')
            resources["encoder"] = joblib.load(f'{xgb_folder}encoder.joblib')
            
            # Load quantile regression models
            q_models = {}
            for q in resources["quantiles"]:
                m = xgb.XGBRegressor()
                m.load_model(f'{xgb_folder}xgb_q{int(q*100):02d}.json')
                q_models[q] = m
            resources["xgb_models"] = q_models
            
            # Load mean regression model
            mean_model = xgb.XGBRegressor()
            if os.path.exists(f'{xgb_folder}xgb_mean.json'):
                mean_model.load_model(f'{xgb_folder}xgb_mean.json')
                resources["xgb_mean"] = mean_model
            
            # Initialize SHAP explainer for the median model
            median_q = min(resources["quantiles"], key=lambda x: abs(x - 0.5))
            q_models[median_q].set_params(device='cpu')
            resources["explainer"] = shap.TreeExplainer(q_models[median_q])
            
            # Load baseline lookup table
            if os.path.exists(f'{xgb_folder}baseline_lookup.json'):
                with open(f'{xgb_folder}baseline_lookup.json', 'r') as f:
                    resources["baseline_lookup"] = json.load(f)
            else:
                 resources["baseline_lookup"] = {"__GLOBAL__": 0}
                 
        except Exception as e:
            resources["error"] = f"XGBoost Model Loading Error: {str(e)}"
    else:
        resources["error"] = f"Model directory not found: {xgb_folder}"

    # Load UI drop-down options
    if os.path.exists('options.json'):
        with open('options.json', 'r', encoding='utf-8') as f: 
            resources["options"] = json.load(f)
    else: 
        resources["options"] = {}
        
    return resources

def smart_selectbox(label, col_name, default_options):
    """Helper to create a Streamlit selectbox with fallback options."""
    opts = res["options"].get(col_name, default_options)
    if "Unknown" not in opts and "unknown" not in opts: 
        final_opts = ["Unknown"] + opts
    else: 
        final_opts = opts
    return st.sidebar.selectbox(label, final_opts)

def user_input_features():
    """Collects target feature inputs from the Streamlit sidebar."""
    inputs = {}
    inputs['daypart'] = smart_selectbox('Daypart', 'daypart', ['Prime Time'])
    inputs['weekday'] = smart_selectbox('Weekday', 'weekday', ['Monday'])
    inputs['network_family'] = smart_selectbox('Network Family', 'network_family', ['Top Network'])
    inputs['sm_name'] = smart_selectbox('Station Name', 'sm_name', ['Unknown'])
    
    default_idx = ALL_DETAILED_GENRES.index('Entertainment') if 'Entertainment' in ALL_DETAILED_GENRES else 0
    inputs['ui_genre'] = st.sidebar.selectbox('Program Genre', ALL_DETAILED_GENRES, index=default_idx)
    inputs['pod'] = st.sidebar.slider('Pod Position', 1, 15, 1)
    inputs['cost'] = st.sidebar.number_input('Spot Cost ($)', min_value=0, value=2500, step=100)
    return inputs

# --- 4. SIDEBAR SETUP ---
if os.path.exists("simulmedia.png"): 
    st.sidebar.image("simulmedia.png", width=180)
else: 
    st.sidebar.markdown("**Simulmedia**")

# Duration selection determines which model folder to load
duration = st.sidebar.radio("Ad Format", ["15", "30"], horizontal=True, format_func=lambda x: f"{x}s Spot")

res = load_resources(duration)
if res["error"]:
    st.error(f"System Error: {res['error']}")
    st.stop()
st.sidebar.divider()

input_data = user_input_features()
st.sidebar.divider()

# UI display preferences
view_mode = st.sidebar.radio("Metric Mode", ["Impressions", "CPM ($)"], index=0)
confidence_choice = st.sidebar.selectbox("Confidence Level", ["90% (Standard)", "80% (Likely)", "50% (Core)"], index=0)

# Map confidence selection to quantiles
if "90%" in confidence_choice: 
    sel_low_q, sel_high_q, range_label = 0.05, 0.95, "90% Range"
elif "80%" in confidence_choice: 
    sel_low_q, sel_high_q, range_label = 0.10, 0.90, "80% Range"
else: 
    sel_low_q, sel_high_q, range_label = 0.25, 0.75, "50% Range"


# --- 5. MAIN APPLICATION LOGIC ---
st.title(f"Intra-Pod Confidence Studio ({duration}s)")

if st.sidebar.button('🚀 Analyze Spot', type="primary"):
    
    # 5.1 Data Preparation
    processing_data = input_data.copy()
    selected_detailed_genre = processing_data.pop('ui_genre')
    group_genre = GENRE_TO_GROUP.get(selected_detailed_genre, "SPECIAL_OTHER")
    processing_data['program_genre_mapped'] = group_genre 
    
    st.markdown(f"""
    <div class="genre-tag">
        Running analysis for: <b>{selected_detailed_genre}</b> <br>
        <span style="color:#666; font-size:0.9em">Mapped to Model Group: <b>{group_genre}</b></span>
    </div>""", unsafe_allow_html=True)
    
    # Prepare dataframe for XGBoost
    xg_data = {
        'weekday': processing_data['weekday'], 'daypart': processing_data['daypart'],
        'network_family': processing_data['network_family'], 'sm_name': processing_data['sm_name'],
        'program_genre': group_genre, 'pod': processing_data['pod'] 
    }
    df = pd.DataFrame([xg_data])
    
    # Handle missing features expected by the model
    for col in df.columns:
        if df[col].iloc[0] == "Unknown": df[col] = "unknown"
    for col in res["features"]:
        if col not in df.columns: df[col] = 1 if col == 'pod' else 'unknown'
    df = df[res["features"]]
    
    # Categorical encoding
    if res["cat_features"]:
        df[res["cat_features"]] = df[res["cat_features"]].astype(str)
        encoded_cols = res["encoder"].transform(df[res["cat_features"]]).astype(int)
        df[res["cat_features"]] = encoded_cols
    
    df_model = df.copy()
    for col in res["cat_features"]: 
        df_model[col] = df_model[col].astype("category")
    
    # 5.2 Model Inference
    # Predict quantiles
    raw_preds = [res["xgb_models"][q].predict(df_model)[0] for q in res["quantiles"]]
    sorted_preds = np.sort(raw_preds)
    sorted_preds = np.maximum(sorted_preds, 0)
    imp_dict = {q: p for q, p in zip(res["quantiles"], sorted_preds)}
    
    # Predict mean
    val_mean = 0
    if "xgb_mean" in res:
        log_pred = res["xgb_mean"].predict(df_model)[0]
        val_mean = max(0, np.expm1(log_pred))

    # 5.3 Baseline Lookup & Risk Calculation
    lookup = res["baseline_lookup"]
    sm, dp = xg_data['sm_name'], xg_data['daypart']
    if sm in lookup and dp in lookup[sm]: 
        val_baseline = lookup[sm][dp]
    elif "__FALLBACK_DAYPART__" in lookup and dp in lookup["__FALLBACK_DAYPART__"]: 
        val_baseline = lookup["__FALLBACK_DAYPART__"][dp]
    else: 
        val_baseline = lookup.get("__GLOBAL__", 0)
    
    val_median = imp_dict[0.50]
    cost = processing_data['cost']

    # Interpolate probability of underperforming against the baseline
    prob_underperform = np.interp(val_baseline, sorted_preds, res["quantiles"])
    
    # Configure display values based on selected metric mode
    if view_mode == "Impressions":
        final_dict = imp_dict
        display_val = val_median
        display_mean = val_mean
        display_base = val_baseline
        format_func = human_format
        y_axis_title = "Predicted Impressions"
    else:
        def to_cpm(imp): return (cost / imp * 1000) if imp > 10 else 0
        final_dict = {q: to_cpm(imp_dict[q]) for q in res["quantiles"]}
        display_val = final_dict[0.50]
        display_mean = to_cpm(val_mean)
        display_base = to_cpm(val_baseline)
        format_func = lambda x: f"${x:.2f}"
        y_axis_title = "Predicted CPM ($)"

    # 5.4 UI Rendering: Top Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-container"><div class="metric-label">Typical (Median)</div>
        <div class="metric-value">{format_func(display_val)}</div></div>""", unsafe_allow_html=True)
    with c2:
        diff = display_mean - display_base
        color = "green" if (diff > 0 and view_mode == "Impressions") else "red"
        st.markdown(f"""<div class="metric-container"><div class="metric-label">Geometric Mean</div>
        <div class="metric-value">{format_func(display_mean)}</div>
        <div class="metric-delta" style="color: {color}">{format_func(abs(diff))} vs Base</div></div>""", unsafe_allow_html=True)
    with c3:
        mn, mx = final_dict[sel_low_q], final_dict[sel_high_q]
        if view_mode == "CPM ($)": mn, mx = min(mn, mx), max(mn, mx) 
        st.markdown(f"""<div class="metric-container"><div class="metric-label">{range_label}</div>
        <div class="metric-value" style="font-size: 20px">{format_func(mn)} - {format_func(mx)}</div></div>""", unsafe_allow_html=True)
    with c4:
            st.markdown(f"""<div class="metric-container"><div class="metric-label">Risk (Prob &lt; Base)</div>
        <div class="prob-badge">{prob_underperform:.1%}</div>
        <div class="metric-label" style="font-size: 12px; margin-top:5px">Chance to miss target</div></div>""", unsafe_allow_html=True)

    st.divider()
    
    # 5.5 UI Rendering: Charts
    col_chart, col_shap = st.columns([2, 1])
    
    with col_chart:
        st.subheader("Probability Distribution (Fan Chart)")
        fig = go.Figure()
        
        # Plot Confidence Intervals
        if 0.05 in final_dict:
            fig.add_trace(go.Scatter(x=[final_dict[0.05], final_dict[0.95]], y=[0.05, 0.95], fill='toself', mode='none', fillcolor='rgba(173, 216, 230, 0.4)', name='90% Range'))
        if 0.25 in final_dict:
            fig.add_trace(go.Scatter(x=[final_dict[0.25], final_dict[0.75]], y=[0.25, 0.75], fill='toself', mode='none', fillcolor='rgba(0, 0, 139, 0.3)', name='50% Range'))
        
        # Plot Distribution Curve
        fig.add_trace(go.Scatter(x=list(final_dict.values()), y=list(final_dict.keys()), mode='lines+markers', name='Distribution Curve', line=dict(color='#0052cc', width=3)))
        
        # Add Reference Lines to Legend
        fig.add_trace(go.Scatter(x=[display_val, display_val], y=[0, 1], mode='lines', name='Median', line=dict(color="gray", width=2, dash="dash")))
        fig.add_trace(go.Scatter(x=[display_base, display_base], y=[0, 1], mode='lines', name='Historical Baseline', line=dict(color="orange", width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=[display_mean, display_mean], y=[0, 1], mode='lines', name='Geometric Mean', line=dict(color="red", width=2, dash="dash")))
        
        fig.update_layout(xaxis_title=y_axis_title, yaxis_title="Probability", height=450, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_shap:
        st.subheader("Key Drivers")
        try:
            # Generate SHAP values for feature importance
            df_shap = df.copy() 
            shap_values = res["explainer"](df_shap)[0]
            impacts = pd.Series(shap_values.values, index=res["features"])
            
            # Filter top positive and negative drivers
            top_pos = impacts[impacts > 0].sort_values(ascending=False).head(4)
            top_neg = impacts[impacts < 0].sort_values(ascending=True).head(4)
            combined = pd.concat([top_pos, top_neg])
            
            # Plot SHAP waterfall/bar chart
            fig_shap = go.Figure()
            fig_shap.add_trace(go.Bar(y=combined.index, x=combined.values, orientation='h', marker=dict(color=combined.values, colorscale=['#ff4b4b', '#21c354'], cmid=0)))
            fig_shap.update_layout(height=400)
            st.plotly_chart(fig_shap, use_container_width=True)
        except Exception as e: 
            st.info("Drivers unavailable for this prediction.")

else:
    st.info("👈 Select parameters from the sidebar and click 'Analyze Spot'.")
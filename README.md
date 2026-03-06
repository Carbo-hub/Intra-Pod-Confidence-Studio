# Intra-Pod Confidence Studio

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://intra-pod-confidence-studio.streamlit.app/)

## Overview
The **Intra-Pod Confidence Studio** is a machine learning tool designed to forecast ad spot impressions and model intra-pod variability. 

Instead of providing just a single point prediction, this tool builds risk models and confidence intervals for spot impressions. This helps advertisers and media planners understand the uncertainty and risks associated with specific ad slots (spots) within a commercial break (pod).

## Core Technology
The predictive engine is built entirely on **XGBoost**. It utilizes quantile regression to generate probabilistic forecasts (e.g., 50%, 80%, and 90% confidence ranges) alongside a log-transformed mean regression model. The architecture is optimized for performance and handles categorical data efficiently.

## Running the Demo

1. **Install dependencies:**
   Ensure you have Python installed, then install the required packages:
   ```bash
   pip install -r requirements.txt
2. **Launch the Web Interface:**
    Start the interactive Streamlit dashboard by running:
   ```bash
   streamlit run app.py

## Dataset & Data Pipeline
Due to GitHub's file size constraints, the full 2 GB dataset used for training is hosted externally. 
**[Download Full Dataset from Google Drive](https://drive.google.com/drive/folders/1Wf2_75e9DfUg84vGGZOp-YMKNC-3Tnt9?usp=sharing)**

For demonstration, testing, and peer-review purposes, two lightweight subsets (54 MB and 38 MB) are included directly in this repository. These are fully compatible with the provided `app.py` and are sufficient to run the local Streamlit dashboard and evaluate the model's inference capabilities.

import pandas as pd
import os

# --- CONFIGURATION ---
INPUT_FILE = 'dataset_15s_clean.csv'
OUTPUT_FILE = 'dataset_15s_minimal.csv'

# Strict list of columns required for the XGBoost model.
# CatBoost-specific features have been explicitly removed.
KEEP_COLUMNS = [
    'weekday',
    'daypart',
    'network_family',
    'sm_name',
    'program_genre', 
    'pod',              
    'spot_impressions'
]

def filter_data():
    """
    Cleans and filters the raw dataset to keep only the features 
    required for training the XGBoost model. Removes missing targets 
    and standardizes textual data to prevent encoding mismatch.
    """
    if not os.path.exists(INPUT_FILE):
        print(f"Error: File '{INPUT_FILE}' not found.")
        return

    print(f"Reading dataset from {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    
    # 1. Strip whitespace from column names
    df.columns = df.columns.str.strip()

    # 2. Verify required columns exist
    missing = [c for c in KEEP_COLUMNS if c not in df.columns]
    if missing:
        # Fallback for genre naming discrepancy 
        if 'program_genre' in missing and 'program_genre_grouped' in df.columns:
            print("Note: Found 'program_genre_grouped'. Renaming it to 'program_genre' for XGBoost compatibility.")
            df.rename(columns={'program_genre_grouped': 'program_genre'}, inplace=True)
            missing.remove('program_genre')
        
        if missing:
            print(f"Error: The following required columns are missing in the dataset: {missing}")
            return

    # 3. Filter out unnecessary columns
    df_filtered = df[KEEP_COLUMNS].copy()

    # 4. Clean text fields (strip trailing/leading spaces to prevent encoding duplicates)
    str_cols = ['weekday', 'daypart', 'network_family', 'sm_name', 'program_genre']
    for col in str_cols:
        if col in df_filtered.columns:
            df_filtered[col] = df_filtered[col].astype(str).str.strip()

    # 5. Remove rows with missing or invalid targets
    df_filtered = df_filtered.dropna(subset=['spot_impressions'])
    df_filtered = df_filtered[df_filtered['spot_impressions'] > 0]

    # 6. Save the cleaned dataset
    df_filtered.to_csv(OUTPUT_FILE, index=False)
    
    print("-" * 30)
    print(f"Success! Filtered dataset saved to {OUTPUT_FILE}")
    print(f"Total rows: {len(df_filtered)}")
    print(f"Columns kept: {df_filtered.columns.tolist()}")
    print("-" * 30)

if __name__ == "__main__":
    filter_data()
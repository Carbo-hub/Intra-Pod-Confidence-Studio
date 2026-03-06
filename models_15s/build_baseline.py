import pandas as pd
import json
import os

DATA_FILE = 'dataset_15s.csv' 

OUTPUT_DIR = 'models_production/'
OUTPUT_FILE = 'baseline_lookup.json'

def build_baseline():
    print("Starting Baseline Calculation...")

    if not os.path.exists(DATA_FILE):
        print(f"Error: Data file '{DATA_FILE}' not found.")
        return
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created directory: {OUTPUT_DIR}")

    print(f"Reading {DATA_FILE}...")
    
    df = pd.read_csv(DATA_FILE)

    df.columns = df.columns.str.strip()

    required_cols = ['sm_name', 'daypart', 'spot_impressions']
    for col in required_cols:
        if col not in df.columns:
            print(f"Error: Column '{col}' is missing in the dataset.")
            return

    print(f"   Loaded {len(df)} rows. Aggregating history...")

    grouped_exact = df.groupby(['sm_name', 'daypart'])['spot_impressions'].mean()
    
    grouped_fallback = df.groupby('daypart')['spot_impressions'].mean()
    
    global_mean = df['spot_impressions'].mean()

    lookup_table = {}

    for (station, daypart), val in grouped_exact.items():
        if station not in lookup_table:
            lookup_table[station] = {}
        lookup_table[station][daypart] = float(val)

    lookup_table["__FALLBACK_DAYPART__"] = {
        dp: float(val) for dp, val in grouped_fallback.items()
    }

    lookup_table["__GLOBAL__"] = float(global_mean)

    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    with open(output_path, 'w') as f:
        json.dump(lookup_table, f)

    print("-" * 40)
    print(f"Success! Baseline lookup saved to: {output_path}")
    print(f"   - Unique Stations: {len(grouped_exact.index.get_level_values(0).unique())}")
    print(f"   - Global Mean: {global_mean:,.0f}")
    print("-" * 40)

if __name__ == "__main__":
    build_baseline()
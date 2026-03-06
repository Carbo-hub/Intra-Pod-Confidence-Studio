import pandas as pd
import os

# --- CONFIGURATION ---
INPUT_FILE = 'dataset_30s_clean.csv'
REPORT_FILE = 'columns_report.csv'

def analyze_dataset():
    """
    Analyzes the dataset and generates a summary report of all columns.
    Includes data types, unique value counts, and top 3 most frequent examples.
    Useful for identifying and dropping irrelevant columns (e.g., IDs, constants).
    """
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    print(f"Loading dataset from {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    
    report_data = []
    
    for col in df.columns:
        # Count unique values
        unique_count = df[col].nunique()
        # Determine data type
        dtype = str(df[col].dtype)
        # Extract top 3 most frequent examples
        examples = df[col].value_counts().head(3).index.tolist()
        
        report_data.append({
            'Column Name': col,
            'Type': dtype,
            'Unique Values Count': unique_count,
            'Examples': str(examples)
        })
    
    report_df = pd.DataFrame(report_data)
    report_df.to_csv(REPORT_FILE, index=False)
    
    print(f"Report successfully saved to {REPORT_FILE}")
    print(f"Total rows in dataset: {len(df)}")
    print("Tip: Open the report file to identify useless columns before filtering.")

if __name__ == "__main__":
    analyze_dataset()
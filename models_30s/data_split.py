import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Configuration
INPUT_FILE = 'dataset_30s.csv'
TRAIN_FILE = 'data_train.csv'
TEST_FILE = 'data_test.csv'
TEST_SIZE = 0.10

def split_dataset():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: File {INPUT_FILE} not found.")
        return

    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    df.columns = df.columns.str.strip()
    
    print(f"Total rows: {len(df)}")

    # Splitting data
    print(f"Splitting: 90% Train / 10% Test...")
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=42, shuffle=True)

    # Saving files
    print("Saving files...")
    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    print("Done.")
    print(f"Train set saved to '{TRAIN_FILE}' ({len(train_df)} rows)")
    print(f"Test set saved to '{TEST_FILE}' ({len(test_df)} rows)")

if __name__ == "__main__":
    split_dataset()
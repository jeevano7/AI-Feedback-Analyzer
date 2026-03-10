# filename: 2_convert_to_jsonl.py (Version 3.0 - Dual-Task with Summary)

import pandas as pd
import json
from sklearn.model_selection import train_test_split

print("Starting Step 2: Converting CSV and Performing a Stratified Split for a Dual-Task Model...")

# --- CONFIGURATION ---
INPUT_FILENAME = 'text_summary.csv' # <-- IMPORTANT: Using the new V2 file
TRAINING_OUTPUT = 'training_dataset_v2.jsonl'
TESTING_OUTPUT = 'testing_dataset_v2.jsonl'
TEST_SET_SIZE = 0.20
RANDOM_STATE = 42

# --- LOAD AND VALIDATE ---
try:
    df = pd.read_csv(INPUT_FILENAME)
except FileNotFoundError:
    print(f"\n❌ Error: The file '{INPUT_FILENAME}' was not found.")
    print("Please complete the manual labeling AND summarizing step and save the file with that exact name.")
    exit()

# NEW VALIDATION: Check for all three required columns
required_columns = ['cleaned_text', 'category', 'summary']
if not all(col in df.columns for col in required_columns):
    print(f"\n❌ Error: The CSV must contain the following columns: {required_columns}")
    exit()

# Drop rows where essential data is missing
df.dropna(subset=required_columns, inplace=True)
df = df[df['category'] != '']
df = df[df['summary'] != '']
print(f"Loaded {len(df)} total labeled and summarized records.")

# --- PERFORM STRATIFIED SPLIT ---
train_df, test_df = train_test_split(
    df,
    test_size=TEST_SET_SIZE,
    random_state=RANDOM_STATE,
    stratify=df['category'] # We still stratify by category to ensure balance
)

print(f"\nSplitting data: {1-TEST_SET_SIZE:.0%} for Training, {TEST_SET_SIZE:.0%} for Testing.")
print(f"Training set size: {len(train_df)} records")
print(f"Testing set size: {len(test_df)} records")

# --- DEFINE THE CONVERSION FUNCTION (NOW INCLUDES SUMMARY) ---
def df_to_jsonl(dataframe, filename):
    """Converts a pandas DataFrame with text, category, and summary to a JSONL file."""
    records_written = 0
    with open(filename, 'w') as f:
        for index, row in dataframe.iterrows():
            json_record = {
                "text": row['cleaned_text'],
                "category": row['category'],
                "summary": row['summary'] # <-- Adding the new summary field
            }
            f.write(json.dumps(json_record) + '\n')
            records_written += 1
    return records_written

# --- CONVERT AND SAVE BOTH FILES ---
print("\nConverting training data...")
train_count = df_to_jsonl(train_df, TRAINING_OUTPUT)
print(f"✅ Saved {train_count} records to '{TRAINING_OUTPUT}'")

print("\nConverting testing data...")
test_count = df_to_jsonl(test_df, TESTING_OUTPUT)
print(f"✅ Saved {test_count} records to '{TESTING_OUTPUT}'")

print("-" * 40)
print("📊 Dataset Split Validation (Distribution of 'category'):")
print("-" * 40)
print("Original Dataset:\n" + str(df['category'].value_counts(normalize=True).mul(100).round(1)))
print("\nTraining Set:\n" + str(train_df['category'].value_counts(normalize=True).mul(100).round(1)))
print("\nTesting Set:\n" + str(test_df['category'].value_counts(normalize=True).mul(100).round(1)))

print("\n🎉 Data preparation for the dual-task model is now complete! 🎉")
print("You are ready to proceed with fine-tuning.")
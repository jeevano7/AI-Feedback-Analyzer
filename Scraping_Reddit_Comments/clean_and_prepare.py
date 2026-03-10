import pandas as pd
import re

print("Starting the data cleaning process...")

# --- LOAD RAW DATA ---
# We will load the reddit comments. If you also have the Play Store data,
# you can load it here and combine them.
try:
    reddit_df = pd.read_csv('reddit_comments.csv')
    print(f"Loaded {len(reddit_df)} rows from reddit_comments.csv")
except FileNotFoundError:
    print("reddit_comments.csv not found. Skipping.")
    reddit_df = pd.DataFrame()

# You can add the Google Play scraper output here too if you have it
# try:
#     playstore_df = pd.read_csv('google_play_reviews.csv')
#     # Rename 'content' column to 'text' to match reddit_df
#     playstore_df = playstore_df.rename(columns={'content': 'text'})
#     print(f"Loaded {len(playstore_df)} rows from google_play_reviews.csv")
# except FileNotFoundError:
#     playstore_df = pd.DataFrame()

# Combine all data sources into one DataFrame
# df = pd.concat([reddit_df, playstore_df], ignore_index=True)
df = reddit_df # For now, we'll just use the Reddit data

# --- DEFINE CLEANING FUNCTION ---
def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # 1. Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # 2. Remove user mentions and subreddit links (e.g., /u/user, /r/subreddit)
    text = re.sub(r'\/u\/\w+|\/r\/\w+', '', text)
    
    # 3. Remove bot messages
    if 'i am a bot' in text.lower() or 'action was performed automatically' in text.lower():
        return ""
        
    # 4. Remove special markdown characters like quotes, asterisks, etc.
    text = re.sub(r'\[.*?\]\(.*?\)|\*|>', '', text) # Removes links like [text](url) and *, >
    
    # 5. Remove '[deleted]' and '[removed]' placeholders
    if text.strip() == '[deleted]' or text.strip() == '[removed]':
        return ""
        
    # 6. Remove extra whitespace and newlines
    text = ' '.join(text.split())
    
    return text.strip()

# --- APPLY CLEANING ---
print("Applying cleaning function to all text...")
df['cleaned_text'] = df['text'].apply(clean_text)

# --- FINALIZE DATAFRAME ---
# Remove rows where the cleaned text is empty
df.dropna(subset=['cleaned_text'], inplace=True)
df = df[df['cleaned_text'] != '']

# Remove duplicate comments
df.drop_duplicates(subset=['cleaned_text'], inplace=True)

# Select only the column we need for labeling
final_df = df[['cleaned_text']]

# --- SAVE CLEANED DATA ---
output_filename = 'cleaned_for_labeling.csv'
final_df.to_csv(output_filename, index=False)

print("-" * 30)
print(f"Cleaning complete! 🎉")
print(f"Saved {len(final_df)} clean, unique comments to '{output_filename}'.")
print("Your next step is to open this file and start labeling.")
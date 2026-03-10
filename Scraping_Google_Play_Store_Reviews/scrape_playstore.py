import pandas as pd
from google_play_scraper import reviews, Sort

print("Starting to scrape Google Play Store reviews...")

# --- CONFIGURATION ---
APP_ID = 'com.instagram.android'  # Instagram's app ID   //'com.grofers.customerapp'

# --- SCRAPING ---
result, continuation_token = reviews(
    APP_ID,
    lang='en',
    country='us',
    sort=Sort.NEWEST,
    count=1000
)

print(f"Successfully scraped {len(result)} reviews.")

# --- DATA PROCESSING ---
df = pd.DataFrame(result)
df = df[['content', 'score']]  # Keep only relevant columns

# --- FILTERING FOR BUG-RELATED REVIEWS ---
KEYWORDS = ['bug', 'crash', 'issue', 'not working', 'broken', 'glitch', 'freeze', 'lag', 'error']
df_filtered = df[df['content'].str.contains('|'.join(KEYWORDS), case=False, na=False)]

print(f"Filtered {len(df_filtered)} relevant reviews mentioning bugs or issues.")

# --- SAVING THE DATA ---
output_filename = 'google_play_reviews.csv'
df_filtered.to_csv(output_filename, index=False)

print(f"Filtered data saved to {output_filename}")
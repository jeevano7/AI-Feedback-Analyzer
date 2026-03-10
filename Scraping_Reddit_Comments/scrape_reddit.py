import praw
import pandas as pd

print("Starting to scrape Reddit comments...")

# --- CONFIGURATION ---
CLIENT_ID = "MHGqjXLDFlR-Uc3jvwG0TQ"
CLIENT_SECRET = "1v-1ilUwL86_7VA4J--9euF5auFC1A"
USER_AGENT = "MyFinalYearProjectScraper/0.1 by Ok_Access2332"

TARGET_SUBREDDIT = 'Instagram'

# --- AUTHENTICATION ---
reddit = praw.Reddit(
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET,
    user_agent=USER_AGENT,
)

print(f"Successfully authenticated with Reddit. Targeting r/{TARGET_SUBREDDIT}.")

subreddit = reddit.subreddit(TARGET_SUBREDDIT)
all_comments = []

# --- SCRAPING ---
print("Fetching comments from the top 25 hot submissions...")
for submission in subreddit.hot(limit=25):
    submission.comments.replace_more(limit=0)
    for comment in submission.comments.list():
        all_comments.append({'text': comment.body, 'score': comment.score})

print(f"Successfully scraped {len(all_comments)} comments.")

# --- DATA PROCESSING ---
df = pd.DataFrame(all_comments)

# Remove deleted/removed
df = df[~df['text'].isin(['[deleted]', '[removed]'])]

# Filter for bug-related keywords
KEYWORDS = ['bug', 'crash', 'issue', 'not working', 'broken', 'glitch', 'freeze', 'lag', 'error']
df_filtered = df[df['text'].str.contains('|'.join(KEYWORDS), case=False, na=False)]

# --- SAVE DATA ---
output_filename = 'reddit_comments.csv'
df_filtered.to_csv(output_filename, index=False)

print(f"Filtered data saved to {output_filename}")
print(f"Total relevant comments found: {len(df_filtered)}")
import pandas as pd
import re
import os

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "News_dataset.csv")

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

print(f"Shape        : {df.shape}")
print(f"Columns      : {list(df.columns)}")
print(f"\nMissing Values:\n{df.isnull().sum()}")

# ─────────────────────────────────────────────
# 2. RENAME COLUMNS TO LOWERCASE
# ─────────────────────────────────────────────
df.columns = [col.lower().strip() for col in df.columns]
print(f"\nRenamed Columns: {list(df.columns)}")

# ─────────────────────────────────────────────
# 3. DROP MISSING VALUES
# ─────────────────────────────────────────────
before = len(df)
df.dropna(subset=["title", "description"], inplace=True)
after = len(df)
print(f"\nRows dropped (nulls): {before - after}")
print(f"Remaining rows      : {after}")

# ─────────────────────────────────────────────
# 4. CLEAN TEXT FUNCTION
# ─────────────────────────────────────────────
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)   # remove URLs
    text = re.sub(r"[^a-zA-Z0-9\s.,!?']", "", text)  # remove special chars
    text = re.sub(r"\s+", " ", text).strip()      # remove extra spaces
    return text

df["title"]       = df["title"].apply(clean_text)
df["description"] = df["description"].apply(clean_text)

# ─────────────────────────────────────────────
# 5. COMBINE TITLE + DESCRIPTION
# ─────────────────────────────────────────────
df["combined_text"] = df["title"] + " [SEP] " + df["description"]

# ─────────────────────────────────────────────
# 6. REMOVE DUPLICATES
# ─────────────────────────────────────────────
before = len(df)
df.drop_duplicates(subset=["combined_text"], inplace=True)
after = len(df)
print(f"Duplicates removed  : {before - after}")
print(f"Final rows          : {after}")

# ─────────────────────────────────────────────
# 7. RESET INDEX & SAVE
# ─────────────────────────────────────────────
df.reset_index(drop=True, inplace=True)

# Save only first 5000 rows for faster processing
df_sample = df.head(5000).copy()

SAVE_PATH = os.path.join(BASE_DIR, "data", "cleaned_news.csv")
df_sample.to_csv(SAVE_PATH, index=False)

print(f"\n✅ Cleaned data saved → {SAVE_PATH}")
print(f"   Final shape: {df_sample.shape}")
print("\nSample:")
print(df_sample[["title", "description", "combined_text"]].head(3))
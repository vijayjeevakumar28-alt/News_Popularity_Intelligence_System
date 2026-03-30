import pandas as pd
import numpy as np
import os
import torch
import pickle
from transformers import DistilBertTokenizer, DistilBertModel
from textblob import TextBlob
import textstat
import re
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
BATCH_SIZE = 32   # reduce to 16 if RAM is low

# ─────────────────────────────────────────────
# 1. LOAD CLEANED DATA
# ─────────────────────────────────────────────
print("Loading cleaned data...")
df = pd.read_csv(os.path.join(DATA_DIR, "cleaned_news.csv"))
print(f"Loaded: {df.shape}")

# ─────────────────────────────────────────────
# 2. LOAD DISTILBERT
# ─────────────────────────────────────────────
print("\nLoading DistilBERT model (first time may take a few minutes)...")
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
model     = DistilBertModel.from_pretrained("distilbert-base-uncased")
model.eval()
print("✅ DistilBERT loaded!")

# ─────────────────────────────────────────────
# 3. EXTRACT EMBEDDINGS (CLS TOKEN)
# ─────────────────────────────────────────────
def get_embeddings(texts, batch_size=BATCH_SIZE):
    all_embeddings = []
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = texts[i:i+batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        with torch.no_grad():
            output = model(**encoded)
        # CLS token embedding
        cls_embeddings = output.last_hidden_state[:, 0, :].numpy()
        all_embeddings.append(cls_embeddings)
        if (i // batch_size) % 5 == 0:
            print(f"  Processed {min(i+batch_size, total)}/{total} articles...")
    return np.vstack(all_embeddings)

print("\nExtracting DistilBERT embeddings...")
texts = df["combined_text"].tolist()
embeddings = get_embeddings(texts)
print(f"✅ Embeddings shape: {embeddings.shape}")

# Save embeddings
np.save(os.path.join(DATA_DIR, "embeddings.npy"), embeddings)
print("✅ Embeddings saved!")

# ─────────────────────────────────────────────
# 4. PROXY POPULARITY SIGNALS
# ─────────────────────────────────────────────
print("\nCalculating popularity signals...")

# Urgency keywords
URGENCY_KEYWORDS = [
    "breaking", "urgent", "alert", "now", "just in", "exclusive",
    "shocking", "crisis", "emergency", "critical", "warning",
    "deadly", "fatal", "attack", "explosion", "killed", "disaster"
]

def urgency_score(text):
    text_lower = text.lower()
    count = sum(1 for kw in URGENCY_KEYWORDS if kw in text_lower)
    return min(count / 3.0, 1.0)  # normalize 0-1

def emotion_score(text):
    blob = TextBlob(str(text))
    # polarity: -1 to 1 → map to 0-1
    polarity     = (blob.sentiment.polarity + 1) / 2
    subjectivity = blob.sentiment.subjectivity
    return (polarity * 0.5 + subjectivity * 0.5)

def lexical_diversity(text):
    words = str(text).lower().split()
    if len(words) == 0:
        return 0
    unique = len(set(words))
    return min(unique / len(words), 1.0)

def readability_score(text):
    try:
        score = textstat.flesch_reading_ease(str(text))
        # 0-100 range, higher = easier to read = more popular
        return max(0, min(score, 100)) / 100
    except:
        return 0.5

def length_score(text):
    words = len(str(text).split())
    # ideal length 50-200 words
    if words < 10:
        return 0.2
    elif words <= 200:
        return min(words / 200, 1.0)
    else:
        return max(1.0 - (words - 200) / 500, 0.5)

def subjectivity_score(text):
    blob = TextBlob(str(text))
    return blob.sentiment.subjectivity

# Apply all signals
df["urgency_score"]    = df["combined_text"].apply(urgency_score)
df["emotion_score"]    = df["combined_text"].apply(emotion_score)
df["lexical_diversity"]= df["combined_text"].apply(lexical_diversity)
df["readability_score"]= df["combined_text"].apply(readability_score)
df["length_score"]     = df["combined_text"].apply(length_score)
df["subjectivity"]     = df["combined_text"].apply(subjectivity_score)

print("✅ All signals calculated!")

# ─────────────────────────────────────────────
# 5. EMBEDDING-BASED SCORE
# ─────────────────────────────────────────────
# Use L2 norm of embedding as semantic richness score
embedding_norms = np.linalg.norm(embeddings, axis=1)
# Normalize to 0-1
embedding_score = (embedding_norms - embedding_norms.min()) / \
                  (embedding_norms.max() - embedding_norms.min() + 1e-9)
df["embedding_score"] = embedding_score

# ─────────────────────────────────────────────
# 6. FINAL POPULARITY SCORE (Weighted)
# ─────────────────────────────────────────────
weights = {
    "embedding_score":  0.30,   # DistilBERT semantic richness
    "emotion_score":    0.20,   # emotional intensity
    "urgency_score":    0.20,   # urgency keywords
    "readability_score":0.15,   # readability
    "lexical_diversity":0.10,   # word variety
    "length_score":     0.05,   # article length
}

df["popularity_score"] = sum(
    df[col] * weight for col, weight in weights.items()
)

# Scale to 0-100
df["popularity_score"] = (
    (df["popularity_score"] - df["popularity_score"].min()) /
    (df["popularity_score"].max() - df["popularity_score"].min() + 1e-9)
) * 100

df["popularity_score"] = df["popularity_score"].round(2)

# ─────────────────────────────────────────────
# 7. RANK ARTICLES
# ─────────────────────────────────────────────
df["rank"] = df["popularity_score"].rank(ascending=False).astype(int)

# Popularity label
def get_label(score):
    if score >= 75:
        return "🔥 Viral"
    elif score >= 50:
        return "📈 Popular"
    elif score >= 25:
        return "📊 Moderate"
    else:
        return "📉 Low"

df["popularity_label"] = df["popularity_score"].apply(get_label)

# ─────────────────────────────────────────────
# 8. SAVE RESULTS
# ─────────────────────────────────────────────
SAVE_PATH = os.path.join(DATA_DIR, "scored_news.csv")
df.to_csv(SAVE_PATH, index=False)
print(f"\n✅ Scored data saved → {SAVE_PATH}")

print("\n📊 Score Distribution:")
print(df["popularity_label"].value_counts())

print("\n🏆 Top 5 Most Popular Articles:")
top5 = df.nlargest(5, "popularity_score")[["title", "popularity_score", "popularity_label"]]
print(top5.to_string())

print("\n📉 Bottom 5 Least Popular Articles:")
bot5 = df.nsmallest(5, "popularity_score")[["title", "popularity_score", "popularity_label"]]
print(bot5.to_string())

print("\n🎉 Scoring complete!")
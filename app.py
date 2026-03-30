import streamlit as st
import pandas as pd
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
from transformers import DistilBertTokenizer, DistilBertModel
from textblob import TextBlob
import textstat
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="News Popularity Intelligence System",
    page_icon="📰",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# ─────────────────────────────────────────────
# LOAD DATA & MODEL
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(DATA_DIR, "scored_news.csv"))

@st.cache_resource
def load_model():
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    model     = DistilBertModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    return tokenizer, model

# ─────────────────────────────────────────────
# SCORING FUNCTIONS
# ─────────────────────────────────────────────
URGENCY_KEYWORDS = [
    "breaking", "urgent", "alert", "now", "just in", "exclusive",
    "shocking", "crisis", "emergency", "critical", "warning",
    "deadly", "fatal", "attack", "explosion", "killed", "disaster"
]

def urgency_score(text):
    text_lower = text.lower()
    count = sum(1 for kw in URGENCY_KEYWORDS if kw in text_lower)
    return min(count / 3.0, 1.0)

def emotion_score(text):
    blob = TextBlob(str(text))
    polarity     = (blob.sentiment.polarity + 1) / 2
    subjectivity = blob.sentiment.subjectivity
    return (polarity * 0.5 + subjectivity * 0.5)

def lexical_diversity(text):
    words = str(text).lower().split()
    if len(words) == 0:
        return 0
    return min(len(set(words)) / len(words), 1.0)

def readability_score(text):
    try:
        score = textstat.flesch_reading_ease(str(text))
        return max(0, min(score, 100)) / 100
    except:
        return 0.5

def length_score(text):
    words = len(str(text).split())
    if words < 10:
        return 0.2
    elif words <= 200:
        return min(words / 200, 1.0)
    else:
        return max(1.0 - (words - 200) / 500, 0.5)

def get_embedding_score(text, tokenizer, model):
    encoded = tokenizer(
        text, padding=True, truncation=True,
        max_length=128, return_tensors="pt"
    )
    with torch.no_grad():
        output = model(**encoded)
    cls_emb = output.last_hidden_state[:, 0, :].numpy()
    norm = float(np.linalg.norm(cls_emb))
    return min(norm / 30.0, 1.0)

def predict_popularity(title, description, tokenizer, model):
    combined = title + " [SEP] " + description

    emb_score  = get_embedding_score(combined, tokenizer, model)
    emo_score  = emotion_score(combined)
    urg_score  = urgency_score(combined)
    read_score = readability_score(combined)
    lex_score  = lexical_diversity(combined)
    len_score  = length_score(combined)

    weights = {
        "DistilBERT Semantic":  (emb_score,  0.30),
        "Emotion Intensity":    (emo_score,  0.20),
        "Urgency Score":        (urg_score,  0.20),
        "Readability":          (read_score, 0.15),
        "Lexical Diversity":    (lex_score,  0.10),
        "Length Score":         (len_score,  0.05),
    }

    raw_score  = sum(v * w for v, w in weights.values())
    popularity = min(raw_score * 100, 100)
    signal_scores = {k: round(v * 100, 1) for k, (v, _) in weights.items()}

    if popularity >= 75:
        label, color = "🔥 Viral",    "#e74c3c"
    elif popularity >= 50:
        label, color = "📈 Popular",  "#2ecc71"
    elif popularity >= 25:
        label, color = "📊 Moderate", "#3498db"
    else:
        label, color = "📉 Low",      "#95a5a6"

    return round(popularity, 2), label, color, signal_scores

# ─────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────
st.sidebar.title("📰 News Popularity")
st.sidebar.markdown("**Intelligence System**")
st.sidebar.divider()
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "🔍 News Intelligence", "🧠 Model Reasoning"]
)

try:
    df = load_data()
    data_loaded = True
except:
    data_loaded = False

# ═══════════════════════════════════════════════
# PAGE 1: HOME
# ═══════════════════════════════════════════════
if page == "🏠 Home":
    st.title("📰 News Popularity Intelligence System")
    st.markdown("### Transformer-Based Deep Learning | GUVI × HCL Final Project")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📌 Problem Statement")
        st.markdown("""
        Digital news platforms must decide **which articles to highlight** at publishing time.

        However, real-world popularity indicators like:
        - 👆 Clicks
        - 🔁 Shares
        - 👁️ Impressions

        ...are **NOT available** at the time of publishing.

        > **Challenge:** How can we predict popularity using only the article's text?
        """)

    with col2:
        st.subheader("❓ Why No Labels?")
        st.markdown("""
        Popularity is a **latent variable** — it cannot be directly observed.

        It must be **inferred** from:
        - 💬 Emotional intensity of the text
        - ⚡ Urgency and novelty of the topic
        - 📖 Linguistic clarity and readability
        - 🎯 Action-oriented phrasing
        - 📝 Narrative structure

        This project uses **self-supervised proxy signals** instead of labels.
        """)

    st.divider()
    st.subheader("🏗️ System Architecture")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.info("📰 News\nTitle +\nDescription")
    col2.info("🤖 DistilBERT\nTokenizer +\nEmbeddings")
    col3.info("📊 Proxy\nSignal\nCalculation")
    col4.info("⚖️ Weighted\nScoring\nLogic")
    col5.info("🎯 Popularity\nScore\n(0-100)")

    st.divider()
    if data_loaded:
        st.subheader("📊 Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Articles",  f"{len(df):,}")
        col2.metric("Viral Articles",  f"{len(df[df['popularity_score'] >= 75]):,}")
        col3.metric("Avg Score",       f"{df['popularity_score'].mean():.1f}")
        col4.metric("Top Score",       f"{df['popularity_score'].max():.1f}")

        st.subheader("🏆 Top 10 Most Popular Articles")
        top10 = df.nlargest(10, "popularity_score")[
            ["title", "popularity_score", "popularity_label"]
        ].reset_index(drop=True)
        top10.index += 1
        st.dataframe(top10, use_container_width=True)

# ═══════════════════════════════════════════════
# PAGE 2: NEWS INTELLIGENCE
# ═══════════════════════════════════════════════
elif page == "🔍 News Intelligence":
    st.title("🔍 News Intelligence — Predict Popularity")
    st.markdown("Enter a news article title and description to get its popularity score.")
    st.divider()

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("📝 Enter Article")
        title       = st.text_input("News Title",
                        placeholder="e.g. Breaking: Major earthquake hits coastal city")
        description = st.text_area("News Description",
                        placeholder="Enter the news article description here...",
                        height=180)
        predict_btn = st.button("🚀 Analyze Popularity", type="primary")

    with col2:
        st.subheader("📊 Compare Multiple Articles")
        st.markdown("Enter up to 3 titles to compare:")
        t1 = st.text_input("Article 1 Title", key="t1")
        t2 = st.text_input("Article 2 Title", key="t2")
        t3 = st.text_input("Article 3 Title", key="t3")
        compare_btn = st.button("⚖️ Compare Articles")

    st.divider()

    # ── Single Prediction ──
    if predict_btn and title and description:
        with st.spinner("🤖 DistilBERT is analyzing your article..."):
            tokenizer, model = load_model()
            score, label, color, signals = predict_popularity(
                title, description, tokenizer, model)

        st.subheader("🎯 Prediction Result")
        col1, col2, col3 = st.columns(3)
        col1.metric("Popularity Score", f"{score}/100")
        col2.metric("Predicted Label",  label)
        col3.metric("Word Count",       f"{len((title+description).split())}")

        st.markdown(
            f"<div style='background:{color}22; border-left:5px solid {color};"
            f"padding:16px; border-radius:8px; margin:12px 0;'>"
            f"<h2 style='color:{color}; margin:0;'>{label} — Score: {score}/100</h2>"
            f"</div>", unsafe_allow_html=True)

        st.subheader("🔍 Signal Breakdown")
        fig, ax = plt.subplots(figsize=(10, 4))
        bars = ax.barh(list(signals.keys()), list(signals.values()),
                       color=["#3498db","#e74c3c","#f39c12",
                              "#2ecc71","#9b59b6","#1abc9c"])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Score (0-100)")
        ax.set_title("Popularity Signal Breakdown")
        for bar, val in zip(bars, signals.values()):
            ax.text(bar.get_width()+1, bar.get_y()+bar.get_height()/2,
                    f"{val}", va="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        top_signal = max(signals, key=signals.get)
        low_signal = min(signals, key=signals.get)
        st.success(f"✅ **Strongest Signal:** {top_signal} ({signals[top_signal]}/100)")
        st.warning(f"⚠️ **Weakest Signal:** {low_signal} ({signals[low_signal]}/100)")

        if score >= 75:
            st.info("🔥 Viral potential — recommend featuring on homepage!")
        elif score >= 50:
            st.info("📈 Likely popular — good candidate for promotion.")
        elif score >= 25:
            st.info("📊 Moderate appeal — consider niche targeting.")
        else:
            st.info("📉 Low popularity potential — may need rewriting.")

    elif predict_btn:
        st.warning("⚠️ Please enter both Title and Description!")

    # ── Compare Articles ──
    if compare_btn:
        titles = [t for t in [t1, t2, t3] if t.strip()]
        if len(titles) < 2:
            st.warning("Please enter at least 2 titles to compare!")
        else:
            with st.spinner("Comparing articles..."):
                tokenizer, model = load_model()
                results = []
                for t in titles:
                    score, label, color, signals = predict_popularity(
                        t, "No description provided.", tokenizer, model)
                    results.append({"Title": t[:60], "Score": score, "Label": label})

            results_df = pd.DataFrame(results).sort_values(
                "Score", ascending=False).reset_index(drop=True)
            results_df.index += 1
            st.subheader("📊 Comparison Results")
            st.dataframe(results_df, use_container_width=True)

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar([r["Title"][:30]+"..." for r in results],
                   [r["Score"] for r in results],
                   color=["#e74c3c", "#3498db", "#2ecc71"][:len(results)])
            ax.set_ylim(0, 100)
            ax.set_ylabel("Popularity Score")
            ax.set_title("Article Comparison")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

# ═══════════════════════════════════════════════
# PAGE 3: MODEL REASONING
# ═══════════════════════════════════════════════
elif page == "🧠 Model Reasoning":
    st.title("🧠 Model Reasoning & Explainability")
    st.divider()

    st.subheader("🤖 How DistilBERT Works in This System")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Step 1 — Tokenization**
        - Title + Description combined with `[SEP]`
        - DistilBERT tokenizer splits into subwords
        - `[CLS]` token added at start

        **Step 2 — Embedding Extraction**
        - Text passed through 6 Transformer layers
        - Each word gets a 768-dimensional vector
        - `[CLS]` token captures full article meaning
        """)
    with col2:
        st.markdown("""
        **Step 3 — Proxy Signal Calculation**
        - 6 signals computed from text + embeddings
        - Each captures a different popularity factor

        **Step 4 — Weighted Scoring**
        - Signals combined using domain-knowledge weights
        - Final score normalized to 0-100
        - Articles ranked and labeled
        """)

    st.divider()
    st.subheader("⚖️ Scoring Weights Explained")
    weights_data = {
        "Signal":        ["DistilBERT Semantic","Emotion Intensity",
                          "Urgency Score","Readability",
                          "Lexical Diversity","Length Score"],
        "Weight":        ["30%","20%","20%","15%","10%","5%"],
        "Why Important": [
            "Captures deep semantic meaning via Transformer",
            "Emotional articles get more shares and clicks",
            "Breaking/urgent news drives immediate attention",
            "Easy-to-read articles reach wider audiences",
            "Rich vocabulary signals quality content",
            "Medium-length articles perform best"
        ]
    }
    st.dataframe(pd.DataFrame(weights_data), use_container_width=True)

    st.divider()
    if data_loaded:
        st.subheader("📊 Score Distribution")
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(df["popularity_score"], bins=40,
                    color="#3498db", edgecolor="white")
            ax.set_title("Popularity Score Distribution")
            ax.set_xlabel("Score")
            ax.set_ylabel("Number of Articles")
            st.pyplot(fig)
            plt.close()
        with col2:
            label_counts = df["popularity_label"].value_counts()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.pie(label_counts.values, labels=label_counts.index,
                   autopct="%1.1f%%",
                   colors=["#e74c3c","#2ecc71","#3498db","#95a5a6"],
                   startangle=140)
            ax.set_title("Article Category Distribution")
            st.pyplot(fig)
            plt.close()

    st.divider()
    st.subheader("📝 Case Studies")
    if data_loaded:
        st.markdown("#### 🔥 Example Viral Article")
        viral = df[df["popularity_label"] == "🔥 Viral"].head(1)
        if not viral.empty:
            st.info(f"**Title:** {viral.iloc[0]['title']}")
            st.success(f"**Score:** {viral.iloc[0]['popularity_score']}/100 — "
                       "High urgency + strong emotion + rich semantic content")

        st.markdown("#### 📉 Example Low Popularity Article")
        low = df[df["popularity_label"] == "📉 Low"].head(1)
        if not low.empty:
            st.info(f"**Title:** {low.iloc[0]['title']}")
            st.error(f"**Score:** {low.iloc[0]['popularity_score']}/100 — "
                     "Low urgency + neutral tone + weak semantic signal")

    st.divider()
    st.subheader("🧪 Proxy Signal Justification")
    st.markdown("""
    | Signal | Justification |
    |--------|--------------|
    | **Urgency Keywords** | Words like "breaking", "crisis" drive immediate clicks |
    | **Emotional Polarity** | High-emotion content gets shared more on social media |
    | **Readability** | Flesch score — easier articles reach broader audiences |
    | **Lexical Diversity** | Varied vocabulary signals well-researched content |
    | **DistilBERT Embedding** | Semantic richness captures topic novelty and depth |
    | **Length** | Medium-length articles (50-200 words) perform best |
    """)
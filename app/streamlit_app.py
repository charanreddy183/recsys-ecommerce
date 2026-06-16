"""
Streamlit demo: pick a customer, see their purchase history and the
model's recommendations side by side.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from baseline_popularity import PopularityRecommender  # noqa: E402
from collaborative_filtering import ALSRecommender  # noqa: E402
from data_loader import load_articles, load_processed  # noqa: E402

st.set_page_config(page_title="E-Commerce Recommendation Demo", layout="wide")
st.title("🛍️ E-Commerce Recommendation Engine")
st.caption("Hybrid recommender (collaborative filtering + popularity fallback) "
           "trained on the H&M Personalized Fashion Recommendations dataset.")


@st.cache_resource
def load_everything():
    train = load_processed("train")
    articles = load_articles()
    popularity_model = PopularityRecommender().fit(train)
    try:
        als_model = ALSRecommender.load()
    except FileNotFoundError:
        als_model = None
    return train, articles, popularity_model, als_model


try:
    train, articles, popularity_model, als_model = load_everything()
except FileNotFoundError as e:
    st.error(f"Processed data / models not found ({e}). "
             "Run the Week 1-2 scripts in src/ first to generate them.")
    st.stop()


# --- Customer selector ---
sample_customers = train["customer_id"].unique()[:200]
customer_id = st.selectbox("Select a customer", sample_customers)

k = st.slider("Number of recommendations", 5, 20, 10)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Purchase History")
    history = train.loc[train["customer_id"] == customer_id, "article_id"].unique()
    hist_articles = articles[articles["article_id"].isin(history)]
    if hist_articles.empty:
        st.info("No purchase history (new/cold-start customer).")
    else:
        for _, row in hist_articles.head(k).iterrows():
            st.write(f"**{row.get('prod_name', row['article_id'])}** — {row.get('product_type_name', '')}")

with col2:
    st.subheader("Recommended For You")
    exclude = set(history)

    recs: list[str] = []
    source = "popularity"
    if als_model is not None:
        recs = als_model.recommend(customer_id, k=k, exclude=exclude)
        if recs:
            source = "collaborative filtering"

    if len(recs) < k:
        recs.extend(popularity_model.recommend(customer_id, k=k, exclude=exclude | set(recs)))

    st.caption(f"Source: {source}")
    rec_articles = articles[articles["article_id"].isin(recs)]
    # preserve recommendation order
    rec_articles = rec_articles.set_index("article_id").loc[[a for a in recs if a in rec_articles.index]].reset_index()

    for _, row in rec_articles.iterrows():
        st.write(f"**{row.get('prod_name', row['article_id'])}** — {row.get('product_type_name', '')}")

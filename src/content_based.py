"""
Content-based recommender using TF-IDF over product text metadata
(e.g. product name, description, department, category).

This handles cold-start for NEW ITEMS (no purchase history yet) and
complements collaborative filtering, which struggles with new items.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


class ContentBasedRecommender:
    def __init__(self, text_columns: list[str] | None = None):
        # Adjust to match the actual H&M articles.csv columns you want to use
        self.text_columns = text_columns or [
            "prod_name",
            "product_type_name",
            "product_group_name",
            "colour_group_name",
            "department_name",
            "detail_desc",
        ]
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=20_000)
        self.article_ids: list[str] = []
        self.tfidf_matrix = None

    def fit(self, articles: pd.DataFrame) -> "ContentBasedRecommender":
        available_cols = [c for c in self.text_columns if c in articles.columns]
        text = articles[available_cols].fillna("").astype(str).agg(" ".join, axis=1)

        self.article_ids = articles["article_id"].tolist()
        self.tfidf_matrix = self.vectorizer.fit_transform(text)
        return self

    def similar_items(self, article_id: str, k: int = 10) -> list[str]:
        """Return the k most similar items to a given article based on text content."""
        if article_id not in self.article_ids:
            return []

        idx = self.article_ids.index(article_id)
        sims = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()

        # exclude itself, take top-k
        top_idx = np.argsort(-sims)[1 : k + 1]
        return [self.article_ids[i] for i in top_idx]

    def recommend(self, customer_id: str, k: int = 10, exclude: set | None = None, user_history: list[str] | None = None) -> list[str]:
        """Recommend items similar to a user's most recently purchased items.

        Args:
            user_history: list of article_ids the user has purchased
                (pass from utils.get_user_history). Required for personalization.
        """
        exclude = exclude or set()
        if not user_history:
            return []

        # use the most recent item in history as the "seed"
        seed_item = user_history[-1]
        candidates = self.similar_items(seed_item, k=k * 2)

        recs = [item for item in candidates if item not in exclude][:k]
        return recs

    def save(self, name: str = "content_model") -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODEL_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(name: str = "content_model") -> "ContentBasedRecommender":
        with open(MODEL_DIR / f"{name}.pkl", "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    from data_loader import load_articles

    articles = load_articles()
    model = ContentBasedRecommender().fit(articles)
    model.save()

    sample_id = articles["article_id"].iloc[0]
    print(f"Items similar to {sample_id}:")
    print(model.similar_items(sample_id, k=5))

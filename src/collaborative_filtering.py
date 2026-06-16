"""
Collaborative filtering recommender using Alternating Least Squares (ALS)
on implicit feedback (purchases), via the `implicit` library.

ALS is fast, scales well, and is a standard production technique for
implicit-feedback recommendation (used by Spotify, etc.).
"""

import pickle
from pathlib import Path

import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

from utils import build_id_mappings, build_interaction_matrix

MODEL_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


class ALSRecommender:
    def __init__(self, factors: int = 64, regularization: float = 0.01, iterations: int = 15):
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=42,
        )
        self.user_to_idx = {}
        self.idx_to_user = {}
        self.item_to_idx = {}
        self.idx_to_item = {}
        self.user_items: csr_matrix | None = None

    def fit(self, transactions: pd.DataFrame) -> "ALSRecommender":
        self.user_to_idx, self.idx_to_user, self.item_to_idx, self.idx_to_item = build_id_mappings(transactions)
        self.user_items = build_interaction_matrix(transactions, self.user_to_idx, self.item_to_idx)

        # implicit expects a confidence-weighted matrix; multiply by a
        # constant alpha is a common heuristic (BPR/ALS paper convention)
        alpha = 15
        confidence_matrix = (self.user_items * alpha).astype("double")

        self.model.fit(confidence_matrix)
        return self

    def recommend(self, customer_id: str, k: int = 10, exclude: set | None = None) -> list[str]:
        """Return top-k recommended article_ids for a customer.

        Falls back to an empty list if the customer was not seen during
        training (cold-start) — combine with PopularityRecommender for a
        production fallback.
        """
        if customer_id not in self.user_to_idx:
            return []

        user_idx = self.user_to_idx[customer_id]
        user_vector = self.user_items[user_idx]

        ids, scores = self.model.recommend(
            user_idx,
            user_vector,
            N=k + len(exclude or []),  # over-fetch so we can filter exclusions
            filter_already_liked_items=True,
        )

        exclude = exclude or set()
        recs = []
        for item_idx in ids:
            article_id = self.idx_to_item[item_idx]
            if article_id not in exclude:
                recs.append(article_id)
            if len(recs) == k:
                break

        return recs

    def save(self, name: str = "als_model") -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODEL_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(name: str = "als_model") -> "ALSRecommender":
        with open(MODEL_DIR / f"{name}.pkl", "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    from data_loader import load_processed
    from evaluation import evaluate_recommender

    train = load_processed("train")
    test = load_processed("test")

    model = ALSRecommender(factors=64, iterations=15).fit(train)
    model.save()

    metrics = evaluate_recommender(model, train, test, k=10)
    print("ALS collaborative filtering metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

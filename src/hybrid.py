"""
Hybrid recommender combining collaborative filtering (ALS) and
content-based recommendations.

Strategy: take the ALS recommendations as the primary list, and use
content-based recommendations to fill in / boost items when the user
has very little history (cold-start mitigation) or to diversify results.

This simple weighted-blend approach is a good starting point — for an
interview talking point, discuss how this could evolve into a learned
re-ranking model (e.g. LightGBM ranker on CF score + content score +
recency + price features).
"""

import pandas as pd

from baseline_popularity import PopularityRecommender
from collaborative_filtering import ALSRecommender
from content_based import ContentBasedRecommender
from utils import get_user_history


class HybridRecommender:
    def __init__(
        self,
        als_model: ALSRecommender,
        content_model: ContentBasedRecommender,
        popularity_model: PopularityRecommender,
        min_history_for_cf: int = 3,
    ):
        self.als_model = als_model
        self.content_model = content_model
        self.popularity_model = popularity_model
        self.min_history_for_cf = min_history_for_cf

    def recommend(self, customer_id: str, k: int = 10, exclude: set | None = None, transactions: pd.DataFrame | None = None) -> list[str]:
        exclude = exclude or set()
        history = get_user_history(transactions, customer_id) if transactions is not None else []

        recs: list[str] = []

        # Warm users: lead with collaborative filtering
        if len(history) >= self.min_history_for_cf:
            recs.extend(self.als_model.recommend(customer_id, k=k, exclude=exclude))

        # Fill remaining slots with content-based suggestions from recent purchases
        if len(recs) < k and history:
            content_recs = self.content_model.recommend(
                customer_id, k=k, exclude=exclude | set(recs), user_history=history
            )
            recs.extend(content_recs)

        # Cold-start / still not enough: fall back to popularity
        if len(recs) < k:
            pop_recs = self.popularity_model.recommend(customer_id, k=k, exclude=exclude | set(recs))
            recs.extend(pop_recs)

        return recs[:k]


if __name__ == "__main__":
    from data_loader import load_articles, load_processed
    from evaluation import evaluate_recommender

    train = load_processed("train")
    test = load_processed("test")
    articles = load_articles()

    # Train/load each component model first
    als_model = ALSRecommender().fit(train)
    content_model = ContentBasedRecommender().fit(articles)
    popularity_model = PopularityRecommender().fit(train)

    hybrid = HybridRecommender(als_model, content_model, popularity_model)

    # Note: evaluate_recommender's `model.recommend` signature needs `transactions`
    # passed through — wrap with a lambda or partial when evaluating, e.g.:
    # from functools import partial
    # eval_model = partial(hybrid.recommend, transactions=train)
    print("Hybrid recommender assembled. See evaluation notes in comments above.")

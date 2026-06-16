"""
Simple popularity-based recommender.

This is the benchmark every other model must beat. It also doubles as the
cold-start fallback for new users with no purchase history.
"""

import pandas as pd


class PopularityRecommender:
    def __init__(self):
        self.top_items: list[str] = []

    def fit(self, transactions: pd.DataFrame) -> "PopularityRecommender":
        """Rank items by total number of purchases."""
        counts = transactions["article_id"].value_counts()
        self.top_items = counts.index.tolist()
        return self

    def recommend(self, customer_id: str | None = None, k: int = 10, exclude: set | None = None) -> list[str]:
        """Return the top-k most popular items.

        Args:
            customer_id: unused, kept for API consistency with other recommenders.
            k: number of items to return.
            exclude: set of article_ids to exclude (e.g. items already purchased).
        """
        exclude = exclude or set()
        recs = [item for item in self.top_items if item not in exclude]
        return recs[:k]


if __name__ == "__main__":
    from data_loader import load_processed
    from evaluation import evaluate_recommender

    train = load_processed("train")
    test = load_processed("test")

    model = PopularityRecommender().fit(train)

    metrics = evaluate_recommender(model, train, test, k=10)
    print("Popularity baseline metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

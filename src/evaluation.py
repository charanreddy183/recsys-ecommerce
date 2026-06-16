"""
Ranking metrics for evaluating recommenders: Precision@K, Recall@K, NDCG@K.

All metrics are computed per-user against held-out (future) purchases
and then averaged across users.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm


def precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    recommended_k = recommended[:k]
    hits = sum(1 for item in recommended_k if item in relevant)
    return hits / k


def recall_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    recommended_k = recommended[:k]
    hits = sum(1 for item in recommended_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    recommended_k = recommended[:k]

    dcg = 0.0
    for i, item in enumerate(recommended_k):
        if item in relevant:
            dcg += 1.0 / np.log2(i + 2)  # +2 because rank is 0-indexed

    # ideal DCG: all relevant items at the top
    n_ideal = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_ideal))

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_recommender(model, train: pd.DataFrame, test: pd.DataFrame, k: int = 10, max_users: int | None = 5000) -> dict:
    """Evaluate a recommender against held-out test transactions.

    The model must implement `.recommend(customer_id, k, exclude)` returning
    a ranked list of article_ids.

    Args:
        model: a fitted recommender (PopularityRecommender, ALS wrapper, etc.)
        train: training transactions (used to build the `exclude` set per user)
        test: held-out transactions (ground truth "future purchases")
        k: cutoff for all metrics
        max_users: cap the number of test users evaluated, for speed. Set to
            None to evaluate on all users.

    Returns:
        dict with mean precision@k, recall@k, ndcg@k across evaluated users.
    """
    test_users = test["customer_id"].unique()
    if max_users:
        test_users = test_users[:max_users]

    train_history = train.groupby("customer_id")["article_id"].apply(set).to_dict()
    test_relevant = test.groupby("customer_id")["article_id"].apply(set).to_dict()

    precisions, recalls, ndcgs = [], [], []

    for user in tqdm(test_users, desc=f"Evaluating @{k}"):
        relevant = test_relevant.get(user, set())
        if not relevant:
            continue

        exclude = train_history.get(user, set())
        recs = model.recommend(customer_id=user, k=k, exclude=exclude)

        precisions.append(precision_at_k(recs, relevant, k))
        recalls.append(recall_at_k(recs, relevant, k))
        ndcgs.append(ndcg_at_k(recs, relevant, k))

    return {
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "n_users_evaluated": len(precisions),
    }

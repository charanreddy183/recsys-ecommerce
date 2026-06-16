"""
Shared utilities: user/item id <-> index mappings and sparse
user-item interaction matrix construction.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def build_id_mappings(transactions: pd.DataFrame) -> tuple[dict, dict, dict, dict]:
    """Create integer index mappings for customer_id and article_id.

    Returns:
        user_to_idx, idx_to_user, item_to_idx, idx_to_item
    """
    unique_users = transactions["customer_id"].unique()
    unique_items = transactions["article_id"].unique()

    user_to_idx = {u: i for i, u in enumerate(unique_users)}
    idx_to_user = {i: u for u, i in user_to_idx.items()}

    item_to_idx = {a: i for i, a in enumerate(unique_items)}
    idx_to_item = {i: a for a, i in item_to_idx.items()}

    return user_to_idx, idx_to_user, item_to_idx, idx_to_item


def build_interaction_matrix(
    transactions: pd.DataFrame,
    user_to_idx: dict,
    item_to_idx: dict,
) -> csr_matrix:
    """Build a sparse user-item matrix from transactions.

    Each entry is the number of times a user purchased an item
    (used as an implicit "confidence" signal for ALS).

    Rows = users, Columns = items.
    """
    df = transactions[
        transactions["customer_id"].isin(user_to_idx) & transactions["article_id"].isin(item_to_idx)
    ]

    rows = df["customer_id"].map(user_to_idx).values
    cols = df["article_id"].map(item_to_idx).values

    # count repeat purchases as higher "confidence"
    data = np.ones(len(df), dtype=np.float32)

    matrix = csr_matrix(
        (data, (rows, cols)),
        shape=(len(user_to_idx), len(item_to_idx)),
    )

    # collapse duplicate (user, item) entries by summing -> repeat purchase counts
    matrix.sum_duplicates()
    return matrix


def get_user_history(transactions: pd.DataFrame, customer_id: str) -> list[str]:
    """Return list of article_ids a customer has previously purchased."""
    return transactions.loc[transactions["customer_id"] == customer_id, "article_id"].unique().tolist()

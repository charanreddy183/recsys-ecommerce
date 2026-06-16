"""
Data loading, sampling, and time-based train/test splitting for the
H&M Personalized Fashion Recommendations dataset.

Expected files (place under data/raw/):
    - transactions_train.csv  (columns: t_dat, customer_id, article_id, price, sales_channel_id)
    - customers.csv
    - articles.csv
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


def load_transactions(nrows: int | None = None) -> pd.DataFrame:
    """Load raw transactions. Use `nrows` while developing to avoid loading
    the full multi-GB file."""
    df = pd.read_csv(
        RAW_DIR / "transactions_train.csv",
        nrows=nrows,
        dtype={"article_id": str, "customer_id": str},
        parse_dates=["t_dat"],
    )
    return df


def load_articles() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "articles.csv", dtype={"article_id": str})


def load_customers() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "customers.csv", dtype={"customer_id": str})


def sample_customers(transactions: pd.DataFrame, n_customers: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """Down-sample to a manageable number of customers for fast iteration.

    Keeps ALL transactions for the sampled customers, so interaction
    history per user stays intact.
    """
    rng = pd.Series(transactions["customer_id"].unique()).sample(
        n=min(n_customers, transactions["customer_id"].nunique()), random_state=seed
    )
    sampled = transactions[transactions["customer_id"].isin(set(rng))].copy()
    return sampled


def time_based_split(transactions: pd.DataFrame, cutoff_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split transactions into train/test sets based on a date cutoff.

    This avoids data leakage: the model never sees future purchases during training.

    Args:
        transactions: full transaction dataframe with a `t_dat` datetime column.
        cutoff_date: e.g. "2020-09-01". Everything before is train, on/after is test.

    Returns:
        (train_df, test_df)
    """
    cutoff = pd.to_datetime(cutoff_date)
    train = transactions[transactions["t_dat"] < cutoff].copy()
    test = transactions[transactions["t_dat"] >= cutoff].copy()
    return train, test


def save_processed(df: pd.DataFrame, name: str) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)


def load_processed(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")


if __name__ == "__main__":
    # Quick smoke test / first-pass sampling pipeline
    print("Loading transactions (first 2M rows for speed)...")
    tx = load_transactions(nrows=2_000_000)
    print(f"Loaded {len(tx):,} rows, {tx['customer_id'].nunique():,} unique customers")

    tx_sampled = sample_customers(tx, n_customers=20_000)
    print(f"Sampled to {len(tx_sampled):,} rows, {tx_sampled['customer_id'].nunique():,} customers")

    train, test = time_based_split(tx_sampled, cutoff_date=tx_sampled["t_dat"].quantile(0.85))
    print(f"Train: {len(train):,} rows | Test: {len(test):,} rows")

    save_processed(train, "train")
    save_processed(test, "test")
    print("Saved processed train/test sets to data/processed/")

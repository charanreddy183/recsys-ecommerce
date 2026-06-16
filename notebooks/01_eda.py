"""
Week 1: Exploratory Data Analysis

Run this first to understand the data before building any models.
Generates plots and prints key stats about purchase patterns,
repeat-purchase rate, and cold-start severity.

Usage:
    python notebooks/01_eda.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from data_loader import load_transactions, sample_customers  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "eda_plots"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading transactions (sample for speed)...")
    tx = load_transactions(nrows=2_000_000)
    tx = sample_customers(tx, n_customers=20_000)

    print(f"\n=== Basic Stats ===")
    print(f"Transactions: {len(tx):,}")
    print(f"Unique customers: {tx['customer_id'].nunique():,}")
    print(f"Unique articles: {tx['article_id'].nunique():,}")
    print(f"Date range: {tx['t_dat'].min()} to {tx['t_dat'].max()}")

    # --- Purchases per customer (cold-start / sparsity check) ---
    purchases_per_user = tx.groupby("customer_id").size()
    print(f"\n=== Purchases per Customer ===")
    print(purchases_per_user.describe())
    pct_one_purchase = (purchases_per_user == 1).mean() * 100
    print(f"% of customers with only 1 purchase: {pct_one_purchase:.1f}%")

    fig, ax = plt.subplots(figsize=(8, 5))
    purchases_per_user.clip(upper=50).hist(bins=50, ax=ax)
    ax.set_title("Purchases per Customer (clipped at 50)")
    ax.set_xlabel("# purchases")
    ax.set_ylabel("# customers")
    fig.savefig(OUTPUT_DIR / "purchases_per_customer.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # --- Purchases per article (long-tail check) ---
    purchases_per_item = tx.groupby("article_id").size().sort_values(ascending=False)
    print(f"\n=== Purchases per Article (Long Tail) ===")
    top_10_pct_share = purchases_per_item.head(int(len(purchases_per_item) * 0.1)).sum() / purchases_per_item.sum()
    print(f"Top 10% of articles account for {top_10_pct_share * 100:.1f}% of all purchases")

    fig, ax = plt.subplots(figsize=(8, 5))
    purchases_per_item.head(1000).reset_index(drop=True).plot(ax=ax)
    ax.set_title("Purchase Count for Top 1000 Articles (Long Tail)")
    ax.set_xlabel("Article rank")
    ax.set_ylabel("# purchases")
    fig.savefig(OUTPUT_DIR / "article_long_tail.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # --- Purchases over time (seasonality check) ---
    daily = tx.groupby(tx["t_dat"].dt.date).size()
    fig, ax = plt.subplots(figsize=(10, 4))
    daily.plot(ax=ax)
    ax.set_title("Daily Transaction Volume")
    ax.set_xlabel("Date")
    ax.set_ylabel("# transactions")
    fig.savefig(OUTPUT_DIR / "daily_volume.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"\nPlots saved to {OUTPUT_DIR}")
    print("\nNext steps:")
    print("- Use the cold-start % to decide your `min_history_for_cf` threshold in hybrid.py")
    print("- Pick a cutoff date for train/test split (e.g. last 1-2 weeks of data as test)")


if __name__ == "__main__":
    main()

# E-Commerce Recommendation Engine

End-to-end recommendation system for the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) dataset.
Includes a popularity baseline, collaborative filtering (ALS), content-based filtering, a hybrid model,
proper time-based evaluation, and a deployable demo (FastAPI + Streamlit).

## Problem Statement

Given a customer's purchase history, recommend the next products they are likely to buy.
This mirrors the "you may also like" / personalized homepage problem common in e-commerce.

## Dataset

Download from Kaggle: https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data

Place the following files in `data/raw/`:
- `transactions_train.csv`
- `customers.csv`
- `articles.csv`

> Tip: the full dataset is large (~3GB). For development, sample a subset of customers
> (e.g. 50k-100k) using `src/data_loader.py::sample_customers()` so iteration is fast,
> then scale up once your pipeline works.

## Project Structure

```
recsys-ecommerce/
├── data/
│   ├── raw/              # original Kaggle CSVs (not committed)
│   └── processed/        # cached parquet files, mappings
├── src/
│   ├── data_loader.py    # loading, sampling, time-based train/test split
│   ├── utils.py           # user/item id mappings, sparse matrix builder
│   ├── baseline_popularity.py
│   ├── collaborative_filtering.py  # ALS-based CF (implicit library)
│   ├── content_based.py  # TF-IDF / embedding-based recommender
│   ├── hybrid.py          # combines CF + content scores
│   └── evaluation.py      # Precision@K, Recall@K, NDCG@K
├── notebooks/
│   └── 01_eda.py          # exploratory data analysis script
├── app/
│   ├── main.py             # FastAPI serving endpoint
│   └── streamlit_app.py   # interactive demo UI
├── requirements.txt
└── README.md
```

## Roadmap (3-4 weeks)

**Week 1 — EDA & Baseline**
- Run `notebooks/01_eda.py` to understand purchase distributions, repeat-purchase rate,
  cold-start severity (% of users/items with <5 interactions).
- Implement and evaluate `baseline_popularity.py`. This is your benchmark for everything else.

**Week 2 — Core Models**
- Build the user-item interaction matrix (`src/utils.py`).
- Train ALS collaborative filtering (`src/collaborative_filtering.py`).
- Build a content-based recommender using article descriptions/metadata (`src/content_based.py`).
- Evaluate both against the baseline using `src/evaluation.py` (Precision@K, Recall@K, NDCG@K)
  on a **time-based split** (train on transactions before date X, test on transactions after).

**Week 3 — Hybrid Model + Session Signals**
- Combine CF and content scores in `src/hybrid.py` (weighted blend or re-ranking).
- Optional stretch: add an "items frequently bought together" co-occurrence model for
  session-based recommendations.
- Build a results table comparing all approaches across metrics.

**Week 4 — Productionize & Tell the Story**
- Wrap your best model in `app/main.py` (FastAPI: `/recommend/{customer_id}`).
- Build `app/streamlit_app.py` so a reviewer can pick a customer and see recommendations
  with product images.
- Deploy to Hugging Face Spaces or Render. Record a short demo GIF for your README/LinkedIn.

## Setup

```bash
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Running the demo (once models are trained)

```bash
# API
uvicorn app.main:app --reload

# Streamlit UI
streamlit run app/streamlit_app.py
```

## Results (fill in once you've run evaluation)

| Model                  | Precision@10 | Recall@10 | NDCG@10 |
|------------------------|--------------|-----------|---------|
| Popularity baseline    |              |           |         |
| Collaborative filtering|              |           |         |
| Content-based          |              |           |         |
| Hybrid                 |              |           |         |

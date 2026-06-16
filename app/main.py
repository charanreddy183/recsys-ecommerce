"""
FastAPI app serving product recommendations.

Run with:
    uvicorn app.main:app --reload

Then visit http://127.0.0.1:8000/docs for interactive API docs.
"""

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from baseline_popularity import PopularityRecommender  # noqa: E402
from collaborative_filtering import ALSRecommender  # noqa: E402
from data_loader import load_processed  # noqa: E402

app = FastAPI(
    title="E-Commerce Recommendation API",
    description="Serves personalized product recommendations using a collaborative "
    "filtering model with a popularity-based fallback for cold-start users.",
    version="1.0.0",
)

# --- Load models at startup ---
# NOTE: train models first via:
#   python src/baseline_popularity.py
#   python src/collaborative_filtering.py
_train = None
_als_model: ALSRecommender | None = None
_popularity_model: PopularityRecommender | None = None


@app.on_event("startup")
def load_models():
    global _train, _als_model, _popularity_model
    try:
        _train = load_processed("train")
        _popularity_model = PopularityRecommender().fit(_train)
        _als_model = ALSRecommender.load()
    except FileNotFoundError as e:
        print(f"WARNING: model artifacts not found ({e}). "
              "Train models first (see README Week 2-3).")


class RecommendationResponse(BaseModel):
    customer_id: str
    recommendations: list[str]
    source: str  # "collaborative_filtering" or "popularity_fallback"


@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "message": "E-Commerce Recommendation API. See /docs for usage."}


@app.get("/recommend/{customer_id}", response_model=RecommendationResponse, tags=["recommendations"])
def recommend(customer_id: str, k: int = 10):
    if _popularity_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Train models first.")

    exclude = set()
    if _train is not None:
        exclude = set(_train.loc[_train["customer_id"] == customer_id, "article_id"])

    source = "popularity_fallback"
    recs: list[str] = []

    if _als_model is not None:
        recs = _als_model.recommend(customer_id, k=k, exclude=exclude)
        if recs:
            source = "collaborative_filtering"

    if len(recs) < k:
        fallback = _popularity_model.recommend(customer_id, k=k, exclude=exclude | set(recs))
        recs.extend(fallback)

    return RecommendationResponse(customer_id=customer_id, recommendations=recs[:k], source=source)

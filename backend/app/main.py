from datetime import datetime, timezone

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.analyzer import align_sentiment_and_prices, compute_metrics
from app.cache import get_cached_analysis, init_db, save_cached_analysis
from app.data_fetcher import fetch_news, fetch_prices
from app.sentiment import score_news_df

DISCLAIMER = (
    "EarningsWhisper is a learning project. It does not predict stock prices "
    "and is not investment advice."
)

app = FastAPI(
    title="EarningsWhisper API",
    description=DISCLAIMER,
    version="1.0.0",
)

# Allow our React frontend (Vite runs on port 5173 in M5) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["GET"],
    allow_headers=["*"],
)

# Initialize SQLite table on startup
init_db()


def _clean_float(val, digits: int = 4):
    """Convert pandas NaN to None so JSON serialization never crashes."""
    return None if pd.isna(val) else round(float(val), digits)


@app.get("/health")
def health_check():
    """Simple liveness endpoint to verify the backend is running."""
    return {
        "status": "ok",
        "model": "ProsusAI/finbert",
        "disclaimer": DISCLAIMER,
    }


@app.get("/analyze")
def analyze_ticker(
    ticker: str = Query(..., min_length=1, max_length=15, description="Stock ticker, e.g. AAPL"),
    days: int = Query(default=30, ge=7, le=180, description="Lookback window in calendar days (7-180)"),
    refresh: bool = Query(default=False, description="Set true to bypass SQLite cache"),
):
    """
    Fetch prices & news, score headlines with FinBERT, align to next trading day,
    compute honest metrics vs. majority-class baseline, and cache the result in SQLite.
    """
    clean_ticker = ticker.strip().upper()

    # 1. Check SQLite cache first (unless refresh=True)
    if not refresh:
        cached = get_cached_analysis(clean_ticker, days)
        if cached is not None:
            return cached

    # 2. Fetch raw prices (+5 buffer days for clean return alignment) and news
    try:
        prices_df = fetch_prices(clean_ticker, days=days + 5)
        news_df = fetch_news(clean_ticker, days=days)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 502
        msg = (
            "Finnhub rate limit reached (60 calls/min). Please wait a minute and retry."
            if status == 429
            else f"Upstream news API error (HTTP {status})."
        )
        raise HTTPException(status_code=status, detail=msg)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch market data: {exc}")

    if news_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No news headlines found for '{clean_ticker}' in the last {days} days.",
        )

    # 3. Run FinBERT scoring and M3 alignment + metrics
    scored_news_df = score_news_df(news_df)
    aligned_df = align_sentiment_and_prices(prices_df, scored_news_df)
    metrics = compute_metrics(aligned_df)

    # 4. Format daily time series for charts
    daily_series = [
        {
            "date": str(row["date"]),
            "close": _clean_float(row["close"], 2),
            "daily_return": _clean_float(row["daily_return"], 4),
            "next_day_return": _clean_float(row["next_day_return"], 4),
            "avg_sentiment": _clean_float(row["avg_sentiment"], 4),
            "headline_count": int(row["headline_count"]),
        }
        for _, row in aligned_df.iterrows()
    ]

    # 5. Format latest 100 headlines for UI table (metrics above use ALL scored headlines)
    headlines_list = [
        {
            "published_utc": row["published_utc"].isoformat(),
            "headline": row["headline"],
            "source": row["source"],
            "url": row["url"],
            "label": row["label"],
            "sentiment_score": _clean_float(row["sentiment_score"], 4),
            "p_positive": _clean_float(row["p_positive"], 4),
            "p_negative": _clean_float(row["p_negative"], 4),
        }
        for _, row in scored_news_df.head(100).iterrows()
    ]

    payload = {
        "ticker": clean_ticker,
        "days": days,
        "cached": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "news_provider": str(news_df["provider_api"].iloc[0]),
        "total_headlines_scored": len(scored_news_df),
        "disclaimer": DISCLAIMER,
        "metrics": metrics,
        "daily_series": daily_series,
        "headlines": headlines_list,
    }

    # 6. Save to SQLite cache for fast repeat lookups
    save_cached_analysis(clean_ticker, days, payload)
    return payload

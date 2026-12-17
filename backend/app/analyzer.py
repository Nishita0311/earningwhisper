from bisect import bisect_left
from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# US stock market (NYSE / NASDAQ) closes at 16:00 (4:00 PM) Eastern Time
MARKET_CLOSE_HOUR_ET = 16


def _map_to_effective_trading_day(published_et: pd.Timestamp, sorted_trading_dates: list):
    """
    Map a headline's US Eastern timestamp to the trading day whose close it can inform.
    - Before 16:00 ET on a trading day -> same day (public before close -> predicts next day's return).
    - At/after 16:00 ET -> shifted to next calendar day, then snapped to the next trading day.
    - Weekend/holiday -> snapped forward to the next trading day.
    Returns None if the headline falls after the last available trading day in prices_df.
    """
    candidate = published_et.date()
    if published_et.hour >= MARKET_CLOSE_HOUR_ET:
        candidate = candidate + timedelta(days=1)

    # Binary search (bisect_left) finds the first trading day >= candidate in O(log n)
    idx = bisect_left(sorted_trading_dates, candidate)
    if idx >= len(sorted_trading_dates):
        return None
    return sorted_trading_dates[idx]


def align_sentiment_and_prices(prices_df: pd.DataFrame, scored_news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate FinBERT headline scores to one average score per trading day
    and align each day's sentiment with the NEXT trading day's return.
    """
    prices = prices_df.copy()
    prices["date"] = pd.to_datetime(prices["date"]).dt.date
    prices = prices.sort_values("date").reset_index(drop=True)

    # Daily return on day t = (close_t - close_{t-1}) / close_{t-1}
    prices["daily_return"] = prices["close"].pct_change()
    # Next trading day's return = return of day (t + 1), placed on row t
    prices["next_day_return"] = prices["daily_return"].shift(-1)

    trading_dates = prices["date"].tolist()

    news = scored_news_df.copy()
    news["published_utc"] = pd.to_datetime(news["published_utc"], utc=True)
    # Convert UTC -> US Eastern Time (handles EST/EDT daylight saving automatically)
    news["published_et"] = news["published_utc"].dt.tz_convert("America/New_York")

    news["effective_date"] = news["published_et"].apply(
        lambda ts: _map_to_effective_trading_day(ts, trading_dates)
    )
    news = news.dropna(subset=["effective_date"])

    # Aggregate all headlines for each effective trading day
    daily_sentiment = (
        news.groupby("effective_date")
        .agg(
            avg_sentiment=("sentiment_score", "mean"),
            headline_count=("sentiment_score", "count"),
        )
        .reset_index()
        .rename(columns={"effective_date": "date"})
    )

    # Inner join keeps only trading days that have BOTH price data and news headlines
    aligned = pd.merge(prices, daily_sentiment, on="date", how="inner")
    aligned = aligned.sort_values("date").reset_index(drop=True)
    return aligned


def _safe_corr(func, x: pd.Series, y: pd.Series):
    """Run Pearson/Spearman safely; returns (None, None) if too few points or zero variance."""
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return None, None
    stat, p_val = func(x, y)
    return round(float(stat), 4), round(float(p_val), 4)


def compute_metrics(aligned_df: pd.DataFrame, train_ratio: float = 0.7) -> dict:
    """
    Compute Pearson & Spearman correlation and directional accuracy vs. a majority-class
    baseline using a chronological (time-based) train/test split.
    """
    # Drop the latest trading day whose next_day_return hasn't happened yet (NaN)
    df = aligned_df.dropna(subset=["avg_sentiment", "next_day_return"]).copy()
    df = df.sort_values("date").reset_index(drop=True)

    n_total = len(df)
    if n_total < 5:
        return {
            "sample_size": n_total,
            "error": "Not enough aligned trading days (need at least 5) to compute reliable metrics.",
        }

    # Target: 1 if next trading day closed higher, else 0
    df["actual_up"] = (df["next_day_return"] > 0).astype(int)
    # Simple rule: sentiment > 0 => predict UP (1), else DOWN (0)
    df["pred_up"] = (df["avg_sentiment"] > 0).astype(int)

    # Chronological time-based split (NEVER random shuffle on time series!)
    split_idx = max(1, min(n_total - 1, int(n_total * train_ratio)))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    # Majority class is learned STRICTLY from train_df to avoid test-set leakage
    majority_class = int(train_df["actual_up"].mean() >= 0.5)
    majority_label = "UP" if majority_class == 1 else "DOWN"

    # Full-sample correlations
    pearson_r, pearson_p = _safe_corr(pearsonr, df["avg_sentiment"], df["next_day_return"])
    spearman_r, spearman_p = _safe_corr(spearmanr, df["avg_sentiment"], df["next_day_return"])

    # Accuracy on unseen future test days (the honest benchmark)
    test_accuracy = float((test_df["pred_up"] == test_df["actual_up"]).mean())
    test_baseline_accuracy = float((test_df["actual_up"] == majority_class).mean())

    # Overall accuracy across all aligned days (for reference)
    full_accuracy = float((df["pred_up"] == df["actual_up"]).mean())
    full_baseline_accuracy = float((df["actual_up"] == majority_class).mean())

    beats_baseline = test_accuracy > test_baseline_accuracy

    return {
        "sample_size": n_total,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "train_date_range": f"{train_df['date'].min()} to {train_df['date'].max()}",
        "test_date_range": f"{test_df['date'].min()} to {test_df['date'].max()}",
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "majority_class_in_train": majority_label,
        "test_directional_accuracy": round(test_accuracy, 4),
        "test_baseline_accuracy": round(test_baseline_accuracy, 4),
        "full_directional_accuracy": round(full_accuracy, 4),
        "full_baseline_accuracy": round(full_baseline_accuracy, 4),
        "beats_baseline_on_test": beats_baseline,
        "small_sample_warning": n_total < 30,
    }


if __name__ == "__main__":
    # Quick terminal test reusing M2's saved AAPL CSV (no need to re-run FinBERT!)
    from pathlib import Path
    from data_fetcher import fetch_prices

    csv_path = Path(__file__).resolve().parent.parent / "data" / "aapl_scored_30d.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Run M2 notebook first to create {csv_path}")

    prices_df = fetch_prices("AAPL", days=35)
    scored_news_df = pd.read_csv(csv_path)

    aligned_df = align_sentiment_and_prices(prices_df, scored_news_df)
    metrics = compute_metrics(aligned_df)

    print("\n--- Aligned Daily Table (Last 5 Rows) ---")
    print(aligned_df[["date", "close", "avg_sentiment", "headline_count", "next_day_return"]].tail(5).to_string(index=False))

    print("\n--- Honest Evaluation Metrics (AAPL) ---")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

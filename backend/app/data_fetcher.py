import os
from datetime import date, timedelta

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

# .env file dhundh kar uske andar ka FINNHUB_API_KEY load karta hai
load_dotenv()

FINNHUB_BASE_URL = "https://finnhub.io/api/v1/company-news"


def fetch_prices(ticker: str, days: int = 30) -> pd.DataFrame:
    """
    yfinance se last `days` calendar days ke daily stock prices (OHLCV) laata hai.
    """
    ticker = ticker.strip().upper()
    end_date = date.today() + timedelta(days=1)  # yfinance end_date ko include nahi karta, isliye +1
    start_date = date.today() - timedelta(days=days)

    stock = yf.Ticker(ticker)
    df = stock.history(start=start_date.isoformat(), end=end_date.isoformat())

    if df.empty:
        raise ValueError(f"No price data found for ticker '{ticker}'. Check the symbol.")

    # Date pehle table ka index (row label) hota hai; reset_index() use normal column bana deta hai
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["Date"]).dt.date
    df = df[["date", "Open", "High", "Low", "Close", "Volume"]].copy()
    df.columns = ["date", "open", "high", "low", "close", "volume"]

    return df.sort_values("date").reset_index(drop=True)


def _fetch_yfinance_news_fallback(ticker: str) -> pd.DataFrame:
    """
    Backup news fetcher agar Finnhub empty return kare (jaise Indian .NS stocks pe).
    Note: yfinance sirf ~8-10 recent headlines deta hai.
    """
    raw_news = yf.Ticker(ticker).news or []
    rows = []

    for item in raw_news:
        content = item.get("content", item)
        headline = content.get("title") or item.get("title")
        if not headline:
            continue

        pub_time = content.get("pubDate") or item.get("providerPublishTime")
        if isinstance(pub_time, (int, float)):
            published_utc = pd.to_datetime(pub_time, unit="s", utc=True)
        else:
            published_utc = pd.to_datetime(pub_time, utc=True, errors="coerce")

        provider = content.get("provider", {})
        source = provider.get("displayName") if isinstance(provider, dict) else item.get("publisher", "Yahoo Finance")
        url_obj = content.get("canonicalUrl", {})
        url = url_obj.get("url") if isinstance(url_obj, dict) else item.get("link", "")

        rows.append({
            "published_utc": published_utc,
            "headline": headline.strip(),
            "source": source or "Yahoo Finance",
            "url": url or "",
            "provider_api": "yfinance_fallback",
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.dropna(subset=["published_utc"]).drop_duplicates(subset=["headline"])
        df = df.sort_values("published_utc", ascending=False).reset_index(drop=True)
    return df


def fetch_news(ticker: str, days: int = 30, chunk_days: int = 4) -> pd.DataFrame:
    """
    Fetch dated company news headlines from Finnhub using 7-day chunks so high-volume
    stocks like AAPL don't get truncated by Finnhub's ~250-article per-call cap.
    Falls back to yfinance news if Finnhub returns 0 headlines.
    """
    ticker = ticker.strip().upper()
    api_key = os.getenv("FINNHUB_API_KEY")

    if not api_key or api_key == "your_finnhub_api_key_here":
        raise ValueError("FINNHUB_API_KEY is missing in .env. Add your key and retry.")

    end_date = date.today()
    start_date = end_date - timedelta(days=days)

    all_articles = []
    chunk_end = end_date

    # 7-7 din ke windows mein loop chalao taaki har window ~250 cap ke neeche rahe
    while chunk_end >= start_date:
        chunk_start = max(start_date, chunk_end - timedelta(days=chunk_days - 1))
        params = {
            "symbol": ticker,
            "from": chunk_start.isoformat(),
            "to": chunk_end.isoformat(),
            "token": api_key,
        }
        response = requests.get(FINNHUB_BASE_URL, params=params, timeout=15)
        response.raise_for_status()
        all_articles.extend(response.json())

        # Agle pichhle week pe shift ho jao
        chunk_end = chunk_start - timedelta(days=1)

    if not all_articles:
        print(f"[Info] Finnhub returned 0 headlines for '{ticker}'. Trying yfinance fallback...")
        return _fetch_yfinance_news_fallback(ticker)

    rows = []
    for art in all_articles:
        headline = (art.get("headline") or "").strip()
        ts = art.get("datetime")
        if not headline or not ts:
            continue

        rows.append({
            "published_utc": pd.to_datetime(ts, unit="s", utc=True),
            "headline": headline,
            "source": art.get("source", "Unknown"),
            "url": art.get("url", ""),
            "provider_api": "finnhub",
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["headline"]).sort_values("published_utc", ascending=False).reset_index(drop=True)
    return df


if __name__ == "__main__":
    # Ye block tabhi chalta hai jab tum is file ko directly terminal se run karti ho
    test_ticker = "AAPL"
    prices_df = fetch_prices(test_ticker, days=30)
    news_df = fetch_news(test_ticker, days=30)

    print(f"\n--- {test_ticker} Prices ({len(prices_df)} trading days) ---")
    print(prices_df.tail(5))

    print(f"\n--- {test_ticker} News ({len(news_df)} unique headlines) ---")
    print(news_df[["published_utc", "source", "headline"]].head(5))
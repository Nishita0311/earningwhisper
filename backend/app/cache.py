import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

# SQLite database file inside backend/data/ (already ignored by .gitignore)
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "earningswhisper.db"
CACHE_TTL_HOURS = 12


def _get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    """Create the cache table if it doesn't exist yet."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_cache (
                ticker TEXT NOT NULL,
                days INTEGER NOT NULL,
                cached_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (ticker, days)
            )
            """
        )
        conn.commit()


def get_cached_analysis(ticker: str, days: int) -> dict | None:
    """Return cached analysis dict if found and fresher than CACHE_TTL_HOURS, else None."""
    with _get_connection() as conn:
        row = conn.execute(
            """
            SELECT cached_at_utc, payload_json
            FROM analysis_cache
            WHERE ticker = ? AND days = ?
            """,
            (ticker.upper(), days),
        ).fetchone()

    if not row:
        return None

    cached_at = datetime.fromisoformat(row[0])
    age = datetime.now(timezone.utc) - cached_at
    if age > timedelta(hours=CACHE_TTL_HOURS):
        return None

    payload = json.loads(row[1])
    payload["cached"] = True
    return payload


def save_cached_analysis(ticker: str, days: int, payload: dict) -> None:
    """Insert or overwrite the cached JSON result for (ticker, days)."""
    now_utc = datetime.now(timezone.utc).isoformat()
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO analysis_cache (ticker, days, cached_at_utc, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (ticker.upper(), days, now_utc, json.dumps(payload)),
        )
        conn.commit()

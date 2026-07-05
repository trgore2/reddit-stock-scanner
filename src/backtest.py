"""Backtesting (step 6): validate the scoring pipeline against reality.

Runs the *exact same* scoring pipeline (src/pipeline.py) as of a past
date, using only Reddit data already sitting in the local SQLite cache -
this mode never calls the Reddit API. If you haven't been running `scan`
regularly, there won't be historical data to backtest against for a given
date. It then looks up each qualifying ticker's actual price change 1/4/12
weeks later via yfinance and reports hit rate + average return by score
decile, so `signals.weights` can be tuned against realized outcomes
instead of guesses.

Known limitation: yfinance only exposes *current* fundamentals, not a
point-in-time snapshot. The fundamentals-based rank used in a backtest
therefore reflects today's balance sheet/valuation, not what a redditor
would have seen on `as_of_date`. Price history, in contrast, is properly
point-in-time. Weight backtested fundamental-rank correlations with more
skepticism than the Reddit-signal-score correlations for this reason.
"""
from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from src import db
from src.config import get
from src.net_utils import retry_with_backoff
from src.pipeline import run_pipeline_on_data
from src.tickers import load_symbol_universe

logger = logging.getLogger(__name__)


def _load_historical_data(
    conn: Any, subreddits: list[str], as_of_ts: float, window_days: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pull posts/comments/authors from the local cache only - no API calls."""
    since_ts = as_of_ts - window_days * 86400
    posts_df = db.fetch_posts_df(conn, subreddits=subreddits, since_ts=since_ts, until_ts=as_of_ts)
    if posts_df.empty:
        return posts_df, pd.DataFrame(), pd.DataFrame()
    comments_df = db.fetch_comments_df(conn, posts_df["post_id"].tolist())
    authors = pd.unique(pd.concat([posts_df["author"], comments_df["author"]], ignore_index=True).dropna())
    authors_df = db.fetch_authors_df(conn, list(authors))
    return posts_df, comments_df, authors_df


def _get_price_series(ticker: str, start: pd.Timestamp, end: pd.Timestamp, config: dict[str, Any]) -> pd.Series | None:
    def _fetch() -> pd.DataFrame:
        return yf.Ticker(ticker).history(
            start=start.strftime("%Y-%m-%d"), end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        )

    fetch = retry_with_backoff(config)(_fetch)
    try:
        hist = fetch()
    except Exception as exc:  # noqa: BLE001 - one bad ticker shouldn't kill the whole backtest
        logger.warning("Price history fetch failed for %s: %s", ticker, exc)
        return None
    if hist is None or hist.empty:
        return None
    series = hist["Close"].copy()
    if series.index.tz is not None:
        series.index = series.index.tz_localize(None)
    return series


def _price_near(series: pd.Series | None, target: pd.Timestamp) -> float | None:
    """Closest trading-day close on or before `target`; falls back to the
    earliest available price if `target` predates the series entirely."""
    if series is None or series.empty:
        return None
    on_or_before = series[series.index <= target]
    if not on_or_before.empty:
        return float(on_or_before.iloc[-1])
    return float(series.iloc[0])


def compute_forward_returns(
    ticker_list: list[str], as_of: pd.Timestamp, horizons_weeks: list[int], config: dict[str, Any]
) -> pd.DataFrame:
    """Look up each ticker's actual price change `horizons_weeks` after `as_of`.

    A horizon that hasn't fully elapsed yet (as_of + horizon > now) is left
    as NaN rather than silently reporting a partial-period return.
    """
    now = pd.Timestamp.utcnow().tz_localize(None)
    max_horizon_days = max(horizons_weeks) * 7
    rows = []
    for ticker in ticker_list:
        series = _get_price_series(
            ticker, as_of - pd.Timedelta(days=7), as_of + pd.Timedelta(days=max_horizon_days + 5), config
        )
        baseline = _price_near(series, as_of)
        row: dict[str, Any] = {"ticker": ticker, "baseline_price": baseline}
        for weeks in horizons_weeks:
            target = as_of + pd.Timedelta(weeks=weeks)
            if target > now:
                row[f"return_{weeks}w"] = np.nan
                continue
            price = _price_near(series, target)
            if baseline and price is not None and baseline > 0:
                row[f"return_{weeks}w"] = (price - baseline) / baseline
            else:
                row[f"return_{weeks}w"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _decile_summary(
    df: pd.DataFrame, score_col: str, horizons_weeks: list[int], n_deciles: int, hit_threshold: float
) -> pd.DataFrame:
    scored = df.dropna(subset=[score_col]).copy()
    if scored.empty:
        return pd.DataFrame()
    try:
        scored["decile"] = pd.qcut(scored[score_col], n_deciles, labels=False, duplicates="drop") + 1
    except ValueError:
        scored["decile"] = 1  # too few distinct scores to form real deciles

    rows = []
    for weeks in horizons_weeks:
        col = f"return_{weeks}w"
        if col not in scored.columns:
            continue
        for decile, group in scored.groupby("decile"):
            valid = group[col].dropna()
            if valid.empty:
                continue
            rows.append(
                {
                    "score_basis": score_col,
                    "decile": int(decile),
                    "horizon_weeks": weeks,
                    "n_tickers": len(valid),
                    "hit_rate": float((valid > hit_threshold).mean()),
                    "avg_return_pct": float(valid.mean() * 100),
                    "median_return_pct": float(valid.median() * 100),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["score_basis", "horizon_weeks", "decile"]).reset_index(drop=True)


def run_backtest(as_of_date: date, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Score tickers as of `as_of_date` using cached Reddit data, then grade
    the calls against actual subsequent price action.

    Returns {"scored": <per-ticker results + forward returns>,
             "decile_summary": <hit rate / avg return by decile, for both
             the Reddit signal score and the fundamental score>}.
    """
    conn = db.get_connection(get(config, "cache.db_path"))
    try:
        as_of_ts = datetime.combine(as_of_date, datetime.min.time()).timestamp()
        window_days = get(config, "reddit.time_window_days", 7)
        subreddits = get(config, "reddit.subreddits")

        posts_df, comments_df, authors_df = _load_historical_data(conn, subreddits, as_of_ts, window_days)
        if posts_df.empty:
            logger.warning(
                "No cached Reddit posts found in the %dd window before %s. Backtesting only "
                "uses locally cached data (never hits the live API) - run `scan` regularly so "
                "history accumulates, or pick a date you've already scanned.",
                window_days, as_of_date,
            )
            return {"scored": pd.DataFrame(), "decile_summary": pd.DataFrame()}

        symbol_universe = load_symbol_universe(config)
        ranked_df = run_pipeline_on_data(posts_df, comments_df, authors_df, config, symbol_universe)
        if ranked_df.empty:
            logger.warning("No tickers survived scoring as of %s.", as_of_date)
            return {"scored": pd.DataFrame(), "decile_summary": pd.DataFrame()}
    finally:
        conn.close()

    horizons_weeks = get(config, "backtest.horizons_weeks", [1, 4, 12])
    n_deciles = get(config, "backtest.score_deciles", 10)
    hit_threshold = get(config, "backtest.hit_return_threshold", 0.0)

    returns_df = compute_forward_returns(ranked_df["ticker"].tolist(), pd.Timestamp(as_of_date), horizons_weeks, config)
    scored = ranked_df.merge(returns_df, on="ticker", how="left")

    decile_summary = pd.concat(
        [
            _decile_summary(scored, "adjusted_score", horizons_weeks, n_deciles, hit_threshold),
            _decile_summary(scored, "fundamental_score", horizons_weeks, n_deciles, hit_threshold),
        ],
        ignore_index=True,
    )

    n_with_returns = int(scored.get("return_1w", pd.Series(dtype=float)).notna().sum())
    logger.info("Backtest as of %s: %d ticker(s) scored, %d with valid forward-return data",
                as_of_date, len(scored), n_with_returns)
    return {"scored": scored, "decile_summary": decile_summary}

"""Fundamental screen (step 5 of the pipeline).

Reddit engagement gets a ticker onto the list; this module decides how it
ranks. For every surviving ticker we pull, via yfinance: market cap, price
vs. 52-week range, valuation multiples (P/E, P/S, EV/EBITDA), debt/equity,
cash position, and shares-outstanding growth (dilution).

Sector medians are computed *within the current run's ticker universe*
(there's no bundled external sector database) - each ticker is compared
against the median of whatever other tickers in this run share its
yfinance-reported sector. This is a real limitation for small runs; the
number of peers used is always reported (`n_peers_in_run`) so a thin
comparison is visible, not hidden.

Many small caps are missing half of their `.info` fields (no analyst
coverage, no EV/EBITDA, etc.). Every fetch is wrapped so missing data
produces NaN + a logged flag, never a crash. `low_confidence` marks
tickers where too few fundamental components were available to trust the
score.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from src import db
from src.net_utils import retry_with_backoff

logger = logging.getLogger(__name__)

_FIELD_LABELS = {
    "pe_trailing": "trailing P/E",
    "pe_forward": "forward P/E",
    "ps_ratio": "P/S",
    "ev_ebitda": "EV/EBITDA",
    "debt_to_equity": "debt/equity",
    "total_cash": "cash position",
    "dilution_pct": "share dilution (1y)",
    "sector": "sector classification",
}


def _get_conn(config: dict[str, Any], conn):
    if conn is not None:
        return conn, False
    path = config.get("fundamentals", {}).get("cache_db_path") or config["cache"]["db_path"]
    return db.get_connection(path), True


def _compute_dilution_pct(ticker_obj: "yf.Ticker") -> float | None:
    """Shares-outstanding growth over the trailing year, via yfinance's share-count history."""
    try:
        start = (pd.Timestamp.utcnow() - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
        shares = ticker_obj.get_shares_full(start=start)
        if shares is None or len(shares) < 2:
            return None
        first, last = float(shares.iloc[0]), float(shares.iloc[-1])
        if first <= 0:
            return None
        return (last - first) / first * 100.0
    except Exception as exc:  # noqa: BLE001 - yfinance's failure modes vary widely
        logger.debug("Dilution lookup failed for %s: %s", getattr(ticker_obj, "ticker", "?"), exc)
        return None


def _raw_yf_fetch(ticker: str) -> dict[str, Any]:
    t = yf.Ticker(ticker)
    info = t.info or {}
    return {
        "ticker": ticker,
        "market_cap": info.get("marketCap"),
        "current_price": info.get("currentPrice") or info.get("regularMarketPrice"),
        "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
        "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
        "pe_trailing": info.get("trailingPE"),
        "pe_forward": info.get("forwardPE"),
        "ps_ratio": info.get("priceToSalesTrailing12Months"),
        "ev_ebitda": info.get("enterpriseToEbitda"),
        "debt_to_equity": info.get("debtToEquity"),
        "total_cash": info.get("totalCash"),
        "shares_outstanding": info.get("sharesOutstanding"),
        "dilution_pct": _compute_dilution_pct(t),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
    }


def _fetch_from_yfinance(ticker: str, config: dict[str, Any]) -> dict[str, Any]:
    fetch = retry_with_backoff(config)(_raw_yf_fetch)
    try:
        data = fetch(ticker)
    except Exception as exc:  # noqa: BLE001 - never let one bad ticker crash the screen
        logger.error("yfinance fetch failed for %s after retries: %s", ticker, exc)
        data = {"ticker": ticker, "fetch_error": str(exc)}

    data["data_quality_flags"] = [
        label for key, label in _FIELD_LABELS.items() if data.get(key) in (None, "")
    ]
    data["fetched_at"] = time.time()
    return data


def fetch_fundamentals(ticker: str, config: dict[str, Any], conn=None) -> dict[str, Any]:
    """Fetch one ticker's fundamentals, using the SQLite cache when fresh."""
    ttl_hours = config["fundamentals"]["cache_ttl_hours"]
    conn, owns_conn = _get_conn(config, conn)
    try:
        cached = db.get_fresh_fundamentals(conn, ticker, ttl_hours)
        if cached is not None:
            return cached
        data = _fetch_from_yfinance(ticker, config)
        db.set_fundamentals_cache(conn, ticker, data)
        conn.commit()
        return data
    finally:
        if owns_conn:
            conn.close()


def get_market_caps(tickers: list[str], config: dict[str, Any], conn=None) -> dict[str, float | None]:
    """Cheap lookup used by pump_filter.py's micro-cap coordinated-attention check.

    Shares the same cache as the full fundamental screen, so calling this
    ahead of `screen_fundamentals` for the same ticker doesn't cost a
    second yfinance round trip.
    """
    conn, owns_conn = _get_conn(config, conn)
    try:
        return {t: fetch_fundamentals(t, config, conn=conn).get("market_cap") for t in tickers}
    finally:
        if owns_conn:
            conn.close()


# --------------------------------------------------------------------------
# Sector medians + value scoring
# --------------------------------------------------------------------------

def _compute_sector_medians(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sector"] = df["sector"].fillna("Unknown")
    metric_cols = ["pe_trailing", "ps_ratio", "ev_ebitda"]
    medians = df.groupby("sector")[metric_cols].median().add_prefix("sector_median_").reset_index()
    peer_counts = df.groupby("sector").size().rename("n_peers_in_run").reset_index()
    df = df.merge(medians, on="sector", how="left").merge(peer_counts, on="sector", how="left")
    return df


def _normalize_0_100(series: pd.Series, invert: bool = False) -> pd.Series:
    s = series.astype(float)
    valid = s.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=s.index)
    lo, hi = valid.min(), valid.max()
    if hi - lo < 1e-9:
        norm = pd.Series(np.where(s.isna(), np.nan, 50.0), index=s.index)
        return norm
    norm = (s - lo) / (hi - lo) * 100
    if invert:
        norm = 100 - norm
    return norm


def _compute_value_score(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    weights = config["fundamentals"]["weights"]
    dilution_flag_threshold = config["fundamentals"]["dilution_flag_threshold_pct"]
    min_components = config["fundamentals"]["min_components_for_confidence"]

    def discount(value_col: str, median_col: str) -> pd.Series:
        v, m = df[value_col], df[median_col]
        with np.errstate(divide="ignore", invalid="ignore"):
            d = (m - v) / m.abs()
        d[(m.isna()) | (v.isna()) | (m == 0)] = np.nan
        return d

    valuation_discount = pd.concat(
        [
            discount("pe_trailing", "sector_median_pe_trailing"),
            discount("ps_ratio", "sector_median_ps_ratio"),
            discount("ev_ebitda", "sector_median_ev_ebitda"),
        ],
        axis=1,
    ).mean(axis=1, skipna=True)
    df["valuation_discount_pct"] = valuation_discount * 100
    valuation_score = _normalize_0_100(valuation_discount)

    debt_score = _normalize_0_100(df["debt_to_equity"], invert=True)

    cash_ratio = df["total_cash"] / df["market_cap"]
    cash_ratio[(df["market_cap"].isna()) | (df["market_cap"] == 0)] = np.nan
    df["cash_to_market_cap_pct"] = cash_ratio * 100
    cash_score = _normalize_0_100(cash_ratio)

    dilution_score = _normalize_0_100(df["dilution_pct"], invert=True)
    df["dilution_flag"] = df["dilution_pct"] > dilution_flag_threshold

    price_range = df["fifty_two_week_high"] - df["fifty_two_week_low"]
    price_position = (df["current_price"] - df["fifty_two_week_low"]) / price_range
    price_position[(price_range.isna()) | (price_range == 0)] = np.nan
    df["price_52w_position_pct"] = (price_position * 100).clip(lower=0, upper=100)
    # Framed as a *value* signal (closer to the 52w low scores higher) -
    # this is a proxy, not a quality judgement; a stock can be near its low
    # because it's cheap or because something is genuinely wrong with it.
    # fundamental_score intentionally gives this the smallest default
    # weight for that reason (see config.yaml: fundamentals.weights).
    price_position_score = 100 - df["price_52w_position_pct"]

    components = pd.DataFrame(
        {
            "valuation": valuation_score,
            "debt": debt_score,
            "cash": cash_score,
            "dilution": dilution_score,
            "price_position": price_position_score,
        }
    )
    for name, series in components.items():
        df[f"{name}_score"] = series

    weighted_sum = pd.Series(0.0, index=df.index)
    weight_total = pd.Series(0.0, index=df.index)
    for name, series in components.items():
        w = weights[name]
        available = series.notna()
        weighted_sum = weighted_sum + series.fillna(0) * w * available
        weight_total = weight_total + w * available

    df["n_fundamental_components"] = components.notna().sum(axis=1)
    df["low_confidence"] = df["n_fundamental_components"] < min_components
    df["fundamental_score"] = np.where(weight_total > 0, weighted_sum / weight_total, np.nan)
    return df


def screen_fundamentals(tickers: list[str], config: dict[str, Any], conn=None) -> pd.DataFrame:
    """Fetch + score fundamentals for every surviving ticker.

    Returns one row per ticker with raw fundamentals, sector medians,
    per-component scores, `fundamental_score` (0-100, higher = more
    undervalued by this run's peer comparison), and `low_confidence` /
    `data_quality_flags` for transparency when data is thin.
    """
    if not tickers:
        return pd.DataFrame()

    conn, owns_conn = _get_conn(config, conn)
    try:
        rows = [fetch_fundamentals(t, config, conn=conn) for t in tickers]
    finally:
        if owns_conn:
            conn.close()

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = _compute_sector_medians(df)
    df = _compute_value_score(df, config)
    logger.info("Screened fundamentals for %d ticker(s); %d flagged low_confidence",
                len(df), int(df["low_confidence"].sum()))
    return df

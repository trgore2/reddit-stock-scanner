"""Ticker extraction and validation (step 2 of the pipeline).

Two detection patterns:
  * $CASHTAG  - explicit, user-intended ticker reference. Always trusted.
  * STANDALONE - a bare 2-5 letter uppercase word (e.g. "GME"). Noisy,
    because plenty of real tickers are also common English words/acronyms
    (ALL, IT, ON, SO, CAN, ARE...). Standalone matches must (a) survive the
    exchange-symbol validation, (b) not be in the configurable blocklist,
    and (c) appear at least `tickers.standalone_min_occurrences` times
    across the corpus - unless the same ticker also shows up at least once
    as a $cashtag, in which case it's trusted immediately.

The exchange symbol universe is downloaded from NASDAQ Trader's public
symbol directories and cached to parquet (config: tickers.symbol_cache_*).
"""
from __future__ import annotations

import io
import logging
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import get
from src.net_utils import retry_with_backoff

logger = logging.getLogger(__name__)

_CASHTAG_RE = re.compile(r"\$([A-Za-z]{1,5})\b")


def _standalone_regex(config: dict[str, Any]) -> re.Pattern:
    lo = get(config, "tickers.min_ticker_len", 2)
    hi = get(config, "tickers.max_ticker_len", 5)
    return re.compile(rf"\b([A-Z]{{{lo},{hi}}})\b")


# --------------------------------------------------------------------------
# Symbol universe (NASDAQ / NYSE / AMEX validation list)
# --------------------------------------------------------------------------

def _download_symbol_file(url: str) -> pd.DataFrame:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    # NASDAQ Trader appends a "File Creation Time: ..." footer line that
    # breaks the pipe-delimited parsing if left in.
    lines = [ln for ln in resp.text.splitlines() if not ln.startswith("File Creation Time")]
    return pd.read_csv(io.StringIO("\n".join(lines)), sep="|")


def load_symbol_universe(config: dict[str, Any], force_refresh: bool = False) -> set[str]:
    """Return the set of valid exchange ticker symbols, using a parquet cache."""
    cache_path = Path(get(config, "tickers.symbol_cache_path"))
    cache_days = get(config, "tickers.symbol_cache_days", 7)

    if not force_refresh and cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600
        if age_hours < cache_days * 24:
            symbols = set(pd.read_parquet(cache_path)["symbol"])
            logger.info("Loaded %d exchange symbols from cache (%.1fh old)", len(symbols), age_hours)
            return symbols

    download = retry_with_backoff(config, (requests.exceptions.RequestException,))(_download_symbol_file)

    symbols: set[str] = set()
    for url in get(config, "tickers.symbol_list_urls"):
        try:
            df = download(url)
        except requests.exceptions.RequestException as exc:
            logger.error("Failed to download symbol list from %s: %s", url, exc)
            continue
        symbol_col = "Symbol" if "Symbol" in df.columns else "ACT Symbol"
        if "Test Issue" in df.columns:
            df = df[df["Test Issue"] != "Y"]
        symbols.update(df[symbol_col].dropna().astype(str).str.strip().str.upper())

    if not symbols:
        if cache_path.exists():
            logger.warning("Symbol list downloads failed; falling back to stale cache at %s", cache_path)
            return set(pd.read_parquet(cache_path)["symbol"])
        raise RuntimeError(
            "Could not build ticker symbol universe: all downloads failed and no cache exists."
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": sorted(symbols)}).to_parquet(cache_path, index=False)
    logger.info("Downloaded and cached %d exchange symbols to %s", len(symbols), cache_path)
    return symbols


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

def _extract_candidates(text: str, standalone_re: re.Pattern) -> list[tuple[str, bool]]:
    """Return (ticker, via_cashtag) candidate tuples found in a block of text."""
    if not text:
        return []
    cashtags = {m.group(1).upper() for m in _CASHTAG_RE.finditer(text)}
    standalone = {m.group(1) for m in standalone_re.finditer(text)}
    candidates = [(t, True) for t in cashtags]
    candidates += [(t, False) for t in standalone if t not in cashtags]
    return candidates


def _is_valid_ticker(
    ticker: str, symbol_universe: set[str], blocklist: set[str], min_len: int, max_len: int
) -> bool:
    if ticker in blocklist:
        return False
    if not (min_len <= len(ticker) <= max_len):
        return False
    return ticker in symbol_universe


def aggregate_mentions(
    posts_df: pd.DataFrame,
    comments_df: pd.DataFrame,
    config: dict[str, Any],
    symbol_universe: set[str],
) -> pd.DataFrame:
    """Scan posts (title + body) and comments for validated ticker mentions.

    Returns a long-format DataFrame, one row per (ticker, mention) with
    columns: ticker, source_type, post_id, comment_id, author, created_utc,
    via_cashtag, subreddit. Downstream modules (signals, pump_filter) all
    consume this table.
    """
    blocklist = {b.upper() for b in get(config, "tickers.blocklist", [])}
    min_len = get(config, "tickers.min_ticker_len", 2)
    max_len = get(config, "tickers.max_ticker_len", 5)
    standalone_min_occ = get(config, "tickers.standalone_min_occurrences", 3)
    standalone_re = _standalone_regex(config)

    rows: list[dict[str, Any]] = []

    for post in posts_df.itertuples():
        text = f"{post.title or ''}\n{post.body or ''}"
        for ticker, via_cash in _extract_candidates(text, standalone_re):
            if not _is_valid_ticker(ticker, symbol_universe, blocklist, min_len, max_len):
                continue
            rows.append(
                {
                    "ticker": ticker,
                    "source_type": "post",
                    "post_id": post.post_id,
                    "comment_id": None,
                    "author": post.author,
                    "created_utc": post.created_utc,
                    "via_cashtag": via_cash,
                    "subreddit": post.subreddit,
                }
            )

    if not comments_df.empty:
        subreddit_by_post = posts_df.set_index("post_id")["subreddit"].to_dict()
        for comment in comments_df.itertuples():
            for ticker, via_cash in _extract_candidates(comment.body, standalone_re):
                if not _is_valid_ticker(ticker, symbol_universe, blocklist, min_len, max_len):
                    continue
                rows.append(
                    {
                        "ticker": ticker,
                        "source_type": "comment",
                        "post_id": comment.post_id,
                        "comment_id": comment.comment_id,
                        "author": comment.author,
                        "created_utc": comment.created_utc,
                        "via_cashtag": via_cash,
                        "subreddit": subreddit_by_post.get(comment.post_id),
                    }
                )

    mentions_df = pd.DataFrame(
        rows,
        columns=["ticker", "source_type", "post_id", "comment_id", "author",
                 "created_utc", "via_cashtag", "subreddit"],
    )
    if mentions_df.empty:
        logger.warning("No valid ticker mentions found in this run's data.")
        return mentions_df

    has_cashtag = mentions_df.groupby("ticker")["via_cashtag"].any()
    counts = mentions_df.groupby("ticker").size()
    trusted = set(has_cashtag[has_cashtag].index) | set(counts[counts >= standalone_min_occ].index)
    dropped = sorted(set(mentions_df["ticker"].unique()) - trusted)
    if dropped:
        logger.info(
            "Dropping %d low-confidence standalone-only ticker(s) (< %d occurrences, no $cashtag): %s",
            len(dropped), standalone_min_occ, dropped,
        )
    mentions_df = mentions_df[mentions_df["ticker"].isin(trusted)].reset_index(drop=True)
    logger.info(
        "Extracted %d validated ticker mentions across %d unique tickers.",
        len(mentions_df), mentions_df["ticker"].nunique(),
    )
    return mentions_df

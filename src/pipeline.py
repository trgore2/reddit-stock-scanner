"""Shared scoring orchestration.

Turns a slice of cached Reddit data (posts/comments/authors DataFrames)
into a ranked ticker table by chaining tickers -> signals -> pump_filter
-> fundamentals. Used by both main.py's live `scan` command and
backtest.py's historical scoring - they must use identical logic, since
the entire point of backtesting is to validate this pipeline against
reality.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src import fundamentals, pump_filter, signals, tickers

logger = logging.getLogger(__name__)


def run_pipeline_on_data(
    posts_df: pd.DataFrame,
    comments_df: pd.DataFrame,
    authors_df: pd.DataFrame,
    config: dict[str, Any],
    symbol_universe: set[str],
) -> pd.DataFrame:
    """Extract tickers, score them, flag pumps, screen fundamentals, and rank.

    Reddit signal score (`adjusted_score`, post-pump-penalty) is used only
    as a *qualifying gate* (`output.min_score_to_qualify`) - above that
    bar, tickers are ordered by `fundamental_score`. Reddit engagement
    gets a ticker onto the list; fundamentals decide how it ranks.
    """
    mentions_df = tickers.aggregate_mentions(posts_df, comments_df, config, symbol_universe)
    if mentions_df.empty:
        return pd.DataFrame()

    signals_df = signals.compute_all_signals(mentions_df, posts_df, comments_df, authors_df, config)
    if signals_df.empty:
        return pd.DataFrame()

    flagged_df = pump_filter.apply_pump_filters(signals_df, mentions_df, posts_df, authors_df, config)

    min_score = config["output"]["min_score_to_qualify"]
    qualifying = flagged_df[flagged_df["adjusted_score"] >= min_score].copy()
    dropped_n = len(flagged_df) - len(qualifying)
    if dropped_n:
        logger.info(
            "%d/%d ticker(s) did not clear the qualifying Reddit score of %.0f",
            dropped_n, len(flagged_df), min_score,
        )
    if qualifying.empty:
        logger.warning("No tickers cleared the qualifying score this run.")
        return qualifying

    fundamentals_df = fundamentals.screen_fundamentals(qualifying["ticker"].tolist(), config)
    if fundamentals_df.empty:
        merged = qualifying.copy()
        merged["fundamental_score"] = np.nan
    else:
        merged = qualifying.merge(fundamentals_df, on="ticker", how="left", suffixes=("", "_fund"))

    # Never silently drop a ticker for lacking fundamentals - it just sorts
    # after tickers that have usable data (na_position="last").
    merged["fundamental_score"] = merged["fundamental_score"].astype(float)
    merged = merged.sort_values(
        by=["fundamental_score", "adjusted_score"], ascending=[False, False], na_position="last"
    ).reset_index(drop=True)
    merged.insert(0, "rank", range(1, len(merged) + 1))
    return merged

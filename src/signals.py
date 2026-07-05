"""Signal scoring (step 3 of the pipeline) - reward conviction, not hype.

Four independently-computed pillars, each normalized to a 0-100 scale
across the tickers found in the current run, then blended via
`signals.weights` in config.yaml into a single composite score:

  momentum     - day-over-day mention growth, boosted for still-low-volume
                 "early discovery" tickers and penalized for tickers
                 already at peak attention.
  quality      - post length, presence of financial figures, comment
                 engagement depth, and the ratio of substantive comments to
                 one-liners/emoji.
  credibility  - median account age/karma of the users mentioning a ticker.
  sentiment    - VADER compound sentiment, blended with its dispersion so
                 uniform euphoria (high mean, low spread) is treated as a
                 warning sign rather than a bullish signal, and genuine
                 debate (higher spread) is treated as healthier.

Every intermediate number that feeds the composite score is kept in the
output DataFrame (not just the final score) so report.py can explain
*why* a ticker scored the way it did.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.config import get

logger = logging.getLogger(__name__)

_analyzer = SentimentIntensityAnalyzer()

_FIN_FIGURE_RE = re.compile(
    r"(\$\s?\d[\d,]*\.?\d*)"          # $1,200 / $45.50
    r"|(\d+(\.\d+)?\s?%)"             # 12% / 3.5 %
    r"|\b(EPS|P/E|PE ratio|EBITDA|revenue|earnings|guidance|"
    r"market cap|book value|dividend|yield|debt|cash flow|margin)\b",
    re.IGNORECASE,
)


def _normalize_0_100(series: pd.Series) -> pd.Series:
    """Min-max normalize a series to 0-100. A constant series maps to 50 (neutral)."""
    if series.empty:
        return series
    lo, hi = series.min(), series.max()
    if pd.isna(lo) or pd.isna(hi) or (hi - lo) < 1e-9:
        return pd.Series(50.0, index=series.index)
    return (series - lo) / (hi - lo) * 100.0


# --------------------------------------------------------------------------
# Momentum
# --------------------------------------------------------------------------

def compute_momentum(mentions_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    cfg = config["signals"]["momentum"]
    lookback_days = cfg["lookback_days"]
    recent_days = cfg["recent_days"]
    early_pct = cfg["early_discovery_percentile"]
    early_bonus = cfg["early_discovery_bonus"]
    peak_pct = cfg["peak_penalty_percentile"]
    peak_mult = cfg["peak_penalty_multiplier"]

    cols = ["ticker", "mentions_total", "mentions_recent", "mentions_recent_per_day",
            "mentions_prior_per_day", "growth_pct", "discovery_multiplier", "momentum_score"]
    if mentions_df.empty:
        return pd.DataFrame(columns=cols)

    # Anchor "now" to the latest mention timestamp seen, rather than
    # wall-clock time, so this also works unmodified in backtest.py when
    # scoring as of a past date.
    now = mentions_df["created_utc"].max()
    cutoff_recent = now - recent_days * 86400
    cutoff_lookback = now - lookback_days * 86400

    window_df = mentions_df[mentions_df["created_utc"] >= cutoff_lookback]
    total_counts = window_df.groupby("ticker").size().rename("mentions_total")
    recent_counts = (
        window_df[window_df["created_utc"] >= cutoff_recent].groupby("ticker").size().rename("mentions_recent")
    )
    prior_df = window_df[window_df["created_utc"] < cutoff_recent]
    prior_days = max(lookback_days - recent_days, 1)
    prior_counts_per_day = (prior_df.groupby("ticker").size() / prior_days).rename("mentions_prior_per_day")

    df = pd.concat([total_counts, recent_counts, prior_counts_per_day], axis=1).fillna(0.0)
    df["mentions_recent_per_day"] = df["mentions_recent"] / recent_days

    # Smoothing (+0.5) avoids a divide-by-zero / infinite growth rate for a
    # ticker with zero prior mentions (i.e. a brand new discovery).
    eps = 0.5
    df["growth_pct"] = (df["mentions_recent_per_day"] - df["mentions_prior_per_day"]) / (
        df["mentions_prior_per_day"] + eps
    )

    # Growth is normalized to a non-negative 0-100 scale *before* applying
    # the early-discovery/peak multiplier. This matters: multiplying a
    # possibly-negative raw growth rate directly would make an
    # already-hyped, declining ticker look *better* than a merely-flat one
    # once the peak penalty (<1.0) shrinks its magnitude. Normalizing first
    # guarantees the multiplier can only help early tickers and hurt
    # peaked ones, never invert the ranking.
    growth_score = _normalize_0_100(df["growth_pct"].clip(lower=-1.0))

    total_rank_pct = df["mentions_total"].rank(pct=True)
    multiplier = pd.Series(1.0, index=df.index)
    multiplier[total_rank_pct <= early_pct] = early_bonus
    multiplier[total_rank_pct >= peak_pct] = peak_mult
    df["discovery_multiplier"] = multiplier

    df["momentum_score"] = (growth_score * multiplier).clip(upper=100.0)
    df.index.name = "ticker"
    return df.reset_index()[cols]


# --------------------------------------------------------------------------
# Quality of discussion
# --------------------------------------------------------------------------

def compute_quality(
    mentions_df: pd.DataFrame, posts_df: pd.DataFrame, comments_df: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    cfg = config["signals"]["quality"]
    min_chars = cfg["min_substantive_chars"]
    min_words = cfg["min_substantive_words"]

    cols = ["ticker", "avg_post_length_chars", "pct_posts_with_financial_figures",
            "avg_comments_per_post", "substantive_comment_ratio_pct", "quality_score"]
    if mentions_df.empty or posts_df.empty:
        return pd.DataFrame(columns=cols)

    posts_indexed = posts_df.set_index("post_id")
    post_mentions = mentions_df[mentions_df["source_type"] == "post"][["ticker", "post_id"]].drop_duplicates()

    records = []
    for ticker, group in post_mentions.groupby("ticker"):
        post_ids = group["post_id"].unique()
        posts_sub = posts_indexed.loc[posts_indexed.index.intersection(post_ids)]
        if posts_sub.empty:
            continue
        full_text = posts_sub["title"].fillna("") + " " + posts_sub["body"].fillna("")
        avg_len = full_text.str.len().mean()
        pct_figures = full_text.apply(lambda t: bool(_FIN_FIGURE_RE.search(t))).mean() * 100
        avg_num_comments = posts_sub["num_comments"].mean()

        comments_sub = comments_df[comments_df["post_id"].isin(post_ids)] if not comments_df.empty else comments_df
        if comments_sub is not None and not comments_sub.empty:
            bodies = comments_sub["body"].fillna("")
            word_counts = bodies.str.split().apply(len)
            substantive = (word_counts >= min_words) & (bodies.str.len() >= min_chars)
            substantive_ratio = substantive.mean() * 100
        else:
            substantive_ratio = np.nan

        records.append(
            {
                "ticker": ticker,
                "avg_post_length_chars": avg_len,
                "pct_posts_with_financial_figures": pct_figures,
                "avg_comments_per_post": avg_num_comments,
                "substantive_comment_ratio_pct": substantive_ratio,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = df.set_index("ticker")

    # A ticker whose posts didn't have any comments captured shouldn't be
    # penalized purely for that - fall back to the run's average instead
    # of 0, and flag it via NaN->mean rather than silently dropping it.
    fallback = df["substantive_comment_ratio_pct"].mean()
    df["substantive_comment_ratio_pct"] = df["substantive_comment_ratio_pct"].fillna(fallback)

    components = pd.DataFrame(
        {
            "len_score": _normalize_0_100(df["avg_post_length_chars"]),
            "figures_score": _normalize_0_100(df["pct_posts_with_financial_figures"]),
            "engagement_score": _normalize_0_100(df["avg_comments_per_post"]),
            "substantive_score": _normalize_0_100(df["substantive_comment_ratio_pct"]),
        }
    )
    df["quality_score"] = components.mean(axis=1)
    df.index.name = "ticker"
    return df.reset_index()[cols]


# --------------------------------------------------------------------------
# Poster credibility
# --------------------------------------------------------------------------

def compute_credibility(
    mentions_df: pd.DataFrame, authors_df: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    cfg = config["signals"]["credibility"]
    ref_age = cfg["reference_account_age_days"]
    ref_karma = cfg["reference_karma"]

    cols = ["ticker", "median_account_age_days", "median_karma", "n_known_authors", "credibility_score"]
    if mentions_df.empty:
        return pd.DataFrame(columns=cols)

    authors_indexed = authors_df.set_index("author") if not authors_df.empty else authors_df
    now = time.time()
    unique_author_mentions = mentions_df[["ticker", "author"]].dropna().drop_duplicates()

    records = []
    for ticker, group in unique_author_mentions.groupby("ticker"):
        names = group["author"].unique()
        info = (
            authors_indexed.loc[authors_indexed.index.intersection(names)]
            if authors_indexed is not None and not authors_indexed.empty
            else pd.DataFrame()
        )
        if info.empty:
            records.append(
                {"ticker": ticker, "median_account_age_days": np.nan, "median_karma": np.nan, "n_known_authors": 0}
            )
            continue
        ages_days = (now - info["account_created_utc"]) / 86400
        karma = info["comment_karma"].fillna(0) + info["link_karma"].fillna(0)
        records.append(
            {
                "ticker": ticker,
                "median_account_age_days": ages_days.median(),
                "median_karma": karma.median(),
                "n_known_authors": int(info["account_created_utc"].notna().sum()),
            }
        )

    df = pd.DataFrame(records).set_index("ticker")
    if df.empty:
        return pd.DataFrame(columns=cols)

    # Age is capped at the reference before scoring (a 15-year-old account
    # shouldn't score higher than a 2-year-old one); karma is log-scaled
    # since it's extremely heavy-tailed.
    age_score = (df["median_account_age_days"].clip(upper=ref_age) / ref_age * 100).fillna(0)
    karma_score = (
        (np.log1p(df["median_karma"].clip(lower=0)) / np.log1p(ref_karma) * 100).clip(upper=100).fillna(0)
    )
    df["credibility_score"] = (age_score + karma_score) / 2
    df.index.name = "ticker"
    return df.reset_index()[cols]


# --------------------------------------------------------------------------
# Sentiment (VADER, weighted by dispersion)
# --------------------------------------------------------------------------

def compute_sentiment(
    mentions_df: pd.DataFrame, posts_df: pd.DataFrame, comments_df: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    cfg = config["signals"]["sentiment"]
    dispersion_weight = cfg["dispersion_weight"]
    euphoria_mean_thr = cfg["euphoria_mean_threshold"]
    euphoria_std_thr = cfg["euphoria_std_threshold"]
    euphoria_penalty = cfg["euphoria_penalty"]

    cols = ["ticker", "mean_sentiment", "sentiment_std", "n_scored", "is_uniform_euphoria", "sentiment_score"]
    if mentions_df.empty:
        return pd.DataFrame(columns=cols)

    comments_indexed = comments_df.set_index("comment_id") if not comments_df.empty else comments_df
    posts_indexed = posts_df.set_index("post_id") if not posts_df.empty else posts_df

    scores_by_ticker: dict[str, list[float]] = {}
    for row in mentions_df.itertuples():
        text = None
        if row.source_type == "comment" and comments_indexed is not None and row.comment_id in getattr(
            comments_indexed, "index", []
        ):
            text = comments_indexed.at[row.comment_id, "body"]
        elif posts_indexed is not None and row.post_id in getattr(posts_indexed, "index", []):
            p = posts_indexed.loc[row.post_id]
            text = f"{p['title'] or ''}. {p['body'] or ''}"
        if not text or not str(text).strip():
            continue
        compound = _analyzer.polarity_scores(str(text))["compound"]
        scores_by_ticker.setdefault(row.ticker, []).append(compound)

    records = []
    for ticker, scores in scores_by_ticker.items():
        arr = np.array(scores)
        records.append(
            {
                "ticker": ticker,
                "mean_sentiment": float(arr.mean()),
                "sentiment_std": float(arr.std()) if len(arr) > 1 else 0.0,
                "n_scored": len(arr),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = df.set_index("ticker")

    mean_component = (df["mean_sentiment"] + 1) / 2 * 100          # [-1, 1] -> [0, 100]
    dispersion_component = df["sentiment_std"].clip(upper=1.0) * 100  # std is typically 0-1

    blended = mean_component * (1 - dispersion_weight) + dispersion_component * dispersion_weight

    euphoria_mask = (df["mean_sentiment"] >= euphoria_mean_thr) & (df["sentiment_std"] <= euphoria_std_thr)
    blended = blended.where(~euphoria_mask, blended * (1 - euphoria_penalty))

    df["is_uniform_euphoria"] = euphoria_mask
    df["sentiment_score"] = blended.clip(lower=0, upper=100)
    df.index.name = "ticker"
    return df.reset_index()[cols]


# --------------------------------------------------------------------------
# Composite
# --------------------------------------------------------------------------

def compute_all_signals(
    mentions_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    comments_df: pd.DataFrame,
    authors_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Run all four scoring pillars and blend them into a composite score.

    Returns one row per ticker with every intermediate metric preserved
    (used by report.py to build the plain-English "why" explanation).
    """
    momentum_df = compute_momentum(mentions_df, config)
    quality_df = compute_quality(mentions_df, posts_df, comments_df, config)
    credibility_df = compute_credibility(mentions_df, authors_df, config)
    sentiment_df = compute_sentiment(mentions_df, posts_df, comments_df, config)

    if mentions_df.empty:
        logger.warning("No ticker mentions to score this run.")
        return pd.DataFrame()

    merged = momentum_df.merge(quality_df, on="ticker", how="outer")
    merged = merged.merge(credibility_df, on="ticker", how="outer")
    merged = merged.merge(sentiment_df, on="ticker", how="outer")

    score_cols = ["momentum_score", "quality_score", "credibility_score", "sentiment_score"]
    for col in score_cols:
        if col not in merged.columns:
            merged[col] = 0.0
    merged[score_cols] = merged[score_cols].fillna(0.0)

    weights = config["signals"]["weights"]
    merged["composite_score"] = (
        merged["momentum_score"] * weights["momentum"]
        + merged["quality_score"] * weights["quality"]
        + merged["credibility_score"] * weights["credibility"]
        + merged["sentiment_score"] * weights["sentiment"]
    )
    merged = merged.sort_values("composite_score", ascending=False).reset_index(drop=True)
    top_score = merged["composite_score"].max() if not merged.empty else 0.0
    logger.info("Scored %d ticker(s); top composite score = %.1f", len(merged), top_score)
    return merged

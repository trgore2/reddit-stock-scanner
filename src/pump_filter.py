"""Pump / coordinated-attention detection (step 4 of the pipeline).

Flags (and downranks - never silently drops) tickers whose Reddit
attention looks manufactured rather than organic:

  * new_account_dominance - mention volume dominated by accounts younger
    than `pump_filter.new_account_age_days`.
  * duplicate_phrasing    - near-identical post text across multiple
    submissions mentioning the same ticker (TF-IDF cosine similarity).
  * microcap_spike        - a sub-$50M market-cap ticker suddenly getting
    a large, sudden jump in mention volume.

This module calls `fundamentals.get_market_caps` for a cheap, cached
market-cap lookup ahead of the full fundamental screen (step 5) - the
micro-cap check needs market cap now, and the cache means it costs nothing
extra when the full screen runs afterwards for the same tickers.

Flagged tickers get a multiplicative penalty on their composite score
(`pump_filter.pump_penalty_weight`) via `adjusted_score`, but every flag
reason is preserved in `pump_flags` so the report can show *why*.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.fundamentals import get_market_caps

logger = logging.getLogger(__name__)


def _flag_new_account_dominance(
    mentions_df: pd.DataFrame, authors_df: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    cfg = config["pump_filter"]
    max_age_days = cfg["new_account_age_days"]
    ratio_threshold = cfg["new_account_mention_ratio_threshold"]

    cols = ["ticker", "new_account_ratio", "flag_new_accounts"]
    if mentions_df.empty or authors_df.empty:
        return pd.DataFrame(columns=cols)

    now = mentions_df["created_utc"].max()
    authors = authors_df.copy()
    authors["age_days"] = (now - authors["account_created_utc"]) / 86400
    # Accounts with no known age (deleted/unfetched) are treated as new by
    # default - an unknown-provenance account is the more conservative
    # assumption for a pump-risk check.
    new_authors = set(authors.loc[authors["age_days"].isna() | (authors["age_days"] < max_age_days), "author"])

    m = mentions_df.dropna(subset=["author"]).copy()
    if m.empty:
        return pd.DataFrame(columns=cols)
    m["is_new_account"] = m["author"].isin(new_authors)
    grouped = m.groupby("ticker")["is_new_account"].mean().rename("new_account_ratio").reset_index()
    grouped["flag_new_accounts"] = grouped["new_account_ratio"] >= ratio_threshold
    return grouped


def _flag_duplicate_phrasing(
    posts_df: pd.DataFrame, mentions_df: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    cfg = config["pump_filter"]
    sim_threshold = cfg["duplicate_similarity_threshold"]
    min_posts = cfg["duplicate_min_posts"]
    pair_ratio_threshold = cfg["duplicate_pair_ratio_threshold"]

    cols = ["ticker", "duplicate_pair_ratio", "flag_duplicate_phrasing"]
    if mentions_df.empty or posts_df.empty:
        return pd.DataFrame(columns=cols)

    posts_indexed = posts_df.set_index("post_id")
    post_mentions = mentions_df[mentions_df["source_type"] == "post"][["ticker", "post_id"]].drop_duplicates()

    results = []
    for ticker, group in post_mentions.groupby("ticker"):
        post_ids = group["post_id"].unique()
        posts_sub = posts_indexed.loc[posts_indexed.index.intersection(post_ids)]
        if len(posts_sub) < min_posts:
            results.append({"ticker": ticker, "duplicate_pair_ratio": 0.0, "flag_duplicate_phrasing": False})
            continue

        texts = (posts_sub["title"].fillna("") + " " + posts_sub["body"].fillna("")).tolist()
        try:
            tfidf = TfidfVectorizer(stop_words="english", max_features=2000).fit_transform(texts)
            sim_matrix = cosine_similarity(tfidf)
        except ValueError:
            # Empty vocabulary (e.g. every post is blank or pure stopwords).
            results.append({"ticker": ticker, "duplicate_pair_ratio": 0.0, "flag_duplicate_phrasing": False})
            continue

        n = len(texts)
        pair_sims = sim_matrix[np.triu_indices(n, k=1)]
        dup_ratio = float((pair_sims >= sim_threshold).mean()) if len(pair_sims) else 0.0
        results.append(
            {
                "ticker": ticker,
                "duplicate_pair_ratio": dup_ratio,
                "flag_duplicate_phrasing": dup_ratio >= pair_ratio_threshold,
            }
        )
    return pd.DataFrame(results)


def _flag_microcap_spike(signals_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    cfg = config["pump_filter"]
    cap_threshold = cfg["microcap_market_cap_usd"]
    spike_multiplier = cfg["microcap_mention_spike_multiplier"]

    cols = ["ticker", "market_cap", "mention_spike_ratio", "flag_microcap_spike"]
    if signals_df.empty:
        return pd.DataFrame(columns=cols)

    tickers = signals_df["ticker"].tolist()
    market_caps = get_market_caps(tickers, config)

    df = signals_df[["ticker", "mentions_recent_per_day", "mentions_prior_per_day"]].copy()
    df["market_cap"] = df["ticker"].map(market_caps)
    eps = 0.5  # same smoothing constant as signals.compute_momentum's growth_pct
    df["mention_spike_ratio"] = df["mentions_recent_per_day"] / (df["mentions_prior_per_day"] + eps)
    df["flag_microcap_spike"] = (
        df["market_cap"].notna() & (df["market_cap"] < cap_threshold) & (df["mention_spike_ratio"] >= spike_multiplier)
    )
    return df[cols]


def apply_pump_filters(
    signals_df: pd.DataFrame,
    mentions_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    authors_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Augment signals_df with pump flags and a penalized `adjusted_score`.

    Adds: new_account_ratio, flag_new_accounts, duplicate_pair_ratio,
    flag_duplicate_phrasing, market_cap, mention_spike_ratio,
    flag_microcap_spike, pump_flags (list[str] reasons), pump_risk_score
    (0-1), adjusted_score.
    """
    if signals_df.empty:
        return signals_df

    penalty_weight = config["pump_filter"]["pump_penalty_weight"]
    new_age_days = config["pump_filter"]["new_account_age_days"]

    new_acct_df = _flag_new_account_dominance(mentions_df, authors_df, config)
    dup_df = _flag_duplicate_phrasing(posts_df, mentions_df, config)
    microcap_df = _flag_microcap_spike(signals_df, config)

    out = signals_df.merge(new_acct_df, on="ticker", how="left")
    out = out.merge(dup_df, on="ticker", how="left")
    out = out.merge(microcap_df, on="ticker", how="left")

    flag_cols = ["flag_new_accounts", "flag_duplicate_phrasing", "flag_microcap_spike"]
    for c in flag_cols:
        if c not in out.columns:
            out[c] = False
        out[c] = out[c].fillna(False).astype(bool)

    def build_reasons(row: pd.Series) -> list[str]:
        reasons = []
        if row["flag_new_accounts"]:
            reasons.append(
                f"{row['new_account_ratio']:.0%} of mentions came from accounts under {new_age_days}d old"
            )
        if row["flag_duplicate_phrasing"]:
            reasons.append(
                f"{row['duplicate_pair_ratio']:.0%} of post pairs are near-duplicate phrasing "
                "(possible coordinated posting)"
            )
        if row["flag_microcap_spike"]:
            cap = row.get("market_cap")
            cap_str = f"${cap / 1e6:.0f}M" if pd.notna(cap) else "unknown cap"
            reasons.append(f"micro-cap ({cap_str}) with a {row['mention_spike_ratio']:.1f}x mention spike")
        return reasons

    out["pump_flags"] = out.apply(build_reasons, axis=1)
    out["pump_risk_score"] = out[flag_cols].sum(axis=1) / len(flag_cols)
    out["adjusted_score"] = out["composite_score"] * (1 - penalty_weight * out["pump_risk_score"])

    flagged = out.loc[out["pump_risk_score"] > 0, "ticker"].tolist()
    if flagged:
        logger.info("Pump filter flagged %d/%d ticker(s): %s", len(flagged), len(out), flagged)
    return out

"""Output (step 7 of the pipeline): ranked CSV + printed table + plain-English "why".

No black-box scores: every row's `why` column is built directly from the
same intermediate numbers used to compute its score, so a user can see
exactly which pillar (momentum / quality / credibility / sentiment /
pump-risk / fundamentals) drove the ranking.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from tabulate import tabulate

logger = logging.getLogger(__name__)

REPORT_COLUMNS = [
    "rank", "ticker", "adjusted_score", "composite_score", "fundamental_score",
    "mentions_total", "growth_pct", "momentum_score", "quality_score",
    "credibility_score", "sentiment_score", "mean_sentiment", "is_uniform_euphoria",
    "pump_flags_str", "pump_risk_score", "market_cap", "pe_trailing", "ps_ratio",
    "ev_ebitda", "debt_to_equity", "cash_to_market_cap_pct", "dilution_pct",
    "price_52w_position_pct", "low_confidence", "why",
]


# --------------------------------------------------------------------------
# Plain-English explanations
# --------------------------------------------------------------------------

def _describe_momentum(row: pd.Series) -> str:
    total = row.get("mentions_total")
    growth = row.get("growth_pct")
    mult = row.get("discovery_multiplier")
    if pd.isna(total):
        return "No mention history available."
    if pd.notna(growth) and growth > 0.1:
        direction = "rising"
    elif pd.notna(growth) and growth < -0.1:
        direction = "falling"
    else:
        direction = "flat"
    stage = ""
    if pd.notna(mult):
        if mult > 1.0:
            stage = " - still early-discovery stage (low absolute mention volume)"
        elif mult < 1.0:
            stage = " - already at peak attention, so momentum is discounted"
    growth_str = f"{growth:+.0%}" if pd.notna(growth) else "n/a"
    return f"Mentions are {direction} ({int(total)} total, {growth_str} recent-vs-prior growth){stage}."


def _describe_quality(row: pd.Series) -> str:
    avg_len = row.get("avg_post_length_chars")
    pct_fig = row.get("pct_posts_with_financial_figures")
    substantive = row.get("substantive_comment_ratio_pct")
    if pd.isna(avg_len):
        return "No discussion-quality data available."
    return (
        f"Discussion quality: avg post length {avg_len:.0f} chars, "
        f"{pct_fig:.0f}% of posts cite concrete figures, "
        f"{substantive:.0f}% of comments are substantive (not one-liners/emoji)."
    )


def _describe_credibility(row: pd.Series) -> str:
    age = row.get("median_account_age_days")
    karma = row.get("median_karma")
    if pd.isna(age):
        return "Poster credibility unknown (no author data captured)."
    years = age / 365
    tone = "credible" if years >= 1 else "mostly newer accounts"
    return f"Posters skew {tone} (median account age {years:.1f}y, median karma {karma:,.0f})."


def _describe_sentiment(row: pd.Series) -> str:
    mean_s = row.get("mean_sentiment")
    std_s = row.get("sentiment_std")
    euphoria = row.get("is_uniform_euphoria")
    if pd.isna(mean_s):
        return "No sentiment data available."
    if mean_s > 0.2:
        tone = "positive"
    elif mean_s < -0.2:
        tone = "negative"
    else:
        tone = "mixed"
    debate = "little debate (low dispersion)" if pd.notna(std_s) and std_s < 0.2 else "genuine debate (higher dispersion)"
    warn = " Uniform-euphoria pattern detected - treat with caution." if euphoria else ""
    return f"Sentiment is {tone} (compound {mean_s:+.2f}) with {debate}.{warn}"


def _describe_pump(row: pd.Series) -> str:
    flags = row.get("pump_flags")
    if not flags:
        return "No pump-risk flags."
    return "Pump-risk flags: " + "; ".join(flags) + "."


def _describe_fundamentals(row: pd.Series) -> str:
    if pd.isna(row.get("fundamental_score")):
        return "Insufficient fundamental data to assess valuation."
    parts = []
    disc = row.get("valuation_discount_pct")
    if pd.notna(disc):
        cmp_word = "discount to" if disc > 0 else "premium to"
        n_peers = int(row.get("n_peers_in_run", 0) or 0)
        parts.append(f"trades at a {abs(disc):.0f}% {cmp_word} sector-peer median multiples (n={n_peers} peers this run)")
    dte = row.get("debt_to_equity")
    if pd.notna(dte):
        parts.append(f"debt/equity {dte:.1f}")
    cash_pct = row.get("cash_to_market_cap_pct")
    if pd.notna(cash_pct):
        parts.append(f"cash = {cash_pct:.0f}% of market cap")
    dilution_pct = row.get("dilution_pct")
    if row.get("dilution_flag"):
        parts.append(f"share count up {dilution_pct:.1f}% over the past year (dilution flag)")
    elif pd.notna(dilution_pct):
        parts.append(f"shares outstanding roughly stable ({dilution_pct:+.1f}% YoY)")
    pos = row.get("price_52w_position_pct")
    if pd.notna(pos):
        parts.append(f"trading at {pos:.0f}% of its 52-week range")
    if row.get("low_confidence"):
        parts.append("LOW CONFIDENCE: too few fundamental data points available")
    return "Fundamentals: " + ", ".join(parts) + "." if parts else "Fundamentals: no usable data."


def build_why_text(row: pd.Series) -> str:
    return " ".join(
        [
            _describe_momentum(row),
            _describe_quality(row),
            _describe_credibility(row),
            _describe_sentiment(row),
            _describe_pump(row),
            _describe_fundamentals(row),
        ]
    )


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def print_table(df: pd.DataFrame, top_n: int) -> None:
    display_cols = [
        "rank", "ticker", "adjusted_score", "fundamental_score", "mentions_total",
        "growth_pct", "quality_score", "sentiment_score", "pump_flags_str",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    top = df.head(top_n)[display_cols].copy()

    if "growth_pct" in top.columns:
        top["growth_pct"] = top["growth_pct"].apply(lambda v: f"{v:+.0%}" if pd.notna(v) else "n/a")
    for col in ("adjusted_score", "fundamental_score", "quality_score", "sentiment_score"):
        if col in top.columns:
            top[col] = top[col].apply(lambda v: f"{v:.1f}" if pd.notna(v) else "n/a")

    print("\n" + tabulate(top, headers="keys", tablefmt="simple", showindex=False) + "\n")


def generate_report(ranked_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Add the why-text column, write the ranked CSV, and print the summary table."""
    if ranked_df.empty:
        logger.warning("Nothing to report - no tickers qualified this run.")
        print("No tickers qualified this run. See the log for why (thresholds, missing data, etc.).")
        return ranked_df

    df = ranked_df.copy()
    df["pump_flags_str"] = df["pump_flags"].apply(lambda f: "; ".join(f) if isinstance(f, list) and f else "none")
    df["why"] = df.apply(build_why_text, axis=1)

    csv_path = config["output"]["csv_path"]
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    export_cols = [c for c in REPORT_COLUMNS if c in df.columns]
    df.to_csv(csv_path, columns=export_cols, index=False)
    logger.info("Wrote %d ranked ticker(s) to %s", len(df), csv_path)

    print_table(df, config["output"]["top_n"])
    return df


def generate_backtest_report(results: dict[str, pd.DataFrame], config: dict[str, Any]) -> None:
    scored = results.get("scored", pd.DataFrame())
    decile_summary = results.get("decile_summary", pd.DataFrame())

    if scored.empty:
        print("Backtest produced no scored tickers - see the log for why.")
        return

    csv_path = config["output"]["backtest_csv_path"]
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(csv_path, index=False)
    logger.info("Wrote backtest results for %d ticker(s) to %s", len(scored), csv_path)

    if decile_summary.empty:
        print("No forward-return data available yet for a decile summary (horizons may not have elapsed, "
              "or too few tickers were scored to form deciles).")
        return

    print("\nBacktest decile summary (score_basis: adjusted_score = Reddit signal, fundamental_score = valuation rank)\n")
    print(tabulate(decile_summary, headers="keys", tablefmt="simple", showindex=False))
    print()

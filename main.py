#!/usr/bin/env python3
"""CLI entrypoint for the Reddit early-stage stock idea scanner.

Usage:
    python main.py scan [--config config.yaml] [--skip-collect]
    python main.py backtest --as-of 2026-05-01 [--config config.yaml]

See README.md for setup (Reddit API credentials, first run, etc).
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime

import pandas as pd

from src import backtest, collector, db, report
from src.config import ensure_dirs, get, load_config
from src.logger import setup_logging
from src.pipeline import run_pipeline_on_data
from src.tickers import load_symbol_universe

logger = logging.getLogger("main")


def _run_scan(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    ensure_dirs(config)
    setup_logging(config)

    if args.skip_collect:
        logger.info("Skipping collection (--skip-collect); scoring against cached data only.")
    else:
        logger.info("Collecting fresh Reddit data...")
        stats = collector.run_collection(config)
        logger.info("Collection stats: %s", stats)

    conn = db.get_connection(get(config, "cache.db_path"))
    try:
        window_days = get(config, "reddit.time_window_days")
        subreddits = get(config, "reddit.subreddits")
        since_ts = time.time() - window_days * 86400

        posts_df = db.fetch_posts_df(conn, subreddits=subreddits, since_ts=since_ts)
        if posts_df.empty:
            logger.warning("No posts in cache for the configured window. Nothing to score.")
            print("No cached posts found for the configured window - nothing to score. "
                  "Run without --skip-collect first, or widen reddit.time_window_days.")
            return

        comments_df = db.fetch_comments_df(conn, posts_df["post_id"].tolist())
        authors = pd.unique(pd.concat([posts_df["author"], comments_df["author"]], ignore_index=True).dropna())
        authors_df = db.fetch_authors_df(conn, list(authors))
    finally:
        conn.close()

    symbol_universe = load_symbol_universe(config)
    ranked_df = run_pipeline_on_data(posts_df, comments_df, authors_df, config, symbol_universe)
    report.generate_report(ranked_df, config)


def _run_backtest(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    ensure_dirs(config)
    setup_logging(config)

    as_of = datetime.strptime(args.as_of, "%Y-%m-%d").date()
    results = backtest.run_backtest(as_of, config)
    report.generate_backtest_report(results, config)


def main() -> None:
    config_parent = argparse.ArgumentParser(add_help=False)
    config_parent.add_argument("--config", default="config.yaml", help="Path to config YAML (default: config.yaml)")

    parser = argparse.ArgumentParser(description="Reddit early-stage, fundamentally-supported stock idea scanner")
    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", parents=[config_parent], help="Run the full live pipeline and produce a ranked report")
    scan_p.add_argument("--skip-collect", action="store_true",
                         help="Don't hit the Reddit API; score using only what's already cached")
    scan_p.set_defaults(func=_run_scan)

    backtest_p = sub.add_parser(
        "backtest", parents=[config_parent], help="Score tickers as of a past date and grade against actual returns"
    )
    backtest_p.add_argument("--as-of", required=True, help="Date to backtest from, format YYYY-MM-DD")
    backtest_p.set_defaults(func=_run_backtest)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

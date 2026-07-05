"""SQLite cache layer.

All raw Reddit data (posts, comments, author info) and fundamentals lookups
are cached here with a `fetched_at` timestamp. Every module that hits an
external API checks this cache first so re-running the pipeline doesn't
re-hit PRAW/yfinance unnecessarily. TTLs are configured per-table in
config.yaml (e.g. `reddit.post_cache_ttl_hours`).
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    post_id TEXT PRIMARY KEY,
    subreddit TEXT NOT NULL,
    title TEXT,
    body TEXT,
    author TEXT,
    created_utc REAL,
    upvotes INTEGER,
    upvote_ratio REAL,
    num_comments INTEGER,
    permalink TEXT,
    fetched_at REAL
);

CREATE TABLE IF NOT EXISTS comments (
    comment_id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL,
    author TEXT,
    body TEXT,
    created_utc REAL,
    score INTEGER,
    fetched_at REAL
);

CREATE TABLE IF NOT EXISTS authors (
    author TEXT PRIMARY KEY,
    account_created_utc REAL,
    comment_karma INTEGER,
    link_karma INTEGER,
    is_deleted INTEGER,
    fetched_at REAL
);

CREATE TABLE IF NOT EXISTS fundamentals_cache (
    ticker TEXT PRIMARY KEY,
    data_json TEXT,
    fetched_at REAL
);

CREATE INDEX IF NOT EXISTS idx_posts_subreddit_created ON posts (subreddit, created_utc);
CREATE INDEX IF NOT EXISTS idx_comments_post_id ON comments (post_id);
"""


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


# --------------------------------------------------------------------------
# Writes (upserts)
# --------------------------------------------------------------------------

def upsert_post(conn: sqlite3.Connection, post: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO posts (post_id, subreddit, title, body, author, created_utc,
                            upvotes, upvote_ratio, num_comments, permalink, fetched_at)
        VALUES (:post_id, :subreddit, :title, :body, :author, :created_utc,
                :upvotes, :upvote_ratio, :num_comments, :permalink, :fetched_at)
        ON CONFLICT(post_id) DO UPDATE SET
            upvotes=excluded.upvotes,
            upvote_ratio=excluded.upvote_ratio,
            num_comments=excluded.num_comments,
            fetched_at=excluded.fetched_at
        """,
        post,
    )


def upsert_comments(conn: sqlite3.Connection, comments: Iterable[dict[str, Any]]) -> None:
    conn.executemany(
        """
        INSERT INTO comments (comment_id, post_id, author, body, created_utc, score, fetched_at)
        VALUES (:comment_id, :post_id, :author, :body, :created_utc, :score, :fetched_at)
        ON CONFLICT(comment_id) DO UPDATE SET
            score=excluded.score,
            fetched_at=excluded.fetched_at
        """,
        list(comments),
    )


def upsert_author(conn: sqlite3.Connection, author: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO authors (author, account_created_utc, comment_karma, link_karma,
                              is_deleted, fetched_at)
        VALUES (:author, :account_created_utc, :comment_karma, :link_karma,
                :is_deleted, :fetched_at)
        ON CONFLICT(author) DO UPDATE SET
            account_created_utc=excluded.account_created_utc,
            comment_karma=excluded.comment_karma,
            link_karma=excluded.link_karma,
            is_deleted=excluded.is_deleted,
            fetched_at=excluded.fetched_at
        """,
        author,
    )


def set_fundamentals_cache(conn: sqlite3.Connection, ticker: str, data: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO fundamentals_cache (ticker, data_json, fetched_at)
        VALUES (?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET data_json=excluded.data_json, fetched_at=excluded.fetched_at
        """,
        (ticker, json.dumps(data), time.time()),
    )


# --------------------------------------------------------------------------
# Reads
# --------------------------------------------------------------------------

def is_post_fresh(conn: sqlite3.Connection, post_id: str, ttl_hours: float) -> bool:
    row = conn.execute("SELECT fetched_at FROM posts WHERE post_id = ?", (post_id,)).fetchone()
    if row is None or row["fetched_at"] is None:
        return False
    return (time.time() - row["fetched_at"]) < ttl_hours * 3600


def get_fresh_author(conn: sqlite3.Connection, author: str, ttl_hours: float) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM authors WHERE author = ?", (author,)).fetchone()
    if row is None or row["fetched_at"] is None:
        return None
    if (time.time() - row["fetched_at"]) >= ttl_hours * 3600:
        return None
    return dict(row)


def get_fresh_fundamentals(conn: sqlite3.Connection, ticker: str, ttl_hours: float) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM fundamentals_cache WHERE ticker = ?", (ticker,)
    ).fetchone()
    if row is None or row["fetched_at"] is None:
        return None
    if (time.time() - row["fetched_at"]) >= ttl_hours * 3600:
        return None
    return json.loads(row["data_json"])


def fetch_posts_df(
    conn: sqlite3.Connection,
    subreddits: list[str] | None = None,
    since_ts: float | None = None,
    until_ts: float | None = None,
) -> pd.DataFrame:
    query = "SELECT * FROM posts WHERE 1=1"
    params: list[Any] = []
    if subreddits:
        placeholders = ",".join("?" for _ in subreddits)
        query += f" AND subreddit IN ({placeholders})"
        params.extend(subreddits)
    if since_ts is not None:
        query += " AND created_utc >= ?"
        params.append(since_ts)
    if until_ts is not None:
        query += " AND created_utc <= ?"
        params.append(until_ts)
    return pd.read_sql_query(query, conn, params=params)


def fetch_comments_df(conn: sqlite3.Connection, post_ids: list[str]) -> pd.DataFrame:
    if not post_ids:
        return pd.DataFrame(
            columns=["comment_id", "post_id", "author", "body", "created_utc", "score", "fetched_at"]
        )
    placeholders = ",".join("?" for _ in post_ids)
    query = f"SELECT * FROM comments WHERE post_id IN ({placeholders})"
    return pd.read_sql_query(query, conn, params=post_ids)


def fetch_authors_df(conn: sqlite3.Connection, authors: list[str]) -> pd.DataFrame:
    if not authors:
        return pd.DataFrame(
            columns=["author", "account_created_utc", "comment_karma", "link_karma", "is_deleted", "fetched_at"]
        )
    placeholders = ",".join("?" for _ in authors)
    query = f"SELECT * FROM authors WHERE author IN ({placeholders})"
    return pd.read_sql_query(query, conn, params=authors)

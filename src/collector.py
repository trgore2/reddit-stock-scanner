"""Reddit data collection (step 1 of the pipeline).

Pulls submissions from the configured subreddits within the configured time
window, along with top-level comments and author account age/karma, and
caches everything to SQLite (see src/db.py) so re-running the pipeline
doesn't re-hit the Reddit API for data that's still fresh.

Design notes:
  * PRAW's prawcore layer already respects Reddit's rate-limit headers and
    sleeps pre-emptively between requests. `retry_with_backoff` (src/net_utils.py)
    is a second line of defense for actual transient failures (timeouts,
    5xx, connection resets) - it retries with exponential backoff + jitter,
    fully driven by config.yaml's `rate_limit.*` block.
  * Retries restart at the *subreddit* level, not the individual request
    level, to keep the PRAW listing generator logic simple. This is safe
    and non-wasteful because posts already cached during the failed attempt
    are skipped on retry (see `db.is_post_fresh`) - the retry effectively
    resumes where it left off.
  * A post row is only written to the cache *after* its comments and
    authors have been persisted successfully, so a mid-submission failure
    never leaves a post marked "fresh" with incomplete comment data.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import praw
import prawcore

from src import db
from src.config import get
from src.net_utils import retry_with_backoff

logger = logging.getLogger(__name__)

# Transient/retryable at the request layer. NotFound/Forbidden are NOT
# included here - those mean "this resource doesn't exist / isn't visible"
# (e.g. a deleted or suspended account) and retrying won't change that.
_RETRYABLE = (prawcore.exceptions.RequestException, prawcore.exceptions.ServerError)


class RedditCollector:
    """Wraps PRAW to pull + cache submissions/comments/authors for one run."""

    def __init__(self, config: dict[str, Any], conn=None):
        self.config = config
        self.conn = conn or db.get_connection(get(config, "cache.db_path"))
        self.reddit = praw.Reddit(
            client_id=get(config, "reddit.client_id"),
            client_secret=get(config, "reddit.client_secret"),
            user_agent=get(config, "reddit.user_agent"),
        )
        self.reddit.read_only = True

        # Decorate instance-bound network calls with backoff at construction
        # time so behavior is driven by this run's config.
        self._collect_subreddit = retry_with_backoff(config, _RETRYABLE)(self._collect_subreddit)
        self._fetch_redditor = retry_with_backoff(config, _RETRYABLE)(self._fetch_redditor)

    def collect(self) -> dict[str, int]:
        """Run one collection pass across all configured subreddits.

        Returns a small stats dict for logging/telemetry.
        """
        subreddits: list[str] = get(self.config, "reddit.subreddits")
        sort = get(self.config, "reddit.sort", "new")
        post_limit = get(self.config, "reddit.post_limit_per_subreddit", 500)
        comment_limit = get(self.config, "reddit.comment_limit_per_post", 50)
        post_ttl = get(self.config, "reddit.post_cache_ttl_hours", 6)
        author_ttl = get(self.config, "reddit.author_cache_ttl_hours", 168)
        window_days = get(self.config, "reddit.time_window_days", 7)
        cutoff_ts = time.time() - window_days * 86400

        stats = {"posts_seen": 0, "posts_refreshed": 0, "posts_skipped_fresh": 0,
                  "comments_fetched": 0, "authors_fetched": 0}

        for sub_name in subreddits:
            logger.info("Collecting r/%s (window=%dd, sort=%s, limit=%d)",
                        sub_name, window_days, sort, post_limit)
            try:
                self._collect_subreddit(
                    sub_name, sort, post_limit, comment_limit, cutoff_ts, post_ttl, author_ttl, stats
                )
            except prawcore.exceptions.PrawcoreException as exc:
                logger.error("Giving up on r/%s after retries exhausted: %s", sub_name, exc)
            self.conn.commit()

        logger.info("Collection complete: %s", stats)
        return stats

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _collect_subreddit(
        self,
        sub_name: str,
        sort: str,
        post_limit: int,
        comment_limit: int,
        cutoff_ts: float,
        post_ttl: float,
        author_ttl: float,
        stats: dict[str, int],
    ) -> None:
        subreddit = self.reddit.subreddit(sub_name)
        listing_fn = getattr(subreddit, sort)

        for submission in listing_fn(limit=post_limit):
            stats["posts_seen"] += 1
            created = float(submission.created_utc)

            if created < cutoff_ts:
                if sort == "new":
                    # .new() is strictly chronological, so once we're past
                    # the window every subsequent post will be too - stop
                    # early instead of paging through the whole subreddit.
                    logger.debug("r/%s: reached window cutoff at post %s", sub_name, submission.id)
                    break
                continue

            if db.is_post_fresh(self.conn, submission.id, post_ttl):
                stats["posts_skipped_fresh"] += 1
                continue

            self._persist_submission(submission, sub_name, comment_limit, author_ttl, stats)
            stats["posts_refreshed"] += 1

    def _persist_submission(
        self,
        submission: Any,
        sub_name: str,
        comment_limit: int,
        author_ttl: float,
        stats: dict[str, int],
    ) -> None:
        submission.comment_sort = "top"
        submission.comments.replace_more(limit=0)
        top_level_comments = list(submission.comments)[:comment_limit]

        post_author_name = self._author_name(submission.author)
        authors_seen: set[str] = {a for a in [post_author_name] if a}

        comment_rows = []
        for c in top_level_comments:
            author_name = self._author_name(c.author)
            if author_name:
                authors_seen.add(author_name)
            comment_rows.append(
                {
                    "comment_id": c.id,
                    "post_id": submission.id,
                    "author": author_name,
                    "body": c.body or "",
                    "created_utc": float(c.created_utc),
                    "score": int(c.score) if c.score is not None else None,
                    "fetched_at": time.time(),
                }
            )

        # Authors and comments must land before the post row so a crash
        # mid-submission doesn't leave a "fresh" post with missing data.
        for author_name in authors_seen:
            if db.get_fresh_author(self.conn, author_name, author_ttl):
                continue
            db.upsert_author(self.conn, self._get_redditor_info(author_name))
            stats["authors_fetched"] += 1

        if comment_rows:
            db.upsert_comments(self.conn, comment_rows)
            stats["comments_fetched"] += len(comment_rows)

        db.upsert_post(
            self.conn,
            {
                "post_id": submission.id,
                "subreddit": sub_name,
                "title": submission.title or "",
                "body": submission.selftext or "",
                "author": post_author_name,
                "created_utc": float(submission.created_utc),
                "upvotes": int(submission.score),
                "upvote_ratio": float(submission.upvote_ratio) if submission.upvote_ratio is not None else None,
                "num_comments": int(submission.num_comments),
                "permalink": submission.permalink,
                "fetched_at": time.time(),
            },
        )

    def _get_redditor_info(self, name: str) -> dict[str, Any]:
        """Fetch account age/karma for one redditor, handling deleted/suspended accounts."""
        now = time.time()
        try:
            redditor = self._fetch_redditor(name)
            return {
                "author": name,
                "account_created_utc": float(redditor.created_utc),
                "comment_karma": int(redditor.comment_karma),
                "link_karma": int(redditor.link_karma),
                "is_deleted": 0,
                "fetched_at": now,
            }
        except (prawcore.exceptions.NotFound, prawcore.exceptions.Forbidden,
                prawcore.exceptions.PrawcoreException, AttributeError, TypeError) as exc:
            logger.info("u/%s unavailable (deleted/suspended/private): %s", name, exc.__class__.__name__)
            return {
                "author": name,
                "account_created_utc": None,
                "comment_karma": None,
                "link_karma": None,
                "is_deleted": 1,
                "fetched_at": now,
            }

    def _fetch_redditor(self, name: str) -> Any:
        redditor = self.reddit.redditor(name)
        _ = redditor.id  # force the network fetch; raises NotFound if gone
        return redditor

    @staticmethod
    def _author_name(author_obj: Any) -> str | None:
        if author_obj is None:
            return None
        try:
            return str(author_obj)
        except Exception:  # noqa: BLE001 - defensive; PRAW lazy objects can raise oddly
            return None


def run_collection(config: dict[str, Any]) -> dict[str, int]:
    """Convenience entrypoint used by main.py."""
    collector = RedditCollector(config)
    try:
        return collector.collect()
    finally:
        collector.conn.close()

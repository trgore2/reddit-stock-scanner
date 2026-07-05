"""Shared network-resilience helpers.

`retry_with_backoff` is used by collector.py (PRAW) and fundamentals.py
(yfinance) so both surfaces get the same exponential-backoff-with-jitter
behavior on transient failures / rate limits, driven entirely by config.yaml
(`rate_limit.*`) rather than hardcoded constants.
"""
from __future__ import annotations

import functools
import logging
import random
import time
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Kept broad and duck-typed on purpose: we don't want a hard dependency on
# every possible prawcore/yfinance/requests exception class living in this
# generic helper. Callers can pass a narrower tuple via `exceptions=`.
DEFAULT_RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (Exception,)


def retry_with_backoff(
    config: dict[str, Any],
    exceptions: tuple[type[BaseException], ...] = DEFAULT_RETRYABLE_EXCEPTIONS,
    reraise_on_exhaust: bool = True,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator factory: retries a function with exponential backoff + jitter.

    Config keys used (rate_limit.*):
      max_retries, base_delay_seconds, max_delay_seconds, jitter_seconds
    """
    rl = config.get("rate_limit", {})
    max_retries = int(rl.get("max_retries", 5))
    base_delay = float(rl.get("base_delay_seconds", 2.0))
    max_delay = float(rl.get("max_delay_seconds", 60.0))
    jitter = float(rl.get("jitter_seconds", 1.0))

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            attempt = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:  # noqa: BLE001 - intentionally broad, see docstring
                    attempt += 1
                    if attempt > max_retries:
                        logger.error(
                            "%s failed after %d attempts: %s", func.__name__, attempt - 1, exc
                        )
                        if reraise_on_exhaust:
                            raise
                        return None  # type: ignore[return-value]
                    delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                    delay += random.uniform(0, jitter)
                    logger.warning(
                        "%s raised %s (attempt %d/%d); retrying in %.1fs",
                        func.__name__,
                        exc.__class__.__name__,
                        attempt,
                        max_retries,
                        delay,
                    )
                    time.sleep(delay)

        return wrapper

    return decorator

"""Retry policy: which responses are worth repeating, and how long to wait.

These are deliberately pure functions with no clock and no sleeping, so the
backoff schedule can be asserted exactly in tests.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

DEFAULT_BACKOFF_BASE = 0.5
DEFAULT_BACKOFF_CAP = 30.0

#: Upper bound applied to a server-supplied ``Retry-After``. The header is
#: honoured, but a misconfigured gateway asking for an hour must not stall the
#: MCP client for an hour: the caller is a language model with a user waiting
#: on it, not a batch job.
DEFAULT_MAX_RETRY_AFTER = 60.0

#: Fraction of the computed delay that is randomised away. Unlike the CLI this
#: package descends from, an MCP server can have several tool calls in flight
#: at once, so identical backoff schedules would resynchronise them into a
#: thundering herd against an instance that is already rate limiting us.
JITTER_FRACTION = 0.25

TOO_MANY_REQUESTS = 429


def is_retryable(status: int) -> bool:
    """True for statuses where repeating the identical GET may succeed.

    That is 429 (rate limited) and any 5xx (server-side fault). Every 4xx other
    than 429 is a client mistake - bad credentials, bad table, bad query - and
    retrying it only wastes the user's time.
    """
    return status == TOO_MANY_REQUESTS or 500 <= status <= 599


def compute_backoff(
    attempt: int,
    *,
    base: float = DEFAULT_BACKOFF_BASE,
    cap: float = DEFAULT_BACKOFF_CAP,
) -> float:
    """Exponential backoff for a zero-indexed retry ``attempt``.

    With the defaults the schedule is 0.5s, 1s, 2s, 4s, 8s ... capped at 30s:

    >>> [compute_backoff(n) for n in range(5)]
    [0.5, 1.0, 2.0, 4.0, 8.0]

    This is the undithered schedule; see :func:`apply_jitter`.
    """
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    if base <= 0:
        raise ValueError("base must be > 0")
    delay = base * (2**attempt)
    return float(min(delay, cap))


def apply_jitter(delay: float, *, key: str, fraction: float = JITTER_FRACTION) -> float:
    """Spread ``delay`` deterministically over ``[delay*(1-fraction), delay]``.

    The offset is derived by hashing ``key`` - in practice the request URL plus
    the attempt number - rather than drawn from a random source. Two concurrent
    calls to different tables therefore back off on different schedules, while
    a single call's schedule stays reproducible in a test without any clock or
    seed juggling.

    >>> apply_jitter(4.0, key="a") == apply_jitter(4.0, key="a")
    True
    >>> 3.0 <= apply_jitter(4.0, key="a") <= 4.0
    True
    """
    if delay <= 0:
        return 0.0
    fraction = min(max(fraction, 0.0), 1.0)
    if fraction == 0.0:
        return float(delay)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    # Two bytes give 1/65536 granularity, far finer than any delay we care
    # about, and keeps the arithmetic exact in float.
    ratio = int.from_bytes(digest[:2], "big") / 65535.0
    return float(delay * (1.0 - fraction * ratio))


def parse_retry_after(
    value: str | None,
    *,
    now: datetime | None = None,
    max_delay: float = DEFAULT_MAX_RETRY_AFTER,
) -> float | None:
    """Interpret a ``Retry-After`` header value as a number of seconds.

    Handles both forms defined by RFC 9110 - delay-seconds and HTTP-date - and
    returns ``None`` for anything unparseable, so the caller can fall back to
    its own backoff schedule. A date in the past yields ``0.0``. The result is
    clamped to ``max_delay``.
    """
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None

    try:
        seconds = float(int(text))
    except ValueError:
        seconds = None

    if seconds is None:
        try:
            when = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        reference = now or datetime.now(timezone.utc)
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=timezone.utc)
        seconds = (when - reference).total_seconds()

    if seconds < 0:
        return 0.0
    return float(min(seconds, max_delay))


__all__ = [
    "DEFAULT_BACKOFF_BASE",
    "DEFAULT_BACKOFF_CAP",
    "DEFAULT_MAX_RETRY_AFTER",
    "JITTER_FRACTION",
    "apply_jitter",
    "compute_backoff",
    "is_retryable",
    "parse_retry_after",
]

"""Secret scrubbing.

Every string that can reach a log line, an error message or a tool result is
funnelled through :func:`redact`. That is deliberately belt-and-braces: the
password is never placed in a URL or a log line in the first place, but a
server error body, a proxy message or an OS-level error string can echo
material we handed it, so the final text is scrubbed regardless of origin.

The stakes are higher here than in a CLI. Text returned by a tool call is
copied verbatim into a language model's context, and from there it may be
summarised, quoted back to the user, or forwarded to another service. A secret
that leaks into a tool result does not stay in one terminal scrollback.
"""

from __future__ import annotations

from typing import Iterable

MASK = "***"

# Secrets shorter than this are ignored: masking every occurrence of a
# two-character password would mangle unrelated text into noise and would tell
# the reader nothing useful.
MIN_SECRET_LENGTH = 4


def redact(text: str, secrets: Iterable[str | None]) -> str:
    """Return ``text`` with every occurrence of each secret replaced by ``***``.

    Empty, ``None`` and very short secrets are skipped. Longer secrets are
    substituted first so that a password containing another secret as a
    substring is masked as a whole.

    >>> redact("login failed for hunter2xyz", ["hunter2xyz"])
    'login failed for ***'
    """
    if not text:
        return text
    usable = sorted(
        {s for s in secrets if s and len(s) >= MIN_SECRET_LENGTH},
        key=len,
        reverse=True,
    )
    for secret in usable:
        text = text.replace(secret, MASK)
    return text


def snippet(body: bytes | str, *, limit: int = 300) -> str:
    """Collapse a response body into a short single-line excerpt.

    Undecodable bytes are replaced rather than raising, so this is safe to call
    on an arbitrary error payload.
    """
    if isinstance(body, bytes):
        text = body.decode("utf-8", errors="replace")
    else:
        text = body
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


__all__ = ["MASK", "redact", "snippet"]

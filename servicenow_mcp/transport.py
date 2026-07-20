"""The HTTP boundary, expressed as a single swappable callable.

A *transport* is any callable with the signature::

    transport(url: str, headers: Mapping[str, str], timeout: float) -> Response

It returns a :class:`Response` for every HTTP status - including 4xx and 5xx,
which are data, not exceptions - and raises :class:`TransportError` only when
no response was obtained at all. The one other exception is
:class:`RedirectRefused`, for a redirect that would carry the credentials
off-host; it is a separate type because the client retries a
:class:`TransportError` and that refusal must not be retried.

Narrowing the network surface to one function is what lets the entire server be
tested without a socket. It also makes the read-only guarantee auditable: there
is exactly one place in this package that opens a connection, it hardcodes
``method="GET"``, and there is no code path that reaches it with anything else.
Nothing a language model can emit through a tool call can turn into a write.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Mapping

from .errors import RedirectRefused, ResponseError, TransportError
from .redact import snippet

USER_AGENT = "servicenow-mcp (+https://github.com/natejums/servicenow-mcp)"

#: Hard ceiling on a single response body. A Table API page is bounded by
#: ``sysparm_limit``, so a body far past this means something other than the
#: API answered - an SSO portal, a proxy error page, a captive network. Reading
#: it in full would trade a clear error for an out-of-memory kill.
MAX_BODY_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class Response:
    """An HTTP response reduced to the three things this client needs."""

    status: int
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes = b""
    truncated: bool = False

    def header(self, name: str) -> str | None:
        """Case-insensitive header lookup."""
        target = name.lower()
        for key, value in self.headers.items():
            if key.lower() == target:
                return value
        return None

    def json(self) -> object:
        """Decode the body as JSON.

        Raises:
            ResponseError: if the body is not valid UTF-8 JSON. The message
                carries a short excerpt so the user can see what arrived
                instead (typically an HTML login page from an SSO redirect).
        """
        if self.truncated:
            raise ResponseError(
                f"response exceeded the {MAX_BODY_BYTES // (1024 * 1024)} MiB "
                "body limit and was not parsed. A Table API page cannot be "
                "this large; the instance is most likely returning an HTML "
                "page instead of JSON."
            )
        try:
            text = self.body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ResponseError(
                f"response body was not valid UTF-8 ({exc.reason})"
            ) from None
        try:
            return json.loads(text)
        except ValueError as exc:
            raise ResponseError(
                f"response was not valid JSON ({exc}); body began: "
                f"{snippet(text, limit=200)!r}"
            ) from None


def is_safe_redirect(from_url: str, to_url: str) -> bool:
    """True if following ``from_url`` -> ``to_url`` keeps the credentials safe.

    urllib copies request headers onto a redirect target, so an ``Authorization``
    header would follow the user's password to wherever the server points. Only
    a same-host HTTPS redirect is treated as safe:

    >>> is_safe_redirect("https://a.service-now.com/api", "https://a.service-now.com/x")
    True
    >>> is_safe_redirect("https://a.service-now.com/api", "http://a.service-now.com/x")
    False
    >>> is_safe_redirect("https://a.service-now.com/api", "https://evil.example/x")
    False
    """
    try:
        source = urllib.parse.urlsplit(from_url)
        target = urllib.parse.urlsplit(to_url, scheme=source.scheme)
    except ValueError:
        return False
    if target.scheme.lower() != "https":
        return False
    return bool(target.netloc) and target.netloc.lower() == source.netloc.lower()


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuses any redirect that would carry the auth header off-host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_safe_redirect(req.full_url, newurl):
            raise RedirectRefused(
                f"refusing to follow HTTP {code} redirect to a different host "
                f"or scheme ({urllib.parse.urlsplit(newurl).netloc or newurl!r}). "
                "This usually means the instance is behind an SSO portal that "
                "does not accept Basic authentication."
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_SafeRedirectHandler())


def _read_capped(stream, limit: int = MAX_BODY_BYTES) -> tuple[bytes, bool]:
    """Read at most ``limit`` bytes, reporting whether more remained.

    One byte past the limit is requested deliberately: it distinguishes a body
    that is exactly at the limit from one that was cut short.
    """
    data = stream.read(limit + 1)
    if data is None:
        return b"", False
    if len(data) > limit:
        return data[:limit], True
    return data, False


def urllib_transport(url: str, headers: Mapping[str, str], timeout: float) -> Response:
    """Default transport, built on :mod:`urllib.request`.

    Every failure mode below the HTTP layer - DNS, connection refused, TLS
    verification, read timeout - is converted into :class:`TransportError` so
    the caller has exactly one network exception to reason about.
    """
    # The read-only guarantee lives on this line. Do not parameterise it.
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with _opener.open(request, timeout=timeout) as response:
            body, truncated = _read_capped(response)
            return Response(
                status=response.status,
                headers={k.lower(): v for k, v in response.headers.items()},
                body=body,
                truncated=truncated,
            )
    except urllib.error.HTTPError as exc:
        # A non-2xx status is a normal outcome; hand it back as a Response and
        # let the client decide whether to retry or explain it.
        truncated = False
        try:
            body, truncated = _read_capped(exc)
        except Exception:  # pragma: no cover - body already consumed
            body = b""
        finally:
            exc.close()
        return Response(
            status=exc.code,
            headers={k.lower(): v for k, v in (exc.headers or {}).items()},
            body=body,
            truncated=truncated,
        )
    except (RedirectRefused, TransportError):
        # Raised by _SafeRedirectHandler from inside opener.open(); pass it
        # through untouched rather than letting a later clause reshape it.
        raise
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, socket.timeout):
            raise TransportError(f"request timed out after {timeout:g}s") from None
        raise TransportError(f"could not reach the instance: {reason}") from None
    except (TimeoutError, socket.timeout):
        raise TransportError(f"request timed out after {timeout:g}s") from None
    except OSError as exc:
        raise TransportError(f"network error: {exc}") from None


__all__ = [
    "MAX_BODY_BYTES",
    "USER_AGENT",
    "Response",
    "is_safe_redirect",
    "urllib_transport",
]

"""Exception hierarchy for the ServiceNow MCP server.

Every exception raised by this package derives from :class:`ServiceNowError`,
so the tool dispatch layer can wrap a handler in a single ``except`` clause and
turn any failure into a well-formed MCP error result rather than a crash.

None of these exceptions ever carry the account password: the client scrubs
message text through :func:`servicenow_mcp.redact.redact` before raising.
"""

from __future__ import annotations


class ServiceNowError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(ServiceNowError):
    """Invalid or missing configuration (credentials, host, policy)."""


class PolicyError(ServiceNowError):
    """The request was refused locally, before any network call.

    Raised when a tool call names a table the operator has not permitted, asks
    for more data than the configured budget allows, or otherwise falls outside
    the envelope this server is willing to act in. Distinct from
    :class:`PermissionError_`, which is the *instance* refusing; this one never
    leaves the process.
    """


class QueryError(ServiceNowError):
    """An encoded query was rejected by the local linter.

    ServiceNow answers a malformed ``sysparm_query`` with an empty result set
    rather than an error, so a typo reads as "no matching records" and the
    caller draws a false conclusion. Catching it here converts a silent wrong
    answer into a loud, fixable one.
    """


class TransportError(ServiceNowError):
    """The request never produced an HTTP response (DNS, TCP, TLS, timeout)."""


class RedirectRefused(ServiceNowError):
    """The instance redirected somewhere the credentials must not follow.

    Deliberately *not* a :class:`TransportError`: refusing a redirect is a
    policy decision with a fixed outcome, so retrying it would waste time on a
    result that cannot change. It almost always means the instance is behind an
    SSO portal that does not accept Basic authentication.
    """


class ResponseError(ServiceNowError):
    """A response arrived but its body was not the JSON envelope we expect."""


class ApiError(ServiceNowError):
    """The API returned a non-success HTTP status.

    Attributes:
        status: HTTP status code.
        detail: Server-supplied detail text, already redacted. May be empty.
    """

    def __init__(self, message: str, *, status: int, detail: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.detail = detail


class AuthenticationError(ApiError):
    """HTTP 401 - the instance rejected the supplied username/password."""


class PermissionError_(ApiError):
    """HTTP 403 - authenticated, but not authorised to read this table."""


class NotFoundError(ApiError):
    """HTTP 404 - no such table (or the API path is wrong)."""


class RateLimitError(ApiError):
    """HTTP 429 - rate limited, and retries were exhausted."""


__all__ = [
    "ApiError",
    "AuthenticationError",
    "ConfigError",
    "NotFoundError",
    "PermissionError_",
    "PolicyError",
    "QueryError",
    "RateLimitError",
    "RedirectRefused",
    "ResponseError",
    "ServiceNowError",
    "TransportError",
]

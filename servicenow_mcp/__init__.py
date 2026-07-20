"""A read-only MCP server for ServiceNow.

Exposes a ServiceNow instance to an MCP client as a small set of read-only
tools, with the local guardrails that a language-model caller makes necessary:
an access policy, response budgets, an encoded-query linter, and explicit
framing of record text as untrusted content.

Standard library only. See the README for configuration.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .errors import (
    ApiError,
    AuthenticationError,
    ConfigError,
    NotFoundError,
    PermissionError_,
    PolicyError,
    QueryError,
    RateLimitError,
    RedirectRefused,
    ResponseError,
    ServiceNowError,
    TransportError,
)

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
    "__version__",
]

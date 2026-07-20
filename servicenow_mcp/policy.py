"""What this server is willing to read, and how much of it.

Everything here is enforced locally, before a request leaves the process. That
placement is the point. The instance already has ACLs, and they are the real
security boundary; this module exists because the *caller* is a language model
driving tool calls from natural language, and a model that has been talked into
asking for the credential store should be stopped by something other than the
hope that the integration account's roles were scoped correctly.

Three separate limits, because they fail in different ways:

* **Table access** stops a read that should never happen at all.
* **Record and byte budgets** stop a read that succeeds and then destroys the
  caller's context window with fifty thousand rows.
* **Field masking** stops a value that is sensitive regardless of which table
  it came from.

The default posture is restrictive but not paranoid: read anything except a
short list of tables that exist specifically to hold secrets, and cap results
at a size a model can actually reason about.
"""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .errors import ConfigError, PolicyError

ENV_ALLOW_TABLES = "SN_MCP_ALLOW_TABLES"
ENV_DENY_TABLES = "SN_MCP_DENY_TABLES"
ENV_MAX_RECORDS = "SN_MCP_MAX_RECORDS"
ENV_MAX_RESPONSE_CHARS = "SN_MCP_MAX_RESPONSE_CHARS"
ENV_MAX_FIELD_CHARS = "SN_MCP_MAX_FIELD_CHARS"
ENV_ALLOW_JAVASCRIPT = "SN_MCP_ALLOW_JAVASCRIPT"
ENV_TIMEOUT = "SN_MCP_TIMEOUT"
ENV_MASK_FIELDS = "SN_MCP_MASK_FIELDS"

#: Tables denied unless the operator names one explicitly in the allowlist.
#: These are not "sensitive" in the way an HR case is sensitive - they are the
#: tables whose entire purpose is to hold credentials, keys and tokens. Reading
#: one into a model's context is a credential disclosure, not a privacy
#: question, so the default is no.
DEFAULT_DENY_TABLES: tuple[str, ...] = (
    "sys_user_password",
    "sys_user_token",
    "sys_auth_profile*",
    "oauth_credential",
    "oauth_entity*",
    "oauth_requestor_profile",
    "sys_certificate",
    "sys_credentials",
    "discovery_credentials",
    "ecc_agent_ssh_credentials",
    "cmdb_ci_credentials",
    "sys_properties",
    "ldap_server_config",
)

#: Field names whose values are masked wherever they appear. Matched as a
#: substring against the lowercased field name, so 'u_api_key_prod' and
#: 'smtp_password' are both caught without enumerating them.
DEFAULT_MASK_FIELDS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "private_key",
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "client_secret",
)

DEFAULT_MAX_RECORDS = 100
DEFAULT_MAX_RESPONSE_CHARS = 60_000
DEFAULT_MAX_FIELD_CHARS = 2_000
DEFAULT_TIMEOUT = 30.0

#: Table names are restricted to the characters ServiceNow actually uses, so a
#: value like ``incident/../../admin`` cannot escape the API path.
_TABLE_RE = re.compile(r"^[A-Za-z0-9_]+$")

MASKED = "[masked by SN_MCP_MASK_FIELDS]"


def validate_table(table: str) -> str:
    """Validate a table name and return it stripped.

    >>> validate_table("  incident ")
    'incident'

    Raises:
        ConfigError: if the name is empty or contains anything but letters,
            digits and underscores.
    """
    name = (table or "").strip()
    if not name:
        raise ConfigError("table name is required")
    if not _TABLE_RE.match(name):
        raise ConfigError(
            f"invalid table name {table!r}: expected letters, digits and "
            "underscores only (for example 'incident' or 'sys_user')"
        )
    return name


def _split_patterns(value: str | None) -> tuple[str, ...]:
    """Parse a comma- or whitespace-separated pattern list from the environment."""
    if not value:
        return ()
    parts = re.split(r"[,\s]+", value.strip())
    return tuple(p.lower() for p in parts if p)


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number (got {raw!r})") from None
    if parsed < 1:
        raise ConfigError(f"{name} must be at least 1 (got {parsed})")
    return parsed


def _positive_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number (got {raw!r})") from None
    if parsed <= 0:
        raise ConfigError(f"{name} must be greater than 0 (got {parsed})")
    return parsed


def _flag(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    """Read a boolean environment flag.

    Accepts the spellings people actually use, and refuses the ones that are
    ambiguous rather than guessing:

    >>> _flag({"X": "1"}, "X")
    True
    >>> _flag({"X": "false"}, "X")
    False
    """
    raw = (env.get(name) or "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigError(
        f"{name} must be one of 1/0, true/false, yes/no, on/off (got {raw!r})"
    )


@dataclass(frozen=True)
class Policy:
    """The locally enforced limits for one server process.

    Attributes:
        allow_tables: If non-empty, *only* tables matching one of these
            fnmatch patterns may be read. An entry here also overrides the
            denylist, which is the sanctioned way to read a denied table.
        deny_tables: Patterns refused unless explicitly allowed above.
        max_records: Ceiling on records returned by a single tool call.
        max_response_chars: Ceiling on the rendered size of a tool result.
        max_field_chars: Ceiling on a single field's value before truncation.
        mask_fields: Substrings that mark a field name as secret-bearing.
        allow_javascript: Permit ``javascript:`` expressions in queries.
        timeout: Per-request socket timeout in seconds.
    """

    allow_tables: tuple[str, ...] = ()
    deny_tables: tuple[str, ...] = DEFAULT_DENY_TABLES
    max_records: int = DEFAULT_MAX_RECORDS
    max_response_chars: int = DEFAULT_MAX_RESPONSE_CHARS
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS
    mask_fields: tuple[str, ...] = DEFAULT_MASK_FIELDS
    allow_javascript: bool = False
    timeout: float = DEFAULT_TIMEOUT

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Policy":
        """Build a policy from ``SN_MCP_*`` variables, falling back to defaults.

        Raises:
            ConfigError: if any variable is present but unparseable. A typo in
                a limit must not silently degrade to the default - that is how
                an operator ends up believing a cap is in force when it is not.
        """
        source = os.environ if env is None else env
        user_deny = _split_patterns(source.get(ENV_DENY_TABLES))
        user_mask = _split_patterns(source.get(ENV_MASK_FIELDS))
        return cls(
            allow_tables=_split_patterns(source.get(ENV_ALLOW_TABLES)),
            deny_tables=DEFAULT_DENY_TABLES + user_deny,
            max_records=_positive_int(source, ENV_MAX_RECORDS, DEFAULT_MAX_RECORDS),
            max_response_chars=_positive_int(
                source, ENV_MAX_RESPONSE_CHARS, DEFAULT_MAX_RESPONSE_CHARS
            ),
            max_field_chars=_positive_int(
                source, ENV_MAX_FIELD_CHARS, DEFAULT_MAX_FIELD_CHARS
            ),
            mask_fields=DEFAULT_MASK_FIELDS + user_mask,
            allow_javascript=_flag(source, ENV_ALLOW_JAVASCRIPT),
            timeout=_positive_float(source, ENV_TIMEOUT, DEFAULT_TIMEOUT),
        )

    # -- table access ------------------------------------------------------

    def _explicitly_allowed(self, table: str) -> bool:
        return any(fnmatch.fnmatch(table, pattern) for pattern in self.allow_tables)

    def _denied_by(self, table: str) -> str | None:
        for pattern in self.deny_tables:
            if fnmatch.fnmatch(table, pattern):
                return pattern
        return None

    def check_table(self, table: str) -> str:
        """Validate ``table`` and confirm this server may read it.

        The allowlist is checked first and wins outright: naming a table there
        is the operator saying "yes, this one specifically", which is exactly
        the deliberate act that should be able to override a default denial.

        Returns:
            The validated table name.

        Raises:
            ConfigError: if the name is not a legal table name.
            PolicyError: if the configuration does not permit reading it.
        """
        name = validate_table(table).lower()

        if self._explicitly_allowed(name):
            return name

        if self.allow_tables:
            raise PolicyError(
                f"table {name!r} is not in this server's allowlist. "
                f"{ENV_ALLOW_TABLES} is set to "
                f"{', '.join(self.allow_tables)!r}, and only tables matching "
                "those patterns can be read. Ask the operator of this MCP "
                "server to add it if you need it."
            )

        denied_by = self._denied_by(name)
        if denied_by is not None:
            raise PolicyError(
                f"table {name!r} is blocked because it matches the denied "
                f"pattern {denied_by!r}. Tables on this list exist to store "
                "credentials, keys or tokens, and reading one into a model's "
                f"context would disclose them. To override, add {name!r} to "
                f"{ENV_ALLOW_TABLES}."
            )
        return name

    def table_allowed(self, table: str) -> bool:
        """Non-raising form of :meth:`check_table`, for filtering listings."""
        try:
            self.check_table(table)
        except (ConfigError, PolicyError):
            return False
        return True

    # -- budgets -----------------------------------------------------------

    def clamp_records(self, requested: int | None) -> tuple[int, str | None]:
        """Clamp a requested record count to :attr:`max_records`.

        Returns the effective limit and, when clamping occurred, a note to
        surface in the result. Silently returning fewer records than asked for
        is precisely how a caller concludes it has seen everything.
        """
        if requested is None:
            return self.max_records, None
        if requested < 1:
            raise PolicyError(f"limit must be at least 1 (got {requested})")
        if requested > self.max_records:
            return (
                self.max_records,
                f"requested limit {requested} exceeds this server's cap of "
                f"{self.max_records}; returning at most {self.max_records}. "
                f"Raise {ENV_MAX_RECORDS} to change it, or page with 'offset'.",
            )
        return requested, None

    def mask_field(self, name: str) -> bool:
        """True if a field with this name should have its value masked.

        >>> Policy().mask_field("u_smtp_password")
        True
        >>> Policy().mask_field("short_description")
        False
        """
        lowered = name.lower()
        return any(marker in lowered for marker in self.mask_fields)

    def describe(self) -> dict[str, object]:
        """A JSON-safe summary, for the diagnostics tool and ``--check``."""
        return {
            "allow_tables": list(self.allow_tables) or "(all except denied)",
            "deny_tables": list(self.deny_tables),
            "max_records": self.max_records,
            "max_response_chars": self.max_response_chars,
            "max_field_chars": self.max_field_chars,
            "mask_fields": list(self.mask_fields),
            "allow_javascript": self.allow_javascript,
            "timeout_seconds": self.timeout,
            "writes_possible": False,
        }


__all__ = [
    "DEFAULT_DENY_TABLES",
    "DEFAULT_MASK_FIELDS",
    "DEFAULT_MAX_FIELD_CHARS",
    "DEFAULT_MAX_RECORDS",
    "DEFAULT_MAX_RESPONSE_CHARS",
    "ENV_ALLOW_TABLES",
    "ENV_ALLOW_JAVASCRIPT",
    "ENV_DENY_TABLES",
    "ENV_MASK_FIELDS",
    "ENV_MAX_FIELD_CHARS",
    "ENV_MAX_RECORDS",
    "ENV_MAX_RESPONSE_CHARS",
    "ENV_TIMEOUT",
    "MASKED",
    "Policy",
    "validate_table",
]

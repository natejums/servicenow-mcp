"""Instance credentials, sourced from the environment.

The variable names match ``servicenow-scraper`` so a machine already set up to
run that CLI can host this server with no extra configuration.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Mapping

from .errors import ConfigError

ENV_INSTANCE = "SN_INSTANCE"
ENV_USER = "SN_USER"
ENV_PASSWORD = "SN_PASS"

# ServiceNow hostnames are plain DNS labels. Anything else is rejected outright
# rather than being pasted into a URL, which keeps a stray "/" or "?" in the
# instance name from silently retargeting the request.
_HOST_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$")


def normalize_host(instance: str) -> str:
    """Turn a user-supplied instance identifier into a bare hostname.

    Accepts a short instance name, a full hostname, or a URL, and always
    returns a hostname:

    >>> normalize_host("dev12345")
    'dev12345.service-now.com'
    >>> normalize_host("https://acme.service-now.com/nav_to.do")
    'acme.service-now.com'

    Raises:
        ConfigError: if the value is empty or is not a usable hostname.
    """
    if instance is None:
        raise ConfigError(f"{ENV_INSTANCE} is not set")
    value = instance.strip()
    if not value:
        raise ConfigError(f"{ENV_INSTANCE} is empty")

    # Drop a scheme and anything from the first path/query separator onward.
    if "//" in value:
        value = value.split("//", 1)[1]
    for separator in ("/", "?", "#"):
        value = value.split(separator, 1)[0]
    value = value.strip().rstrip(".")
    if "@" in value or ":" in value:
        raise ConfigError(
            f"{ENV_INSTANCE} must be an instance name or hostname without "
            "credentials or a port (for example 'dev12345' or "
            "'dev12345.service-now.com')"
        )
    if not value or ".." in value or not _HOST_RE.match(value):
        raise ConfigError(
            f"{ENV_INSTANCE} value {instance!r} is not a valid instance name "
            "or hostname"
        )
    if "." not in value:
        value = f"{value}.service-now.com"
    return value.lower()


@dataclass(frozen=True)
class Credentials:
    """Basic-auth credentials for one ServiceNow instance.

    ``repr`` is overridden so the password cannot reach a log line, a traceback
    frame dump or a debugger transcript by accident. That matters more in a
    long-lived server than in a one-shot CLI: this object stays resident for
    the life of the process and is in scope for every exception raised.
    """

    host: str
    user: str
    password: str

    def __repr__(self) -> str:
        return f"Credentials(host={self.host!r}, user={self.user!r}, password=***)"

    __str__ = __repr__

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Credentials":
        """Build credentials from ``SN_INSTANCE`` / ``SN_USER`` / ``SN_PASS``.

        Raises:
            ConfigError: naming every variable that is missing or empty.
        """
        source = os.environ if env is None else env
        missing = [
            name
            for name in (ENV_INSTANCE, ENV_USER, ENV_PASSWORD)
            if not (source.get(name) or "").strip()
        ]
        if missing:
            raise ConfigError(
                "missing required environment variable(s): "
                + ", ".join(missing)
                + "\nSet them in the 'env' block of your MCP client config, or "
                "export them before launching the server:\n"
                f"  export {ENV_INSTANCE}=dev12345\n"
                f"  export {ENV_USER}=api.reader\n"
                f"  read -rs {ENV_PASSWORD} && export {ENV_PASSWORD}"
            )
        return cls(
            host=normalize_host(source[ENV_INSTANCE]),
            user=source[ENV_USER].strip(),
            password=source[ENV_PASSWORD],
        )


__all__ = [
    "ENV_INSTANCE",
    "ENV_PASSWORD",
    "ENV_USER",
    "Credentials",
    "normalize_host",
]

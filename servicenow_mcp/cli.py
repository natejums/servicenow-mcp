"""Command line entry point.

Running with no arguments starts the MCP server on stdio, which is how an MCP
client launches it. The other modes exist for the human setting it up:
``--check`` answers "is this configured correctly" without involving a client,
which is far easier to debug than a red icon in someone's chat window.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__
from .credentials import Credentials
from .errors import ServiceNowError
from .client import TableClient
from .policy import Policy
from .server import SERVER_NAME, serve
from .tools import TOOLS

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="servicenow-mcp",
        description=(
            "A read-only MCP server for ServiceNow. With no arguments, speaks "
            "MCP over stdio; an MCP client launches it this way. The other "
            "modes are for verifying a setup by hand."
        ),
        epilog=(
            "Configuration comes from the environment: SN_INSTANCE, SN_USER "
            "and SN_PASS are required; the SN_MCP_* variables tune the access "
            "policy and are documented in the README."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "verify credentials against the instance, print the policy in "
            "force, and exit. Makes one request."
        ),
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="print the tools this server exposes, and exit. Makes no request.",
    )
    parser.add_argument(
        "--policy",
        action="store_true",
        help="print the effective access policy as JSON, and exit. Makes no request.",
    )
    parser.add_argument("--version", action="version", version=f"{SERVER_NAME} {__version__}")
    return parser


def _check(out, err) -> int:
    """Verify configuration and connectivity, reporting to ``out``."""
    try:
        credentials = Credentials.from_env()
        policy = Policy.from_env()
    except ServiceNowError as exc:
        err.write(f"configuration error: {exc}\n")
        return EXIT_CONFIG

    out.write(f"instance: {credentials.host}\n")
    out.write(f"user:     {credentials.user}\n")
    out.write("mode:     read-only (GET requests only)\n\n")

    client = TableClient(credentials, timeout=policy.timeout)
    try:
        identity = client.whoami()
    except ServiceNowError as exc:
        err.write(f"connection check failed: {exc}\n")
        return EXIT_ERROR

    out.write("authentication: ok\n")
    if identity.get("profile_found"):
        out.write(f"authenticated as: {identity.get('name')} <{identity.get('email')}>\n")
        if not identity.get("active"):
            out.write("warning: that account is marked inactive on the instance\n")
        if identity.get("locked_out"):
            out.write("warning: that account is locked out\n")
    else:
        out.write(f"note: {identity.get('note')}\n")

    out.write("\npolicy:\n")
    out.write(json.dumps(policy.describe(), indent=2))
    out.write("\n")
    return EXIT_OK


def _list_tools(out) -> int:
    for tool in TOOLS:
        out.write(f"{tool.name}\n")
        for line in tool.description.split(". "):
            text = line.strip()
            if text:
                out.write(f"    {text.rstrip('.')}.\n")
        out.write("\n")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns the process exit code."""
    args = build_parser().parse_args(argv)

    if args.list_tools:
        return _list_tools(sys.stdout)

    if args.policy:
        try:
            policy = Policy.from_env()
        except ServiceNowError as exc:
            sys.stderr.write(f"configuration error: {exc}\n")
            return EXIT_CONFIG
        sys.stdout.write(json.dumps(policy.describe(), indent=2) + "\n")
        return EXIT_OK

    if args.check:
        return _check(sys.stdout, sys.stderr)

    return serve()


__all__ = ["EXIT_CONFIG", "EXIT_ERROR", "EXIT_OK", "build_parser", "main"]

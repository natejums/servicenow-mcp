"""JSON-RPC 2.0 framing for the stdio transport.

MCP over stdio is newline-delimited JSON-RPC: one message per line on stdin,
one per line on stdout. That simplicity hides a failure mode worth stating
plainly, because it accounts for a large share of "my MCP server doesn't work"
reports:

**Nothing may be written to stdout except protocol messages.** A stray
``print``, a warning from a library, a debug line left in by accident - each
becomes a line the client tries to parse as JSON-RPC, and the session dies with
an error that points nowhere near the actual cause. This module therefore takes
its output stream as an argument and writes only through :func:`write_message`,
and :mod:`servicenow_mcp.server` redirects the process's ``sys.stdout`` to
stderr for the lifetime of the run so that even third-party code cannot corrupt
the channel.

The parsing side is written to be unshakeable rather than strict. A malformed
line produces an error response and the loop continues; it never raises out of
:func:`read_messages`. A server that exits on the first bad line takes the
user's whole session with it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterator, TextIO

JSONRPC_VERSION = "2.0"

# Codes from the JSON-RPC 2.0 specification.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

#: Refuse any single line longer than this. A legitimate MCP request is a few
#: kilobytes; a line in the megabytes means the peer is malfunctioning, and
#: buffering it whole is how a server gets OOM-killed by its own client.
MAX_LINE_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class Message:
    """One well-formed incoming message.

    Attributes:
        method: The method name.
        params: Params object; always a dict, defaulted to empty.
        id: Request id, or ``None`` for a notification. Note that a request may
            legitimately carry the id ``0`` or ``""``, so callers must test
            :attr:`is_request` rather than the truthiness of this field.
    """

    method: str
    params: dict[str, Any]
    id: Any = None
    is_request: bool = True


@dataclass(frozen=True)
class Malformed:
    """An incoming line that could not be honoured, with the reply to send."""

    code: int
    message: str
    id: Any = None


def success(request_id: Any, result: Any) -> dict[str, Any]:
    """Build a JSON-RPC success response."""
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def failure(
    request_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    """Build a JSON-RPC error response."""
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": error}


def write_message(stream: TextIO, message: dict[str, Any]) -> None:
    """Serialise ``message`` onto ``stream`` as one line, then flush.

    ``ensure_ascii`` is left on so that a record containing an unpaired
    surrogate - which ServiceNow will happily store and which
    :func:`json.dumps` will happily emit - cannot produce a line the client's
    UTF-8 decoder rejects.

    Flushing on every message is not optional: the client is blocked waiting
    for this line, and a buffered response is indistinguishable from a hung
    server.
    """
    stream.write(json.dumps(message, ensure_ascii=True, default=str) + "\n")
    stream.flush()


def parse_line(line: str) -> Message | Malformed | None:
    """Parse one line into a :class:`Message`, a :class:`Malformed`, or ``None``.

    ``None`` means the line was blank and should be skipped silently.

    The id is recovered before validation wherever possible, so that an error
    response can be correlated by the client rather than arriving with a null
    id it cannot match to anything:

    >>> parse_line('{"jsonrpc":"2.0","id":1,"method":"ping"}').method
    'ping'
    >>> parse_line("not json").code == PARSE_ERROR
    True
    >>> parse_line("   ") is None
    True
    """
    text = line.strip()
    if not text:
        return None

    if len(text.encode("utf-8", errors="ignore")) > MAX_LINE_BYTES:
        return Malformed(
            INVALID_REQUEST,
            f"message exceeds the {MAX_LINE_BYTES // (1024 * 1024)} MiB line limit",
        )

    try:
        payload = json.loads(text)
    except ValueError as exc:
        return Malformed(PARSE_ERROR, f"invalid JSON: {exc}")

    if isinstance(payload, list):
        # Batching was removed from MCP in the 2025-06-18 revision. Saying so
        # is more useful than a bare "invalid request".
        return Malformed(
            INVALID_REQUEST,
            "batch requests are not supported; send one message per line",
        )
    if not isinstance(payload, dict):
        return Malformed(
            INVALID_REQUEST,
            f"expected a JSON object, got {type(payload).__name__}",
        )

    # Pull the id out first so every error below can be addressed correctly.
    raw_id = payload.get("id")
    has_id = "id" in payload and raw_id is not None
    if has_id and not isinstance(raw_id, (str, int, float)):
        return Malformed(
            INVALID_REQUEST, f"id must be a string or number, got {type(raw_id).__name__}"
        )
    reply_id = raw_id if has_id else None

    version = payload.get("jsonrpc")
    if version is not None and version != JSONRPC_VERSION:
        return Malformed(
            INVALID_REQUEST,
            f"unsupported jsonrpc version {version!r}, expected '2.0'",
            reply_id,
        )

    method = payload.get("method")
    if not isinstance(method, str) or not method:
        return Malformed(INVALID_REQUEST, "missing or non-string 'method'", reply_id)

    params = payload.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        # Positional params are legal JSON-RPC but no MCP method uses them,
        # and silently coercing would hide a real client bug.
        return Malformed(
            INVALID_PARAMS,
            f"'params' must be an object, got {type(params).__name__}",
            reply_id,
        )

    return Message(method=method, params=params, id=reply_id, is_request=has_id)


def read_messages(stream: TextIO) -> Iterator[Message | Malformed]:
    """Yield parsed messages from ``stream`` until end of input.

    Blank lines are skipped. Decoding errors on the underlying stream are
    surfaced as :class:`Malformed` rather than propagating, so a single
    mis-encoded byte cannot end the session.
    """
    while True:
        try:
            line = stream.readline()
        except UnicodeDecodeError as exc:
            yield Malformed(PARSE_ERROR, f"input was not valid UTF-8: {exc}")
            continue
        except (KeyboardInterrupt, EOFError):
            return
        if line == "":  # EOF, as distinct from a blank line
            return
        parsed = parse_line(line)
        if parsed is not None:
            yield parsed


__all__ = [
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "JSONRPC_VERSION",
    "MAX_LINE_BYTES",
    "METHOD_NOT_FOUND",
    "PARSE_ERROR",
    "Malformed",
    "Message",
    "failure",
    "parse_line",
    "read_messages",
    "success",
    "write_message",
]

"""Test doubles: a scripted transport, a fake clock, and record builders.

Nothing in the suite opens a socket. The transport is a plain callable with the
same signature as the real one, so the client under test cannot tell the
difference, and every retry, pagination and error path is reachable without a
ServiceNow instance.
"""

from __future__ import annotations

import json
import urllib.parse
from typing import Any, Callable, Mapping, Sequence

from servicenow_mcp.credentials import Credentials
from servicenow_mcp.errors import TransportError
from servicenow_mcp.transport import Response

CREDENTIALS = Credentials(host="dev12345.service-now.com", user="api.reader", password="s3cret-pw")


def json_response(payload: Any, *, status: int = 200, headers: Mapping[str, str] | None = None) -> Response:
    """A Response carrying ``payload`` encoded as JSON."""
    return Response(
        status=status,
        headers=dict(headers or {"content-type": "application/json"}),
        body=json.dumps(payload).encode("utf-8"),
    )


def records_response(records: Sequence[Mapping[str, Any]], **kwargs: Any) -> Response:
    """A Table API response wrapping ``records`` in the result envelope."""
    return json_response({"result": list(records)}, **kwargs)


def count_response(total: int) -> Response:
    """An aggregate API response reporting ``total``."""
    return json_response({"result": {"stats": {"count": str(total)}}})


def error_response(status: int, message: str = "boom", detail: str = "") -> Response:
    """A ServiceNow-shaped error body at ``status``."""
    return json_response(
        {"error": {"message": message, "detail": detail}, "status": "failure"},
        status=status,
    )


class ScriptedTransport:
    """Returns queued responses in order, recording every URL requested.

    A queued item may be a :class:`Response` to return or an exception instance
    to raise, which is how transport failures and retry schedules are tested.
    """

    def __init__(self, responses: Sequence[Response | Exception] | None = None) -> None:
        self.queue: list[Response | Exception] = list(responses or [])
        self.urls: list[str] = []
        self.headers: list[Mapping[str, str]] = []
        self.timeouts: list[float] = []

    def push(self, *responses: Response | Exception) -> "ScriptedTransport":
        self.queue.extend(responses)
        return self

    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> Response:
        self.urls.append(url)
        self.headers.append(dict(headers))
        self.timeouts.append(timeout)
        if not self.queue:
            raise AssertionError(
                f"transport was called with no queued response left: {url}"
            )
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    # -- assertions helpers ------------------------------------------------

    @property
    def calls(self) -> int:
        return len(self.urls)

    def params(self, index: int = 0) -> dict[str, str]:
        """Parsed query parameters of the request at ``index``."""
        query = urllib.parse.urlsplit(self.urls[index]).query
        return dict(urllib.parse.parse_qsl(query))

    def path(self, index: int = 0) -> str:
        return urllib.parse.urlsplit(self.urls[index]).path


class RoutedTransport:
    """Answers by matching a substring of the URL, in the order rules were added.

    Useful for the multi-request paths - the schema walk issues one request per
    level of the class hierarchy plus one per dictionary lookup, and asserting
    on a fixed queue order there would make the tests brittle.
    """

    def __init__(self) -> None:
        self.rules: list[tuple[str, Callable[[str], Response] | Response]] = []
        self.urls: list[str] = []

    def route(self, contains: str, response: Callable[[str], Response] | Response) -> "RoutedTransport":
        self.rules.append((contains, response))
        return self

    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> Response:
        self.urls.append(url)
        decoded = urllib.parse.unquote_plus(url)
        for contains, response in self.rules:
            if contains in decoded:
                return response(decoded) if callable(response) else response
        raise AssertionError(f"no route matched: {decoded}")

    @property
    def calls(self) -> int:
        return len(self.urls)


class FakeClock:
    """Records sleeps instead of performing them."""

    def __init__(self) -> None:
        self.slept: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)

    @property
    def total(self) -> float:
        return sum(self.slept)


def incident(number: str = "INC0010001", **overrides: Any) -> dict[str, Any]:
    """A plausible incident record, overridable field by field."""
    record = {
        "sys_id": "46d44a23a9fe19810012d100cca80666",
        "number": number,
        "short_description": "Printer on floor 3 is jammed",
        "priority": "3",
        "state": "2",
        "active": "true",
        "assigned_to": {"value": "681ccaf9c0a8016400b98a06818d57c7"},
        "sys_created_on": "2026-07-01 09:14:22",
    }
    record.update(overrides)
    return record


def transport_error(message: str = "connection refused") -> TransportError:
    return TransportError(message)


__all__ = [
    "CREDENTIALS",
    "FakeClock",
    "RoutedTransport",
    "ScriptedTransport",
    "count_response",
    "error_response",
    "incident",
    "json_response",
    "records_response",
    "transport_error",
]

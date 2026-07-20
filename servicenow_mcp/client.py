"""A read-only client for the ServiceNow REST API.

Standard library only. The HTTP layer is injected (see
:mod:`servicenow_mcp.transport`), so pagination, retry, error mapping and the
schema walk are all exercised in tests without a network.

Three API surfaces are used, all of them GET:

* ``/api/now/table/{table}`` for records,
* ``/api/now/stats/{table}`` for counts without transferring rows,
* the ``sys_dictionary`` and ``sys_db_object`` tables for schema metadata.
"""

from __future__ import annotations

import base64
import re
import time
import urllib.parse
from typing import Any, Callable, Iterator, Mapping, Sequence

from .credentials import Credentials
from .errors import (
    ApiError,
    AuthenticationError,
    ConfigError,
    NotFoundError,
    PermissionError_,
    RateLimitError,
    ResponseError,
    ServiceNowError,
    TransportError,
)
from .policy import validate_table
from .redact import redact, snippet
from .retry import (
    DEFAULT_BACKOFF_BASE,
    DEFAULT_BACKOFF_CAP,
    DEFAULT_MAX_RETRY_AFTER,
    apply_jitter,
    compute_backoff,
    is_retryable,
    parse_retry_after,
)
from .transport import USER_AGENT, Response, urllib_transport

DEFAULT_TIMEOUT = 30.0
DEFAULT_PAGE_SIZE = 200
DEFAULT_MAX_RETRIES = 3

#: Accepted values for ``sysparm_display_value``.
DISPLAY_VALUE_CHOICES = ("false", "true", "all")

TABLE_PATH = "/api/now/table"
STATS_PATH = "/api/now/stats"

#: Ceiling on how far :meth:`TableClient.describe_table` will climb the class
#: hierarchy. Real hierarchies are three or four deep; a longer chain means a
#: cycle in ``super_class``, and following it forever would hang the caller.
MAX_HIERARCHY_DEPTH = 12

_SYS_ID_RE = re.compile(r"^[0-9a-fA-F]{32}$")

Transport = Callable[[str, Mapping[str, str], float], Response]
Logger = Callable[[str], None]


def build_query(
    *,
    limit: int,
    offset: int = 0,
    query: str | None = None,
    fields: Sequence[str] | None = None,
    display_value: str = "false",
    exclude_reference_link: bool = True,
) -> str:
    """Build the ``sysparm_*`` query string for one page request.

    Parameter order is fixed so that generated URLs are stable and can be
    asserted directly in tests.

    Raises:
        ConfigError: for a non-positive ``limit``, a negative ``offset`` or an
            unrecognised ``display_value``.
    """
    if limit < 1:
        raise ConfigError("limit must be at least 1")
    if offset < 0:
        raise ConfigError("offset must not be negative")
    if display_value not in DISPLAY_VALUE_CHOICES:
        raise ConfigError(
            f"invalid display_value {display_value!r}: expected one of "
            + ", ".join(DISPLAY_VALUE_CHOICES)
        )

    params: list[tuple[str, str]] = []
    if query:
        params.append(("sysparm_query", query))
    if fields:
        selected = [f.strip() for f in fields if f and f.strip()]
        if selected:
            params.append(("sysparm_fields", ",".join(selected)))
    params.append(("sysparm_display_value", display_value))
    if exclude_reference_link:
        params.append(("sysparm_exclude_reference_link", "true"))
    params.append(("sysparm_limit", str(limit)))
    params.append(("sysparm_offset", str(offset)))
    return urllib.parse.urlencode(params)


def build_url(host: str, path: str, table: str, query_string: str = "") -> str:
    """Assemble an absolute API URL for ``table`` on ``host``."""
    url = f"https://{host}{path}/{validate_table(table)}"
    return f"{url}?{query_string}" if query_string else url


def _parse_result(response: Response) -> Any:
    """Unwrap the ``{"result": ...}`` envelope without interpreting it.

    Kept free of credentials on purpose: the messages raised here quote the
    response body, and :meth:`TableClient._unwrap` is what scrubs them.
    """
    payload = response.json()
    if not isinstance(payload, dict) or "result" not in payload:
        raise ResponseError(
            "unexpected response: no 'result' key in the JSON body. "
            f"Body began: {snippet(response.body, limit=200)!r}"
        )
    return payload["result"]


def _as_records(result: Any) -> list[dict[str, Any]]:
    """Coerce a ``result`` value into a list of record objects."""
    if isinstance(result, dict):  # a single-record fetch by sys_id
        return [result]
    if not isinstance(result, list):
        raise ResponseError(
            f"unexpected response: 'result' was {type(result).__name__}, "
            "expected a list of records"
        )
    for item in result:
        if not isinstance(item, dict):
            raise ResponseError(
                "unexpected response: 'result' contained a "
                f"{type(item).__name__} where a record object was expected"
            )
    return result


class TableClient:
    """Reads records and schema from one ServiceNow instance.

    Every method on this class issues GET requests only. There is no create,
    update or delete, by design - see :mod:`servicenow_mcp.safety` for why.

    Args:
        credentials: Instance host plus Basic-auth user and password.
        timeout: Per-request socket timeout in seconds.
        max_retries: Retries *after* the first attempt, so the default of 3
            means at most 4 requests for a single page.
        transport: HTTP callable; defaults to the urllib implementation.
            Override it to test without a network.
        sleep: Delay function, injected so tests can assert the backoff
            schedule without actually waiting.
        log: Optional single-argument callable for progress messages. Text is
            redacted before it is handed over.
    """

    def __init__(
        self,
        credentials: Credentials,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_cap: float = DEFAULT_BACKOFF_CAP,
        max_retry_after: float = DEFAULT_MAX_RETRY_AFTER,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        log: Logger | None = None,
    ) -> None:
        if timeout <= 0:
            raise ConfigError("timeout must be greater than 0")
        if max_retries < 0:
            raise ConfigError("max_retries must not be negative")
        self.credentials = credentials
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.backoff_base = float(backoff_base)
        self.backoff_cap = float(backoff_cap)
        self.max_retry_after = float(max_retry_after)
        self._transport: Transport = transport or urllib_transport
        self._sleep = sleep
        self._log = log
        self.request_count = 0

    # -- internals ---------------------------------------------------------

    def _scrub(self, text: str) -> str:
        """Remove the password from any text on its way out of the client."""
        return redact(text, [self.credentials.password])

    def _note(self, message: str) -> None:
        if self._log is not None:
            self._log(self._scrub(message))

    def _headers(self) -> dict[str, str]:
        token = base64.b64encode(
            f"{self.credentials.user}:{self.credentials.password}".encode("utf-8")
        ).decode("ascii")
        return {
            "Accept": "application/json",
            "Authorization": f"Basic {token}",
            "User-Agent": USER_AGENT,
        }

    def _server_detail(self, response: Response) -> str:
        """Pull ServiceNow's own error text out of a failure body, if present."""
        try:
            payload = response.json()
        except ServiceNowError:
            return snippet(response.body)
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                parts = [
                    str(error[key]) for key in ("message", "detail") if error.get(key)
                ]
                return snippet(": ".join(parts)) if parts else ""
            if isinstance(error, str) and error.strip():
                return snippet(error)
            # Valid JSON with nothing error-shaped in it: better to say nothing
            # than to echo an opaque fragment of the body.
            return ""
        return snippet(response.body)

    def _api_error(self, response: Response, table: str) -> ApiError:
        """Map a failure status onto an actionable exception."""
        status = response.status
        detail = self._scrub(self._server_detail(response))
        host = self.credentials.host
        user = self.credentials.user
        suffix = f" Server said: {detail}" if detail else ""

        if status == 401:
            return AuthenticationError(
                f"authentication failed for user {user!r} on {host} (HTTP 401). "
                "Check SN_USER and SN_PASS; if the account uses MFA or SSO, "
                "create a dedicated integration user with Basic auth enabled."
                + suffix,
                status=status,
                detail=detail,
            )
        if status == 403:
            return PermissionError_(
                f"user {user!r} is not allowed to read table {table!r} on "
                f"{host} (HTTP 403). The account needs read access to the "
                "table - check its roles and the table ACLs." + suffix,
                status=status,
                detail=detail,
            )
        if status == 404:
            return NotFoundError(
                f"table {table!r} was not found on {host} (HTTP 404). Use the "
                "table's system name rather than its label, for example "
                "'sys_user' instead of 'User'. servicenow_list_tables can find "
                "the system name." + suffix,
                status=status,
                detail=detail,
            )
        if status == 429:
            return RateLimitError(
                f"rate limited by {host} (HTTP 429) and retries were exhausted. "
                "Ask for fewer records, or try again shortly." + suffix,
                status=status,
                detail=detail,
            )
        if 500 <= status <= 599:
            return ApiError(
                f"{host} returned a server error (HTTP {status}) and retries "
                "were exhausted." + suffix,
                status=status,
                detail=detail,
            )
        return ApiError(
            f"request to {host} failed with HTTP {status}." + suffix,
            status=status,
            detail=detail,
        )

    def _request(self, url: str, table: str) -> Response:
        """GET ``url``, retrying transient failures with exponential backoff."""
        headers = self._headers()
        attempt = 0
        while True:
            self.request_count += 1
            try:
                response = self._transport(url, headers, self.timeout)
            except TransportError as exc:
                if attempt >= self.max_retries:
                    raise TransportError(
                        self._scrub(f"{exc} (gave up after {attempt + 1} attempt(s))")
                    ) from None
                delay = apply_jitter(
                    compute_backoff(
                        attempt, base=self.backoff_base, cap=self.backoff_cap
                    ),
                    key=f"{url}:{attempt}",
                )
                self._note(f"{exc}; retrying in {delay:g}s")
                self._sleep(delay)
                attempt += 1
                continue

            if is_retryable(response.status) and attempt < self.max_retries:
                delay = parse_retry_after(
                    response.header("Retry-After"), max_delay=self.max_retry_after
                )
                reason = "Retry-After"
                if delay is None:
                    delay = apply_jitter(
                        compute_backoff(
                            attempt, base=self.backoff_base, cap=self.backoff_cap
                        ),
                        key=f"{url}:{attempt}",
                    )
                    reason = "backoff"
                self._note(
                    f"HTTP {response.status} from the instance; "
                    f"retrying in {delay:g}s ({reason})"
                )
                self._sleep(delay)
                attempt += 1
                continue

            if response.status >= 400:
                raise self._api_error(response, table)
            return response

    def _unwrap(self, response: Response) -> Any:
        """Unwrap ``result``, scrubbing credentials out of any shape error.

        Every :class:`ResponseError` from the parser quotes part of the body,
        and a misbehaving instance can echo our own credentials back at us, so
        the message is scrubbed on the way out just like the API-error path.
        """
        try:
            return _parse_result(response)
        except ResponseError as exc:
            raise ResponseError(self._scrub(str(exc))) from None

    def _records(self, response: Response) -> list[dict[str, Any]]:
        try:
            return _as_records(self._unwrap(response))
        except ResponseError as exc:
            raise ResponseError(self._scrub(str(exc))) from None

    # -- records -----------------------------------------------------------

    def fetch_page(
        self,
        table: str,
        *,
        limit: int,
        offset: int = 0,
        query: str | None = None,
        fields: Sequence[str] | None = None,
        display_value: str = "false",
        exclude_reference_link: bool = True,
    ) -> list[dict[str, Any]]:
        """Fetch exactly one page of records."""
        table = validate_table(table)
        query_string = build_query(
            limit=limit,
            offset=offset,
            query=query,
            fields=fields,
            display_value=display_value,
            exclude_reference_link=exclude_reference_link,
        )
        url = build_url(self.credentials.host, TABLE_PATH, table, query_string)
        self._note(f"GET {url}")
        response = self._request(url, table)
        records = self._records(response)
        self._note(f"received {len(records)} record(s) at offset {offset}")
        return records

    def iter_records(
        self,
        table: str,
        *,
        query: str | None = None,
        fields: Sequence[str] | None = None,
        display_value: str = "false",
        exclude_reference_link: bool = True,
        page_size: int = DEFAULT_PAGE_SIZE,
        offset: int = 0,
        limit: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield records across pages, stopping as soon as the data runs out.

        Termination has three independent exits, and the common cases cost no
        extra request:

        * a page shorter than the one requested is the last page;
        * an empty page ends the walk - this is the case where the total is an
          exact multiple of ``page_size``, so the previous page looked full;
        * once ``limit`` records have been yielded, no further request is made.

        Args:
            page_size: Records requested per HTTP call.
            offset: Records to skip before the first one yielded.
            limit: Maximum records to yield in total; ``None`` means every
                matching record.
        """
        if page_size < 1:
            raise ConfigError("page_size must be at least 1")
        if offset < 0:
            raise ConfigError("offset must not be negative")
        if limit is not None and limit < 0:
            raise ConfigError("limit must not be negative")

        position = offset
        yielded = 0
        while True:
            if limit is not None:
                remaining = limit - yielded
                if remaining <= 0:
                    return
                request_size = min(page_size, remaining)
            else:
                request_size = page_size

            page = self.fetch_page(
                table,
                limit=request_size,
                offset=position,
                query=query,
                fields=fields,
                display_value=display_value,
                exclude_reference_link=exclude_reference_link,
            )
            if not page:
                return

            # Guard against an instance that ignores sysparm_limit: never
            # consume more than was asked for, so offsets stay consistent.
            if len(page) > request_size:
                page = page[:request_size]

            for record in page:
                yield record
            yielded += len(page)
            position += len(page)

            if len(page) < request_size:
                return

    def fetch_records(self, table: str, **kwargs: Any) -> list[dict[str, Any]]:
        """Eagerly collect every record :meth:`iter_records` would yield."""
        return list(self.iter_records(table, **kwargs))

    def fetch_by_sys_id(
        self,
        table: str,
        sys_id: str,
        *,
        fields: Sequence[str] | None = None,
        display_value: str = "false",
    ) -> dict[str, Any] | None:
        """Fetch one record by ``sys_id``, or ``None`` if it does not exist.

        A missing record is reported by returning ``None`` rather than by
        raising: "no such record" is an ordinary answer to a lookup, and the
        caller usually wants to say so rather than handle an exception.
        """
        table = validate_table(table)
        if not _SYS_ID_RE.match((sys_id or "").strip()):
            raise ConfigError(
                f"invalid sys_id {sys_id!r}: expected 32 hexadecimal characters"
            )
        records = self.fetch_page(
            table,
            limit=1,
            query=f"sys_id={sys_id.strip()}",
            fields=fields,
            display_value=display_value,
        )
        return records[0] if records else None

    def count(self, table: str, *, query: str | None = None) -> int:
        """Count matching records without transferring any of them.

        Uses the aggregate API, so counting two million rows costs one request
        and a handful of bytes rather than paging the entire table.
        """
        table = validate_table(table)
        params: list[tuple[str, str]] = []
        if query:
            params.append(("sysparm_query", query))
        params.append(("sysparm_count", "true"))
        url = build_url(
            self.credentials.host, STATS_PATH, table, urllib.parse.urlencode(params)
        )
        self._note(f"GET {url}")
        result = self._unwrap(self._request(url, table))

        stats = result.get("stats") if isinstance(result, dict) else None
        raw = stats.get("count") if isinstance(stats, dict) else None
        if raw is None:
            raise ResponseError(
                "unexpected response from the aggregate API: no "
                "'result.stats.count' in the body"
            )
        try:
            return int(raw)
        except (TypeError, ValueError):
            raise ResponseError(
                f"aggregate API returned a non-numeric count ({raw!r})"
            ) from None

    # -- schema ------------------------------------------------------------

    def _table_meta(self, *, name: str | None = None, sys_id: str | None = None):
        """Fetch one ``sys_db_object`` row by name or by sys_id."""
        if name is not None:
            query = f"name={validate_table(name)}"
        else:
            # This sys_id came back from the instance rather than from the
            # caller, but it is still interpolated into a query, and a '^' in
            # it would append conditions of the instance's choosing.
            candidate = (sys_id or "").strip()
            if not _SYS_ID_RE.match(candidate):
                raise ResponseError(
                    "instance returned a super_class reference that is not a "
                    f"sys_id ({candidate!r}); refusing to query on it"
                )
            query = f"sys_id={candidate}"
        rows = self.fetch_page(
            "sys_db_object",
            limit=1,
            query=query,
            fields=["name", "label", "super_class", "sys_id"],
        )
        return rows[0] if rows else None

    def table_hierarchy(self, table: str) -> list[str]:
        """Return ``table`` followed by each ancestor, nearest first.

        Field definitions in ServiceNow live on the table that declares them,
        not on the table you query. Most of what makes an ``incident`` an
        incident is declared on ``task``: ``number``, ``short_description``,
        ``assigned_to``, ``priority``, ``state``. Asking ``sys_dictionary`` for
        ``name=incident`` therefore returns a dozen columns and omits nearly
        everything the caller was looking for - a listing that is not wrong so
        much as quietly, badly incomplete.

        So the hierarchy is walked. Each step is one small request, and real
        hierarchies bottom out in three or four; :data:`MAX_HIERARCHY_DEPTH`
        stops a ``super_class`` cycle from looping forever.
        """
        chain: list[str] = []
        seen: set[str] = set()
        current = self._table_meta(name=table)

        depth = 0
        while current is not None and depth < MAX_HIERARCHY_DEPTH:
            name = str(current.get("name") or "").strip()
            if not name or name in seen:
                break
            chain.append(name)
            seen.add(name)

            parent = current.get("super_class")
            parent_id = parent.get("value") if isinstance(parent, dict) else parent
            if not parent_id or not str(parent_id).strip():
                break
            current = self._table_meta(sys_id=str(parent_id).strip())
            depth += 1

        # A table with no sys_db_object row is still worth describing: custom
        # or restricted-metadata instances happen, and the dictionary query
        # below may still succeed.
        return chain or [validate_table(table)]

    def describe_table(self, table: str) -> dict[str, Any]:
        """Return the column definitions for ``table``, including inherited ones.

        Returns:
            A dict with ``table``, ``hierarchy`` and ``columns``. Each column
            carries the table that declared it, so a caller can tell an
            incident-specific field from one inherited off ``task``.
        """
        hierarchy = self.table_hierarchy(table)

        columns: list[dict[str, Any]] = []
        seen: set[str] = set()
        for owner in hierarchy:
            rows = self.fetch_records(
                "sys_dictionary",
                query=f"name={owner}^elementISNOTEMPTY^ORDERBYelement",
                fields=[
                    "element",
                    "column_label",
                    "internal_type",
                    "reference",
                    "max_length",
                    "mandatory",
                    "read_only",
                ],
                limit=500,
            )
            for row in rows:
                element = str(row.get("element") or "").strip()
                # A subclass can redefine an inherited column; the nearest
                # definition wins, and the walk is already nearest-first.
                if not element or element in seen:
                    continue
                seen.add(element)
                columns.append(
                    {
                        "name": element,
                        "label": row.get("column_label") or "",
                        "type": _plain(row.get("internal_type")),
                        "references": _plain(row.get("reference")) or None,
                        "max_length": row.get("max_length") or None,
                        "mandatory": _truthy(row.get("mandatory")),
                        "read_only": _truthy(row.get("read_only")),
                        "declared_on": owner,
                    }
                )

        columns.sort(key=lambda column: column["name"])
        return {"table": hierarchy[0], "hierarchy": hierarchy, "columns": columns}

    def list_tables(
        self, *, contains: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """List tables whose name or label contains ``contains``."""
        # '^' and '=' are stripped rather than escaped: encoded queries have no
        # escape syntax, so a search term containing a separator would append
        # conditions of the caller's choosing to this query.
        safe = ""
        if contains:
            safe = contains.replace("^", " ").replace("=", " ").strip()

        # ServiceNow evaluates 'A^B^ORC' as '(A AND B) OR C', so an extra
        # AND-condition in front of this OR pair would not constrain the
        # right-hand side at all. Keeping the query to a single OR group is
        # simpler than getting the precedence right.
        if safe:
            query = f"nameLIKE{safe}^ORlabelLIKE{safe}^ORDERBYname"
        else:
            query = "ORDERBYname"

        rows = self.fetch_records(
            "sys_db_object",
            query=query,
            fields=["name", "label", "super_class"],
            limit=limit,
        )
        return [
            {"name": _plain(row.get("name")), "label": _plain(row.get("label"))}
            for row in rows
        ]

    def whoami(self) -> dict[str, Any]:
        """Report the account this server is authenticating as.

        Matches ``sys_user`` on the configured username. If the instance maps
        logins differently the lookup can come back empty; that is reported
        honestly rather than papered over, because a wrong answer here sends
        the caller off debugging the wrong permission.
        """
        rows = self.fetch_page(
            "sys_user",
            limit=1,
            query=f"user_name={self.credentials.user}",
            fields=["user_name", "name", "email", "active", "sys_id", "locked_out"],
        )
        if not rows:
            return {
                "authenticated": True,
                "user_name": self.credentials.user,
                "profile_found": False,
                "note": (
                    "Authentication succeeded, but no sys_user row has "
                    f"user_name={self.credentials.user!r}. The account may sign "
                    "in under a different user_name, or the integration user "
                    "may not be able to read sys_user."
                ),
            }
        row = rows[0]
        return {
            "authenticated": True,
            "profile_found": True,
            "user_name": _plain(row.get("user_name")),
            "name": _plain(row.get("name")),
            "email": _plain(row.get("email")),
            "active": _truthy(row.get("active")),
            "locked_out": _truthy(row.get("locked_out")),
            "sys_id": _plain(row.get("sys_id")),
        }


def _plain(value: Any) -> str:
    """Reduce a possibly-reference field value to a plain string."""
    if isinstance(value, dict):
        for key in ("display_value", "value"):
            inner = value.get(key)
            if isinstance(inner, str) and inner.strip():
                return inner
        return ""
    return "" if value is None else str(value)


def _truthy(value: Any) -> bool:
    """Interpret a ServiceNow boolean, which arrives as the string 'true'."""
    return _plain(value).strip().lower() in ("true", "1")


__all__ = [
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_PAGE_SIZE",
    "DEFAULT_TIMEOUT",
    "DISPLAY_VALUE_CHOICES",
    "MAX_HIERARCHY_DEPTH",
    "STATS_PATH",
    "TABLE_PATH",
    "TableClient",
    "build_query",
    "build_url",
]

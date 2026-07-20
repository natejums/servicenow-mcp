"""The tools this server exposes, and how their results are rendered.

Two ideas run through the whole module.

**Tool descriptions are the interface.** A model chooses a tool and fills its
arguments from the description alone. A vague one produces plausible-looking
calls that fail on the instance, so the descriptions below say what the
argument *is*, give a worked example, and name the tool to call when the caller
does not know a table or field name yet.

**A result must never be silently partial.** Every cap this server applies -
record limits, byte budgets, field truncation, masked values - is reported in
the result text. A tool that quietly returns 100 of 4,000 matching records
teaches the model that it has seen everything, and the model will say so.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .client import DISPLAY_VALUE_CHOICES, TableClient
from .errors import ConfigError, PolicyError, ServiceNowError
from .policy import Policy
from .query import SYNTAX_REFERENCE, lint_query
from .safety import envelope, prepare_records, summarize_flags

#: Hard ceiling on ``fields``. A model that asks for two hundred columns has
#: usually pasted a schema listing rather than chosen anything.
MAX_FIELDS = 100


@dataclass
class Context:
    """Everything a handler needs: the instance client and the local policy."""

    client: TableClient
    policy: Policy


@dataclass(frozen=True)
class Tool:
    """One MCP tool: its schema, and the callable that runs it."""

    name: str
    title: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[Context, Mapping[str, Any]], str]

    def spec(self) -> dict[str, Any]:
        """The ``tools/list`` entry for this tool.

        The ``readOnlyHint`` annotation is not decorative. It tells a client it
        may run this tool without a confirmation prompt, and it is true here
        for every tool because the transport has no write path at all.
        """
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "title": self.title,
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": True,
            },
        }


# -- argument coercion -----------------------------------------------------
#
# Arguments arrive from a language model, so they are checked rather than
# trusted. Every failure names the argument, says what was wrong, and shows the
# accepted form, because that message is the only thing the model gets to learn
# from before it retries.


def _string(args: Mapping[str, Any], name: str, *, required: bool = False) -> str:
    value = args.get(name)
    if value is None or value == "":
        if required:
            raise ConfigError(f"{name!r} is required")
        return ""
    if not isinstance(value, str):
        raise ConfigError(
            f"{name!r} must be a string, got {type(value).__name__} ({value!r})"
        )
    return value.strip()


def _integer(args: Mapping[str, Any], name: str, default: int | None) -> int | None:
    value = args.get(name)
    if value is None:
        return default
    if isinstance(value, bool):  # bool is an int subclass; almost never meant
        raise ConfigError(f"{name!r} must be a number, got a boolean")
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            raise ConfigError(f"{name!r} must be a whole number, got {value!r}") from None
    if isinstance(value, float):
        if value != int(value):
            raise ConfigError(f"{name!r} must be a whole number, got {value!r}")
        value = int(value)
    if not isinstance(value, int):
        raise ConfigError(f"{name!r} must be a whole number, got {type(value).__name__}")
    return value


def _boolean(args: Mapping[str, Any], name: str, default: bool = False) -> bool:
    value = args.get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    raise ConfigError(f"{name!r} must be true or false, got {value!r}")


def _string_list(args: Mapping[str, Any], name: str) -> list[str]:
    """Accept either a JSON array or the comma-separated string models often send."""
    value = args.get(name)
    if value is None or value == "":
        return []
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple)):
        items = []
        for item in value:
            if not isinstance(item, str):
                raise ConfigError(
                    f"{name!r} must contain only strings, found "
                    f"{type(item).__name__} ({item!r})"
                )
            items.append(item.strip())
    else:
        raise ConfigError(
            f"{name!r} must be an array of strings or a comma-separated string, "
            f"got {type(value).__name__}"
        )

    cleaned = [item for item in items if item]
    if len(cleaned) > MAX_FIELDS:
        raise PolicyError(
            f"{name!r} lists {len(cleaned)} entries; the maximum is {MAX_FIELDS}"
        )
    return cleaned


def _unknown_arguments(args: Mapping[str, Any], schema: Mapping[str, Any]) -> list[str]:
    """Report arguments the schema does not define.

    Reported as a note rather than an error. An unexpected argument is usually
    a model reaching for a feature that does not exist, and answering the part
    of the question that *was* expressible beats refusing outright - as long as
    the result says plainly that the extra argument was ignored.
    """
    known = set(schema.get("properties", {}))
    return sorted(set(args) - known)


# -- rendering -------------------------------------------------------------


def _render(
    *,
    header: str,
    notes: Sequence[str],
    warning: str | None,
    payload: Any,
    source: str,
    policy: Policy,
) -> str:
    """Assemble a tool result: header, notes, then the framed data block.

    The data is dropped record by record until the whole thing fits the byte
    budget, so the header and any warnings always survive. Losing the note that
    says "this was truncated" in order to fit more of the truncated data would
    be exactly the wrong trade.
    """
    lines = [header]
    if warning:
        lines.append("")
        lines.append(warning)

    records = payload if isinstance(payload, list) else None
    dropped = 0

    while True:
        body = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        note_lines = list(notes)
        if dropped:
            note_lines.append(
                f"{dropped} record(s) omitted to stay within this server's "
                f"{policy.max_response_chars}-character response budget. Narrow "
                "the query or ask for fewer 'fields' to see them."
            )
        rendered = "\n".join(
            lines + ([""] + [f"- {n}" for n in note_lines] if note_lines else [])
        )
        rendered = f"{rendered}\n\n{envelope(body, source=source)}"

        if len(rendered) <= policy.max_response_chars:
            return rendered
        if not records or len(records) <= 1:
            # Nothing left to drop; truncate the body itself rather than
            # returning something the client will reject for size.
            keep = max(policy.max_response_chars - len(rendered) + len(body), 500)
            body = body[:keep] + "\n… [response truncated at the byte budget]"
            return "\n".join(lines) + "\n\n" + envelope(body, source=source)

        # Drop ~10% at a time; this converges in a few passes without
        # re-rendering once per record.
        step = max(1, len(records) // 10)
        del records[-step:]
        dropped += step
        payload = records


# -- handlers --------------------------------------------------------------


def _query_table(context: Context, args: Mapping[str, Any]) -> str:
    policy = context.policy
    table = policy.check_table(_string(args, "table", required=True))
    query = _string(args, "query")
    fields = _string_list(args, "fields")
    offset = _integer(args, "offset", 0) or 0
    display_value = _string(args, "display_value") or "true"
    include_total = _boolean(args, "include_total", False)

    if display_value not in DISPLAY_VALUE_CHOICES:
        raise ConfigError(
            f"'display_value' must be one of {', '.join(DISPLAY_VALUE_CHOICES)}, "
            f"got {display_value!r}"
        )
    if offset < 0:
        raise ConfigError(f"'offset' must not be negative, got {offset}")

    limit, clamp_note = policy.clamp_records(_integer(args, "limit", None))

    lint = lint_query(query, allow_javascript=policy.allow_javascript)
    lint.raise_if_invalid()

    records = context.client.fetch_records(
        table,
        query=query or None,
        fields=fields or None,
        display_value=display_value,
        limit=limit,
        offset=offset,
    )

    notes: list[str] = []
    if clamp_note:
        notes.append(clamp_note)
    notes.extend(lint.warnings)

    total: int | None = None
    if include_total:
        total = context.client.count(table, query=query or None)

    prepared = prepare_records(records, policy)
    if prepared.masked_fields:
        notes.append(
            "masked by policy: " + ", ".join(sorted(prepared.masked_fields))
        )
    if prepared.truncated_fields:
        notes.append(
            "field values shortened to "
            f"{policy.max_field_chars} characters: "
            + ", ".join(sorted(prepared.truncated_fields))
        )
    if prepared.neutralized:
        notes.append(
            "a record contained text imitating this server's data delimiter; "
            "it was defanged"
        )

    header = f"{len(prepared.records)} record(s) from {table!r} on {context.client.credentials.host}"
    if total is not None:
        header += f" — {total} match the query in total"
        if total > offset + len(prepared.records):
            notes.append(
                f"showing records {offset + 1}-{offset + len(prepared.records)} of "
                f"{total}. Pass offset={offset + len(prepared.records)} for the next page."
            )
    elif len(prepared.records) == limit:
        notes.append(
            f"exactly {limit} records came back, which is the limit in force - "
            "there are probably more. Pass include_total=true for the real "
            f"count, or offset={offset + limit} for the next page."
        )
    if not prepared.records:
        notes.append(
            "no records matched. If that is surprising, check the field names "
            "with servicenow_describe_table - a query naming a field that does "
            "not exist returns an empty set rather than an error."
        )

    return _render(
        header=header,
        notes=notes,
        warning=summarize_flags(prepared.flags),
        payload=prepared.records,
        source=f"the {table!r} table",
        policy=policy,
    )


def _get_record(context: Context, args: Mapping[str, Any]) -> str:
    policy = context.policy
    table = policy.check_table(_string(args, "table", required=True))
    sys_id = _string(args, "sys_id", required=True)
    fields = _string_list(args, "fields")
    display_value = _string(args, "display_value") or "true"

    record = context.client.fetch_by_sys_id(
        table, sys_id, fields=fields or None, display_value=display_value
    )
    if record is None:
        return (
            f"No record with sys_id {sys_id!r} exists in {table!r} on "
            f"{context.client.credentials.host}. The sys_id may belong to a "
            "different table, or the record may be outside what this account "
            "is allowed to read - ServiceNow returns an empty result for both."
        )

    prepared = prepare_records([record], policy)
    notes = []
    if prepared.masked_fields:
        notes.append("masked by policy: " + ", ".join(sorted(prepared.masked_fields)))
    if prepared.truncated_fields:
        notes.append(
            "field values shortened: " + ", ".join(sorted(prepared.truncated_fields))
        )

    return _render(
        header=f"Record {sys_id} from {table!r}",
        notes=notes,
        warning=summarize_flags(prepared.flags),
        payload=prepared.records[0],
        source=f"the {table!r} table",
        policy=policy,
    )


def _count_records(context: Context, args: Mapping[str, Any]) -> str:
    policy = context.policy
    table = policy.check_table(_string(args, "table", required=True))
    query = _string(args, "query")

    lint = lint_query(query, allow_javascript=policy.allow_javascript)
    lint.raise_if_invalid()

    total = context.client.count(table, query=query or None)
    described = f"matching {query!r}" if query else "in total"
    lines = [f"{total} record(s) in {table!r} {described}."]
    if lint.warnings:
        lines.append("")
        lines.extend(f"- {warning}" for warning in lint.warnings)
    if total == 0:
        lines.append("")
        lines.append(
            "- A count of zero can also mean the query names a field that does "
            "not exist; ServiceNow does not distinguish the two. "
            "servicenow_describe_table confirms field names."
        )
    return "\n".join(lines)


def _describe_table(context: Context, args: Mapping[str, Any]) -> str:
    policy = context.policy
    table = policy.check_table(_string(args, "table", required=True))
    schema = context.client.describe_table(table)

    columns = schema["columns"]
    if not columns:
        return (
            f"No column definitions came back for {table!r}. The table may not "
            "exist, or this account may not be able to read sys_dictionary. "
            "servicenow_list_tables can confirm the system name."
        )

    hierarchy = " -> ".join(schema["hierarchy"])
    header = (
        f"{len(columns)} column(s) on {table!r}. "
        f"Class hierarchy: {hierarchy}. Columns inherited from a parent are "
        "marked with the table that declares them."
    )
    # Schema is authored by administrators, not by ticket submitters, so the
    # injection scan is skipped; a column label is not an attack surface worth
    # the false positives.
    prepared = prepare_records(columns, policy, scan=False)
    return _render(
        header=header,
        notes=[],
        warning=None,
        payload=prepared.records,
        source=f"the data dictionary for {table!r}",
        policy=policy,
    )


def _list_tables(context: Context, args: Mapping[str, Any]) -> str:
    policy = context.policy
    contains = _string(args, "contains")
    limit, clamp_note = policy.clamp_records(_integer(args, "limit", 50))

    tables = context.client.list_tables(contains=contains or None, limit=limit)
    visible = [table for table in tables if policy.table_allowed(table["name"])]
    hidden = len(tables) - len(visible)

    notes = []
    if clamp_note:
        notes.append(clamp_note)
    if hidden:
        notes.append(f"{hidden} table(s) hidden by this server's access policy")
    if len(tables) == limit:
        notes.append(
            f"the listing stopped at the limit of {limit}; narrow 'contains' to "
            "see more specific matches"
        )

    described = f"matching {contains!r}" if contains else "on the instance"
    return _render(
        header=f"{len(visible)} readable table(s) {described}",
        notes=notes,
        warning=None,
        payload=visible,
        source="the table dictionary",
        policy=policy,
    )


def _query_syntax(context: Context, args: Mapping[str, Any]) -> str:
    """Return the encoded-query reference. Deliberately makes no network call."""
    return SYNTAX_REFERENCE


def _check_connection(context: Context, args: Mapping[str, Any]) -> str:
    identity = context.client.whoami()
    report = {
        "instance": context.client.credentials.host,
        "identity": identity,
        "policy": context.policy.describe(),
    }
    return (
        "Connection check for "
        f"{context.client.credentials.host}.\n\n"
        + json.dumps(report, indent=2, default=str)
        + "\n\nThis server issues GET requests only. It cannot create, update "
        "or delete anything on the instance, whatever it is asked to do."
    )


# -- registry --------------------------------------------------------------

_TABLE_ARG = {
    "type": "string",
    "description": (
        "System name of the table, not its UI label: 'sys_user' rather than "
        "'User', 'incident' rather than 'Incidents'. Use servicenow_list_tables "
        "to find it."
    ),
}

_QUERY_ARG = {
    "type": "string",
    "description": (
        "A ServiceNow encoded query. This is NOT SQL: conditions are joined by "
        "'^' for AND and '^OR' for OR, with no spaces around operators, and "
        "there is no WHERE or SELECT. Example: "
        "'active=true^priority=1^ORDERBYDESCsys_created_on'. Call "
        "servicenow_query_syntax for the full operator list. Omit to match "
        "every record. A query that names a field which does not exist returns "
        "zero records rather than an error, so verify field names with "
        "servicenow_describe_table when a result is unexpectedly empty."
    ),
}

_FIELDS_ARG = {
    "type": "array",
    "items": {"type": "string"},
    "description": (
        "Columns to return. Naming the few you need is markedly cheaper than "
        "the default of every column, and keeps results readable. Omit for all "
        "columns."
    ),
}

_DISPLAY_VALUE_ARG = {
    "type": "string",
    "enum": list(DISPLAY_VALUE_CHOICES),
    "description": (
        "'true' (the default here) resolves references to human-readable names, "
        "so assigned_to reads 'Alice Smith'. 'false' returns raw sys_ids, which "
        "you want when feeding a value into another query. 'all' returns both."
    ),
}

TOOLS: tuple[Tool, ...] = (
    Tool(
        name="servicenow_query_table",
        title="Query a ServiceNow table",
        description=(
            "Read records from any ServiceNow table using an encoded query. "
            "This is the main tool for answering questions about incidents, "
            "changes, users, CIs or anything else stored on the instance. "
            "Read-only. Results are capped by the server's policy and every "
            "cap applied is reported in the result."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "table": _TABLE_ARG,
                "query": _QUERY_ARG,
                "fields": _FIELDS_ARG,
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        "Maximum records to return. Clamped to the server's "
                        "configured ceiling, and the clamp is reported."
                    ),
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Records to skip; use with 'limit' to page.",
                },
                "display_value": _DISPLAY_VALUE_ARG,
                "include_total": {
                    "type": "boolean",
                    "description": (
                        "Also report how many records match in total, at the "
                        "cost of one extra request. Worth it whenever you need "
                        "to know if you are seeing everything."
                    ),
                },
            },
            "required": ["table"],
            "additionalProperties": False,
        },
        handler=_query_table,
    ),
    Tool(
        name="servicenow_get_record",
        title="Get one record by sys_id",
        description=(
            "Fetch a single record by its 32-character sys_id. Use this after "
            "a query has given you an id, or when the user supplies one. "
            "Returns a clear 'no such record' message rather than an error if "
            "nothing matches."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "table": _TABLE_ARG,
                "sys_id": {
                    "type": "string",
                    "description": "The record's 32-character hexadecimal sys_id.",
                },
                "fields": _FIELDS_ARG,
                "display_value": _DISPLAY_VALUE_ARG,
            },
            "required": ["table", "sys_id"],
            "additionalProperties": False,
        },
        handler=_get_record,
    ),
    Tool(
        name="servicenow_count_records",
        title="Count matching records",
        description=(
            "Count records matching a query without transferring any of them. "
            "One request, a few bytes, and no context cost regardless of the "
            "number. Prefer this over querying with a large limit whenever the "
            "question is 'how many'."
        ),
        input_schema={
            "type": "object",
            "properties": {"table": _TABLE_ARG, "query": _QUERY_ARG},
            "required": ["table"],
            "additionalProperties": False,
        },
        handler=_count_records,
    ),
    Tool(
        name="servicenow_describe_table",
        title="Describe a table's columns",
        description=(
            "List a table's columns with their types, labels and reference "
            "targets, including columns inherited from parent tables - most of "
            "an incident's fields are declared on 'task', and a listing that "
            "omitted them would be misleading. Call this before writing a query "
            "against an unfamiliar table, or when a query returns unexpectedly "
            "little."
        ),
        input_schema={
            "type": "object",
            "properties": {"table": _TABLE_ARG},
            "required": ["table"],
            "additionalProperties": False,
        },
        handler=_describe_table,
    ),
    Tool(
        name="servicenow_list_tables",
        title="Find tables by name",
        description=(
            "Search the instance's tables by system name or label. Use it to "
            "turn a user's words - 'the change requests', 'our CMDB servers' - "
            "into the system name the other tools need. Tables blocked by this "
            "server's policy are omitted, and the count of omissions reported."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "contains": {
                    "type": "string",
                    "description": (
                        "Substring to match against the name or label. Omit to "
                        "list tables alphabetically."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Maximum tables to return.",
                },
            },
            "additionalProperties": False,
        },
        handler=_list_tables,
    ),
    Tool(
        name="servicenow_query_syntax",
        title="Encoded query syntax reference",
        description=(
            "The full ServiceNow encoded-query operator reference, with worked "
            "examples. Makes no network call. Read this before guessing at "
            "query syntax - encoded queries look enough like SQL to invite the "
            "wrong habits, and a malformed query returns an empty result set "
            "rather than an error, which is easy to misread as 'no matches'."
        ),
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        handler=_query_syntax,
    ),
    Tool(
        name="servicenow_check_connection",
        title="Check the connection and policy",
        description=(
            "Verify that credentials work, report which account the server "
            "authenticates as, and show the limits currently in force. Start "
            "here when another tool fails with a permission error, to tell "
            "'wrong credentials' apart from 'right credentials, missing role'."
        ),
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        handler=_check_connection,
    ),
)

TOOLS_BY_NAME: dict[str, Tool] = {tool.name: tool for tool in TOOLS}


def call_tool(context: Context, name: str, arguments: Mapping[str, Any]) -> str:
    """Run one tool, returning its result text.

    Raises:
        KeyError: if ``name`` is not a known tool.
        ServiceNowError: for any expected failure; the caller renders it as an
            MCP error result rather than a protocol error.
    """
    tool = TOOLS_BY_NAME[name]
    args = dict(arguments or {})

    ignored = _unknown_arguments(args, tool.input_schema)
    result = tool.handler(context, args)
    if ignored:
        result += (
            "\n\nNote: this tool has no "
            + ", ".join(repr(name) for name in ignored)
            + " argument; it was ignored. Accepted arguments are: "
            + ", ".join(sorted(tool.input_schema.get("properties", {})))
            + "."
        )
    return result


__all__ = [
    "MAX_FIELDS",
    "TOOLS",
    "TOOLS_BY_NAME",
    "Context",
    "Tool",
    "call_tool",
]

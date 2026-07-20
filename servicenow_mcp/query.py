"""A local linter for ServiceNow encoded queries.

ServiceNow answers a malformed ``sysparm_query`` with ``{"result": []}`` and
HTTP 200. There is no error, no warning, and no hint that anything went wrong -
a typo is indistinguishable from a table that genuinely has no matching rows.

For a human running a CLI that is merely annoying; they know what they meant
and will look again. For a language model it is a trap. The model asks "are
there any P1 incidents open", writes ``priority = 1 AND active = true`` out of
SQL habit, receives an empty list, and reports with complete confidence that
there are none. The failure is silent, confident and wrong, which is the worst
combination available.

So the query is parsed here, before it is sent. The posture throughout is that
a false rejection is worse than a false pass: a query this module cannot make
sense of is forwarded with a warning attached, and only constructs that are
*definitely* wrong - SQL keywords, C-style boolean operators, a condition with
no operator at all - are refused outright.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .errors import QueryError

#: Operators that take a value on the right-hand side, longest first so that
#: ``NOTLIKE`` is matched before ``LIKE`` and ``>=`` before ``>``.
VALUE_OPERATORS = (
    "STARTSWITH",
    "ENDSWITH",
    "NOTLIKE",
    "NOT IN",
    "INSTANCEOF",
    "NSAMEAS",
    "SAMEAS",
    "BETWEEN",
    "DYNAMIC",
    "LIKE",
    "IN",
    ">=",
    "<=",
    "!=",
    "=",
    ">",
    "<",
)

#: Operators that stand alone - the condition ends after the operator.
BARE_OPERATORS = (
    "ISNOTEMPTY",
    "ISEMPTY",
    "ANYTHING",
    "EMPTYSTRING",
    "VALCHANGES",
)

#: Sort directives, which attach directly to a field name with no separator:
#: ``ORDERBYDESCsys_created_on``.
ORDER_PREFIXES = ("ORDERBYDESC", "ORDERBY")

#: A field reference, including dot-walked paths like ``assigned_to.manager``.
_FIELD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)*$")

# Values are free text, so a naive search for SQL keywords misfires on real
# queries: 'short_descriptionLIKEnetwork or wifi' contains the word "or" and is
# perfectly valid. Every pattern below is therefore anchored to something a
# value cannot plausibly contain - a following condition, or the very start of
# the query - so that the keyword has to be doing structural work to be flagged.
_CONDITION_AHEAD = r"[A-Za-z][A-Za-z0-9_.]*\s*(?:!=|>=|<=|=|>|<|LIKE\b|IN\b|IS\b)"

#: SQL constructs that mean the caller reached for the wrong language. Each
#: maps to the encoded-query spelling that was actually wanted.
_SQL_MISTAKES = (
    (
        re.compile(rf"(?i)\bAND\s+(?={_CONDITION_AHEAD})"),
        "SQL 'AND'",
        "join conditions with '^'",
    ),
    (
        re.compile(rf"(?i)\bOR\s+(?={_CONDITION_AHEAD})"),
        "SQL 'OR'",
        "join conditions with '^OR'",
    ),
    (
        re.compile(r"(?i)^\s*SELECT\b"),
        "SQL 'SELECT'",
        "name the columns in the 'fields' argument instead",
    ),
    (
        re.compile(r"(?i)^\s*WHERE\b"),
        "SQL 'WHERE'",
        "drop it; a query is just the conditions",
    ),
    (
        re.compile(r"(?i)\bORDER\s+BY\s+(?=[A-Za-z])"),
        "SQL 'ORDER BY'",
        "use '^ORDERBYfield' or '^ORDERBYDESCfield'",
    ),
    (
        re.compile(r"(?i)\bIS\s+NOT\s+NULL\b"),
        "SQL 'IS NOT NULL'",
        "use 'fieldISNOTEMPTY'",
    ),
    (re.compile(r"(?i)\bIS\s+NULL\b"), "SQL 'IS NULL'", "use 'fieldISEMPTY'"),
)

_BOOLEAN_OPERATOR_RE = re.compile(r"&&|\|\|")


@dataclass(frozen=True)
class LintResult:
    """The verdict on one encoded query.

    Attributes:
        query: The query as supplied.
        errors: Problems that make the query certainly wrong. Non-empty means
            the query is not sent.
        warnings: Constructs that are suspicious but legal, or that this linter
            does not recognise. The query is still sent; these ride along in
            the tool result so the caller can see them.
        conditions: The query split on its boolean joiners, for display.
    """

    query: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when nothing blocking was found."""
        return not self.errors

    def raise_if_invalid(self) -> None:
        """Raise :class:`QueryError` listing every problem found.

        Raises:
            QueryError: if :attr:`errors` is non-empty.
        """
        if self.ok:
            return
        lines = [f"invalid encoded query: {self.query!r}"]
        lines.extend(f"  - {message}" for message in self.errors)
        lines.append(
            "Encoded query syntax: conditions joined by '^' (AND) or '^OR' "
            "(OR), each written as field + operator + value with no spaces "
            "around the operator, for example "
            "'active=true^priority=1^ORDERBYDESCsys_created_on'."
        )
        raise QueryError("\n".join(lines))


def split_conditions(query: str) -> list[str]:
    """Split an encoded query on its boolean joiners.

    ``^OR`` and ``^NQ`` are joiners in their own right, so the split keeps them
    out of the condition text:

    >>> split_conditions("active=true^ORpriority=1")
    ['active=true', 'priority=1']
    >>> split_conditions("a=1^NQb=2")
    ['a=1', 'b=2']

    The ``OR`` joiner needs a lookahead to survive contact with ``ORDERBY``,
    which begins with the same two letters. Without it the sort directive is
    eaten by the separator and the remainder parses as gibberish:

    >>> split_conditions("active=true^ORDERBYDESCsys_created_on")
    ['active=true', 'ORDERBYDESCsys_created_on']
    """
    if not query:
        return []
    parts = re.split(r"\^(?:OR(?!DERBY)|NQ)?", query)
    return [part for part in (p.strip() for p in parts) if part]


def _looks_like_order_directive(condition: str) -> bool:
    return condition.upper().startswith(ORDER_PREFIXES)


def _check_order_directive(condition: str) -> list[str]:
    """Validate an ``ORDERBY`` / ``ORDERBYDESC`` directive."""
    for prefix in ORDER_PREFIXES:
        if condition.startswith(prefix):
            rest = condition[len(prefix) :]
            if not rest:
                return [
                    f"'{condition}' names no field; write "
                    f"'{prefix}sys_created_on' with the field appended directly"
                ]
            if not _FIELD_RE.match(rest):
                return [
                    f"'{condition}' does not look like a field name after "
                    f"'{prefix}' (got {rest!r})"
                ]
            return []
    # Reached only when the directive is not uppercase; ORDERBY is a literal,
    # so report the one prefix that was actually used rather than both.
    upper = condition.upper()
    for prefix in ORDER_PREFIXES:
        if upper.startswith(prefix):
            return [
                f"'{condition}' must be uppercase: write "
                f"'{prefix}{condition[len(prefix):]}'"
            ]
    return []  # pragma: no cover - guarded by _looks_like_order_directive


def _split_operator(condition: str, *, fold_case: bool = False) -> tuple[str, str, str] | None:
    """Split a condition into ``(field, operator, value)``.

    Matching is case-sensitive by default, and that is load-bearing rather than
    incidental. Word operators are substrings that occur naturally in ordinary
    field names: ``sys_domain`` contains ``IN``, ``sys_class_name`` contains
    ``IN`` too. Searching case-insensitively and taking the leftmost hit splits
    ``sys_domain=global`` into field ``sys_doma`` and operator ``IN``, which is
    both wrong and confusing. ServiceNow spells operators in uppercase and
    field names in lowercase, so honouring case resolves the ambiguity exactly.

    Where two operators genuinely overlap the leftmost wins, which is what
    makes ``numberSTARTSWITHINC`` split on ``STARTSWITH`` rather than on the
    ``IN`` inside its own value.

    Args:
        fold_case: Match case-insensitively. Used only for the second pass that
            produces a "write it in uppercase" hint; never for real parsing.

    Bare operators yield an empty value. Returns ``None`` when no operator can
    be located, which the caller reports as an error.
    """
    haystack = condition.upper() if fold_case else condition

    # Bare operators are checked first: 'activeISEMPTY' contains no '=' and
    # would otherwise fall through as operator-less.
    for operator in BARE_OPERATORS:
        index = haystack.find(operator)
        if index > 0 and index + len(operator) == len(condition):
            return condition[:index], operator, ""

    best: tuple[int, str] | None = None
    for operator in VALUE_OPERATORS:
        index = haystack.find(operator)
        if index <= 0:
            continue
        # Prefer the leftmost operator; among operators starting at the same
        # position, VALUE_OPERATORS order (longest first) already wins.
        if best is None or index < best[0]:
            best = (index, operator)
    if best is None:
        return None
    index, operator = best
    return condition[:index], operator, condition[index + len(operator) :]


def _check_condition(condition: str, *, allow_javascript: bool) -> tuple[list[str], list[str]]:
    """Validate one condition, returning ``(errors, warnings)``."""
    errors: list[str] = []
    warnings: list[str] = []

    if _looks_like_order_directive(condition):
        return _check_order_directive(condition), warnings

    split = _split_operator(condition)
    if split is None:
        # A second, case-folded pass turns the useless "no operator here" into
        # the specific correction, since writing 'like' for 'LIKE' is a far
        # more common mistake than inventing an operator outright.
        folded = _split_operator(condition, fold_case=True)
        if folded is not None:
            _, operator, _ = folded
            errors.append(
                f"'{condition}' spells its operator in lowercase. ServiceNow "
                f"operators are uppercase: write '{operator}'."
            )
        else:
            errors.append(
                f"'{condition}' has no recognised operator. Expected something "
                "like 'field=value', 'fieldLIKEtext' or 'fieldISEMPTY'."
            )
        return errors, warnings

    name, operator, value = split
    name = name.strip()

    if not name:
        errors.append(f"'{condition}' has no field name before '{operator}'")
    elif not _FIELD_RE.match(name):
        if name != name.strip():
            warnings.append(
                f"field name {name!r} has surrounding whitespace; ServiceNow "
                "does not trim it, so this condition may never match"
            )
        else:
            warnings.append(
                f"{name!r} does not look like a ServiceNow field name. Field "
                "names are lowercase with underscores ('assigned_to'), not "
                "labels ('Assigned to'). Dot-walking is allowed."
            )

    if operator == "=" and value.startswith("="):
        # '_split_operator' stops at the first '=', so 'priority==1' arrives
        # here as operator '=' with a value of '=1'. Checking it on the parsed
        # condition rather than the raw text avoids flagging a literal '=='
        # that happens to sit inside a value.
        errors.append(
            f"'{condition}' uses '==' - encoded-query equality is a single '='"
        )

    if operator in VALUE_OPERATORS and not value:
        # 'field=' is how you match an empty string, so this is legal but is
        # far more often a truncated query than a deliberate one.
        warnings.append(
            f"'{condition}' has an empty value. If you meant 'is empty', "
            f"'{name}ISEMPTY' says so unambiguously."
        )

    if value.strip().lower().startswith("javascript:"):
        if allow_javascript:
            warnings.append(
                f"'{condition}' uses a javascript: expression, which the "
                "instance evaluates server-side."
            )
        else:
            errors.append(
                f"'{condition}' uses a javascript: expression. These are "
                "evaluated server-side by the instance and are disabled by "
                "default; set SN_MCP_ALLOW_JAVASCRIPT=1 to permit them."
            )

    return errors, warnings


def lint_query(query: str | None, *, allow_javascript: bool = False) -> LintResult:
    """Check an encoded query for constructs that cannot mean what was intended.

    An empty query is valid - it matches every record - and lints clean:

    >>> lint_query("").ok
    True
    >>> lint_query("active=true^priority=1").ok
    True

    SQL habits are caught with a specific correction rather than a generic
    parse failure:

    >>> result = lint_query("priority = 1 AND active = true")
    >>> result.ok
    False
    >>> any("join conditions with '^'" in e for e in result.errors)
    True
    """
    text = (query or "").strip()
    if not text:
        return LintResult(query="")

    errors: list[str] = []
    warnings: list[str] = []

    for pattern, label, fix in _SQL_MISTAKES:
        if pattern.search(text):
            errors.append(f"{label} is not encoded-query syntax - {fix}")

    if _BOOLEAN_OPERATOR_RE.search(text):
        errors.append(
            "'&&' and '||' are not encoded-query syntax - use '^' for AND and "
            "'^OR' for OR"
        )

    if text.startswith("^"):
        warnings.append("query starts with '^', which leaves an empty leading condition")
    if text.endswith("^"):
        warnings.append("query ends with '^', which leaves an empty trailing condition")

    conditions = split_conditions(text)
    if not conditions and not errors:
        errors.append("query contains no conditions")

    # Once a SQL keyword has been found, every condition below it will also
    # fail to parse; reporting each one buries the single useful message.
    if not errors:
        for condition in conditions:
            condition_errors, condition_warnings = _check_condition(
                condition, allow_javascript=allow_javascript
            )
            errors.extend(condition_errors)
            warnings.extend(condition_warnings)

    return LintResult(
        query=text, errors=errors, warnings=warnings, conditions=conditions
    )


#: Reference text for the ``servicenow_query_syntax`` tool. Kept here beside
#: the linter so the two cannot drift apart.
SYNTAX_REFERENCE = """\
ServiceNow encoded query syntax (the sysparm_query parameter).

A query is a list of conditions joined by separators. There is no SELECT, no
WHERE, and no whitespace around operators.

Joining conditions
  ^          AND          active=true^priority=1
  ^OR        OR           priority=1^ORpriority=2
  ^NQ        new query    active=true^NQstate=6
             (an independent OR'd group)

Comparison
  =          equals               state=6
  !=         not equals           state!=6
  >  <  >=  <=                    priority<=2
  IN         any of               state IN 1,2,3  ->  stateIN1,2,3
  NOT IN     none of              stateNOT IN1,2
  BETWEEN    inclusive range      priorityBETWEEN1@3

Text
  LIKE       contains             short_descriptionLIKEoutage
  NOTLIKE    does not contain     short_descriptionNOTLIKEtest
  STARTSWITH                      numberSTARTSWITHINC
  ENDSWITH                        numberENDSWITH0012

Emptiness (these take no value)
  ISEMPTY            assigned_toISEMPTY
  ISNOTEMPTY         assigned_toISNOTEMPTY

Sorting (the field is appended directly, with no operator)
  ORDERBYfield       ^ORDERBYnumber
  ORDERBYDESCfield   ^ORDERBYDESCsys_created_on

Dot-walking through reference fields
  assigned_to.name=Alice Smith
  cmdb_ci.support_group.name=Network

Field names are the system names, not the labels shown in the UI: 'assigned_to'
not 'Assigned to', 'short_description' not 'Short description', 'sys_created_on'
not 'Created'. Use servicenow_describe_table to look them up.

Worked examples
  Open P1 incidents, newest first
    active=true^priority=1^ORDERBYDESCsys_created_on
  Unassigned incidents in two states
    assigned_toISEMPTY^stateIN1,2
  Anything mentioning 'vpn' opened this month
    short_descriptionLIKEvpn^sys_created_on>=javascript:gs.beginningOfThisMonth()
    (the javascript: form is disabled unless SN_MCP_ALLOW_JAVASCRIPT=1)
"""


__all__ = [
    "BARE_OPERATORS",
    "ORDER_PREFIXES",
    "SYNTAX_REFERENCE",
    "VALUE_OPERATORS",
    "LintResult",
    "lint_query",
    "split_conditions",
]

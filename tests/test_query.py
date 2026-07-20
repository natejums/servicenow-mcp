"""The encoded-query linter: what it catches, and what it must not catch.

Half of these tests exist to stop the linter being too clever. A query it
wrongly rejects is worse than one it lets through, because the instance would
have answered the second correctly and refuses the first outright.
"""

from __future__ import annotations

import unittest

from servicenow_mcp.errors import QueryError
from servicenow_mcp.query import lint_query, split_conditions


class ValidQueryTests(unittest.TestCase):
    """Queries that must lint clean."""

    def assert_clean(self, query: str) -> None:
        result = lint_query(query)
        self.assertTrue(result.ok, f"{query!r} was rejected: {result.errors}")

    def test_empty_query_is_valid(self):
        # An absent sysparm_query matches every record; that is a real request.
        self.assertTrue(lint_query("").ok)
        self.assertTrue(lint_query(None).ok)

    def test_ordinary_queries(self):
        for query in (
            "active=true",
            "active=true^priority=1",
            "active=true^ORpriority=1",
            "a=1^NQb=2",
            "assigned_toISEMPTY",
            "assigned_toISNOTEMPTY^stateIN1,2",
            "stateNOT IN1,2",
            "priorityBETWEEN1@3",
            "short_descriptionLIKEvpn",
            "short_descriptionNOTLIKEtest",
            "numberSTARTSWITHINC",
            "numberENDSWITH0012",
            "cmdb_ci.support_group.name=Network",
            "sys_created_on>=2026-01-01",
        ):
            with self.subTest(query=query):
                self.assert_clean(query)

    def test_field_names_containing_operator_substrings(self):
        # 'sys_domain' ends in the letters IN, and 'sys_class_name' contains
        # them too. Matching operators case-insensitively and taking the
        # leftmost hit split these on the IN operator, yielding field
        # 'sys_doma' and a value of '=global'. Operators are uppercase and
        # field names are not, which is what resolves it.
        for query in (
            "sys_domain=global",
            "sys_class_name=cmdb_ci_server",
            "sys_domain_path=/",
            "business_service=abc",
        ):
            with self.subTest(query=query):
                self.assert_clean(query)

    def test_value_may_contain_operator_substrings(self):
        # STARTSWITH is found before the IN inside its own value 'INC'.
        result = lint_query("numberSTARTSWITHINC")
        self.assertTrue(result.ok)

    def test_english_and_or_in_a_value_is_not_sql(self):
        # The words appear in ordinary ticket text constantly. Flagging them
        # would reject valid queries, so the SQL patterns require a following
        # condition before they fire.
        for query in (
            "short_descriptionLIKEnetwork or wifi",
            "short_descriptionLIKEcheese and crackers",
            "descriptionLIKEuser cannot print or scan",
        ):
            with self.subTest(query=query):
                self.assert_clean(query)

    def test_order_directives(self):
        for query in (
            "active=true^ORDERBYnumber",
            "active=true^ORDERBYDESCsys_created_on",
            "ORDERBYDESCpriority",
        ):
            with self.subTest(query=query):
                self.assert_clean(query)


class SplitConditionTests(unittest.TestCase):
    def test_splits_on_each_joiner(self):
        self.assertEqual(split_conditions("a=1^b=2"), ["a=1", "b=2"])
        self.assertEqual(split_conditions("a=1^ORb=2"), ["a=1", "b=2"])
        self.assertEqual(split_conditions("a=1^NQb=2"), ["a=1", "b=2"])

    def test_orderby_is_not_eaten_by_the_or_joiner(self):
        # Regression: '^OR' matched the first three characters of
        # '^ORDERBYDESC...', leaving 'DERBYDESCsys_created_on' to be parsed as
        # a condition. The OR joiner needs a negative lookahead.
        self.assertEqual(
            split_conditions("active=true^ORDERBYDESCsys_created_on"),
            ["active=true", "ORDERBYDESCsys_created_on"],
        )
        self.assertEqual(
            split_conditions("a=1^ORDERBYnumber"), ["a=1", "ORDERBYnumber"]
        )


class SqlHabitTests(unittest.TestCase):
    """SQL constructs get a specific correction, not a generic parse failure."""

    def reasons(self, query: str) -> str:
        result = lint_query(query)
        self.assertFalse(result.ok, f"{query!r} was accepted")
        return " ".join(result.errors)

    def test_sql_and_is_rejected_with_the_fix(self):
        self.assertIn("join conditions with '^'", self.reasons("priority = 1 AND active = true"))

    def test_sql_or_is_rejected_with_the_fix(self):
        self.assertIn("'^OR'", self.reasons("priority = 1 OR priority = 2"))

    def test_select_and_where(self):
        self.assertIn("SELECT", self.reasons("SELECT number FROM incident"))
        self.assertIn("WHERE", self.reasons("WHERE active=true"))

    def test_is_null_maps_to_isempty(self):
        self.assertIn("ISEMPTY", self.reasons("assigned_to IS NULL"))
        self.assertIn("ISNOTEMPTY", self.reasons("assigned_to IS NOT NULL"))

    def test_order_by_with_a_space(self):
        self.assertIn("ORDERBY", self.reasons("active=true ORDER BY number"))

    def test_c_style_boolean_operators(self):
        self.assertIn("'^'", self.reasons("active=true&&priority=1"))
        self.assertIn("'^OR'", self.reasons("active=true||priority=1"))

    def test_double_equals(self):
        # Caught on the parsed condition rather than the raw text, so a literal
        # '==' inside a value does not trip it.
        self.assertIn("single '='", self.reasons("priority==1"))


class OperatorCaseTests(unittest.TestCase):
    def test_lowercase_operator_gets_a_targeted_hint(self):
        result = lint_query("short_descriptionlikevpn")
        self.assertFalse(result.ok)
        self.assertIn("uppercase", " ".join(result.errors))
        self.assertIn("LIKE", " ".join(result.errors))

    def test_lowercase_orderby_names_the_right_prefix(self):
        result = lint_query("active=true^orderbynumber")
        self.assertFalse(result.ok)
        # It must suggest ORDERBYnumber, not ORDERBYDESC-anything.
        self.assertIn("ORDERBYnumber", " ".join(result.errors))

    def test_condition_with_no_operator_at_all(self):
        result = lint_query("justsomewords")
        self.assertFalse(result.ok)
        self.assertIn("no recognised operator", " ".join(result.errors))


class JavascriptTests(unittest.TestCase):
    QUERY = "sys_created_on>=javascript:gs.beginningOfThisMonth()"

    def test_rejected_by_default(self):
        result = lint_query(self.QUERY)
        self.assertFalse(result.ok)
        self.assertIn("SN_MCP_ALLOW_JAVASCRIPT", " ".join(result.errors))

    def test_allowed_but_warned_when_enabled(self):
        result = lint_query(self.QUERY, allow_javascript=True)
        self.assertTrue(result.ok)
        self.assertIn("server-side", " ".join(result.warnings))


class WarningTests(unittest.TestCase):
    """Suspicious but legal constructs pass, carrying a note."""

    def test_empty_value_warns_but_passes(self):
        result = lint_query("assigned_to=")
        self.assertTrue(result.ok)
        self.assertIn("ISEMPTY", " ".join(result.warnings))

    def test_label_shaped_field_name_warns_but_passes(self):
        result = lint_query("Assigned to=Alice")
        self.assertTrue(result.ok)
        self.assertIn("field name", " ".join(result.warnings))

    def test_trailing_separator_warns(self):
        self.assertIn("trailing", " ".join(lint_query("active=true^").warnings))


class RaiseTests(unittest.TestCase):
    def test_raise_if_invalid_is_silent_when_clean(self):
        lint_query("active=true").raise_if_invalid()  # must not raise

    def test_raise_if_invalid_lists_every_problem(self):
        with self.assertRaises(QueryError) as caught:
            lint_query("priority = 1 AND active = true").raise_if_invalid()
        message = str(caught.exception)
        self.assertIn("invalid encoded query", message)
        self.assertIn("join conditions with '^'", message)
        # The message must teach the correct form, not just refuse.
        self.assertIn("active=true^priority=1", message)


if __name__ == "__main__":
    unittest.main()

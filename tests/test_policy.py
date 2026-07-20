"""The access policy: which tables, how much data, and which values are masked."""

from __future__ import annotations

import unittest

from servicenow_mcp.errors import ConfigError, PolicyError
from servicenow_mcp.policy import (
    DEFAULT_MAX_RECORDS,
    Policy,
    validate_table,
)


class TableNameTests(unittest.TestCase):
    def test_accepts_real_table_names(self):
        self.assertEqual(validate_table("incident"), "incident")
        self.assertEqual(validate_table("  sys_user "), "sys_user")
        self.assertEqual(validate_table("u_custom_table_2"), "u_custom_table_2")

    def test_rejects_anything_that_could_escape_the_api_path(self):
        for name in ("incident/../../admin", "incident?x=1", "a b", "", "   ", "in.cident"):
            with self.subTest(name=name):
                with self.assertRaises(ConfigError):
                    validate_table(name)


class DenyListTests(unittest.TestCase):
    def test_credential_tables_are_denied_by_default(self):
        policy = Policy()
        for table in (
            "sys_user_password",
            "sys_credentials",
            "sys_certificate",
            "sys_properties",
            "discovery_credentials",
        ):
            with self.subTest(table=table):
                with self.assertRaises(PolicyError):
                    policy.check_table(table)

    def test_glob_patterns_in_the_deny_list(self):
        policy = Policy()
        for table in ("sys_auth_profile_basic", "oauth_entity", "oauth_entity_profile"):
            with self.subTest(table=table):
                with self.assertRaises(PolicyError):
                    policy.check_table(table)

    def test_ordinary_tables_pass(self):
        policy = Policy()
        for table in ("incident", "change_request", "sys_user", "cmdb_ci_server"):
            with self.subTest(table=table):
                self.assertEqual(policy.check_table(table), table)

    def test_denial_message_names_the_pattern_and_the_escape_hatch(self):
        with self.assertRaises(PolicyError) as caught:
            Policy().check_table("sys_user_password")
        message = str(caught.exception)
        self.assertIn("sys_user_password", message)
        self.assertIn("SN_MCP_ALLOW_TABLES", message)

    def test_user_supplied_denials_add_to_the_defaults(self):
        policy = Policy.from_env({"SN_MCP_DENY_TABLES": "hr_case,u_secret*"})
        with self.assertRaises(PolicyError):
            policy.check_table("hr_case")
        with self.assertRaises(PolicyError):
            policy.check_table("u_secret_notes")
        # The built-ins are still in force alongside them.
        with self.assertRaises(PolicyError):
            policy.check_table("sys_user_password")


class AllowListTests(unittest.TestCase):
    def test_allowlist_excludes_everything_else(self):
        policy = Policy.from_env({"SN_MCP_ALLOW_TABLES": "incident,cmdb_ci*"})
        self.assertEqual(policy.check_table("incident"), "incident")
        self.assertEqual(policy.check_table("cmdb_ci_server"), "cmdb_ci_server")
        with self.assertRaises(PolicyError):
            policy.check_table("sys_user")

    def test_explicit_allow_overrides_a_default_denial(self):
        # The documented escape hatch: naming a denied table in the allowlist
        # is the operator deliberately saying "this one specifically".
        policy = Policy.from_env({"SN_MCP_ALLOW_TABLES": "sys_properties"})
        self.assertEqual(policy.check_table("sys_properties"), "sys_properties")

    def test_table_allowed_is_the_non_raising_form(self):
        policy = Policy()
        self.assertTrue(policy.table_allowed("incident"))
        self.assertFalse(policy.table_allowed("sys_user_password"))
        self.assertFalse(policy.table_allowed("not a table"))


class ClampTests(unittest.TestCase):
    def test_absent_limit_uses_the_ceiling(self):
        limit, note = Policy().clamp_records(None)
        self.assertEqual(limit, DEFAULT_MAX_RECORDS)
        self.assertIsNone(note)

    def test_under_the_ceiling_passes_through_silently(self):
        limit, note = Policy().clamp_records(10)
        self.assertEqual(limit, 10)
        self.assertIsNone(note)

    def test_over_the_ceiling_clamps_and_says_so(self):
        # Silence here is the failure mode the whole server is built to avoid.
        limit, note = Policy(max_records=25).clamp_records(500)
        self.assertEqual(limit, 25)
        self.assertIsNotNone(note)
        self.assertIn("25", note)
        self.assertIn("500", note)

    def test_nonsense_limit_is_refused(self):
        with self.assertRaises(PolicyError):
            Policy().clamp_records(0)


class MaskTests(unittest.TestCase):
    def test_secret_bearing_field_names_match_as_substrings(self):
        policy = Policy()
        for name in (
            "password",
            "u_smtp_password",
            "API_KEY",
            "client_secret",
            "oauth_access_token",
            "ssh_private_key",
        ):
            with self.subTest(name=name):
                self.assertTrue(policy.mask_field(name))

    def test_ordinary_fields_are_untouched(self):
        policy = Policy()
        for name in ("short_description", "assigned_to", "number", "state"):
            with self.subTest(name=name):
                self.assertFalse(policy.mask_field(name))

    def test_extra_masks_from_the_environment(self):
        policy = Policy.from_env({"SN_MCP_MASK_FIELDS": "ssn,national_id"})
        self.assertTrue(policy.mask_field("u_employee_ssn"))
        self.assertTrue(policy.mask_field("password"))  # defaults survive


class EnvironmentTests(unittest.TestCase):
    def test_defaults_when_nothing_is_set(self):
        policy = Policy.from_env({})
        self.assertEqual(policy.max_records, DEFAULT_MAX_RECORDS)
        self.assertFalse(policy.allow_javascript)
        self.assertEqual(policy.allow_tables, ())

    def test_each_limit_is_read(self):
        policy = Policy.from_env(
            {
                "SN_MCP_MAX_RECORDS": "5",
                "SN_MCP_MAX_RESPONSE_CHARS": "1000",
                "SN_MCP_MAX_FIELD_CHARS": "50",
                "SN_MCP_TIMEOUT": "12.5",
                "SN_MCP_ALLOW_JAVASCRIPT": "true",
            }
        )
        self.assertEqual(policy.max_records, 5)
        self.assertEqual(policy.max_response_chars, 1000)
        self.assertEqual(policy.max_field_chars, 50)
        self.assertEqual(policy.timeout, 12.5)
        self.assertTrue(policy.allow_javascript)

    def test_a_malformed_value_raises_rather_than_silently_defaulting(self):
        # Falling back to the default here would leave an operator believing a
        # cap is in force when it is not.
        for env in (
            {"SN_MCP_MAX_RECORDS": "lots"},
            {"SN_MCP_MAX_RECORDS": "0"},
            {"SN_MCP_MAX_RECORDS": "-3"},
            {"SN_MCP_TIMEOUT": "soon"},
            {"SN_MCP_TIMEOUT": "0"},
            {"SN_MCP_ALLOW_JAVASCRIPT": "maybe"},
        ):
            with self.subTest(env=env):
                with self.assertRaises(ConfigError):
                    Policy.from_env(env)

    def test_boolean_spellings(self):
        for raw in ("1", "true", "TRUE", "yes", "on"):
            self.assertTrue(Policy.from_env({"SN_MCP_ALLOW_JAVASCRIPT": raw}).allow_javascript)
        for raw in ("0", "false", "no", "off", ""):
            self.assertFalse(Policy.from_env({"SN_MCP_ALLOW_JAVASCRIPT": raw}).allow_javascript)

    def test_patterns_split_on_commas_or_whitespace(self):
        policy = Policy.from_env({"SN_MCP_ALLOW_TABLES": "incident, change_request\tsys_user"})
        self.assertEqual(policy.allow_tables, ("incident", "change_request", "sys_user"))

    def test_describe_reports_that_writes_are_impossible(self):
        self.assertIs(Policy().describe()["writes_possible"], False)


if __name__ == "__main__":
    unittest.main()

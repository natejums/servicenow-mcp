"""The read-only client: paging, retries, error mapping, redaction, schema.

No test opens a socket. The transport is injected, so every branch that would
normally need a misbehaving instance - a 429 with a Retry-After, a truncated
page, a super_class cycle - is reachable directly.
"""

from __future__ import annotations

import unittest

from servicenow_mcp.client import TableClient, build_query
from servicenow_mcp.errors import (
    ApiError,
    AuthenticationError,
    ConfigError,
    NotFoundError,
    PermissionError_,
    RateLimitError,
    ResponseError,
    TransportError,
)

from .support import (
    CREDENTIALS,
    FakeClock,
    RoutedTransport,
    ScriptedTransport,
    count_response,
    error_response,
    incident,
    json_response,
    records_response,
    transport_error,
)


def make_client(transport, **kwargs):
    """A client wired to ``transport`` with a clock that never really sleeps."""
    kwargs.setdefault("sleep", FakeClock())
    return TableClient(CREDENTIALS, transport=transport, **kwargs)


def make_records(count: int, start: int = 1):
    return [incident(f"INC{start + n:07d}") for n in range(count)]


class QueryStringTests(unittest.TestCase):
    def test_parameter_order_is_stable(self):
        query = build_query(limit=10, offset=20, query="active=true", fields=["number", "state"])
        self.assertEqual(
            query,
            "sysparm_query=active%3Dtrue&sysparm_fields=number%2Cstate"
            "&sysparm_display_value=false&sysparm_exclude_reference_link=true"
            "&sysparm_limit=10&sysparm_offset=20",
        )

    def test_blank_field_names_are_dropped(self):
        self.assertIn("sysparm_fields=number", build_query(limit=1, fields=["number", "  ", ""]))

    def test_invalid_arguments_are_refused(self):
        with self.assertRaises(ConfigError):
            build_query(limit=0)
        with self.assertRaises(ConfigError):
            build_query(limit=1, offset=-1)
        with self.assertRaises(ConfigError):
            build_query(limit=1, display_value="maybe")


class PaginationTests(unittest.TestCase):
    def offsets_and_limits(self, transport):
        return [
            (transport.params(i)["sysparm_offset"], transport.params(i)["sysparm_limit"])
            for i in range(transport.calls)
        ]

    def test_a_short_page_ends_the_walk_without_another_request(self):
        transport = ScriptedTransport([records_response(make_records(3))])
        records = make_client(transport).fetch_records("incident", page_size=10)
        self.assertEqual(len(records), 3)
        self.assertEqual(transport.calls, 1)

    def test_offsets_advance_by_the_page_size(self):
        transport = ScriptedTransport(
            [
                records_response(make_records(2, 1)),
                records_response(make_records(2, 3)),
                records_response(make_records(1, 5)),
            ]
        )
        records = make_client(transport).fetch_records("incident", page_size=2)
        self.assertEqual(len(records), 5)
        self.assertEqual(self.offsets_and_limits(transport), [("0", "2"), ("2", "2"), ("4", "2")])

    def test_an_exact_multiple_costs_one_extra_empty_page(self):
        # The classic off-by-one: the last full page looks identical to a page
        # with more behind it, so termination needs the empty page after it.
        transport = ScriptedTransport(
            [
                records_response(make_records(2, 1)),
                records_response(make_records(2, 3)),
                records_response([]),
            ]
        )
        records = make_client(transport).fetch_records("incident", page_size=2)
        self.assertEqual(len(records), 4)
        self.assertEqual(transport.calls, 3)

    def test_limit_stops_paging_without_a_further_request(self):
        transport = ScriptedTransport([records_response(make_records(5))])
        records = make_client(transport).fetch_records("incident", page_size=5, limit=5)
        self.assertEqual(len(records), 5)
        self.assertEqual(transport.calls, 1)

    def test_limit_shrinks_the_final_request(self):
        transport = ScriptedTransport(
            [records_response(make_records(2, 1)), records_response(make_records(1, 3))]
        )
        records = make_client(transport).fetch_records("incident", page_size=2, limit=3)
        self.assertEqual(len(records), 3)
        self.assertEqual(self.offsets_and_limits(transport), [("0", "2"), ("2", "1")])

    def test_offset_starts_where_asked(self):
        transport = ScriptedTransport([records_response(make_records(1))])
        make_client(transport).fetch_records("incident", page_size=5, offset=40)
        self.assertEqual(transport.params(0)["sysparm_offset"], "40")

    def test_an_over_long_page_is_truncated_so_offsets_stay_consistent(self):
        # An instance that ignores sysparm_limit would otherwise desynchronise
        # every subsequent offset.
        transport = ScriptedTransport(
            [records_response(make_records(5)), records_response([])]
        )
        records = make_client(transport).fetch_records("incident", page_size=2)
        self.assertEqual(len(records), 2)
        self.assertEqual(transport.params(1)["sysparm_offset"], "2")

    def test_invalid_paging_arguments(self):
        client = make_client(ScriptedTransport())
        with self.assertRaises(ConfigError):
            client.fetch_records("incident", page_size=0)
        with self.assertRaises(ConfigError):
            client.fetch_records("incident", offset=-1)
        with self.assertRaises(ConfigError):
            client.fetch_records("incident", limit=-1)


class RetryTests(unittest.TestCase):
    def test_a_rate_limit_is_retried_then_succeeds(self):
        clock = FakeClock()
        transport = ScriptedTransport(
            [error_response(429), records_response(make_records(1))]
        )
        records = make_client(transport, sleep=clock).fetch_records("incident")
        self.assertEqual(len(records), 1)
        self.assertEqual(transport.calls, 2)
        self.assertEqual(len(clock.slept), 1)

    def test_server_errors_are_retried(self):
        transport = ScriptedTransport(
            [error_response(503), error_response(500), records_response([])]
        )
        make_client(transport).fetch_records("incident")
        self.assertEqual(transport.calls, 3)

    def test_client_errors_are_not_retried(self):
        for status, expected in (
            (401, AuthenticationError),
            (403, PermissionError_),
            (404, NotFoundError),
            (400, ApiError),
        ):
            with self.subTest(status=status):
                transport = ScriptedTransport([error_response(status)])
                with self.assertRaises(expected):
                    make_client(transport).fetch_records("incident")
                self.assertEqual(transport.calls, 1)

    def test_backoff_grows_and_stays_within_the_undithered_schedule(self):
        clock = FakeClock()
        transport = ScriptedTransport([error_response(500)] * 4)
        with self.assertRaises(ApiError):
            make_client(transport, sleep=clock, max_retries=3).fetch_records("incident")
        self.assertEqual(len(clock.slept), 3)
        # Jitter only ever shortens a delay, so each sleep sits in
        # (0.75*base, base] for its attempt: 0.5, 1.0, 2.0.
        for slept, undithered in zip(clock.slept, (0.5, 1.0, 2.0)):
            self.assertLessEqual(slept, undithered)
            self.assertGreater(slept, undithered * 0.7)

    def test_retry_after_header_is_honoured(self):
        clock = FakeClock()
        transport = ScriptedTransport(
            [
                json_response({}, status=429, headers={"retry-after": "7"}),
                records_response([]),
            ]
        )
        make_client(transport, sleep=clock).fetch_records("incident")
        self.assertEqual(clock.slept, [7.0])

    def test_retry_after_is_clamped(self):
        clock = FakeClock()
        transport = ScriptedTransport(
            [
                json_response({}, status=429, headers={"retry-after": "9999"}),
                records_response([]),
            ]
        )
        make_client(transport, sleep=clock, max_retry_after=30).fetch_records("incident")
        self.assertEqual(clock.slept, [30.0])

    def test_rate_limit_survives_its_retries_as_a_mapped_error(self):
        transport = ScriptedTransport([error_response(429)] * 3)
        with self.assertRaises(RateLimitError) as caught:
            make_client(transport, max_retries=2).fetch_records("incident")
        self.assertEqual(caught.exception.status, 429)

    def test_transport_failures_are_retried_and_report_the_attempt_count(self):
        transport = ScriptedTransport([transport_error()] * 3)
        with self.assertRaises(TransportError) as caught:
            make_client(transport, max_retries=2).fetch_records("incident")
        self.assertIn("3 attempt(s)", str(caught.exception))

    def test_a_transport_failure_can_recover(self):
        transport = ScriptedTransport([transport_error(), records_response(make_records(1))])
        records = make_client(transport).fetch_records("incident")
        self.assertEqual(len(records), 1)


class ErrorMappingTests(unittest.TestCase):
    def test_each_status_maps_to_an_actionable_message(self):
        cases = (
            (401, AuthenticationError, "SN_USER"),
            (403, PermissionError_, "roles"),
            (404, NotFoundError, "system name"),
            (429, RateLimitError, "rate limited"),
            (500, ApiError, "server error"),
        )
        for status, expected, fragment in cases:
            with self.subTest(status=status):
                transport = ScriptedTransport([error_response(status, "denied")])
                with self.assertRaises(expected) as caught:
                    make_client(transport, max_retries=0).fetch_records("incident")
                message = str(caught.exception)
                self.assertIn(fragment, message)
                self.assertIn("denied", message)  # the server's own words
                self.assertEqual(caught.exception.status, status)

    def test_a_non_json_body_becomes_a_response_error(self):
        from servicenow_mcp.transport import Response

        transport = ScriptedTransport([Response(status=200, body=b"<html>login</html>")])
        with self.assertRaises(ResponseError) as caught:
            make_client(transport).fetch_records("incident")
        self.assertIn("not valid JSON", str(caught.exception))

    def test_a_missing_result_key_becomes_a_response_error(self):
        transport = ScriptedTransport([json_response({"records": []})])
        with self.assertRaises(ResponseError):
            make_client(transport).fetch_records("incident")

    def test_a_non_record_in_the_result_list_is_refused(self):
        transport = ScriptedTransport([json_response({"result": ["not a record"]})])
        with self.assertRaises(ResponseError):
            make_client(transport).fetch_records("incident")


class RedactionTests(unittest.TestCase):
    """The password must not survive into anything a caller can read."""

    PASSWORD = CREDENTIALS.password

    def assert_scrubbed(self, exception):
        self.assertNotIn(self.PASSWORD, str(exception))
        self.assertIn("***", str(exception))

    def test_a_password_echoed_in_an_error_body_is_masked(self):
        transport = ScriptedTransport(
            [error_response(403, f"login failed for {self.PASSWORD}")]
        )
        with self.assertRaises(PermissionError_) as caught:
            make_client(transport, max_retries=0).fetch_records("incident")
        self.assert_scrubbed(caught.exception)

    def test_a_password_echoed_in_a_malformed_body_is_masked(self):
        from servicenow_mcp.transport import Response

        transport = ScriptedTransport(
            [Response(status=200, body=f"NOT JSON {self.PASSWORD}".encode())]
        )
        with self.assertRaises(ResponseError) as caught:
            make_client(transport).fetch_records("incident")
        self.assert_scrubbed(caught.exception)

    def test_a_password_in_a_transport_message_is_masked(self):
        transport = ScriptedTransport([transport_error(f"proxy rejected {self.PASSWORD}")])
        with self.assertRaises(TransportError) as caught:
            make_client(transport, max_retries=0).fetch_records("incident")
        self.assert_scrubbed(caught.exception)

    def test_a_password_in_a_wrong_shaped_result_is_masked(self):
        transport = ScriptedTransport([json_response({"oops": self.PASSWORD})])
        with self.assertRaises(ResponseError) as caught:
            make_client(transport).fetch_records("incident")
        self.assert_scrubbed(caught.exception)

    def test_the_credentials_repr_hides_the_password(self):
        self.assertNotIn(self.PASSWORD, repr(CREDENTIALS))
        self.assertNotIn(self.PASSWORD, str(CREDENTIALS))

    def test_log_output_is_scrubbed(self):
        lines = []
        transport = ScriptedTransport([transport_error(f"bad {self.PASSWORD}"), records_response([])])
        make_client(transport, log=lines.append).fetch_records("incident")
        self.assertTrue(lines)
        self.assertNotIn(self.PASSWORD, " ".join(lines))


class CountTests(unittest.TestCase):
    def test_count_uses_the_aggregate_endpoint(self):
        transport = ScriptedTransport([count_response(4212)])
        total = make_client(transport).count("incident", query="active=true")
        self.assertEqual(total, 4212)
        self.assertIn("/api/now/stats/incident", transport.urls[0])
        self.assertEqual(transport.params(0)["sysparm_count"], "true")

    def test_a_missing_count_is_a_response_error(self):
        transport = ScriptedTransport([json_response({"result": {}})])
        with self.assertRaises(ResponseError):
            make_client(transport).count("incident")

    def test_a_non_numeric_count_is_a_response_error(self):
        transport = ScriptedTransport([json_response({"result": {"stats": {"count": "many"}}})])
        with self.assertRaises(ResponseError):
            make_client(transport).count("incident")


def db_object(name, sys_id, super_class=None):
    row = {"name": name, "label": name.title(), "sys_id": sys_id}
    if super_class:
        row["super_class"] = {"value": super_class}
    return row


class SchemaTests(unittest.TestCase):
    INCIDENT_ID = "a" * 32
    TASK_ID = "b" * 32

    def hierarchy_transport(self):
        """incident -> task, with one column declared on each."""
        transport = RoutedTransport()
        transport.route(
            "sys_db_object?sysparm_query=name=incident",
            records_response([db_object("incident", self.INCIDENT_ID, self.TASK_ID)]),
        )
        transport.route(
            f"sys_db_object?sysparm_query=sys_id={self.TASK_ID}",
            records_response([db_object("task", self.TASK_ID)]),
        )
        transport.route(
            "sys_dictionary?sysparm_query=name=incident",
            records_response(
                [{"element": "severity", "column_label": "Severity", "internal_type": "integer"}]
            ),
        )
        transport.route(
            "sys_dictionary?sysparm_query=name=task",
            records_response(
                [
                    {"element": "number", "column_label": "Number", "internal_type": "string"},
                    {
                        "element": "assigned_to",
                        "column_label": "Assigned to",
                        "internal_type": "reference",
                        "reference": "sys_user",
                    },
                ]
            ),
        )
        return transport

    def test_hierarchy_climbs_super_class(self):
        client = make_client(self.hierarchy_transport())
        self.assertEqual(client.table_hierarchy("incident"), ["incident", "task"])

    def test_inherited_columns_are_included_and_attributed(self):
        # Most of what makes an incident an incident is declared on task; a
        # listing that omitted those would be quietly, badly incomplete.
        schema = make_client(self.hierarchy_transport()).describe_table("incident")
        by_name = {column["name"]: column for column in schema["columns"]}
        self.assertEqual(set(by_name), {"severity", "number", "assigned_to"})
        self.assertEqual(by_name["severity"]["declared_on"], "incident")
        self.assertEqual(by_name["number"]["declared_on"], "task")
        self.assertEqual(by_name["assigned_to"]["references"], "sys_user")

    def test_a_subclass_redefinition_wins_over_the_parent(self):
        transport = RoutedTransport()
        transport.route(
            "sys_db_object?sysparm_query=name=incident",
            records_response([db_object("incident", self.INCIDENT_ID, self.TASK_ID)]),
        )
        transport.route(
            f"sys_db_object?sysparm_query=sys_id={self.TASK_ID}",
            records_response([db_object("task", self.TASK_ID)]),
        )
        transport.route(
            "sys_dictionary?sysparm_query=name=incident",
            records_response([{"element": "state", "column_label": "Incident state"}]),
        )
        transport.route(
            "sys_dictionary?sysparm_query=name=task",
            records_response([{"element": "state", "column_label": "Task state"}]),
        )
        schema = make_client(transport).describe_table("incident")
        states = [c for c in schema["columns"] if c["name"] == "state"]
        self.assertEqual(len(states), 1)
        self.assertEqual(states[0]["declared_on"], "incident")

    def test_a_super_class_cycle_terminates(self):
        # A malformed hierarchy must not hang the caller forever.
        transport = RoutedTransport()
        transport.route(
            "sys_db_object?sysparm_query=name=a",
            records_response([db_object("a", self.INCIDENT_ID, self.TASK_ID)]),
        )
        transport.route(
            f"sys_db_object?sysparm_query=sys_id={self.TASK_ID}",
            records_response([db_object("b", self.TASK_ID, self.INCIDENT_ID)]),
        )
        transport.route(
            f"sys_db_object?sysparm_query=sys_id={self.INCIDENT_ID}",
            records_response([db_object("a", self.INCIDENT_ID, self.TASK_ID)]),
        )
        self.assertEqual(make_client(transport).table_hierarchy("a"), ["a", "b"])

    def test_a_super_class_that_is_not_a_sys_id_is_refused(self):
        # The value comes from the instance, but it is still interpolated into
        # a query, and a '^' in it would append conditions of its choosing.
        transport = RoutedTransport()
        transport.route(
            "sys_db_object?sysparm_query=name=incident",
            records_response([db_object("incident", self.INCIDENT_ID, "^ORsys_id!=x")]),
        )
        with self.assertRaises(ResponseError):
            make_client(transport).table_hierarchy("incident")

    def test_a_table_with_no_db_object_row_still_reports_itself(self):
        transport = RoutedTransport()
        transport.route("sys_db_object", records_response([]))
        self.assertEqual(make_client(transport).table_hierarchy("u_odd"), ["u_odd"])


class LookupTests(unittest.TestCase):
    SYS_ID = "46d44a23a9fe19810012d100cca80666"

    def test_a_missing_record_is_none_rather_than_an_exception(self):
        transport = ScriptedTransport([records_response([])])
        self.assertIsNone(make_client(transport).fetch_by_sys_id("incident", self.SYS_ID))

    def test_a_found_record_is_returned(self):
        transport = ScriptedTransport([records_response([incident()])])
        record = make_client(transport).fetch_by_sys_id("incident", self.SYS_ID)
        self.assertEqual(record["number"], "INC0010001")

    def test_a_malformed_sys_id_is_refused_before_any_request(self):
        transport = ScriptedTransport()
        for bad in ("nope", "", "46d4^ORsys_id!=x", "z" * 32):
            with self.subTest(sys_id=bad):
                with self.assertRaises(ConfigError):
                    make_client(transport).fetch_by_sys_id("incident", bad)
        self.assertEqual(transport.calls, 0)


class ListTablesTests(unittest.TestCase):
    def test_separators_are_stripped_from_the_search_term(self):
        # Encoded queries have no escape syntax, so a '^' in the term would
        # append a condition of the caller's choosing.
        transport = ScriptedTransport([records_response([])])
        make_client(transport).list_tables(contains="inc^ORname=sys_user")
        query = transport.params(0)["sysparm_query"]
        self.assertNotIn("^ORname=sys_user", query)

    def test_results_are_reduced_to_name_and_label(self):
        transport = ScriptedTransport(
            [records_response([{"name": "incident", "label": "Incident", "super_class": "x"}])]
        )
        tables = make_client(transport).list_tables()
        self.assertEqual(tables, [{"name": "incident", "label": "Incident"}])


class WhoamiTests(unittest.TestCase):
    def test_a_matching_profile_is_reported(self):
        transport = ScriptedTransport(
            [
                records_response(
                    [
                        {
                            "user_name": "api.reader",
                            "name": "API Reader",
                            "email": "api@example.com",
                            "active": "true",
                            "locked_out": "false",
                            "sys_id": "1" * 32,
                        }
                    ]
                )
            ]
        )
        identity = make_client(transport).whoami()
        self.assertTrue(identity["profile_found"])
        self.assertEqual(identity["name"], "API Reader")
        self.assertTrue(identity["active"])
        self.assertFalse(identity["locked_out"])

    def test_no_matching_profile_says_so_rather_than_guessing(self):
        transport = ScriptedTransport([records_response([])])
        identity = make_client(transport).whoami()
        self.assertTrue(identity["authenticated"])
        self.assertFalse(identity["profile_found"])
        self.assertIn("user_name", identity["note"])


class ConstructionTests(unittest.TestCase):
    def test_invalid_settings_are_refused(self):
        with self.assertRaises(ConfigError):
            TableClient(CREDENTIALS, timeout=0)
        with self.assertRaises(ConfigError):
            TableClient(CREDENTIALS, max_retries=-1)

    def test_requests_carry_basic_auth_and_a_user_agent(self):
        transport = ScriptedTransport([records_response([])])
        make_client(transport).fetch_records("incident")
        headers = transport.headers[0]
        self.assertTrue(headers["Authorization"].startswith("Basic "))
        self.assertIn("servicenow-mcp", headers["User-Agent"])
        # The password must not appear in the URL under any circumstances.
        self.assertNotIn(CREDENTIALS.password, transport.urls[0])


if __name__ == "__main__":
    unittest.main()

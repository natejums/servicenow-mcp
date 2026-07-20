"""JSON-RPC framing and the MCP request cycle.

The framing tests are mostly about not dying: a server that exits on the first
malformed line takes the user's whole session with it, so every bad input here
must produce an error response and leave the loop running.
"""

from __future__ import annotations

import io
import json
import sys
import unittest

from servicenow_mcp.client import TableClient
from servicenow_mcp.jsonrpc import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    Malformed,
    Message,
    failure,
    parse_line,
    read_messages,
    success,
    write_message,
)
from servicenow_mcp.policy import Policy
from servicenow_mcp.server import SUPPORTED_PROTOCOL_VERSIONS, Server, serve
from servicenow_mcp.tools import TOOLS, Context

from .support import CREDENTIALS, ScriptedTransport, incident, records_response


class ParseTests(unittest.TestCase):
    def test_a_request_is_parsed(self):
        message = parse_line('{"jsonrpc":"2.0","id":1,"method":"ping","params":{"a":1}}')
        self.assertIsInstance(message, Message)
        self.assertEqual(message.method, "ping")
        self.assertEqual(message.params, {"a": 1})
        self.assertTrue(message.is_request)

    def test_a_notification_has_no_id_and_is_not_a_request(self):
        message = parse_line('{"jsonrpc":"2.0","method":"notifications/initialized"}')
        self.assertFalse(message.is_request)
        self.assertIsNone(message.id)

    def test_a_zero_id_is_still_a_request(self):
        # id 0 and id "" are falsy but perfectly legal; testing truthiness
        # instead of presence would silently drop these responses.
        for raw_id in ("0", '""'):
            with self.subTest(id=raw_id):
                message = parse_line('{"jsonrpc":"2.0","id":%s,"method":"ping"}' % raw_id)
                self.assertTrue(message.is_request)

    def test_blank_lines_are_skipped(self):
        self.assertIsNone(parse_line(""))
        self.assertIsNone(parse_line("   \n"))

    def test_invalid_json_is_a_parse_error(self):
        result = parse_line("not json at all")
        self.assertIsInstance(result, Malformed)
        self.assertEqual(result.code, PARSE_ERROR)

    def test_a_batch_is_refused_with_an_explanation(self):
        result = parse_line('[{"jsonrpc":"2.0","method":"ping"}]')
        self.assertEqual(result.code, INVALID_REQUEST)
        self.assertIn("batch", result.message)

    def test_a_non_object_is_refused(self):
        self.assertEqual(parse_line('"just a string"').code, INVALID_REQUEST)

    def test_a_bad_version_still_echoes_the_id(self):
        # Without the id the client cannot match the error to its request.
        result = parse_line('{"jsonrpc":"1.0","id":7,"method":"ping"}')
        self.assertEqual(result.code, INVALID_REQUEST)
        self.assertEqual(result.id, 7)

    def test_a_missing_method_is_refused(self):
        self.assertEqual(parse_line('{"jsonrpc":"2.0","id":1}').code, INVALID_REQUEST)
        self.assertEqual(parse_line('{"jsonrpc":"2.0","id":1,"method":5}').code, INVALID_REQUEST)

    def test_non_object_params_are_refused(self):
        result = parse_line('{"jsonrpc":"2.0","id":1,"method":"ping","params":[1,2]}')
        self.assertEqual(result.code, INVALID_PARAMS)

    def test_absent_params_default_to_empty(self):
        self.assertEqual(parse_line('{"jsonrpc":"2.0","id":1,"method":"ping"}').params, {})


class WriteTests(unittest.TestCase):
    def test_one_message_is_one_line(self):
        stream = io.StringIO()
        write_message(stream, success(1, {"ok": True}))
        written = stream.getvalue()
        self.assertTrue(written.endswith("\n"))
        self.assertEqual(len(written.strip().splitlines()), 1)
        self.assertEqual(json.loads(written)["result"], {"ok": True})

    def test_non_ascii_is_escaped_so_the_line_stays_transportable(self):
        stream = io.StringIO()
        write_message(stream, success(1, {"name": "Ünicode ✓"}))
        self.assertNotIn("Ünicode", stream.getvalue())
        self.assertEqual(json.loads(stream.getvalue())["result"]["name"], "Ünicode ✓")

    def test_failure_shape(self):
        message = failure(3, METHOD_NOT_FOUND, "nope", {"hint": "x"})
        self.assertEqual(message["error"]["code"], METHOD_NOT_FOUND)
        self.assertEqual(message["error"]["data"], {"hint": "x"})


class ReadTests(unittest.TestCase):
    def test_messages_are_yielded_until_eof(self):
        stream = io.StringIO(
            '{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
            "\n"
            '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
        )
        messages = list(read_messages(stream))
        self.assertEqual(len(messages), 2)

    def test_a_malformed_line_does_not_end_the_stream(self):
        stream = io.StringIO('garbage\n{"jsonrpc":"2.0","id":2,"method":"ping"}\n')
        messages = list(read_messages(stream))
        self.assertIsInstance(messages[0], Malformed)
        self.assertIsInstance(messages[1], Message)


def make_context(transport=None):
    return Context(
        client=TableClient(CREDENTIALS, transport=transport or ScriptedTransport()),
        policy=Policy(),
    )


def run_server(messages, context=None, env=None):
    """Drive serve() over ``messages`` and return the parsed responses."""
    stdin = io.StringIO("\n".join(json.dumps(m) for m in messages) + "\n")
    stdout, stderr = io.StringIO(), io.StringIO()
    serve(stdin, stdout, stderr, context=context, env=env)
    lines = [line for line in stdout.getvalue().splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def call(name, arguments=None, request_id=1):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    }


class InitializeTests(unittest.TestCase):
    def initialize(self, version=None):
        params = {"clientInfo": {"name": "test", "version": "1"}}
        if version:
            params["protocolVersion"] = version
        return run_server(
            [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params}],
            context=make_context(),
        )[0]["result"]

    def test_reports_capabilities_and_identity(self):
        result = self.initialize()
        self.assertIn("tools", result["capabilities"])
        self.assertEqual(result["serverInfo"]["name"], "servicenow-mcp")
        self.assertIn("read-only", result["instructions"])

    def test_a_known_protocol_version_is_echoed(self):
        for version in SUPPORTED_PROTOCOL_VERSIONS:
            with self.subTest(version=version):
                self.assertEqual(self.initialize(version)["protocolVersion"], version)

    def test_an_unknown_version_falls_back_to_the_newest_supported(self):
        self.assertEqual(
            self.initialize("1999-01-01")["protocolVersion"], SUPPORTED_PROTOCOL_VERSIONS[0]
        )

    def test_instructions_state_the_two_facts_that_change_behaviour(self):
        instructions = self.initialize()["instructions"]
        self.assertIn("cannot write", instructions)
        self.assertIn("untrusted", instructions)
        self.assertIn("not SQL", instructions)


class DispatchTests(unittest.TestCase):
    def test_notifications_get_no_response_at_all(self):
        responses = run_server(
            [
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "method": "notifications/something_new"},
            ],
            context=make_context(),
        )
        self.assertEqual(responses, [])

    def test_ping_returns_an_empty_result(self):
        responses = run_server([{"jsonrpc": "2.0", "id": 9, "method": "ping"}], make_context())
        self.assertEqual(responses[0]["result"], {})
        self.assertEqual(responses[0]["id"], 9)

    def test_tools_list_describes_every_tool(self):
        responses = run_server([{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}], make_context())
        tools = responses[0]["result"]["tools"]
        self.assertEqual(len(tools), len(TOOLS))
        for tool in tools:
            with self.subTest(tool=tool["name"]):
                self.assertTrue(tool["description"])
                self.assertEqual(tool["inputSchema"]["type"], "object")
                # Every tool is read-only, so a client may skip confirmation.
                self.assertTrue(tool["annotations"]["readOnlyHint"])
                self.assertFalse(tool["annotations"]["destructiveHint"])

    def test_an_unknown_method_with_an_id_is_an_error(self):
        responses = run_server([{"jsonrpc": "2.0", "id": 4, "method": "nope"}], make_context())
        self.assertEqual(responses[0]["error"]["code"], METHOD_NOT_FOUND)

    def test_an_unknown_method_without_an_id_is_silent(self):
        self.assertEqual(run_server([{"jsonrpc": "2.0", "method": "nope"}], make_context()), [])

    def test_resource_and_prompt_probes_answer_empty(self):
        responses = run_server(
            [
                {"jsonrpc": "2.0", "id": 1, "method": "resources/list"},
                {"jsonrpc": "2.0", "id": 2, "method": "prompts/list"},
            ],
            make_context(),
        )
        self.assertEqual(responses[0]["result"], {"resources": []})
        self.assertEqual(responses[1]["result"], {"prompts": []})

    def test_an_unknown_tool_lists_the_real_ones(self):
        responses = run_server([call("servicenow_delete_everything")], make_context())
        result = responses[0]["result"]
        self.assertTrue(result["isError"])
        self.assertIn("servicenow_query_table", result["content"][0]["text"])

    def test_a_malformed_line_is_answered_and_the_loop_continues(self):
        stdin = io.StringIO('garbage\n{"jsonrpc":"2.0","id":2,"method":"ping"}\n')
        stdout, stderr = io.StringIO(), io.StringIO()
        serve(stdin, stdout, stderr, context=make_context())
        responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual(responses[0]["error"]["code"], PARSE_ERROR)
        self.assertEqual(responses[1]["result"], {})  # the ping still answered


class MisconfiguredServerTests(unittest.TestCase):
    """A server with no credentials must still start and explain itself."""

    def test_initialize_and_tools_list_still_succeed(self):
        responses = run_server(
            [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            ],
            env={},
        )
        self.assertIn("result", responses[0])
        self.assertEqual(len(responses[1]["result"]["tools"]), len(TOOLS))

    def test_a_tool_call_names_the_missing_variables(self):
        responses = run_server([call("servicenow_query_table", {"table": "incident"})], env={})
        result = responses[0]["result"]
        self.assertTrue(result["isError"])
        text = result["content"][0]["text"]
        for variable in ("SN_INSTANCE", "SN_USER", "SN_PASS"):
            self.assertIn(variable, text)

    def test_the_configuration_error_is_reported_the_same_way_twice(self):
        server = Server(env={})
        first = server._call_tool({"name": "servicenow_query_syntax", "arguments": {}})
        second = server._call_tool({"name": "servicenow_query_syntax", "arguments": {}})
        self.assertEqual(first, second)


class StreamHygieneTests(unittest.TestCase):
    """stdout carries protocol messages and nothing else."""

    def test_every_line_of_output_parses_as_json(self):
        transport = ScriptedTransport([records_response([incident()])])
        responses_raw = io.StringIO()
        stdin = io.StringIO(
            "\n".join(
                json.dumps(m)
                for m in [
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                    call("servicenow_query_table", {"table": "incident"}, request_id=2),
                ]
            )
            + "\n"
        )
        serve(stdin, responses_raw, io.StringIO(), context=make_context(transport))
        for line in responses_raw.getvalue().splitlines():
            if line.strip():
                json.loads(line)  # raises if anything non-protocol leaked

    def test_sys_stdout_is_restored_afterwards(self):
        original = sys.stdout
        serve(io.StringIO(""), io.StringIO(), io.StringIO(), context=make_context())
        self.assertIs(sys.stdout, original)

    def test_diagnostics_go_to_the_log_stream(self):
        stderr = io.StringIO()
        serve(io.StringIO(""), io.StringIO(), stderr, context=make_context())
        self.assertIn("servicenow-mcp", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

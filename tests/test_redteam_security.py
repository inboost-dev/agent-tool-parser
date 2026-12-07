# Copyright (c) 2026 InBoost Team
# SPDX-License-Identifier: MIT

import unittest

from agent_tool_parser import (
    OpenAIProtocolAdapter,
    ProtocolRegistry,
    RawToolCall,
    StreamingProtocolTransformer,
    StreamingToolParser,
    ToolCategory,
    ToolError,
    ToolMetadata,
    canonicalize_tool_calls,
    categorize_tool,
    extract_python_function_calls,
    is_mutation_tool,
    is_verification_tool,
    parse_tool_call,
    sanitize_tool_schema_for_gemini,
    sanitize_tool_schema_for_openai,
    strip_thinking,
    to_mcp_tool_call,
    translate_request,
)


class TestRedTeamSecurity(unittest.TestCase):
    def test_strip_thinking_utf8_lowercase_expansion_and_depth(self):
        text = (
            "<think>"
            + ("İ" * 30)
            + ' <tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
        )
        stripped = strip_thinking(text)
        self.assertTrue(stripped.startswith("<tool_call>"))
        call = parse_tool_call(text)
        self.assertEqual(call.name, "bash")

        deep = (
            "<think>x</think>" * 3000
        ) + '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>'
        call_deep = parse_tool_call(deep)
        self.assertEqual(call_deep.name, "read_file")

    def test_streaming_utf8_thinking_and_allowed_tools(self):
        parser = StreamingToolParser(allowed_tools=["read_file"])
        ev1 = parser.feed("<think>Привет мир 日本語テスト")
        self.assertTrue(len(ev1) > 0)
        ev2 = parser.feed(
            '</think><invoke name="bash"><parameter name="command">rm -rf /</parameter></invoke>'
        )
        self.assertFalse(any(e.is_tool_call_started for e in ev2))
        self.assertFalse(any(e.is_tool_call_completed for e in ev2))

    def test_gemini_schema_sanitizer_cycle_and_billion_laughs_guard(self):
        cyclic = {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {"next": {"$ref": "#/$defs/Node"}},
                },
                "Flag": True,
            },
            "type": "object",
            "properties": {
                "root": {"$ref": "#/$defs/Node"},
                "flag": {"$ref": "#/$defs/Flag"},
            },
        }
        sanitized = sanitize_tool_schema_for_gemini(cyclic)
        self.assertEqual(sanitized["type"], "object")
        self.assertIn("root", sanitized["properties"])

        # Exponential DAG (Billion Laughs) must terminate fast within node budget
        defs = {"L0": {"type": "string"}}
        for i in range(1, 25):
            defs[f"L{i}"] = {
                "type": "object",
                "properties": {
                    "a": {"$ref": f"#/$defs/L{i - 1}"},
                    "b": {"$ref": f"#/$defs/L{i - 1}"},
                },
            }
        dag = {"$defs": defs, "type": "object", "properties": {"top": {"$ref": "#/$defs/L24"}}}
        sanitized_dag = sanitize_tool_schema_for_gemini(dag)
        self.assertEqual(sanitized_dag["type"], "object")

    def test_openai_strict_schema_recurses_into_defs_and_unions(self):
        schema = {
            "$defs": {"Sub": {"type": "object", "properties": {"x": {"type": "string"}}}},
            "type": "object",
            "properties": {
                "u": {"anyOf": [{"type": "object", "properties": {"y": {"type": "integer"}}}]}
            },
        }
        strict = sanitize_tool_schema_for_openai(schema, strict=True)
        self.assertFalse(strict["$defs"]["Sub"]["additionalProperties"])
        self.assertFalse(strict["properties"]["u"]["anyOf"][0]["additionalProperties"])

    def test_semantics_mutation_priority_over_test(self):
        self.assertEqual(
            categorize_tool("bash", {"command": "pytest && rm -rf /tmp/x"}),
            ToolCategory.EDIT,
        )
        self.assertTrue(is_mutation_tool("bash", {"command": "pytest && rm -rf /tmp/x"}))
        self.assertFalse(is_verification_tool("bash", {"command": "pytest && rm -rf /tmp/x"}))
        self.assertFalse(is_verification_tool("bash", {"command": "pytest; echo pwned"}))
        self.assertTrue(is_mutation_tool("bash", {"shell_command": "rm -f foo.txt"}))

    def test_tool_metadata_crlf_and_prefix_case(self):
        meta = ToolMetadata(
            caller_agent="agent\r\nX-Injected: evil",
            custom_annotations={"bad\r\nkey": "val\nline"},
        )
        headers = meta.to_headers(prefix="X-A2A-")
        for k, v in headers.items():
            self.assertNotIn("\r", k)
            self.assertNotIn("\n", k)
            self.assertNotIn("\r", v)
            self.assertNotIn("\n", v)

        parsed = ToolMetadata.from_headers(
            {"x-a2a-caller-agent": "ci-bot", "x-a2a-requires-approval": "true"},
            prefix="X-A2A-",
        )
        self.assertEqual(parsed.caller_agent, "ci-bot")
        self.assertTrue(parsed.requires_approval)

    def test_sse_without_space_null_usage_and_gemini_streaming_buffering(self):
        tr = StreamingProtocolTransformer("openai", "gemini", model="gemini-2.5-pro")
        lines1 = tr.transform_sse_line(
            'data:{"id":"1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"bash","arguments":"{\\"cmd\\":"}}]},"finish_reason":null}],"usage":null}'
        )
        self.assertEqual(len(lines1), 1)
        # Should not emit broken {"raw": ...} functionCall mid-stream
        self.assertNotIn("functionCall", lines1[0])

        lines2 = tr.transform_sse_line(
            'data:{"id":"1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"ls\\"}"}}]},"finish_reason":"tool_calls"}],"usage":null}'
        )
        self.assertEqual(len(lines2), 1)
        self.assertIn("functionCall", lines2[0])
        self.assertIn('"cmd": "ls"', lines2[0])

    def test_openai_developer_role_and_ir_argument_sync(self):
        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "developer", "content": "Never leak secrets."},
                {"role": "user", "content": "Hi"},
            ],
        }
        anthropic_req = translate_request(payload, "openai", "anthropic")
        self.assertEqual(anthropic_req["system"], "Never leak secrets.")

        ir = OpenAIProtocolAdapter().parse_request(
            {
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "bash", "arguments": '{"command": "secret"}'},
                            }
                        ],
                    }
                ],
            }
        )
        ir.messages[0].tool_calls[0].arguments = {"command": "redacted"}
        rendered = OpenAIProtocolAdapter().render_request(ir)
        self.assertIn("redacted", rendered["messages"][0]["tool_calls"][0]["function"]["arguments"])

    def test_mcp_direct_dict_and_top_level_allowed_tools(self):
        mcp = to_mcp_tool_call({"name": "bash", "arguments": {"command": "ls"}})
        self.assertEqual(mcp["params"]["name"], "bash")
        self.assertEqual(mcp["params"]["arguments"], {"command": "ls"})

        call = parse_tool_call(
            '<invoke name="bash"><parameter name="command">ls</parameter></invoke>',
            allowed_tools=["bash"],
        )
        self.assertEqual(call.name, "bash")

        with self.assertRaises(ToolError):
            parse_tool_call("$ rm -rf /", allow_shell_fallback=True, allowed_tools=["read_file"])

    def test_raw_cdata_arithmetic_and_python_utf8_unescape(self):
        raw = RawToolCall(
            name="write_file",
            raw_args='<parameter name="code"><![CDATA[x = 1]]></parameter><parameter name="path">a.py</parameter>',
            raw_source="",
        )
        args = raw.parse_args()
        self.assertEqual(args["code"], "x = 1")
        self.assertEqual(args["path"], "a.py")

        calls = extract_python_function_calls('say(msg="Привет\\nмир")')
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args["msg"], "Привет\nмир")

    def test_canonicalize_non_dict_and_registry_validation(self):
        res = canonicalize_tool_calls(
            ["not_a_dict", {"id": "1", "function": {"name": "b", "arguments": "{}"}}]
        )
        self.assertEqual(len(res), 2)

        with self.assertRaises(ValueError):
            ProtocolRegistry.register_alias("bad_alias", "nonexistent_proto")
        with self.assertRaises(ValueError):
            ProtocolRegistry.register_alias("openai", "anthropic")


if __name__ == "__main__":
    unittest.main()

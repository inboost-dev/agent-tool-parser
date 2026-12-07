# agent-tool-parser

[![PyPI version](https://img.shields.io/badge/pypi-v0.2.1-blue.svg)](https://pypi.org/project/agent-tool-parser/)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://pypi.org/)
[![Crates.io](https://img.shields.io/badge/crates.io-v0.2.1-orange.svg)](https://crates.io/crates/agent-tool-parser-core)
[![Rust](https://img.shields.io/badge/rust-1.75%2B-red.svg)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)]()

Extracts tool calls from LLM text, repairs broken JSON, sanitizes tool schemas, and translates wire formats across OpenAI, Anthropic, Gemini, and MCP.

Runs in pure Python with zero runtime dependencies, or uses the compiled Rust extension (PyO3) when installed. Also ships C-ABI, Go (`cgo`), and WebAssembly bindings.

> Agent-readable index: see [llms.txt](llms.txt) for exact signatures, types, and file paths.

---

## Install

```bash
pip install agent-tool-parser
```

Optional extras:

```bash
pip install "agent-tool-parser[fast]"   # adds orjson for faster pure-Python JSON
pip install "agent-tool-parser[all]"    # adds orjson and json-repair
```

---

## 3-Line Example

```python
from agent_tool_parser import parse_tool_call

raw_output = """
<think>Checking test suite before creating commit...</think>
<｜tool call begin｜>function=bash<｜tool sep｜>{"command": "pytest tests/"}<｜tool call end｜>
"""

call = parse_tool_call(raw_output)
print(call.name)             # "bash"
print(call.args)             # {"command": "pytest tests/"}
print(call.is_verification)  # True
```

---

## Quick Lookup (Humans & Coding Agents)

| Task | Function / Class | Signature / Input | Return Value |
| :--- | :--- | :--- | :--- |
| Parse 1 call (strict) | `parse_tool_call` | `(text: str, *, allowed_tools=None) -> ToolCall` | `ToolCall` or raises `ToolError` |
| Parse all calls (strict) | `parse_tool_calls` | `(text: str, *, allowed_tools=None) -> list[ToolCall]` | `list[ToolCall]` or raises `ToolError` |
| Parse 1 call (safe) | `try_parse_tool_call` | `(text: str, *, allowed_tools=None) -> ToolCall \| None` | `ToolCall` or `None` |
| Parse all calls (safe) | `try_parse_tool_calls` | `(text: str, *, allowed_tools=None) -> list[ToolCall]` | `list[ToolCall]` (`[]` if none) |
| Stream tokens | `StreamingToolParser` | `.feed(chunk: str) -> list[StreamEvent]` | Events (`text`, `thinking`, `tool_call_*`) |
| Repair broken JSON | `safe_json_loads` | `(s: str, default=None) -> Any` | Parsed JSON or `default` |
| Fix Gemini schemas | `sanitize_tool_schema_for_gemini` | `(schema: dict) -> dict` | Gemini-safe JSON Schema |
| Enforce OpenAI strict | `sanitize_tool_schema_for_openai` | `(schema: dict, strict: bool = True) -> dict` | Strict JSON Schema |
| Translate request | `translate_request` | `(payload, from_format, to_format, ...)` | Translated request `dict` |
| Translate response | `translate_response` | `(payload, from_format, to_format, ...)` | Translated response `dict` |
| Translate SSE line | `create_streaming_transformer` | `(from_format, to_format).transform_sse_line(line)` | `list[str]` SSE lines |
| Bridge to MCP call | `to_mcp_tool_call` | `(output: str \| dict) -> dict` | MCP JSON-RPC 2.0 `tools/call` |
| Format MCP result | `to_mcp_call_result` | `(content: Any, is_error: bool = False) -> dict` | MCP `CallToolResult` |
| A2A audit headers | `ToolMetadata.to_headers` | `(prefix: str = "x-a2a-") -> dict[str, str]` | Sanitized HTTP headers |
| Stabilize KV-cache | `canonicalize_tool_calls` | `(tool_calls: list[dict]) -> list[dict]` | Sorted-key `tool_calls` |
| Classify tool action | `categorize_tool` | `(name: str, args: dict \| None = None)` | `ToolCategory` enum |

---

## Common Workflows

### 1. Extract Tool Calls from Mixed Model Output

Models often emit chain-of-thought blocks (`<think>...</think>`), XML tags, Python-style calls, or unescaped quotes inside shell commands.

```python
from agent_tool_parser import try_parse_tool_calls

raw_output = """
Evaluating file modifications.
<tool_use>
  <name>edit_file</name>
  <arguments>{"path": "src/auth.py", "patch": "def verify():\n    return True\n"}</arguments>
</tool_use>
"""

for call in try_parse_tool_calls(raw_output):
    print(call.name, call.args)
```

Pass `allowed_tools={"read_file", "edit_file"}` to ignore any tool name outside your allowlist.

### 2. Stream Events Token-by-Token

Feed token chunks as they arrive from an inference stream. `StreamingToolParser` emits events as soon as a tool name appears, so you can warm up a sandbox or ask for user approval before arguments finish generating.

```python
from agent_tool_parser import StreamingToolParser

parser = StreamingToolParser(allowed_tools={"bash", "read_file"})

async for chunk in model_token_stream:
    for event in parser.feed(chunk.text):
        if event.is_text:
            await stream_to_client(event.text)
        elif event.is_thinking:
            await stream_thoughts_to_ui(event.thinking)
        elif event.is_tool_call_started:
            await prepare_sandbox(event.tool_name)
        elif event.is_tool_call_arguments_chunk:
            await stream_argument_delta(event.delta)
        elif event.is_tool_call_completed:
            await dispatch_tool_execution(event.tool_call)

# Flush any truncated call if the stream ended mid-generation:
for event in parser.finish():
    if event.is_tool_call_completed:
        await dispatch_tool_execution(event.tool_call)
```

### 3. Translate Between OpenAI, Anthropic, and Gemini

Translate requests, responses, and SSE stream lines without extra SDKs. Works with built-in provider aliases (`copilot`, `cursor`, `opencode`, `deepseek`, `mistral`, `vllm`, `ollama`, `azure`).

```python
from agent_tool_parser import (
    translate_request,
    translate_response,
    create_streaming_transformer,
)

gemini_req = translate_request(
    openai_request,
    from_format="openai",
    to_format="gemini",
    override_model="gemini-2.5-pro",
)

openai_resp = translate_response(
    gemini_resp,
    from_format="gemini",
    to_format="openai",
    model="gpt-4o",
)

transformer = create_streaming_transformer(
    from_format="gemini",
    to_format="openai",
    model="gpt-4o",
)
for out_line in transformer.transform_sse_line(incoming_sse_line):
    yield out_line
```

### 4. Sanitize Tool Schemas

Pydantic and OpenAPI schemas often trigger `400 Bad Request` on Gemini because Gemini rejects `$schema`, `$defs`, `$ref`, `default`, `examples`, and `anyOf`.

```python
from agent_tool_parser import sanitize_tool_schema_for_gemini, sanitize_tool_schema_for_openai

safe_gemini = sanitize_tool_schema_for_gemini(raw_pydantic_schema)
safe_openai = sanitize_tool_schema_for_openai(raw_schema, strict=True)
```

### 5. Bridge to MCP and A2A Headers

Convert raw tool outputs or OpenAI dicts to MCP JSON-RPC 2.0 `tools/call` payloads, and attach `x-a2a-*` metadata headers across agent handoffs.

```python
from agent_tool_parser import (
    to_mcp_tool_call,
    to_mcp_call_result,
    convert_tool_definitions,
    ToolMetadata,
)

mcp_rpc = to_mcp_tool_call(
    '<tool_call>{"name": "read_file", "arguments": {"path": "main.py"}}</tool_call>'
)

mcp_res = to_mcp_call_result({"status": "saved", "bytes": 1024})
gemini_tools = convert_tool_definitions(mcp_tools, from_format="mcp", to_format="gemini")

meta = ToolMetadata(
    caller_agent="agent-supervisor",
    requires_approval=True,
    is_mutation=True,
    security_level="restricted",
    custom_annotations={"tenant": "prod-eu"},
)
headers = meta.to_headers(prefix="x-a2a-")
```

### 6. Keep KV-Caches Warm and Inspect Actions

Permuted JSON argument keys break prefix KV-caches in vLLM and SGLang. Canonicalize `tool_calls` before appending them back to message history, and inspect `.is_mutation` / `.is_verification` before running commands.

```python
from agent_tool_parser import canonicalize_tool_calls, parse_tool_call

messages[-1]["tool_calls"] = canonicalize_tool_calls(messages[-1]["tool_calls"])

call = parse_tool_call(model_output)
if call.is_mutation:
    require_confirmation(call)
if call.is_verification:
    log_test_run(call)
```

Note: chained shell commands (`pytest && rm -rf /`) are flagged as mutations (`is_mutation=True`, `is_verification=False`), not as safe test runs.

---

## Multi-Language Bindings

### Go (`cgo`)

```go
package main

import (
    "fmt"
    "log"
    agenttoolparser "github.com/inboost-dev/agent-tool-parser/bindings/go/agenttoolparser"
)

func main() {
    raw := `<｜tool calls begin｜><｜tool call begin｜>function=search<｜tool sep｜>{"pattern": "parse", "path": "."}<｜tool call end｜><｜tool calls end｜>`
    call, err := agenttoolparser.ParseToolCall(raw)
    if err != nil {
        log.Fatal(err)
    }
    fmt.Printf("Tool: %s, Args: %v\n", call.Name, call.Args)
}
```

### Rust

```rust
use agent_tool_parser_core::parse_tool_call;

fn main() {
    let raw = "<invoke name=\"bash\"><parameter name=\"cmd\">git status</parameter></invoke>";
    let call = parse_tool_call(raw).expect("Valid tool invocation");
    println!("Tool: {}, Args: {:?}", call.name, call.args);
}
```

### C / C++ (`agent_tool_parser.h`)

```c
#include "agent_tool_parser.h"
#include <stdio.h>

int main() {
    const char* raw = "<invoke name=\"bash\"><parameter name=\"cmd\">pwd</parameter></invoke>";
    ATPToolCall* call = atp_parse_tool_call(raw);
    if (call) {
        printf("Tool: %s\nArguments: %s\n", call->name, call->args_json);
        atp_free_tool_call(call);
    }
    return 0;
}
```

---

## Supported Formats

| Format | Example |
| :--- | :--- |
| Anthropic XML | `<tool_use><name>read_file</name><arguments>{"path": "src/core.py"}</arguments></tool_use>` |
| OpenAI JSON | `{"tool_calls": [{"type": "function", "function": {"name": "search", "arguments": "{...}"}}]}` |
| Qwen / Open-Weights XML | `<function=search><parameter=query>vector</parameter></function>` |
| Container Tags | `<tool_call><function=search>...</function></tool_call>` |
| DeepSeek Native | `<｜tool call begin｜>function=bash<｜tool sep｜>{"command": "pytest"}<｜tool call end｜>` |
| DeepSeek DSML | `<｜DSML｜tool name=search><｜DSML｜parameter name=query>vector</｜DSML｜parameter>` |
| Qwen-Agent Tokens | `<\|action_start\|><\|action_name\|>run<\|action_args\|>{"script": "main.py"}<\|action_end\|>` |
| Llama 3.1+ Python Tag | `<\|python_tag\|>bash.call(command="pytest")` |
| Mistral Tool Calls | `[TOOL_CALLS] [{"name": "search", "arguments": {"query": "vector"}}]` |
| Python Call Syntax | `read_file(path="src/main.py", offset=10)` |
| ReAct Notation | `Action: bash\nAction Input: pytest` |
| Hermes 2/3 XML | `<tool_call>{"name": "search", "arguments": {"query": "vector"}}</tool_call>` |
| Direct Parameter XML | `<tool_name>search</tool_name><query>vector</query>` |
| Markdown Fenced JSON | ````json\n{"tool": "bash", "command": "git status"}\n```` |
| XML CDATA Payloads | `<parameter name="patch"><![CDATA[def test():\n    assert True]]></parameter>` |
| Malformed JSON | `{'tool': 'bash', 'command': 'pytest', 'verbose': True,}` |
| Thinking Blocks | `<think>Analyzing context...</think>` (stripped before parsing) |

---

## Why Client-Side Parsing?

| Dimension | Client-Side (`agent-tool-parser`) | Constrained Decoding (XGrammar, Outlines) | Secondary LLM Pass |
| :--- | :--- | :--- | :--- |
| Execution boundary | Client runtime after generation | Inference sampler loop | Extra model request |
| API compatibility | Any HTTP/REST text stream | Needs direct logit access | Any text endpoint |
| Dependencies | Python stdlib (0 external deps) | PyTorch / CUDA / inference stack | Extra inference service |
| Format coverage | XML, DSML, Markdown JSON, Python AST, CDATA | JSON Schema / EBNF grammars | Prompt-dependent |

1. **Managed APIs**: Providers like OpenRouter, DeepSeek API, Groq, and Fireworks return text streams without custom logit samplers.
2. **Reasoning tokens**: Reasoning models emit `<think>...</think>` blocks before tool calls; client-side parsing strips thinking blocks cleanly.
3. **Code & shell payloads**: Tool arguments often contain multi-line scripts, diffs, or CDATA blocks where strict JSON escaping breaks.

---

## Repository Layout

```text
agent-tool-parser/
├── src/agent_tool_parser/          # Pure-Python engine (zero external runtime deps)
│   ├── _accelerated*.so            # Optional PyO3 compiled extension
│   └── __init__.py                 # Runtime dispatch (ACCELERATED flag)
├── crates/
│   ├── agent-tool-parser-core/     # Rust extraction engine
│   ├── agent-tool-parser-c/        # C-ABI library & agent_tool_parser.h
│   ├── agent-tool-parser-py/       # PyO3 Python extension
│   └── agent-tool-parser-wasm/     # WebAssembly bindings (wasm-bindgen)
├── bindings/go/agenttoolparser/    # Go cgo wrapper
├── tests/                          # Python & differential parity tests
└── llms.txt                        # Compact index for AI coding agents
```

- **Pure-Python fallback**: Set `AGENT_TOOL_PARSER_NO_EXT=1` (or omit the `.so`) to force the pure-Python engine.
- **Test coverage**: 202 Python unit and parity tests (run in both native PyO3 and pure-Python modes), 107 Rust workspace tests, and 9 Go C-ABI tests.

---

## Performance

Measured on Python 3.12 (AMD EPYC, single thread):

| Operation | Average Latency | Throughput |
| :--- | :---: | :---: |
| `translate_request` | 0.017 ms | ~58,000 ops/sec |
| `transform_chunk` | 0.003 ms | ~300,000 chunks/sec |
| DSML markup extraction | 0.038 ms | ~26,000 calls/sec |
| DeepSeek delimiter parsing | 0.024 ms | ~41,000 calls/sec |
| Markdown & malformed JSON repair | 0.015 ms | ~65,000 calls/sec |

---

## Contributing

Changes to parsing rules, format extractors, or cleaners must be applied to both the pure-Python reference engine and the Rust core (`crates/agent-tool-parser-core/`). See [CONTRIBUTING.md](CONTRIBUTING.md) for commit sign-off (`git commit -s`), linting, and test commands.

## Acknowledgments

- [@Rexllnia](https://github.com/Rexllnia) (SakikoTogawa) for reporting and contributing the UTF-8 multi-byte character boundary fix ([#2](https://github.com/inboost-dev/agent-tool-parser/issues/2), [#3](https://github.com/inboost-dev/agent-tool-parser/pull/3)), which led to full CJK and multilingual Unicode support in v0.2.0.

## Security & Disclaimer

`agent-tool-parser` is a **passive text parser**. It does not validate permissions, sandbox processes, or execute parsed commands. Always validate tool names, schemas, and arguments before execution. See [SECURITY.md](SECURITY.md) and [DISCLAIMER.md](DISCLAIMER.md).

## License

MIT License — see [LICENSE](LICENSE). Copyright (c) 2026 InBoost Team.

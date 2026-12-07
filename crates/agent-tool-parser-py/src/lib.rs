// Copyright (c) 2026 InBoost Team
// SPDX-License-Identifier: MIT

#![allow(unexpected_cfgs)]
#![allow(clippy::useless_conversion)]

use agent_tool_parser_core::{cleaners, ToolParser as CoreToolParser, ToolParserConfig};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pythonize::pythonize;
use std::collections::{HashMap, HashSet};

pyo3::create_exception!(_accelerated, ToolError, pyo3::exceptions::PyValueError);

#[pyclass(name = "ToolCall", module = "_accelerated")]
#[derive(Clone)]
pub struct PyToolCall {
    #[pyo3(get)]
    pub name: String,
    pub args_val: serde_json::Value,
    #[pyo3(get)]
    pub raw_source: String,
}

#[pymethods]
impl PyToolCall {
    #[new]
    #[pyo3(signature = (name, args=None, raw_source=String::new()))]
    fn new<'py>(
        _py: Python<'py>,
        name: String,
        args: Option<Bound<'py, PyAny>>,
        raw_source: String,
    ) -> PyResult<Self> {
        let args_val = if let Some(a) = args {
            pythonize::depythonize(&a)
                .unwrap_or_else(|_| serde_json::Value::Object(serde_json::Map::new()))
        } else {
            serde_json::Value::Object(serde_json::Map::new())
        };
        Ok(Self {
            name,
            args_val,
            raw_source,
        })
    }

    #[getter]
    fn args<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        pythonize(py, &self.args_val).map_err(|e| ToolError::new_err(e.to_string()))
    }

    #[getter]
    fn category(&self) -> &'static str {
        agent_tool_parser_core::semantics::categorize_tool(&self.name, Some(&self.args_val))
            .as_str()
    }

    #[getter]
    fn normalized_name(&self) -> String {
        agent_tool_parser_core::semantics::normalize_tool_name(&self.name)
    }

    #[getter]
    fn normalized_args<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let norm = agent_tool_parser_core::semantics::normalize_tool_args(&self.args_val);
        pythonize(py, &norm).map_err(|e| ToolError::new_err(e.to_string()))
    }

    #[getter]
    fn is_mutation(&self) -> bool {
        agent_tool_parser_core::semantics::is_mutation_tool(&self.name, Some(&self.args_val))
    }

    #[getter]
    fn is_verification(&self) -> bool {
        agent_tool_parser_core::semantics::is_verification_tool(&self.name, Some(&self.args_val))
    }

    #[getter]
    fn is_execution(&self) -> bool {
        agent_tool_parser_core::semantics::is_execution_tool(&self.name)
    }

    #[getter]
    fn is_read(&self) -> bool {
        agent_tool_parser_core::semantics::is_read_tool(&self.name)
    }

    #[getter]
    fn is_search(&self) -> bool {
        agent_tool_parser_core::semantics::is_search_tool(&self.name)
    }

    #[getter]
    fn is_submit(&self) -> bool {
        agent_tool_parser_core::semantics::is_submit_tool(&self.name)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("name", &self.name)?;
        dict.set_item("args", self.args(py)?)?;
        dict.set_item("raw_source", &self.raw_source)?;
        dict.set_item("category", self.category())?;
        Ok(dict)
    }

    fn to_canonical_json(&self) -> String {
        agent_tool_parser_core::canonical::canonical_json_dumps(&self.args_val)
    }

    #[pyo3(signature = (call_id=None, canonical=true))]
    fn to_openai_tool_call<'py>(
        &self,
        py: Python<'py>,
        call_id: Option<String>,
        canonical: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let id = call_id.unwrap_or_else(|| format!("call_{}", self.name));
        let arguments = if canonical {
            self.to_canonical_json()
        } else {
            serde_json::to_string(&self.args_val).unwrap_or_default()
        };

        let dict = PyDict::new_bound(py);
        dict.set_item("id", id)?;
        dict.set_item("type", "function")?;

        let func = PyDict::new_bound(py);
        func.set_item("name", &self.name)?;
        func.set_item("arguments", arguments)?;

        dict.set_item("function", func)?;
        Ok(dict)
    }

    fn __repr__<'py>(&self, py: Python<'py>) -> PyResult<String> {
        let name_repr = self.name.to_object(py).bind(py).repr()?.to_string();
        let cat_repr = self.category().to_object(py).bind(py).repr()?.to_string();
        let args_repr = self.args(py)?.repr()?.to_string();
        Ok(format!(
            "ToolCall(name={}, category={}, args={})",
            name_repr, cat_repr, args_repr
        ))
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.name == other.name
            && self.args_val == other.args_val
            && self.raw_source == other.raw_source
    }
}

impl PyToolCall {
    fn from_core(tc: agent_tool_parser_core::ToolCall) -> Self {
        Self {
            name: tc.name,
            args_val: tc.args,
            raw_source: tc.raw_source,
        }
    }
}

fn extract_string_set(obj: Option<Bound<'_, PyAny>>) -> PyResult<Option<HashSet<String>>> {
    let Some(any) = obj else {
        return Ok(None);
    };
    let iter = any.iter()?;
    let mut set = HashSet::new();
    for item in iter {
        let s: String = item?.extract()?;
        set.insert(s);
    }
    Ok(Some(set))
}

fn build_parser_config(
    allowed_tools: Option<Bound<'_, PyAny>>,
    tool_aliases: Option<HashMap<String, String>>,
    param_aliases: Option<HashMap<String, String>>,
    code_param_keys: Option<Bound<'_, PyAny>>,
    strip_thinking: bool,
    allow_shell_fallback: bool,
) -> PyResult<ToolParserConfig> {
    let mut config = ToolParserConfig::default();
    if let Some(at) = extract_string_set(allowed_tools)? {
        config.allowed_tools = Some(at);
    }
    if let Some(ta) = tool_aliases {
        for (k, v) in ta {
            config
                .tool_aliases
                .insert(k.to_lowercase(), v.to_lowercase());
        }
    }
    if let Some(pa) = param_aliases {
        for (k, v) in pa {
            config.param_aliases.insert(k.to_lowercase(), v);
        }
    }
    if let Some(cp) = extract_string_set(code_param_keys)? {
        config.code_param_keys = cp;
    }
    config.strip_thinking = strip_thinking;
    config.allow_shell_fallback = allow_shell_fallback;
    Ok(config)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    text,
    allowed_tools=None,
    tool_aliases=None,
    param_aliases=None,
    code_param_keys=None,
    strip_thinking=true,
    allow_shell_fallback=false
))]
fn parse_tool_call(
    py: Python<'_>,
    text: &str,
    allowed_tools: Option<Bound<'_, PyAny>>,
    tool_aliases: Option<HashMap<String, String>>,
    param_aliases: Option<HashMap<String, String>>,
    code_param_keys: Option<Bound<'_, PyAny>>,
    strip_thinking: bool,
    allow_shell_fallback: bool,
) -> PyResult<PyToolCall> {
    let config = build_parser_config(
        allowed_tools,
        tool_aliases,
        param_aliases,
        code_param_keys,
        strip_thinking,
        allow_shell_fallback,
    )?;
    py.allow_threads(|| {
        CoreToolParser::with_config(config)
            .parse(text)
            .map(PyToolCall::from_core)
            .map_err(|e| ToolError::new_err(e.message))
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    text,
    allowed_tools=None,
    tool_aliases=None,
    param_aliases=None,
    code_param_keys=None,
    strip_thinking=true,
    allow_shell_fallback=false
))]
fn parse_tool_calls(
    py: Python<'_>,
    text: &str,
    allowed_tools: Option<Bound<'_, PyAny>>,
    tool_aliases: Option<HashMap<String, String>>,
    param_aliases: Option<HashMap<String, String>>,
    code_param_keys: Option<Bound<'_, PyAny>>,
    strip_thinking: bool,
    allow_shell_fallback: bool,
) -> PyResult<Vec<PyToolCall>> {
    let config = build_parser_config(
        allowed_tools,
        tool_aliases,
        param_aliases,
        code_param_keys,
        strip_thinking,
        allow_shell_fallback,
    )?;
    py.allow_threads(|| {
        CoreToolParser::with_config(config)
            .parse_calls(text)
            .map(|list| list.into_iter().map(PyToolCall::from_core).collect())
            .map_err(|e| ToolError::new_err(e.message))
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    text,
    allowed_tools=None,
    tool_aliases=None,
    param_aliases=None,
    code_param_keys=None,
    strip_thinking=true,
    allow_shell_fallback=false
))]
fn try_parse_tool_call(
    py: Python<'_>,
    text: &str,
    allowed_tools: Option<Bound<'_, PyAny>>,
    tool_aliases: Option<HashMap<String, String>>,
    param_aliases: Option<HashMap<String, String>>,
    code_param_keys: Option<Bound<'_, PyAny>>,
    strip_thinking: bool,
    allow_shell_fallback: bool,
) -> PyResult<Option<PyToolCall>> {
    let config = build_parser_config(
        allowed_tools,
        tool_aliases,
        param_aliases,
        code_param_keys,
        strip_thinking,
        allow_shell_fallback,
    )?;
    Ok(py.allow_threads(|| {
        CoreToolParser::with_config(config)
            .try_parse(text)
            .map(PyToolCall::from_core)
    }))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    text,
    allowed_tools=None,
    tool_aliases=None,
    param_aliases=None,
    code_param_keys=None,
    strip_thinking=true,
    allow_shell_fallback=false
))]
fn try_parse_tool_calls(
    py: Python<'_>,
    text: &str,
    allowed_tools: Option<Bound<'_, PyAny>>,
    tool_aliases: Option<HashMap<String, String>>,
    param_aliases: Option<HashMap<String, String>>,
    code_param_keys: Option<Bound<'_, PyAny>>,
    strip_thinking: bool,
    allow_shell_fallback: bool,
) -> PyResult<Vec<PyToolCall>> {
    let config = build_parser_config(
        allowed_tools,
        tool_aliases,
        param_aliases,
        code_param_keys,
        strip_thinking,
        allow_shell_fallback,
    )?;
    Ok(py.allow_threads(|| {
        CoreToolParser::with_config(config)
            .try_parse_calls(text)
            .into_iter()
            .map(PyToolCall::from_core)
            .collect()
    }))
}

#[pyfunction]
#[pyo3(signature = (s, default=None))]
fn safe_json_loads<'py>(
    py: Python<'py>,
    s: &str,
    default: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    match cleaners::safe_json_loads(s) {
        Some(val) => pythonize(py, &val).map_err(|e| PyValueError::new_err(e.to_string())),
        None => match default {
            Some(d) => Ok(d),
            None => Ok(py.None().into_bound(py)),
        },
    }
}

#[pyfunction]
fn clean_json_str(py: Python<'_>, s: &str) -> String {
    py.allow_threads(|| cleaners::clean_json_str(s))
}

#[pyfunction]
fn repair_unescaped_quotes(py: Python<'_>, s: &str) -> String {
    py.allow_threads(|| cleaners::repair_unescaped_quotes(s))
}

#[pyfunction]
fn detect_vector_engine() -> &'static str {
    agent_tool_parser_core::detect_vector_engine().as_str()
}

#[pyfunction]
fn normalize_truncated_json_prefix(s: &str) -> String {
    cleaners::normalize_truncated_json_prefix(s).into_owned()
}

#[pyfunction]
fn extract_json_objects(py: Python<'_>, text: &str) -> Vec<String> {
    py.allow_threads(|| cleaners::extract_json_objects(text))
}

#[pyfunction]
fn strip_thinking(py: Python<'_>, text: &str) -> String {
    py.allow_threads(|| cleaners::strip_thinking(text))
}

#[pyfunction]
fn canonicalize_arguments_string(s: &str) -> String {
    agent_tool_parser_core::canonicalize_arguments_string(s)
}

#[pyfunction]
fn canonical_json_dumps<'py>(_py: Python<'py>, obj: Bound<'py, PyAny>) -> PyResult<String> {
    let val: serde_json::Value =
        pythonize::depythonize(&obj).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(agent_tool_parser_core::canonical_json_dumps(&val))
}

#[pyfunction]
fn canonical_sort_keys<'py>(
    py: Python<'py>,
    obj: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let val: serde_json::Value =
        pythonize::depythonize(&obj).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let sorted = agent_tool_parser_core::canonical_sort_keys(&val);
    pythonize(py, &sorted).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyclass(name = "ToolParser", module = "_accelerated")]
pub struct PyToolParser {
    inner: CoreToolParser,
}

#[pymethods]
impl PyToolParser {
    #[new]
    #[pyo3(signature = (
        allowed_tools=None,
        tool_aliases=None,
        param_aliases=None,
        code_param_keys=None,
        strip_thinking=true,
        allow_shell_fallback=false
    ))]
    fn new(
        allowed_tools: Option<Bound<'_, PyAny>>,
        tool_aliases: Option<HashMap<String, String>>,
        param_aliases: Option<HashMap<String, String>>,
        code_param_keys: Option<Bound<'_, PyAny>>,
        strip_thinking: bool,
        allow_shell_fallback: bool,
    ) -> PyResult<Self> {
        let config = build_parser_config(
            allowed_tools,
            tool_aliases,
            param_aliases,
            code_param_keys,
            strip_thinking,
            allow_shell_fallback,
        )?;

        Ok(Self {
            inner: CoreToolParser::with_config(config),
        })
    }

    fn parse(&self, py: Python<'_>, text: &str) -> PyResult<PyToolCall> {
        py.allow_threads(|| {
            self.inner
                .parse(text)
                .map(PyToolCall::from_core)
                .map_err(|e| ToolError::new_err(e.message))
        })
    }

    fn parse_calls(&self, py: Python<'_>, text: &str) -> PyResult<Vec<PyToolCall>> {
        py.allow_threads(|| {
            self.inner
                .parse_calls(text)
                .map(|list| list.into_iter().map(PyToolCall::from_core).collect())
                .map_err(|e| ToolError::new_err(e.message))
        })
    }

    fn parse_all(&self, py: Python<'_>, text: &str) -> PyResult<Vec<PyToolCall>> {
        self.parse_calls(py, text)
    }

    fn parse_many(&self, py: Python<'_>, text: &str) -> PyResult<Vec<PyToolCall>> {
        self.parse_calls(py, text)
    }

    fn try_parse(&self, py: Python<'_>, text: &str) -> Option<PyToolCall> {
        py.allow_threads(|| self.inner.try_parse(text).map(PyToolCall::from_core))
    }

    fn try_parse_calls(&self, py: Python<'_>, text: &str) -> Vec<PyToolCall> {
        py.allow_threads(|| {
            self.inner
                .try_parse_calls(text)
                .into_iter()
                .map(PyToolCall::from_core)
                .collect()
        })
    }

    fn try_parse_all(&self, py: Python<'_>, text: &str) -> Vec<PyToolCall> {
        self.try_parse_calls(py, text)
    }

    fn try_parse_many(&self, py: Python<'_>, text: &str) -> Vec<PyToolCall> {
        self.try_parse_calls(py, text)
    }
}

#[pyclass(name = "RawToolCall", module = "_accelerated")]
#[derive(Clone)]
pub struct PyRawToolCall {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub raw_args: String,
    #[pyo3(get)]
    pub raw_source: String,
    #[pyo3(get)]
    pub call_id: Option<String>,
}

#[pymethods]
impl PyRawToolCall {
    #[new]
    #[pyo3(signature = (name, raw_args, raw_source, call_id=None))]
    fn new(name: String, raw_args: String, raw_source: String, call_id: Option<String>) -> Self {
        Self {
            name,
            raw_args,
            raw_source,
            call_id,
        }
    }

    fn parse_args<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let raw =
            agent_tool_parser_core::RawToolCall::new(&self.name, &self.raw_args, &self.raw_source);
        let val = raw
            .parse_args()
            .map_err(|e| ToolError::new_err(e.message))?;
        pythonize(py, &val).map_err(|e| ToolError::new_err(e.to_string()))
    }

    fn to_tool_call(&self) -> PyResult<PyToolCall> {
        let raw =
            agent_tool_parser_core::RawToolCall::new(&self.name, &self.raw_args, &self.raw_source);
        let tc = raw
            .to_tool_call()
            .map_err(|e| ToolError::new_err(e.message))?;
        Ok(PyToolCall::from_core(tc))
    }

    fn __repr__(&self) -> String {
        format!(
            "RawToolCall(name={:?}, raw_args={:?})",
            self.name, self.raw_args
        )
    }
}

#[pyfunction]
fn extract_raw_tool_calls(py: Python<'_>, text: &str) -> Vec<PyRawToolCall> {
    py.allow_threads(|| {
        agent_tool_parser_core::extract_raw_tool_calls(text)
            .into_iter()
            .map(|r| PyRawToolCall {
                name: r.name,
                raw_args: r.raw_args,
                raw_source: r.raw_source,
                call_id: r.call_id,
            })
            .collect()
    })
}

#[pyfunction]
fn try_extract_raw_tool_call(py: Python<'_>, text: &str) -> Option<PyRawToolCall> {
    extract_raw_tool_calls(py, text).into_iter().next()
}

#[pyclass(name = "StreamEvent", module = "_accelerated")]
#[derive(Clone)]
pub struct PyStreamEvent {
    #[pyo3(get)]
    pub event_type: String,
    #[pyo3(get)]
    pub text: Option<String>,
    #[pyo3(get)]
    pub thinking: Option<String>,
    #[pyo3(get)]
    pub name: Option<String>,
    #[pyo3(get)]
    pub call_id: Option<String>,
    #[pyo3(get)]
    pub delta: Option<String>,
    #[pyo3(get)]
    pub tool_call: Option<PyToolCall>,
}

impl PyStreamEvent {
    fn from_core(e: agent_tool_parser_core::StreamEvent) -> Self {
        match e {
            agent_tool_parser_core::StreamEvent::Text(t) => Self {
                event_type: "text".to_string(),
                text: Some(t),
                thinking: None,
                name: None,
                call_id: None,
                delta: None,
                tool_call: None,
            },
            agent_tool_parser_core::StreamEvent::Thinking(t) => Self {
                event_type: "thinking".to_string(),
                text: None,
                thinking: Some(t),
                name: None,
                call_id: None,
                delta: None,
                tool_call: None,
            },
            agent_tool_parser_core::StreamEvent::ToolCallStarted { name, call_id } => Self {
                event_type: "tool_call_started".to_string(),
                text: None,
                thinking: None,
                name: Some(name),
                call_id,
                delta: None,
                tool_call: None,
            },
            agent_tool_parser_core::StreamEvent::ToolCallArgumentsChunk { name, delta } => Self {
                event_type: "tool_call_arguments_chunk".to_string(),
                text: None,
                thinking: None,
                name: Some(name),
                call_id: None,
                delta: Some(delta),
                tool_call: None,
            },
            agent_tool_parser_core::StreamEvent::ToolCallCompleted(tc) => Self {
                event_type: "tool_call_completed".to_string(),
                text: None,
                thinking: None,
                name: None,
                call_id: None,
                delta: None,
                tool_call: Some(PyToolCall::from_core(tc)),
            },
        }
    }
}

#[pymethods]
impl PyStreamEvent {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        event_type,
        text=None,
        thinking=None,
        name=None,
        call_id=None,
        delta=None,
        tool_call=None,
        content=None,
        tool_name=None,
    ))]
    fn new(
        event_type: String,
        mut text: Option<String>,
        mut thinking: Option<String>,
        mut name: Option<String>,
        call_id: Option<String>,
        mut delta: Option<String>,
        tool_call: Option<PyToolCall>,
        content: Option<String>,
        tool_name: Option<String>,
    ) -> Self {
        if let Some(c) = content {
            match event_type.as_str() {
                "thinking" => thinking = Some(c),
                "text" => text = Some(c),
                "tool_call_arguments_chunk" => delta = Some(c),
                _ => {}
            }
        }
        if tool_name.is_some() && name.is_none() {
            name = tool_name;
        }
        Self {
            event_type,
            text,
            thinking,
            name,
            call_id,
            delta,
            tool_call,
        }
    }

    #[getter]
    fn is_text(&self) -> bool {
        self.event_type == "text"
    }

    #[getter]
    fn is_thinking(&self) -> bool {
        self.event_type == "thinking"
    }

    #[getter]
    fn is_tool_call_started(&self) -> bool {
        self.event_type == "tool_call_started"
    }

    #[getter]
    fn is_tool_call_arguments_chunk(&self) -> bool {
        self.event_type == "tool_call_arguments_chunk"
    }

    #[getter]
    fn is_tool_call_completed(&self) -> bool {
        self.event_type == "tool_call_completed"
    }

    #[getter]
    fn is_tool_call(&self) -> bool {
        matches!(
            self.event_type.as_str(),
            "tool_call_started" | "tool_call_arguments_chunk" | "tool_call_completed"
        )
    }

    #[getter]
    fn content(&self) -> String {
        if let Some(ref t) = self.text {
            t.clone()
        } else if let Some(ref th) = self.thinking {
            th.clone()
        } else if let Some(ref d) = self.delta {
            d.clone()
        } else {
            String::new()
        }
    }

    #[getter]
    fn tool_name(&self) -> Option<String> {
        if let Some(ref n) = self.name {
            Some(n.clone())
        } else {
            self.tool_call.as_ref().map(|tc| tc.name.clone())
        }
    }

    fn __repr__(&self) -> String {
        format!("StreamEvent(type={:?})", self.event_type)
    }
}

#[pyclass(name = "StreamingToolParser", module = "_accelerated")]
pub struct PyStreamingToolParser {
    inner: agent_tool_parser_core::StreamingToolParser,
}

#[pymethods]
impl PyStreamingToolParser {
    #[new]
    #[pyo3(signature = (
        allowed_tools=None,
        tool_aliases=None,
        param_aliases=None,
        allow_shell_fallback=false,
    ))]
    fn new(
        allowed_tools: Option<Bound<'_, PyAny>>,
        tool_aliases: Option<HashMap<String, String>>,
        param_aliases: Option<HashMap<String, String>>,
        allow_shell_fallback: bool,
    ) -> PyResult<Self> {
        let config = build_parser_config(
            allowed_tools,
            tool_aliases,
            param_aliases,
            None,
            true,
            allow_shell_fallback,
        )?;

        Ok(Self {
            inner: agent_tool_parser_core::StreamingToolParser::with_config(config),
        })
    }

    fn feed(&mut self, py: Python<'_>, chunk: &str) -> Vec<PyStreamEvent> {
        py.allow_threads(|| {
            self.inner
                .feed(chunk)
                .into_iter()
                .map(PyStreamEvent::from_core)
                .collect()
        })
    }

    fn finish(&mut self, py: Python<'_>) -> Vec<PyStreamEvent> {
        py.allow_threads(|| {
            self.inner
                .finish()
                .into_iter()
                .map(PyStreamEvent::from_core)
                .collect()
        })
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pyfunction]
#[pyo3(signature = (name, args=None))]
fn categorize_tool<'py>(name: &str, args: Option<Bound<'py, PyAny>>) -> &'static str {
    let args_val = args.and_then(|a| pythonize::depythonize(&a).ok());
    agent_tool_parser_core::semantics::categorize_tool(name, args_val.as_ref()).as_str()
}

#[pyfunction]
fn normalize_tool_name(raw_name: &str) -> String {
    agent_tool_parser_core::semantics::normalize_tool_name(raw_name)
}

#[pyfunction]
fn normalize_tool_args<'py>(
    py: Python<'py>,
    args: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let val: serde_json::Value = pythonize::depythonize(&args).unwrap_or(serde_json::Value::Null);
    let norm = agent_tool_parser_core::semantics::normalize_tool_args(&val);
    pythonize(py, &norm).map_err(|e| ToolError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (name, args=None))]
fn is_mutation_tool<'py>(name: &str, args: Option<Bound<'py, PyAny>>) -> bool {
    let args_val = args.and_then(|a| pythonize::depythonize(&a).ok());
    agent_tool_parser_core::semantics::is_mutation_tool(name, args_val.as_ref())
}

#[pyfunction]
fn is_execution_tool(name: &str) -> bool {
    agent_tool_parser_core::semantics::is_execution_tool(name)
}

#[pyfunction]
#[pyo3(signature = (name, args=None))]
fn is_verification_tool<'py>(name: &str, args: Option<Bound<'py, PyAny>>) -> bool {
    let args_val = args.and_then(|a| pythonize::depythonize(&a).ok());
    agent_tool_parser_core::semantics::is_verification_tool(name, args_val.as_ref())
}

#[pyfunction]
fn is_read_tool(name: &str) -> bool {
    agent_tool_parser_core::semantics::is_read_tool(name)
}

#[pyfunction]
fn is_search_tool(name: &str) -> bool {
    agent_tool_parser_core::semantics::is_search_tool(name)
}

#[pyfunction]
fn is_submit_tool(name: &str) -> bool {
    agent_tool_parser_core::semantics::is_submit_tool(name)
}

#[pymodule]
fn _accelerated(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ToolError", _py.get_type_bound::<ToolError>())?;
    m.add_class::<PyToolCall>()?;
    m.add_class::<PyToolParser>()?;
    m.add_class::<PyRawToolCall>()?;
    m.add_class::<PyStreamEvent>()?;
    m.add_class::<PyStreamingToolParser>()?;
    m.add_function(wrap_pyfunction!(parse_tool_call, m)?)?;
    m.add_function(wrap_pyfunction!(parse_tool_calls, m)?)?;
    m.add_function(wrap_pyfunction!(try_parse_tool_call, m)?)?;
    m.add_function(wrap_pyfunction!(try_parse_tool_calls, m)?)?;
    m.add_function(wrap_pyfunction!(extract_raw_tool_calls, m)?)?;
    m.add_function(wrap_pyfunction!(try_extract_raw_tool_call, m)?)?;
    m.add_function(wrap_pyfunction!(safe_json_loads, m)?)?;
    m.add_function(wrap_pyfunction!(clean_json_str, m)?)?;
    m.add_function(wrap_pyfunction!(repair_unescaped_quotes, m)?)?;
    m.add_function(wrap_pyfunction!(detect_vector_engine, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_truncated_json_prefix, m)?)?;

    m.add_function(wrap_pyfunction!(extract_json_objects, m)?)?;
    m.add_function(wrap_pyfunction!(strip_thinking, m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize_arguments_string, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_json_dumps, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_sort_keys, m)?)?;
    m.add_function(wrap_pyfunction!(categorize_tool, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_tool_name, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_tool_args, m)?)?;
    m.add_function(wrap_pyfunction!(is_mutation_tool, m)?)?;
    m.add_function(wrap_pyfunction!(is_execution_tool, m)?)?;
    m.add_function(wrap_pyfunction!(is_verification_tool, m)?)?;
    m.add_function(wrap_pyfunction!(is_read_tool, m)?)?;
    m.add_function(wrap_pyfunction!(is_search_tool, m)?)?;
    m.add_function(wrap_pyfunction!(is_submit_tool, m)?)?;
    Ok(())
}

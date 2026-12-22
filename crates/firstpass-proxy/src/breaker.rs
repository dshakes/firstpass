//! The `[breaker]` repeat-action detector: a pure function over the request body.
//!
//! What counts as a failed call depends on what the dialect can say:
//!
//! - Anthropic Messages: `tool_result` with `is_error: true`.
//! - Gemini: a `functionResponse` whose `response` has an `error` key (the documented convention
//!   for function failures, which Gemini CLI follows).
//! - OpenAI Chat (`tool_calls` / `role: "tool"`) and Responses (`function_call` /
//!   `function_call_output`) have no error marker, so identical consecutive calls count whatever
//!   their results say.
//!
//! A new human turn ends the streak, so a refused session recovers when the user says something:
//! a `user` message with no tool result in it, or a text block beside a tool result that is not a
//! `<system-reminder>`.

use std::borrow::Cow;

use serde_json::Value;

struct Call<'a> {
    id: Option<&'a str>,
    name: &'a str,
    args: Cow<'a, Value>,
    failed: bool,
    answered: bool,
}

/// How many identical failed tool calls the conversation ends in.
pub(crate) fn trailing_repeats(body: &Value) -> u32 {
    let mut calls = Vec::new();
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        messages.iter().for_each(|m| message(m, &mut calls));
    } else if let Some(input) = body.get("input").and_then(Value::as_array) {
        input.iter().for_each(|i| item(i, &mut calls));
    } else if let Some(contents) = body.get("contents").and_then(Value::as_array) {
        contents.iter().for_each(|c| content(c, &mut calls));
    }
    let Some(last) = calls.last() else {
        return 0;
    };
    let n = calls
        .iter()
        .rev()
        .take_while(|c| c.failed && c.name == last.name && c.args == last.args)
        .count();
    u32::try_from(n).unwrap_or(u32::MAX)
}

fn str_of<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn push<'a>(
    calls: &mut Vec<Call<'a>>,
    id: Option<&'a str>,
    name: Option<&'a str>,
    args: Option<&'a Value>,
    failed: bool,
) {
    // OpenAI sends arguments as a JSON string: compare what it says, not how it is spaced.
    let args = match args {
        Some(Value::String(s)) => serde_json::from_str(s)
            .map(Cow::Owned)
            .unwrap_or_else(|_| Cow::Owned(Value::String(s.clone()))),
        Some(v) => Cow::Borrowed(v),
        None => Cow::Owned(Value::Null),
    };
    calls.push(Call {
        id,
        name: name.unwrap_or_default(),
        args,
        failed,
        answered: false,
    });
}

/// How far back a tool result looks for its call. The request body is client input: an unbounded
/// search made N results cost N² and one large request could hold a worker for seconds. A result
/// further than this from its call is ignored, which can only under-count failures.
const RESULT_WINDOW: usize = 64;

/// Anthropic Messages and OpenAI Chat share `messages`.
fn message<'a>(m: &'a Value, calls: &mut Vec<Call<'a>>) {
    let role = str_of(m, "role");
    let blocks = m.get("content").and_then(Value::as_array);
    for b in blocks.into_iter().flatten() {
        match str_of(b, "type") {
            Some("tool_use") => push(
                calls,
                str_of(b, "id"),
                str_of(b, "name"),
                b.get("input"),
                false,
            ),
            Some("tool_result") => {
                let id = str_of(b, "tool_use_id");
                if let Some(c) = calls
                    .iter_mut()
                    .rev()
                    .take(RESULT_WINDOW)
                    .find(|c| c.id == id)
                {
                    c.failed = b.get("is_error").and_then(Value::as_bool) == Some(true);
                }
            }
            _ => {}
        }
    }
    for c in m
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let (f, key) = match c.get("custom") {
            Some(custom) => (Some(custom), "input"),
            None => (c.get("function"), "arguments"),
        };
        push(
            calls,
            str_of(c, "id"),
            f.and_then(|f| str_of(f, "name")),
            f.and_then(|f| f.get(key)),
            true,
        );
    }
    if role == Some("user") && human_turn(m.get("content")) {
        calls.clear();
    }
}

fn human_turn(content: Option<&Value>) -> bool {
    let Some(Value::Array(blocks)) = content else {
        return content.is_some();
    };
    if !blocks
        .iter()
        .any(|b| str_of(b, "type") == Some("tool_result"))
    {
        return !blocks.is_empty();
    }
    blocks.iter().any(|b| {
        str_of(b, "text").is_some_and(|t| !t.trim_start().starts_with("<system-reminder>"))
    })
}

/// OpenAI Responses `input` items.
fn item<'a>(i: &'a Value, calls: &mut Vec<Call<'a>>) {
    match str_of(i, "type") {
        Some("function_call") => push(calls, None, str_of(i, "name"), i.get("arguments"), true),
        Some("custom_tool_call") => push(calls, None, str_of(i, "name"), i.get("input"), true),
        None | Some("message") if str_of(i, "role") == Some("user") => calls.clear(),
        _ => {}
    }
}

/// Gemini `contents`.
fn content<'a>(c: &'a Value, calls: &mut Vec<Call<'a>>) {
    let parts = c.get("parts").and_then(Value::as_array);
    let mut responded = false;
    for p in parts.into_iter().flatten() {
        if let Some(f) = p.get("functionCall") {
            push(
                calls,
                str_of(f, "id"),
                str_of(f, "name"),
                f.get("args"),
                false,
            );
        }
        if let Some(r) = p.get("functionResponse") {
            responded = true;
            let (id, name) = (str_of(r, "id"), str_of(r, "name").unwrap_or_default());
            // Without ids, responses answer the oldest unanswered call of that name.
            let recent = calls.len().saturating_sub(RESULT_WINDOW);
            let call = calls[recent..]
                .iter_mut()
                .find(|c| !c.answered && c.name == name && (id.is_none() || c.id == id));
            if let Some(call) = call {
                call.answered = true;
                call.failed = r.pointer("/response/error").is_some_and(|e| !e.is_null());
            }
        }
    }
    let user = matches!(str_of(c, "role"), None | Some("user"));
    if user && !responded && parts.is_some_and(|p| !p.is_empty()) {
        calls.clear();
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// 40,000 calls then 40,000 results in one message: quadratic matching took seconds here.
    #[test]
    fn a_huge_tool_history_is_matched_in_linear_time() {
        let n = 40_000;
        let mut blocks: Vec<Value> = (0..n)
            .map(|i| json!({"type":"tool_use","id":format!("t{i}"),"name":"bash","input":{"i":i}}))
            .collect();
        blocks.extend((0..n).map(|_| json!({"type":"tool_result","tool_use_id":"absent"})));
        let m = json!({"role":"assistant","content":blocks});
        let mut calls = Vec::new();
        let t = std::time::Instant::now();
        message(&m, &mut calls);
        assert_eq!(calls.len(), n);
        assert!(
            t.elapsed() < std::time::Duration::from_secs(2),
            "{:?}",
            t.elapsed()
        );
    }

    fn use_(id: &str, args: Value) -> Value {
        json!({"role":"assistant","content":[{"type":"tool_use","id":id,"name":"bash","input":args}]})
    }
    fn result(id: &str, error: bool) -> Value {
        json!({"role":"user","content":[{"type":"tool_result","tool_use_id":id,"is_error":error}]})
    }
    fn chat_call(id: &str, args: &str) -> Value {
        json!({"role":"assistant","tool_calls":[{"id":id,"type":"function",
               "function":{"name":"bash","arguments":args}}]})
    }
    fn chat_result(id: &str) -> Value {
        json!({"role":"tool","tool_call_id":id,"content":"ok"})
    }
    fn resp_call(args: &str) -> Value {
        json!({"type":"function_call","call_id":"c","name":"bash","arguments":args})
    }
    fn resp_result() -> Value {
        json!({"type":"function_call_output","call_id":"c","output":"ok"})
    }
    fn gem_call(args: Value) -> Value {
        json!({"role":"model","parts":[{"functionCall":{"name":"bash","args":args}}]})
    }
    fn gem_result(key: &str) -> Value {
        json!({"role":"user","parts":[{"functionResponse":{"name":"bash","response":{key:"x"}}}]})
    }

    #[test]
    fn repeats_per_dialect() {
        let go = || json!({"role":"user","content":"go"});
        let a = json!({"cmd":"ls","n":1});
        let fail = |id: &str| [use_(id, a.clone()), result(id, true)];
        let messages = |parts: &[&[Value]]| json!({"messages": parts.concat()});
        let cases: Vec<(&str, Value, u32)> = vec![
            (
                "anthropic, three failures",
                messages(&[&[go()], &fail("1"), &fail("2"), &fail("3")]),
                3,
            ),
            (
                "anthropic, different args",
                messages(&[
                    &fail("1"),
                    &[use_("2", json!({"cmd":"pwd"})), result("2", true)],
                ]),
                1,
            ),
            (
                "anthropic, succeeded",
                messages(&[&[
                    use_("1", a.clone()),
                    result("1", false),
                    use_("2", a.clone()),
                    result("2", false),
                ]]),
                0,
            ),
            (
                "anthropic, success breaks the streak",
                messages(&[
                    &fail("1"),
                    &[use_("2", a.clone()), result("2", false)],
                    &fail("3"),
                ]),
                1,
            ),
            (
                "anthropic, a new user turn resets",
                messages(&[&fail("1"), &fail("2"), &[go()]]),
                0,
            ),
            (
                "anthropic, system reminder beside a result does not reset",
                messages(&[
                    &fail("1"),
                    &[
                        use_("2", a.clone()),
                        json!({"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"2","is_error":true},
                    {"type":"text","text":"<system-reminder>x</system-reminder>"}]}),
                    ],
                ]),
                2,
            ),
            (
                "anthropic, typed text beside a result resets",
                messages(&[
                    &fail("1"),
                    &[
                        use_("2", a.clone()),
                        json!({"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"2","is_error":true},
                    {"type":"text","text":"try another way"}]}),
                    ],
                ]),
                0,
            ),
            (
                "chat, results ignored, spacing and key order canonical",
                json!({"messages":[go(), chat_call("1", r#"{"a":1,"b":2}"#), chat_result("1"),
                    chat_call("2", r#"{ "b": 2, "a": 1 }"#), chat_result("2")]}),
                2,
            ),
            (
                "chat, different args",
                json!({"messages":[chat_call("1", "{}"), chat_result("1"), chat_call("2", r#"{"a":1}"#)]}),
                1,
            ),
            (
                "responses",
                json!({"input":[{"role":"user","content":"go"}, resp_call("{}"), resp_result(),
                    resp_call("{}"), resp_result()]}),
                2,
            ),
            (
                "responses, different args",
                json!({"input":[resp_call("{}"), resp_result(), resp_call(r#"{"a":1}"#)]}),
                1,
            ),
            (
                "responses, user resets",
                json!({"input":[resp_call("{}"), resp_call("{}"), {"role":"user","content":"stop"}]}),
                0,
            ),
            (
                "gemini, errors",
                json!({"contents":[gem_call(a.clone()), gem_result("error"), gem_call(a.clone()), gem_result("error")]}),
                2,
            ),
            (
                "gemini, succeeded",
                json!({"contents":[gem_call(a.clone()), gem_result("output"), gem_call(a.clone()), gem_result("output")]}),
                0,
            ),
            (
                "gemini, different args",
                json!({"contents":[gem_call(a.clone()), gem_result("error"), gem_call(json!({})), gem_result("error")]}),
                1,
            ),
            (
                "gemini, user resets",
                json!({"contents":[gem_call(a.clone()), gem_result("error"), {"role":"user","parts":[{"text":"no"}]}]}),
                0,
            ),
            ("no history", json!({"input":"hi"}), 0),
        ];
        for (name, body, want) in cases {
            assert_eq!(trailing_repeats(&body), want, "{name}");
        }
    }
}

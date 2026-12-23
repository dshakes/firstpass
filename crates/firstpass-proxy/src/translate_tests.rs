//! Pure translation tests, then end to end through the real wire builders against local strict
//! mocks that reject what the real APIs reject.

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode};
use firstpass_core::{ServedFrom, Trace, Verdict};
use tower::ServiceExt;

use super::*;
use crate::loss::tests::{
    CHAT, GEM, HAIKU, MESSAGES, RESPONSES, SONNET, anthropic_ok, count, gemini_ok, openai_ok,
    openai_tool_reply, run, run_with, state,
};
use crate::provider::{
    AnthropicProvider, OpenAiProvider, ProviderRegistry, anthropic_wire_body, openai_wire_body,
};

std::thread_local! {
    /// SHA-256 blocks hashed while fitting ids.
    static ID_OPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn count_blocks(n: usize) {
    ID_OPS.with(|ops| ops.set(ops.get() + n));
}

const LOCAL: &str = "openai/qwen3-coder";
const LEGACY_GPT: &str = "openai/gpt-4.1-mini";

fn request(rung: &str, raw: Value, raw_chat: bool) -> ModelRequest {
    let body = raw.to_string();
    let mut req = if raw_chat {
        crate::proxy::parse_openai_request(body.as_bytes(), true).unwrap()
    } else {
        ModelRequest {
            model: String::new(),
            system: None,
            messages: Vec::new(),
            max_tokens: 1,
            tools: Value::Null,
            raw,
            raw_chat: false,
            cache_prefix: false,
            reasoning_effort: None,
        }
    };
    req.model = rung.to_owned();
    req
}

/// The shape Claude Code sends mid-session: cached system blocks, adaptive thinking with an effort
/// word, a parallel tool batch with one failure and one screenshot, then a reminder.
fn claude_code_turn() -> Value {
    json!({
        "model": "claude-opus-4-8", "max_tokens": 32000, "stream": true,
        "metadata": {"user_id": "u"},
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "xhigh"},
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        "system": [
            {"type": "text", "text": "You are Claude Code."},
            {"type": "text", "text": "Rules.", "cache_control": {"type": "ephemeral"}}
        ],
        "tools": [
            {"name": "Bash", "description": "Run", "input_schema": {"type": "object",
                "properties": {"command": {"type": "string"}}, "required": ["command"]}},
            {"name": "Read", "description": "Read", "input_schema": {"type": "object",
                "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
             "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "fix it"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hm", "signature": "SIG"},
                {"type": "text", "text": "Looking."},
                {"type": "tool_use", "id": "toolu_01A", "name": "Bash", "input": {"command": "ls"}},
                {"type": "tool_use", "id": "toolu_01B", "name": "Read", "input": {"file_path": "/a.png"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01A", "content": "exit 1", "is_error": true},
                {"type": "tool_result", "tool_use_id": "toolu_01B", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}]},
                {"type": "text", "text": "<system-reminder>go on</system-reminder>",
                 "cache_control": {"type": "ephemeral"}}
            ]}
        ]
    })
}

// ── request translation ──────────────────────────────────────────────────────

#[test]
fn a_claude_code_turn_becomes_a_chat_request() {
    let (sent, losses) =
        loss::collect(|| openai_wire_body(&request(LOCAL, claude_code_turn(), false)));
    assert_eq!(
        sent,
        json!({
            "model": "qwen3-coder", "max_tokens": 32000,
            "tools": [
                {"type": "function", "function": {"name": "Bash", "description": "Run",
                    "parameters": {"type": "object",
                        "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
                {"type": "function", "function": {"name": "Read", "description": "Read",
                    "parameters": {"type": "object",
                        "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}}
            ],
            "messages": [
                {"role": "system", "content": "You are Claude Code.\n\nRules."},
                {"role": "user", "content": "fix it"},
                {"role": "assistant", "content": "Looking.", "tool_calls": [
                    {"id": "toolu_01A", "type": "function",
                     "function": {"name": "Bash", "arguments": "{\"command\":\"ls\"}"}},
                    {"id": "toolu_01B", "type": "function",
                     "function": {"name": "Read", "arguments": "{\"file_path\":\"/a.png\"}"}}]},
                {"role": "tool", "tool_call_id": "toolu_01A", "content": "Error: exit 1"},
                {"role": "tool", "tool_call_id": "toolu_01B",
                 "content": "[image output: see the next user message]"},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                    {"type": "text", "text": "<system-reminder>go on</system-reminder>"}]}
            ]
        })
    );
    let got: Vec<_> = losses
        .iter()
        .map(|l| (l.kind.as_str(), l.detail.as_deref(), l.count))
        .collect();
    for want in [
        ("cache_control_dropped", None, 3),
        ("system_relocated", None, 1),
        ("thinking_dropped", None, 1),
        ("image_relocated", None, 1),
        ("field_dropped", Some("is_error"), 1),
        ("field_dropped", Some("context_management"), 1),
        ("metadata_dropped", None, 1),
        // `qwen3-coder` is not known to take a reasoning request.
        ("effort_dropped", None, 1),
    ] {
        assert!(got.contains(&want), "{want:?} missing from {got:?}");
    }
    assert_eq!(got.len(), 8, "{got:?}");
}

/// A Codex turn (Responses → Chat, as the handler does it) on an Anthropic rung.
#[test]
fn a_codex_turn_becomes_a_messages_request() {
    let chat = crate::responses::request_to_chat(&crate::responses::tests::codex_turn());
    let sent = anthropic_wire_body(&request(SONNET, chat.clone(), true));
    assert!(sent["system"].is_string(), "{sent}");
    let chat_names: Vec<_> = items(chat.get("tools"))
        .iter()
        .map(|t| t["function"]["name"].clone())
        .collect();
    let names: Vec<_> = items(sent.get("tools"))
        .iter()
        .map(|t| t["name"].clone())
        .collect();
    assert!(!names.is_empty());
    assert_eq!(names, chat_names);
    assert_eq!(events(&sent), events(&chat), "calls and results survive");
    assert_eq!(anthropic_error(&sent), None, "{sent}");
}

#[test]
fn request_options_cross_in_both_directions() {
    let messages = json!([{"role": "user", "content": "hi"}]);
    let tools = json!([{"name": "t", "input_schema": {"type": "object"}}]);
    for (choice, serial, want) in [
        (json!({"type": "auto"}), false, json!("auto")),
        (json!({"type": "any"}), true, json!("required")),
        (json!({"type": "none"}), false, json!("none")),
        (
            json!({"type": "tool", "name": "t"}),
            true,
            json!({"type": "function", "function": {"name": "t"}}),
        ),
    ] {
        let mut asked = choice.clone();
        if serial {
            asked["disable_parallel_tool_use"] = json!(true);
        }
        let raw = json!({"max_tokens": 9, "temperature": 0.3, "stop_sequences": ["a", "b"],
            "messages": messages, "tools": tools, "tool_choice": asked});
        let chat = openai_wire_body(&request(LEGACY_GPT, raw.clone(), false));
        assert_eq!(chat["tool_choice"], want);
        assert_eq!(chat["parallel_tool_calls"] == false, serial);
        assert_eq!(chat["stop"], json!(["a", "b"]));
        assert_eq!(chat["temperature"], 0.3);
        let back = anthropic_wire_body(&request(HAIKU, chat, true));
        for key in [
            "tool_choice",
            "stop_sequences",
            "temperature",
            "max_tokens",
            "tools",
        ] {
            assert_eq!(back[key], raw[key], "{key}");
        }
    }
    // OpenAI's reasoning models take neither `max_tokens` nor sampling nor `stop`.
    let raw = json!({"max_tokens": 9, "temperature": 0.3, "stop_sequences": ["a"], "messages": messages,
        "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}});
    let chat = openai_wire_body(&request("openai/gpt-5.2", raw, false));
    assert_eq!(chat["max_completion_tokens"], 9);
    for gone in ["max_tokens", "temperature", "stop", "output_config"] {
        assert!(chat.get(gone).is_none(), "{gone}: {chat}");
    }
    assert_eq!(
        chat["response_format"]["json_schema"]["schema"]["type"],
        "object"
    );
    // Claude 4.7 and later reject sampling; a forced call rules out thinking.
    let chat = json!({"temperature": 0.3, "tool_choice": "required", "reasoning_effort": "high",
        "messages": messages, "tools": [{"type": "function", "function": {"name": "t"}}]});
    let sent = anthropic_wire_body(&request(SONNET, chat, true));
    assert!(
        sent.get("temperature").is_none() && sent.get("thinking").is_none(),
        "{sent}"
    );
    assert_eq!(sent["tool_choice"]["type"], "any");
}

#[test]
fn effort_levels_cross_and_clamp() {
    let effort_loss = |losses: &[firstpass_core::LossEntry]| {
        losses
            .iter()
            .find(|l| matches!(l.kind, Kind::EffortRewritten | Kind::EffortDropped))
            .map(|l| (l.kind, l.detail.clone()))
    };
    let clamped = Some((Kind::EffortRewritten, Some("clamped".to_owned())));
    let respelled = Some((Kind::EffortRewritten, None));
    let dropped = Some((Kind::EffortDropped, None));
    for (rung, asked, want, lost) in [
        ("openai/gpt-5.2", "xhigh", Some("xhigh"), &respelled),
        ("openai/gpt-5.2", "max", Some("xhigh"), &clamped),
        ("openai/gpt-5-mini", "xhigh", Some("high"), &clamped),
        ("groq/openai/gpt-oss-120b", "max", Some("high"), &clamped),
        ("openai/gpt-5.2", "medium", Some("medium"), &respelled),
        ("openai/gpt-4.1", "high", None, &dropped),
        ("groq/llama-3.3-70b", "high", None, &dropped),
    ] {
        let raw = json!({"max_tokens": 9, "messages": [], "thinking": {"type": "adaptive"},
                         "output_config": {"effort": asked}});
        let (sent, losses) = loss::collect(|| openai_wire_body(&request(rung, raw, false)));
        assert_eq!(sent["reasoning_effort"].as_str(), want, "{rung} {asked}");
        assert!(sent.get("thinking").is_none() && sent.get("output_config").is_none());
        assert_eq!(&effort_loss(&losses), lost, "{rung} {asked}");
    }
    for (rung, asked, want, lost) in [
        (SONNET, "xhigh", "xhigh", &respelled),
        (SONNET, "max", "max", &respelled),
        (SONNET, "minimal", "low", &clamped),
        ("anthropic/claude-opus-4-6", "xhigh", "high", &clamped),
        ("anthropic/claude-opus-4-6", "max", "max", &respelled),
    ] {
        let raw = json!({"max_tokens": 9, "messages": [], "reasoning_effort": asked});
        let (sent, losses) = loss::collect(|| anthropic_wire_body(&request(rung, raw, true)));
        assert_eq!(sent["output_config"]["effort"], want, "{rung} {asked}");
        assert_eq!(sent["thinking"]["type"], "adaptive");
        assert_eq!(&effort_loss(&losses), lost, "{rung} {asked}");
    }
    // A budget model gets the largest budget Firstpass sends, and says it was lowered.
    let raw = json!({"max_tokens": 64000, "messages": [], "reasoning_effort": "xhigh"});
    let (sent, losses) = loss::collect(|| anthropic_wire_body(&request(HAIKU, raw, true)));
    assert_eq!(sent["thinking"]["budget_tokens"], 16384);
    assert_eq!(effort_loss(&losses), clamped);
    // An operator's `@effort` goes out whatever the model is called.
    let raw = json!({"max_tokens": 9, "messages": []});
    let sent = openai_wire_body(&request("groq/llama-3.3-70b@low", raw, false));
    assert_eq!(sent["reasoning_effort"], "low");
}

// ── refusal ──────────────────────────────────────────────────────────────────

#[test]
fn what_cannot_be_translated_refuses_the_rung() {
    let providers = ProviderRegistry::new("http://localhost", "http://localhost");
    let (anthropic, openai) = (
        providers.get("anthropic").unwrap(),
        providers.get("openai").unwrap(),
    );
    let user = |block: Value| json!({"messages": [{"role": "user", "content": [block]}]});
    let result =
        |block: Value| user(json!({"type": "tool_result", "tool_use_id": "a", "content": [block]}));
    let image = |source: Value| json!({"type": "image", "source": source});
    let url = image(json!({"type": "url", "url": "https://img.invalid/a.png"}));
    for (raw, want) in [
        (
            json!({"tools": [{"name": "t"}, {"type": "custom", "name": "u"}]}),
            None,
        ),
        (
            json!({"tools": [{"type": "bash_20250124", "name": "bash"}]}),
            Some(NO_TOOL),
        ),
        (json!({"mcp_servers": [{}]}), Some(NO_FIELD)),
        (json!({"mcp_servers": []}), None),
        (json!({"inference_geo": "eu"}), Some(NO_FIELD)),
        (user(json!({"type": "document"})), Some(NO_DOCUMENT)),
        (user(json!({"type": "server_tool_use"})), Some(NO_BLOCK)),
        (user(url.clone()), None),
        (
            user(image(json!({"type": "file", "file_id": "f"}))),
            Some(NO_IMAGE),
        ),
        (result(url), None),
        (result(json!({"type": "document"})), Some(NO_DOCUMENT)),
        (result(json!({"type": "search_result"})), Some(NO_BLOCK)),
        (claude_code_turn(), None),
    ] {
        assert_eq!(refusal_of(&*openai, &raw, false), want, "{raw}");
        assert_eq!(
            refusal_of(&*anthropic, &raw, false),
            None,
            "verbatim: {raw}"
        );
    }
    let gemini = crate::provider::GeminiProvider {
        id: "gemini".to_owned(),
        base_url: "http://localhost".to_owned(),
        api_key_env: None,
        http: reqwest::Client::new(),
    };
    let inline = || image(json!({"type": "base64", "media_type": "image/png", "data": "AA"}));
    for (raw, want) in [
        (user(inline()), None),
        (result(inline()), Some(NO_IMAGE)),
        (
            user(image(json!({"type": "url", "url": "u"}))),
            Some(NO_IMAGE),
        ),
    ] {
        assert_eq!(refusal_of(&gemini, &raw, false), want, "{raw}");
    }
    let part = |url: &str| user(json!({"type": "image_url", "image_url": {"url": url}}));
    for (raw, want) in [
        (part("data:image/png;base64,AA"), None),
        (part("https://img.invalid/a.png"), Some(NO_IMAGE_URL)),
        (user(json!({"type": "file"})), Some(NO_DOCUMENT)),
        (user(json!({"type": "input_audio"})), Some(NO_BLOCK)),
        (
            json!({"tools": [{"type": "custom", "custom": {}}]}),
            Some(NO_TOOL),
        ),
        (json!({"web_search_options": {}}), Some(NO_FIELD)),
    ] {
        assert_eq!(refusal_of(&*anthropic, &raw, true), want, "{raw}");
        assert_eq!(refusal_of(&*openai, &raw, true), None, "verbatim: {raw}");
    }
    // Condensed: no raw body, and the Chat image part is still in the normalized fields.
    let mut condensed = request(SONNET, part("https://img.invalid/a.png"), true);
    condensed.raw = Value::Null;
    assert_eq!(refusal(&*anthropic, &condensed), Some(NO_IMAGE_URL));
    assert_eq!(refusal(&*openai, &condensed), None);
}

// ── round trip and ids ───────────────────────────────────────────────────────

/// What a conversation says, independent of dialect and of how messages are split.
fn events(body: &Value) -> Vec<String> {
    let mut out = Vec::new();
    // Chat has no error flag: a failure is only marked in its text.
    let unmarked = |text: String| text.strip_prefix("Error: ").unwrap_or(&text).to_owned();
    let text_of = |v: &Value| match v {
        Value::String(s) => s.clone(),
        v => items(Some(v))
            .iter()
            .filter_map(|b| b["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
    };
    for m in items(body.get("messages")) {
        let role = m["role"].as_str().unwrap_or_default();
        if role == "system" || role == "developer" {
            continue;
        }
        if role == "tool" {
            let text = unmarked(text_of(&m["content"]));
            out.push(format!("result {} {text}", m["tool_call_id"]));
            continue;
        }
        for b in items(m.get("content")) {
            if b["type"] == "tool_result" {
                let text = unmarked(text_of(&b["content"]));
                out.push(format!("result {} {text}", b["tool_use_id"]));
            }
        }
        let text = text_of(&m["content"]);
        if !text.is_empty() {
            out.push(format!("{role} {text}"));
        }
        for b in items(m.get("content")) {
            if b["type"] == "tool_use" {
                out.push(format!("call {} {} {}", b["id"], b["name"], b["input"]));
            }
        }
        for c in items(m.get("tool_calls")) {
            let args: Value =
                serde_json::from_str(c["function"]["arguments"].as_str().unwrap()).unwrap();
            out.push(format!("call {} {} {args}", c["id"], c["function"]["name"]));
        }
    }
    out
}

/// Deterministic generator (splitmix64): a failing seed reproduces.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % n
    }

    fn text(&mut self) -> String {
        const PIECES: &[&str] = &[
            "fix",
            "\"q\"",
            "naïve 日本",
            "a\nb",
            "{}",
            "\\n",
            "Error",
            "0.10",
        ];
        (0..=self.below(3))
            .map(|_| PIECES[self.below(PIECES.len() as u64) as usize])
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// A conversation whose ids look like what `id` makes of (turn, call).
fn conversation(rng: &mut Rng, id: impl Fn(u64, u64) -> String) -> Value {
    let mut messages = vec![json!({"role": "user", "content": rng.text()})];
    for turn in 0..=rng.below(4) {
        let mut said = Vec::new();
        if rng.below(2) == 0 {
            said.push(json!({"type": "text", "text": rng.text()}));
        }
        let calls = 1 + rng.below(3);
        let mut results = Vec::new();
        for call in 0..calls {
            let id = id(turn, call);
            said.push(json!({"type": "tool_use", "id": id, "name": format!("t{}", rng.below(3)),
                "input": {"s": rng.text(), "n": rng.below(9), "nested": {"list": [null, true, 1.5]}}}));
            let content = if rng.below(2) == 0 {
                json!(rng.text())
            } else {
                json!([{"type": "text", "text": rng.text()}, {"type": "text", "text": rng.text()}])
            };
            results.push(
                json!({"type": "tool_result", "tool_use_id": id, "content": content,
                                "is_error": rng.below(4) == 0}),
            );
        }
        if rng.below(3) == 0 {
            results.push(json!({"type": "text", "text": rng.text()}));
        }
        messages.push(json!({"role": "assistant", "content": said}));
        messages.push(json!({"role": "user", "content": results}));
    }
    json!({"max_tokens": 64, "messages": messages})
}

#[test]
fn anthropic_to_chat_and_back_preserves_calls_and_results() {
    for seed in 0..500 {
        let mut rng = Rng(seed);
        let original = conversation(&mut rng, |t, c| format!("toolu_{t}_{c}"));
        let chat = openai_wire_body(&request(LEGACY_GPT, original.clone(), false));
        assert_eq!(events(&chat), events(&original), "seed {seed}");
        assert_eq!(chat_error(&chat), None, "seed {seed}");
        // Every failed result says so.
        let failed = original.to_string().matches("\"is_error\":true").count();
        let marked = items(chat.get("messages"))
            .iter()
            .filter(|m| {
                m["role"] == "tool" && m["content"].as_str().unwrap().starts_with("Error: ")
            })
            .count();
        assert!(marked >= failed, "seed {seed}");
        let back = anthropic_wire_body(&request(SONNET, chat, true));
        assert_eq!(events(&back), events(&original), "seed {seed}");
        assert_eq!(anthropic_error(&back), None, "seed {seed}");
    }
}

#[test]
fn ids_are_rewritten_only_when_needed_and_can_be_undone() {
    let kimi = |t: u64, c: u64| format!("functions.bash:{}", t * 10 + c);
    let vllm = |t: u64, c: u64| format!("chatcmpl-tool-{:032x}", t * 10 + c);
    for seed in 0..200 {
        for (rule, id) in [
            (IdRule::Anthropic, &kimi as &dyn Fn(u64, u64) -> String),
            (IdRule::Chat, &vllm),
            (IdRule::Mistral, &vllm),
        ] {
            let original = conversation(&mut Rng(seed), id);
            let mut sent = original.clone();
            let back = fit_ids(sent.get_mut("messages"), rule);
            let mut calls = HashSet::new();
            let mut undone = sent.clone();
            for b in undone["messages"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .filter_map(|m| m["content"].as_array_mut())
                .flatten()
            {
                for key in ["id", "tool_use_id"] {
                    let Some(new) = b.get(key).and_then(Value::as_str).map(str::to_owned) else {
                        continue;
                    };
                    assert!(rule.accepts(&new), "{rule:?} {new}");
                    if key == "id" {
                        assert!(calls.insert(new.clone()), "{new} used twice");
                    }
                    b[key] = json!(back[&new]);
                }
            }
            assert_eq!(undone, original, "seed {seed} {rule:?}");
        }
        // Valid ids are left alone.
        let mut fine = conversation(&mut Rng(seed), |t, c| format!("toolu_{t}_{c}"));
        let before = fine.clone();
        assert!(fit_ids(fine.get_mut("messages"), IdRule::Anthropic).is_empty());
        assert_eq!(fine, before);
    }
}

/// Some hosts restart their ids every turn; Anthropic rejects a repeat. Each result follows the
/// call it answers, and earlier turns map the same way once more are added.
#[test]
fn repeated_ids_are_told_apart_and_stable_across_turns() {
    let turn = json!([
        {"role": "assistant", "content": [{"type": "tool_use", "id": "call_0", "name": "t", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_0", "content": "r"}]}
    ]);
    let history = |n: usize| {
        let turns = std::iter::repeat_n(turn.as_array().unwrap().clone(), n).flatten();
        let mut body = json!({ "messages": turns.collect::<Vec<_>>() });
        fit_ids(body.get_mut("messages"), IdRule::Anthropic);
        assert_eq!(anthropic_error(&body), None, "{body}");
        body["messages"].as_array().unwrap().clone()
    };
    let (two, three) = (history(2), history(3));
    assert_eq!(two[..], three[..4]);
    assert_eq!(two[0]["content"][0]["id"], "call_0");
    assert_ne!(two[2]["content"][0]["id"], "call_0");
}

// ── end to end ───────────────────────────────────────────────────────────────

/// What Anthropic would reject in `body`'s tool history.
fn anthropic_error(body: &Value) -> Option<String> {
    let mut used = HashSet::new();
    let messages = items(body.get("messages"));
    for (i, m) in messages.iter().enumerate() {
        if m["content"] == "" || m["content"].is_null() || m.get("tool_calls").is_some() {
            return Some(format!("message {i} is not a Messages turn: {m}"));
        }
        let mut open: HashSet<&str> = HashSet::new();
        for b in items(m.get("content")) {
            if b["type"] == "tool_use" {
                let id = b["id"].as_str()?;
                if !IdRule::Anthropic.accepts(id) || !used.insert(id) {
                    return Some(format!("bad tool_use id {id}"));
                }
                open.insert(id);
            }
        }
        let answered: HashSet<&str> = messages
            .get(i + 1)
            .map(|n| items(n.get("content")))
            .unwrap_or_default()
            .iter()
            .filter_map(|b| b["tool_use_id"].as_str())
            .collect();
        if open != answered && !(open.is_empty() && i + 1 == messages.len()) {
            return Some(format!("calls {open:?} answered by {answered:?}"));
        }
    }
    let thinks = body["thinking"]["type"] == "enabled";
    let last = messages.iter().rfind(|m| m["role"] == "assistant");
    let opened = last.is_none_or(|m| m["content"][0]["type"] == "thinking");
    (thinks && !opened).then(|| "thinking enabled over an unsigned turn".to_owned())
}

/// What Chat Completions would reject in `body`.
fn chat_error(body: &Value) -> Option<String> {
    for key in [
        "system",
        "stop_sequences",
        "thinking",
        "output_config",
        "top_k",
    ] {
        if body.get(key).is_some() {
            return Some(format!("unknown field {key}"));
        }
    }
    let mut open: Vec<&str> = Vec::new();
    for m in items(body.get("messages")) {
        if m["role"] == "tool" {
            let id = m["tool_call_id"].as_str()?;
            let Some(i) = open.iter().position(|o| *o == id) else {
                return Some(format!("result {id} answers no call"));
            };
            open.remove(i);
            continue;
        }
        if !open.is_empty() {
            return Some(format!("calls {open:?} unanswered"));
        }
        for b in items(m.get("content")) {
            if !matches!(kind_of(b), Some("text" | "image_url")) {
                return Some(format!("unknown part {b}"));
            }
        }
        for c in items(m.get("tool_calls")) {
            let id = c["id"].as_str()?;
            if !IdRule::Chat.accepts(id) {
                return Some(format!("bad tool call id {id}"));
            }
            open.push(id);
        }
    }
    items(body.get("tools"))
        .iter()
        .find(|t| t["type"] != "function" || !t["function"]["name"].is_string())
        .map(|t| format!("bad tool {t}"))
}

type Calls = Arc<Mutex<Vec<(String, HeaderMap, Value)>>>;

/// A mock of both vendors that answers 400 to what they would reject. `chat` and `messages` are
/// the replies; `{"__status": n}` sets the status. `chat` may instead be a map from model to reply.
async fn strict_upstream(chat: Value, messages: Value) -> (String, Calls) {
    let calls = Calls::default();
    let log = calls.clone();
    let service = axum::Router::new().fallback(
        move |uri: axum::http::Uri, headers: HeaderMap, body: String| {
            let body: Value = serde_json::from_str(&body).unwrap();
            let (error, reply) = if uri.path().ends_with("/chat/completions") {
                let by_model = body["model"].as_str().and_then(|m| chat.get(m));
                (chat_error(&body), by_model.unwrap_or(&chat).clone())
            } else if uri.path().ends_with(":generateContent") {
                (None, gemini_ok())
            } else {
                (anthropic_error(&body), messages.clone())
            };
            log.lock()
                .unwrap()
                .push((uri.path().to_owned(), headers, body));
            let status = if error.is_some() {
                400
            } else {
                u16::try_from(reply["__status"].as_u64().unwrap_or(200)).unwrap()
            };
            let reply = error.map_or(reply, |e| json!({"error": {"message": e}}));
            async move { (StatusCode::from_u16(status).unwrap(), axum::Json(reply)) }
        },
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener, service).await;
    });
    (url, calls)
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    text: String,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.text).unwrap_or_else(|e| panic!("{e}: {}", self.text))
    }

    fn header(&self, name: &str) -> &str {
        self.headers.get(name).map_or("", |v| v.to_str().unwrap())
    }
}

async fn send(state: &crate::proxy::AppState, uri: &str, body: &Value) -> Reply {
    send_pinned(state, uri, body, None).await
}

async fn send_pinned(
    state: &crate::proxy::AppState,
    uri: &str,
    body: &Value,
    pin: Option<&str>,
) -> Reply {
    send_as(state, uri, body, pin, "").await
}

async fn send_as(
    state: &crate::proxy::AppState,
    uri: &str,
    body: &Value,
    pin: Option<&str>,
    bearer: &str,
) -> Reply {
    let mut request = axum::http::Request::post(uri).header("x-api-key", "caller-anthropic-key");
    if !bearer.is_empty() {
        request = request.header("authorization", bearer);
    }
    if let Some(rung) = pin {
        request = request.header("x-firstpass-model", rung);
    }
    let request = request.body(Body::from(body.to_string())).unwrap();
    let app = crate::proxy::app(state.clone()).unwrap();
    let response = app.oneshot(request).await.unwrap();
    let (parts, body) = response.into_parts();
    let bytes = axum::body::to_bytes(body, 1 << 20).await.unwrap();
    Reply {
        status: parts.status,
        headers: parts.headers,
        text: String::from_utf8(bytes.to_vec()).unwrap(),
    }
}

const PRICE: &str =
    "\n[[price]]\nmodel = \"openai/qwen3-coder\"\ninput_per_mtok = 0.0\noutput_per_mtok = 0.0\n";

/// `state` with `tool-args-valid` on the route.
fn gated_state(
    url: &str,
    ladder: &[&str],
) -> (crate::proxy::AppState, tokio::sync::mpsc::Receiver<Trace>) {
    let (mut state, rx) = state(url, ladder, PRICE);
    let mut config = (*state.config).clone();
    config.routing.as_mut().unwrap().routes[0]
        .gates
        .push("tool-args-valid".to_owned());
    state.config = Arc::new(config);
    (state, rx)
}

fn anthropic_call(id: &str) -> Value {
    json!({"model": "m", "stop_reason": "tool_use",
        "content": [{"type": "tool_use", "id": id, "name": "Bash", "input": {"command": "ls"}}],
        "usage": {"input_tokens": 1, "output_tokens": 1}})
}

fn chat_call(id: &str, args: &str) -> Value {
    let mut reply = openai_tool_reply(id, args);
    reply["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = json!("Bash");
    reply
}

fn verdict_of<'a>(trace: &'a Trace, attempt: usize, gate: &str) -> &'a Verdict {
    let gates = &trace.attempts[attempt].gates;
    let result = gates.iter().find(|g| g.gate_id == gate);
    &result
        .unwrap_or_else(|| panic!("{gate}: {gates:?}"))
        .verdict
}

/// (a) A Claude Code tool turn is gated on, and served from, an OpenAI-compatible rung. The host
/// finishes the call with `stop`, as some do, and its id is one Anthropic would later reject.
#[tokio::test]
async fn a_claude_code_tool_turn_is_gated_and_served_from_an_openai_compatible_rung() {
    let mut call = chat_call("functions.Bash:0", r#"{"command":"ls"}"#);
    call["choices"][0]["finish_reason"] = json!("stop");
    let (url, calls) = strict_upstream(call, anthropic_ok()).await;
    let (state, mut rx) = gated_state(&url, &[LOCAL, SONNET]);
    for stream in [false, true] {
        let mut turn = claude_code_turn();
        turn["stream"] = json!(stream);
        let reply = send(&state, MESSAGES, &turn).await;
        assert_eq!(reply.status, 200, "{}", reply.text);
        let trace = rx.recv().await.unwrap();
        assert_eq!(trace.final_.served_from, ServedFrom::Attempt);
        assert_eq!(trace.final_.served_rung, Some(0), "{:?}", trace.attempts);
        assert_eq!(verdict_of(&trace, 0, "tool-args-valid"), &Verdict::Pass);
        assert_eq!(trace.ungated_reason, None);
        assert!(
            trace.attempts[0]
                .losses
                .iter()
                .any(|l| l.kind == Kind::ToolIdRewritten)
        );
        if stream {
            for want in [
                "event: message_start",
                r#""partial_json":"{\"command\":\"ls\"}""#,
                r#""stop_reason":"tool_use""#,
                "event: message_stop",
            ] {
                assert!(reply.text.contains(want), "{want}: {}", reply.text);
            }
            continue;
        }
        assert_eq!(reply.header("x-firstpass-gated"), "true");
        let message = reply.json();
        assert_eq!(message["stop_reason"], "tool_use");
        let block = message["content"].as_array().unwrap().last().unwrap();
        assert_eq!(block["name"], "Bash");
        assert_eq!(block["input"], json!({"command": "ls"}));
        assert!(
            IdRule::Anthropic.accepts(block["id"].as_str().unwrap()),
            "{block}"
        );
    }
    let calls = calls.lock().unwrap();
    assert!(
        calls
            .iter()
            .all(|(path, ..)| path == "/v1/chat/completions")
    );
    // The caller's Anthropic key went to nobody else.
    for (_, headers, _) in calls.iter() {
        assert!(!format!("{headers:?}").contains("caller-anthropic-key"));
    }
}

/// (b) Bad arguments from the OpenAI-compatible rung escalate to the Anthropic rung, which gets the
/// client's own body. Serial and speculative.
#[tokio::test]
async fn a_failed_translated_rung_escalates_to_an_anthropic_rung() {
    let bad = chat_call("call_1", r#"{"command":7}"#);
    let (url, calls) = strict_upstream(bad, anthropic_call("toolu_9")).await;
    let (state, mut rx) = gated_state(&url, &[LOCAL, SONNET]);
    let turn = claude_code_turn();
    let reply = send(
        &state,
        MESSAGES,
        &json!({"stream": false, "model": "m",
        "max_tokens": 9, "tools": turn["tools"], "messages": turn["messages"],
        "system": turn["system"]}),
    )
    .await;
    assert_eq!(reply.json()["content"][0]["id"], "toolu_9");
    let trace = rx.recv().await.unwrap();
    assert_eq!(trace.final_.served_rung, Some(1));
    assert_eq!(verdict_of(&trace, 0, "tool-args-valid"), &Verdict::Fail);
    assert_eq!(verdict_of(&trace, 1, "tool-args-valid"), &Verdict::Pass);
    assert!(!trace.attempts[0].losses.is_empty());
    assert!(trace.attempts[1].losses.is_empty(), "sent verbatim");
    let calls = std::mem::take(&mut *calls.lock().unwrap());
    let paths: Vec<_> = calls.iter().map(|(p, ..)| p.as_str()).collect();
    assert_eq!(paths, ["/v1/chat/completions", "/v1/messages"]);
    assert_eq!(calls[1].2["messages"], turn["messages"]);
    assert_eq!(calls[1].1["x-api-key"], "caller-anthropic-key");

    let mut config = (*state.config).clone();
    config.routing.as_mut().unwrap().escalation.speculation = 1;
    let state = crate::proxy::AppState {
        config: Arc::new(config),
        ..state
    };
    let reply = send(&state, MESSAGES, &turn).await;
    assert!(reply.text.contains("toolu_9"), "{}", reply.text);
    let trace = rx.recv().await.unwrap();
    assert_eq!(trace.final_.served_rung, Some(1));
    assert_eq!(verdict_of(&trace, 0, "tool-args-valid"), &Verdict::Fail);
}

/// (c) A session whose turns alternate vendors, with ids each vendor's own API would reject from
/// the other, and thinking on. The strict mock would 400 a bad id, an unpaired result or thinking
/// over an unsigned turn.
#[tokio::test]
async fn a_session_that_switches_vendor_every_turn_is_accepted() {
    let long = format!("chatcmpl-tool-{}", "f".repeat(32));
    for id in ["functions.Bash:0", "call_0", long.as_str()] {
        let call = chat_call(id, r#"{"command":"ls"}"#);
        let (url, calls) = strict_upstream(call, anthropic_call("toolu_bdrk_01ABCDEF")).await;
        let mut history = vec![json!({"role": "user", "content": "go"})];
        let mut anthropic_turn = 0;
        for (turn, rung) in [LOCAL, HAIKU, LOCAL, LOCAL, HAIKU].into_iter().enumerate() {
            let (state, mut rx) = gated_state(&url, &[rung]);
            let body = json!({"model": "m", "max_tokens": 9000, "messages": history,
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "context_management": {"edits": [{"type": "clear_thinking_20251015"}]},
                "tools": claude_code_turn()["tools"]});
            let reply = send(&state, MESSAGES, &body).await;
            assert_eq!(reply.status, 200, "{id} turn {turn}: {}", reply.text);
            assert_eq!(rx.recv().await.unwrap().final_.served_rung, Some(0));
            let mut content = reply.json()["content"].clone();
            if rung == HAIKU {
                // The mock's id is fixed; a real one is new each time.
                anthropic_turn += 1;
                content[0]["id"] = json!(format!("toolu_bdrk_{anthropic_turn}"));
            }
            let block = content.as_array().unwrap().last().unwrap();
            let result =
                json!([{"type": "tool_result", "tool_use_id": block["id"], "content": "r"}]);
            history.push(json!({"role": "assistant", "content": content}));
            history.push(json!({"role": "user", "content": result}));
        }
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 5);
        let to_haiku = &calls[1].2;
        assert!(to_haiku.get("thinking").is_none(), "{to_haiku}");
        assert!(to_haiku.get("context_management").is_none(), "{to_haiku}");
    }
}

/// (d) Nothing can carry it: relayed unchanged, reason on the receipt and the response. With one
/// rung that can, only the others are skipped.
#[tokio::test]
async fn an_untranslatable_request_is_relayed_or_skips_only_the_rung() {
    let (url, calls) = strict_upstream(openai_ok(), anthropic_ok()).await;
    let body = json!({"model": "claude-x", "max_tokens": 9,
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        "messages": [{"role": "user", "content": "hi"}]});
    let (state, mut rx) = gated_state(&url, &[LOCAL]);
    let reply = send(&state, MESSAGES, &body).await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.header("x-firstpass-gated"), "false");
    assert_eq!(reply.header("x-firstpass-ungated-reason"), NO_TOOL);
    assert_eq!(
        rx.recv().await.unwrap().ungated_reason.as_deref(),
        Some(NO_TOOL)
    );

    let (mut state, mut rx) = gated_state(&url, &[LOCAL, SONNET]);
    // Extra measurement calls keep off the refused rung too.
    let mut config = (*state.config).clone();
    config.routing.as_mut().unwrap().escalation.probe = Some(firstpass_core::config::ProbeConfig {
        k: 2,
        sample_rate: 1.0,
    });
    state.config = Arc::new(config);
    let reply = send(&state, MESSAGES, &body).await;
    assert_eq!(reply.header("x-firstpass-gated"), "true");
    let trace = rx.recv().await.unwrap();
    assert_eq!(trace.final_.served_rung, Some(1));
    assert_eq!(trace.attempts.len(), 1);
    assert_eq!(trace.skipped_rungs[0].reason, NO_TOOL);
    let calls = calls.lock().unwrap();
    assert_eq!(calls[0].2, body, "relayed unchanged");
    assert!(calls.iter().all(|(path, ..)| path == "/v1/messages"));
}

/// Every rung is translated and every one answers 400 (a model without tools, say): the client
/// gets what it would have had without Firstpass. A real failure stays a failure.
#[tokio::test]
async fn a_translation_every_rung_rejects_falls_back_to_passthrough() {
    let no_tools = json!({"__status": 400, "error": {"message": "does not support tools"}});
    let (url, calls) = strict_upstream(no_tools, anthropic_call("toolu_1")).await;
    let (state, mut rx) = gated_state(&url, &[LOCAL, LEGACY_GPT]);
    for stream in [false, true] {
        let mut turn = claude_code_turn();
        turn["stream"] = json!(stream);
        let reply = send(&state, MESSAGES, &turn).await;
        assert_eq!(reply.status, 200, "{}", reply.text);
        assert!(reply.text.contains("toolu_1"), "{}", reply.text);
        if stream {
            assert!(reply.text.contains("event: message_stop"), "{}", reply.text);
            assert_eq!(reply.header("x-firstpass-gated"), "");
        } else {
            assert_eq!(
                reply.header("x-firstpass-ungated-reason"),
                "translation_rejected"
            );
        }
        let trace = rx.recv().await.unwrap();
        assert_eq!(
            trace.ungated_reason.as_deref(),
            Some("translation_rejected")
        );
        let mut calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 3, "both rungs, then one relay");
        calls.clear();
    }
    // A pin names the model to answer, so another never does.
    let mut turn = claude_code_turn();
    turn["stream"] = json!(false);
    let reply = send_pinned(&state, MESSAGES, &turn, Some(LOCAL)).await;
    assert_eq!(reply.status, 400, "{}", reply.text);
    assert_eq!(calls.lock().unwrap().len(), 1, "no relay");
    // With an Anthropic rung the client's own body was tried, so its answer stands.
    let (state, mut rx) = gated_state(&url, &[LOCAL, SONNET]);
    for speculation in [0, 1] {
        let mut config = (*state.config).clone();
        config.routing.as_mut().unwrap().escalation.speculation = speculation;
        let state = crate::proxy::AppState {
            config: Arc::new(config),
            ..state.clone()
        };
        assert_eq!(send(&state, MESSAGES, &turn).await.status, 200);
        assert_eq!(rx.recv().await.unwrap().final_.served_rung, Some(1));
    }

    let (url, _) = strict_upstream(json!({"__status": 401}), anthropic_ok()).await;
    let (state, _rx) = gated_state(&url, &[LOCAL]);
    let mut turn = claude_code_turn();
    turn["stream"] = json!(false);
    assert_eq!(send(&state, MESSAGES, &turn).await.status, 401);
}

/// The one 4xx rule, on both engines: a 400 or 422 climbs when Firstpass wrote the body and stops
/// when the client did; anything about the key or the model stops either way.
#[tokio::test]
async fn a_4xx_climbs_only_when_firstpass_wrote_the_body() {
    let status = |s: u16| json!({"__status": s, "error": {"message": "no"}});
    let ok = || (openai_ok(), anthropic_ok());
    let mut turn = claude_code_turn();
    turn["stream"] = json!(false);
    let own_words = "rejected the request as invalid";
    for (ladder, chat, messages, want, calls, says) in [
        // Translated, then verbatim: climb, and the verbatim rung has the last word.
        ([LOCAL, SONNET], status(400), ok().1, 200, 2, ""),
        ([LOCAL, SONNET], status(422), ok().1, 200, 2, ""),
        ([LOCAL, SONNET], status(400), status(400), 400, 2, own_words),
        // A passing failure after it: worth a retry, so not the 400.
        ([LOCAL, SONNET], status(400), status(503), 502, 2, ""),
        // Verbatim: stop, though the next rung would have answered.
        ([SONNET, LOCAL], ok().0, status(400), 400, 1, own_words),
        ([SONNET, LOCAL], ok().0, status(422), 422, 1, own_words),
        // Not the body's fault: stop, translated or not.
        ([LOCAL, SONNET], status(401), ok().1, 401, 1, "credential"),
        (
            [LOCAL, SONNET],
            status(404),
            ok().1,
            404,
            1,
            "does not know",
        ),
        ([LOCAL, SONNET], status(413), ok().1, 413, 1, "larger"),
    ] {
        for speculation in [0, 1] {
            let (url, seen) = strict_upstream(chat.clone(), messages.clone()).await;
            let (state, mut rx) = gated_state(&url, &ladder);
            let mut config = (*state.config).clone();
            config.routing.as_mut().unwrap().escalation.speculation = speculation;
            let state = crate::proxy::AppState {
                config: Arc::new(config),
                ..state
            };
            let reply = send(&state, MESSAGES, &turn).await;
            let case = format!("{ladder:?} {chat} {messages} {speculation}: {}", reply.text);
            assert_eq!(reply.status, want, "{case}");
            assert!(reply.text.contains(says), "{case}");
            assert_eq!(rx.recv().await.unwrap().attempts.len(), calls, "{case}");
            if speculation == 0 {
                assert_eq!(seen.lock().unwrap().len(), calls, "{case}");
            }
        }
    }
}

/// A refusal keeps its meaning through translation, in both directions and on tool turns, and is
/// served without climbing unless the route says otherwise.
#[tokio::test]
async fn a_refusal_crosses_dialects() {
    let by_text = json!({"model": "m", "choices": [{"finish_reason": "stop",
        "message": {"content": null, "refusal": "I can't"}}]});
    let by_filter = json!({"model": "m", "choices": [{"finish_reason": "content_filter",
        "message": {"content": "part"}}]});
    for refused in [by_text, by_filter] {
        let (url, _) = strict_upstream(refused, anthropic_call("toolu_1")).await;
        let (mut state, mut rx) = gated_state(&url, &[LOCAL, SONNET]);
        for stream in [false, true] {
            let mut turn = claude_code_turn();
            turn["stream"] = json!(stream);
            let reply = send(&state, MESSAGES, &turn).await;
            let shape = r#""stop_reason":"refusal""#;
            assert!(reply.text.contains(shape), "{}", reply.text);
            let trace = rx.recv().await.unwrap();
            assert_eq!(trace.attempts.len(), 1);
            assert_eq!(trace.attempts[0].stop_reason.as_deref(), Some("refusal"));
            assert_eq!(trace.attempts[0].verdict, Verdict::Abstain);
        }
        let mut config = (*state.config).clone();
        config.routing.as_mut().unwrap().routes[0].on_refusal =
            firstpass_core::config::OnRefusal::Escalate;
        state.config = Arc::new(config);
        let reply = send(&state, MESSAGES, &claude_code_turn()).await;
        assert!(reply.text.contains("toolu_1"), "{}", reply.text);
        assert_eq!(rx.recv().await.unwrap().final_.served_rung, Some(1));
    }

    let refused = json!({"model": "m", "content": [], "stop_reason": "refusal"});
    let (url, _) = strict_upstream(openai_ok(), refused).await;
    let (state, mut rx) = gated_state(&url, &[SONNET, LEGACY_GPT]);
    let codex = crate::responses::tests::codex_turn();
    let mut chat = crate::responses::request_to_chat(&codex);
    for (uri, body, want) in [
        (CHAT, &mut chat, r#""finish_reason":"content_filter""#),
        (
            RESPONSES,
            &mut codex.clone(),
            r#""incomplete_details":{"reason":"content_filter"}"#,
        ),
    ] {
        for stream in [false, true] {
            body["stream"] = json!(stream);
            let reply = send(&state, uri, body).await;
            assert!(reply.text.contains(want), "{uri}: {}", reply.text);
            let trace = rx.recv().await.unwrap();
            assert_eq!(trace.attempts.len(), 1, "{uri}");
            assert_eq!(trace.attempts[0].stop_reason.as_deref(), Some("refusal"));
        }
    }
}

/// Who is sent the caller's key: the built-in provider of the vendor it belongs to, and a
/// `[[provider]]` that opts in. A keyed provider gets its own; a keyless one gets no credential
/// header at all. Every inbound API, against every kind of rung.
#[tokio::test]
async fn a_callers_key_stays_with_its_vendor() {
    let (url, calls) = strict_upstream(openai_ok(), anthropic_ok()).await;
    let mut extra = String::new();
    let mut rungs = vec![SONNET.to_owned(), LEGACY_GPT.to_owned()];
    let mut provider = |id: &str, dialect: &str, line: &str| {
        extra.push_str(&format!(
            "\n[[provider]]\nid = \"{id}\"\ndialect = \"{dialect}\"\nbase_url = \"{url}\"\n{line}\n\
             [[price]]\nmodel = \"{id}/m\"\ninput_per_mtok = 0.0\noutput_per_mtok = 0.0\n"
        ));
        rungs.push(format!("{id}/m"));
    };
    for dialect in ["anthropic", "openai", "gemini"] {
        // Cargo sets this variable for every test process.
        let keyed = "api_key_env = \"CARGO_PKG_NAME\"";
        provider(&format!("keyed-{dialect}"), dialect, keyed);
        provider(&format!("keyless-{dialect}"), dialect, "");
        let opted = "forward_caller_key = true";
        provider(&format!("opted-{dialect}"), dialect, opted);
    }
    // The block `firstpass onboard` writes for a local model, aimed at the mock.
    let local = crate::onboard::Provider::Local.provider_block().unwrap();
    assert!(local.contains("http://localhost:11434"));
    extra.push_str(&local.replace("http://localhost:11434", &url));
    rungs.push("ollama/qwen2.5-coder:7b".to_owned());

    let gemini = "/v1beta/models/gemini-2.0-flash:generateContent";
    let hi =
        json!({"model": "x", "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}]});
    for (uri, body) in [
        (MESSAGES, hi.clone()),
        (CHAT, hi),
        (RESPONSES, json!({"model": "x", "input": "hi"})),
        (
            gemini,
            json!({"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}),
        ),
    ] {
        for rung in &rungs {
            let (mut state, _rx) = state(&url, &[rung], &extra);
            let defs = &state.config.routing.as_ref().unwrap().providers;
            state.providers = ProviderRegistry::from_config(defs, &url, &url);
            // Every credential header at once: each belongs to one vendor, whatever the path.
            let request = axum::http::Request::post(uri)
                .header("x-api-key", "caller-anthropic")
                .header("authorization", "Bearer caller-bearer")
                .header("x-goog-api-key", "caller-google")
                .body(Body::from(body.to_string()))
                .unwrap();
            let app = crate::proxy::app(state).unwrap();
            let status = app.oneshot(request).await.unwrap().status();
            assert_eq!(status, 200, "{uri} {rung}");

            let sent = std::mem::take(&mut *calls.lock().unwrap());
            assert_eq!(sent.len(), 1, "{uri} {rung}");
            let got: Vec<(&str, &str)> =
                ["x-api-key", "authorization", "x-goog-api-key", "api-key"]
                    .into_iter()
                    .filter_map(|h| Some((h, sent[0].1.get(h)?.to_str().unwrap())))
                    .collect();
            let case = format!("{uri} -> {rung}: {got:?}");
            let caller: Vec<_> = got.iter().filter(|(_, v)| v.contains("caller")).collect();
            let kind = rung.split('/').next().unwrap();
            match kind {
                // On a Gemini path neither of the other vendors' headers is the caller's own.
                "anthropic" | "opted-anthropic" if uri != gemini => {
                    assert_eq!(caller, [&("x-api-key", "caller-anthropic")], "{case}");
                }
                "openai" | "opted-openai" if uri == CHAT || uri == RESPONSES => {
                    let bearer = ("authorization", "Bearer caller-bearer");
                    assert_eq!(caller, [&bearer], "{case}");
                }
                "opted-gemini" if uri == gemini => {
                    assert_eq!(caller, [&("x-goog-api-key", "caller-google")], "{case}");
                }
                "keyed-anthropic" => assert_eq!(got, [("x-api-key", "firstpass-proxy")], "{case}"),
                "keyed-openai" => {
                    assert_eq!(got, [("authorization", "Bearer firstpass-proxy")], "{case}");
                }
                "keyed-gemini" => {
                    assert_eq!(got, [("x-goog-api-key", "firstpass-proxy")], "{case}");
                }
                k if k.starts_with("keyless-") || k == "ollama" => {
                    assert!(got.is_empty(), "{case}")
                }
                _ => assert!(caller.is_empty(), "{case}"),
            }
        }
    }
}

/// A rung with no key of its own is skipped, never sent the caller's; one with a key sends that.
#[tokio::test]
async fn a_rung_uses_its_own_key_or_is_skipped() {
    let (url, calls) = strict_upstream(openai_ok(), anthropic_ok()).await;
    let http = reqwest::Client::new();
    let openai = |id: &str, env: &str| {
        Arc::new(OpenAiProvider {
            id: id.to_owned(),
            base_url: url.clone(),
            api_key_env: Some(env.to_owned()),
            http: http.clone(),
            ..OpenAiProvider::default()
        }) as Arc<dyn Provider>
    };
    let anthropic = Arc::new(AnthropicProvider {
        id: "anthropic".to_owned(),
        base_url: url.clone(),
        api_key_env: None,
        http: http.clone(),
    });
    let (mut state, mut rx) = gated_state(&url, &[SONNET]);
    let route = |state: &mut crate::proxy::AppState, ladder: &[&str]| {
        let mut config = (*state.config).clone();
        config.routing.as_mut().unwrap().routes[0].ladder =
            ladder.iter().map(|m| (*m).to_owned()).collect();
        state.config = Arc::new(config);
    };
    state.providers = ProviderRegistry::from_map(HashMap::from([
        (
            "bare".to_owned(),
            openai("bare", "FIRSTPASS_TEST_UNSET_KEY"),
        ),
        // Cargo sets this for every test process.
        ("keyed".to_owned(), openai("keyed", "CARGO_PKG_NAME")),
        ("anthropic".to_owned(), anthropic as Arc<dyn Provider>),
    ]));
    let hi = json!({"max_tokens": 9, "messages": [{"role": "user", "content": "hi"}]});

    route(&mut state, &["bare/m", SONNET]);
    assert_eq!(send(&state, MESSAGES, &hi).await.status, 200);
    let trace = rx.recv().await.unwrap();
    assert_eq!(trace.final_.served_rung, Some(1));
    assert_eq!(trace.skipped_rungs[0].reason, "no_credential");

    route(&mut state, &["bare/m", "keyed/m"]);
    assert_eq!(send(&state, MESSAGES, &hi).await.status, 200);
    assert_eq!(rx.recv().await.unwrap().final_.served_rung, Some(1));

    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[1].1["authorization"], "Bearer firstpass-proxy");
    assert!(calls[1].1.get("x-api-key").is_none());
}

/// Chat and Responses tool turns are gated on a mixed ladder: the OpenAI rung gets Chat verbatim,
/// the Anthropic one a translation.
#[test]
fn openai_inbound_tools_are_gated_on_a_mixed_ladder() {
    let chat = json!({"model": "x", "max_tokens": 64, "seed": 7,
        "tools": [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": "t", "arguments": "{\"a\":1}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "r"}]});
    let empty = json!({"model": "m", "choices": [{"message": {"content": ""}}]});
    let replies = vec![empty.clone(), anthropic_ok()];
    let out = run_with(CHAT, &[LEGACY_GPT, HAIKU], "", &chat.to_string(), replies);
    assert_eq!(out.trace.final_.served_rung, Some(1));
    let mut verbatim = chat.clone();
    verbatim["model"] = json!("gpt-4.1-mini");
    assert_eq!(out.sent_json(0), verbatim);
    assert!(out.trace.attempts[0].losses.is_empty());
    assert_eq!(anthropic_error(&out.sent_json(1)), None);
    assert_eq!(events(&out.sent_json(1)), events(&chat));
    let answer: Value = serde_json::from_str(&out.body).unwrap();
    assert_eq!(answer["choices"][0]["message"]["content"], "ok");

    let codex = json!({"model": "x", "input": "hi", "reasoning": {"effort": "xhigh"},
        "tools": [{"type": "function", "name": "t", "parameters": {"type": "object"}}]});
    let replies = vec![empty, anthropic_ok()];
    let out = run_with(
        RESPONSES,
        &[LEGACY_GPT, SONNET],
        "",
        &codex.to_string(),
        replies,
    );
    assert_eq!(
        out.trace.final_.served_rung,
        Some(1),
        "{:?}",
        out.trace.attempts
    );
    assert_eq!(out.sent_json(1)["tools"][0]["name"], "t");
    assert_eq!(out.sent_json(1)["output_config"]["effort"], "xhigh");
}

/// Anthropic tool turns on a Gemini rung: names, errors and options cross.
#[test]
fn an_anthropic_tool_turn_is_gated_on_a_gemini_rung() {
    let body = json!({"model": "x", "max_tokens": 64, "temperature": 0.5,
        "tools": [{"name": "t", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "tool", "name": "t"},
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "t", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "no", "is_error": true}]}]});
    let out = run(MESSAGES, &[GEM], &body, gemini_ok());
    let sent = out.sent_json(0);
    let result = &sent["contents"][2]["parts"][0]["functionResponse"];
    assert_eq!(result, &json!({"name": "t", "response": {"error": "no"}}));
    assert_eq!(
        sent["toolConfig"]["functionCallingConfig"],
        json!({"mode": "ANY", "allowedFunctionNames": ["t"]})
    );
    assert_eq!(sent["generationConfig"]["temperature"], 0.5);
    assert_eq!(out.trace.final_.served_rung, Some(0));
}

#[test]
fn provider_reported_input_edits_are_recorded() {
    let mut reply = anthropic_ok();
    reply["input_transformations"] = json!([{"type": "SECRET"}, {"type": "x"}]);
    reply["context_management"] = json!({"applied_edits": [{"type": "clear_tool_uses_20250919"}]});
    let body =
        json!({"model": "x", "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}]});
    let out = run(MESSAGES, &[HAIKU], &body, reply);
    let edits = |detail| count(&out, Kind::UpstreamTransformed, Some(detail));
    assert_eq!(edits("input_transformations"), 2);
    assert_eq!(edits("context_management"), 1);
    assert!(
        out.header
            .as_deref()
            .unwrap()
            .contains("upstream_transformed=3")
    );
    assert!(
        !serde_json::to_string(&out.trace)
            .unwrap()
            .contains("SECRET")
    );
}

// ── bounded work, pins, relays ───────────────────────────────────────────────

fn id_ops(f: impl FnOnce()) -> usize {
    ID_OPS.with(|n| n.set(0));
    f();
    ID_OPS.with(std::cell::Cell::get)
}

fn calls_named(ids: impl IntoIterator<Item = String>) -> Vec<Value> {
    ids.into_iter()
        .map(|id| json!({"type": "tool_use", "id": id, "name": "t", "input": {}}))
        .collect()
}

/// Ids made to collide: every replacement for `!` up to `k` is already taken by a valid id, then
/// `!` is used `k` times.
fn colliding_ids(rule: IdRule, k: usize) -> Value {
    let taken = (0..k).map(|n| rule.mint(&absorb("!"), n));
    let content = calls_named(taken.chain(std::iter::repeat_n("!".to_owned(), k)));
    json!({"model": "x", "max_tokens": 9, "messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": content}]})
}

#[test]
fn fitting_ids_is_linear_in_the_request() {
    const K: usize = 4000; // ~390 KB
    let mut body = colliding_ids(IdRule::Anthropic, K);
    let ops = id_ops(|| {
        fit_ids(body.get_mut("messages"), IdRule::Anthropic);
    });
    assert!(ops <= 3 * K, "{ops} operations for {K} colliding calls");

    // One id used for every call and result, with nothing colliding, is rewritten.
    let results: Vec<Value> = (0..K)
        .map(|_| json!({"type": "tool_result", "tool_use_id": "!", "content": "r"}))
        .collect();
    let mut body = json!({"messages": [
        {"role": "assistant", "content": calls_named(std::iter::repeat_n("!".to_owned(), K))},
        {"role": "user", "content": results}]});
    let ops = id_ops(|| {
        assert_eq!(
            fit_ids(body.get_mut("messages"), IdRule::Anthropic).len(),
            K
        );
    });
    assert!(ops <= 3 * K, "{ops} operations for {K} repeated calls");
    for i in [0, 1, K - 1] {
        assert_eq!(
            body["messages"][0]["content"][i]["id"],
            body["messages"][1]["content"][i]["tool_use_id"]
        );
    }
}

#[test]
fn a_request_has_a_most_ids_it_may_have_rewritten() {
    let body = |n| {
        json!({"messages": [{"role": "assistant",
        "content": calls_named(std::iter::repeat_n("!".to_owned(), n))}]})
    };
    let check = |n| check_ids(&mut body(n), [LOCAL.to_owned()].iter());
    // The documented limit.
    assert_eq!(check(65_536), Ok(()));
    assert!(check(65_537).is_err());
}

/// A collision does not read a long id again.
#[test]
fn a_long_id_is_hashed_once_however_often_it_collides() {
    let long = "!".repeat(1 << 20);
    let taken = (0..60).map(|n| IdRule::Anthropic.mint(&absorb(&long), n));
    let content = calls_named(taken.chain([long.clone()]));
    let mut body = json!({"messages": [{"role": "assistant", "content": content}]});
    let ops = id_ops(|| {
        assert_eq!(
            fit_ids(body.get_mut("messages"), IdRule::Anthropic).len(),
            1
        );
    });
    assert!(ops < 2 * long.len() / 64, "{ops} blocks");
}

fn is_dialect_400(uri: &str, reply: &Reply) -> bool {
    let error = &reply.json()["error"];
    reply.status == 400
        && error["type"] == "invalid_request_error"
        && (reply.json()["type"] == "error") == (uri == MESSAGES)
}

/// A request whose ids cannot be fitted cheaply or unambiguously is refused in the client's
/// dialect, before any upstream call.
#[tokio::test]
async fn hostile_tool_ids_are_a_400_with_no_upstream_call() {
    let (url, calls) = strict_upstream(openai_ok(), anthropic_ok()).await;
    let chat = |id: Value, answers: Value| {
        json!({"model": "x", "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": id, "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": answers, "content": "r"}]})
    };
    let messages = |id: Value, answers: Value| {
        json!({"model": "x", "max_tokens": 9, "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": id, "name": "t", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": answers, "content": "r"}]}]})
    };
    for (uri, ladder, body, says) in [
        (
            MESSAGES,
            [SONNET, HAIKU],
            colliding_ids(IdRule::Anthropic, 200),
            "too many",
        ),
        (
            MESSAGES,
            [LOCAL, SONNET],
            colliding_ids(IdRule::Anthropic, 200),
            "too many",
        ),
        (
            MESSAGES,
            [SONNET, HAIKU],
            messages(json!(7), json!("a")),
            "string",
        ),
        (
            MESSAGES,
            [LOCAL, SONNET],
            messages(json!("a"), json!({"b": 1})),
            "string",
        ),
        (
            CHAT,
            [LOCAL, LEGACY_GPT],
            chat(json!(7), json!("a")),
            "string",
        ),
        (CHAT, [LOCAL, SONNET], chat(json!("a"), json!(8)), "string"),
    ] {
        let (state, _rx) = gated_state(&url, &ladder);
        let reply = send(&state, uri, &body).await;
        assert!(
            is_dialect_400(uri, &reply),
            "{uri} {ladder:?} {}: {}",
            reply.status,
            reply.text
        );
        assert!(reply.text.contains(says), "{}", reply.text);
        // An open stream carries the same error in-band.
        let mut body = body.clone();
        body["stream"] = json!(true);
        let reply = send(&state, uri, &body).await;
        assert!(
            reply.text.contains("invalid_request_error"),
            "{}",
            reply.text
        );
        assert!(reply.text.contains(says), "{}", reply.text);
        assert_eq!(calls.lock().unwrap().len(), 0, "{uri} {ladder:?}");
    }
}

/// A result whose call is gone never answers a call that was given its id.
#[test]
fn an_orphan_result_is_never_paired_with_a_minted_id() {
    let minted = IdRule::Anthropic.mint(&absorb("!"), 0);
    let result = |id: &str| {
        json!({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": id, "content": "r"}]})
    };
    let call = json!({"role": "assistant", "content": calls_named(["!".to_owned()])});
    // The orphan carries the minted id, before and after the call; or needs one of its own.
    for (messages, call_at, orphan_at) in [
        (json!([result(&minted), call, result("!")]), 1, 0),
        (json!([call, result("!"), result(&minted)]), 0, 2),
        (json!([result("?"), call, result("!")]), 1, 0),
        (json!([result("!"), call, result("!")]), 1, 0),
    ] {
        let mut body = json!({ "messages": messages });
        fit_ids(body.get_mut("messages"), IdRule::Anthropic);
        let m = &body["messages"];
        let (call, orphan) = (
            &m[call_at]["content"][0]["id"],
            &m[orphan_at]["content"][0]["tool_use_id"],
        );
        assert_ne!(call, orphan, "{body}");
        assert_eq!(call, &m[call_at + 1]["content"][0]["tool_use_id"], "{body}");
    }
}

/// The pinned rung answers or nothing does: whatever keeps it from running is a 400 that says so.
#[tokio::test]
async fn a_pinned_rung_that_cannot_run_is_an_error_and_no_other_rung_is_called() {
    let (url, calls) = strict_upstream(openai_ok(), anthropic_ok()).await;
    let user = |content: Value| json!({"model": "x", "max_tokens": 9, "messages": [{"role": "user", "content": content}]});
    let hi = user(json!("hi"));
    let document = user(json!([{"type": "document", "source": {"type": "text", "data": "d"}}]));
    let image = user(json!([{"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}]));
    let block = user(json!([{"type": "text", "text": "hi"}, {"type": "novel", "x": 1}]));
    let mut search = hi.clone();
    search["tools"] = json!([{"type": "web_search_20250305", "name": "web_search"}]);
    let long = user(json!("word ".repeat(2_000)));
    let batch = "anthropic/claude-sonnet-5@batch";
    for (uri, pinned, other, body, says) in [
        (MESSAGES, "keyed/m", SONNET, &hi, "no_credential"),
        (CHAT, "keyed/m", SONNET, &hi, "no_credential"),
        (
            MESSAGES,
            LEGACY_GPT,
            SONNET,
            &document,
            "untranslatable_document",
        ),
        (MESSAGES, LEGACY_GPT, SONNET, &search, NO_TOOL),
        (MESSAGES, LEGACY_GPT, SONNET, &block, "untranslatable_block"),
        (CHAT, SONNET, LEGACY_GPT, &image, NO_IMAGE_URL),
        (MESSAGES, "tiny/m", SONNET, &long, "context"),
        (MESSAGES, batch, SONNET, &hi, "@batch"),
    ] {
        // The rung that could serve it sits above, then below.
        for ladder in [[pinned, other], [other, pinned]] {
            for condense in ["", "[escalation.condense]\n"] {
                let extra = format!(
                    "{condense}[[provider]]\nid = \"keyed\"\ndialect = \"openai\"\n\
                     base_url = \"{url}\"\napi_key_env = \"FIRSTPASS_TEST_UNSET_KEY\"\n\
                     [[provider]]\nid = \"tiny\"\ndialect = \"anthropic\"\nbase_url = \"{url}\"\n\
                     [[price]]\nmodel = \"keyed/m\"\ninput_per_mtok = 0.0\noutput_per_mtok = 0.0\n\
                     [[price]]\nmodel = \"tiny/m\"\ncontext_window = 100\ninput_per_mtok = 0.0\noutput_per_mtok = 0.0\n"
                );
                let (mut state, _rx) = state(&url, &ladder, &extra);
                let defs = &state.config.routing.as_ref().unwrap().providers;
                state.providers = ProviderRegistry::from_config(defs, &url, &url);
                let reply = send_as(&state, uri, body, Some(pinned), "Bearer caller-bearer").await;
                let case = format!("{uri} {pinned} in {ladder:?} {condense}: {}", reply.text);
                assert_eq!(calls.lock().unwrap().len(), 0, "{case}");
                assert!(is_dialect_400(uri, &reply), "{} {case}", reply.status);
                assert!(reply.text.contains(says), "{says}: {case}");
            }
        }
    }
}

/// Condensing makes a pinned request fit its rung or fail; it never moves it to the largest one.
#[tokio::test]
async fn condensing_keeps_a_pin() {
    let (url, calls) = strict_upstream(openai_ok(), anthropic_ok()).await;
    let extra = "[escalation.condense]\n[[price]]\nmodel = \"openai/tiny\"\ncontext_window = 100\n\
                 input_per_mtok = 0.0\noutput_per_mtok = 0.0\n";
    let (state, _rx) = state(&url, &["openai/tiny", SONNET], extra);
    for (turn, status, sent) in [(40, 200, 1), (100, 400, 0)] {
        let messages: Vec<_> = (0..31)
            .map(|i| json!({"role": (["user", "assistant"][i % 2]), "content": "x".repeat(turn)}))
            .collect();
        let body = json!({"model": "x", "max_tokens": 9, "messages": messages});
        let reply = send_pinned(&state, MESSAGES, &body, Some("openai/tiny")).await;
        assert_eq!(reply.status, status, "{}", reply.text);
        let calls = std::mem::take(&mut *calls.lock().unwrap());
        assert_eq!(calls.len(), sent);
        assert!(calls.iter().all(|(path, ..)| path == CHAT));
    }
}

/// A refusal inside an open Responses stream carries the code Codex gives up on, not one it retries.
#[tokio::test]
async fn a_streamed_responses_client_is_told_not_to_retry_a_400() {
    let (url, calls) = strict_upstream(openai_ok(), anthropic_ok()).await;
    let (state, _rx) = gated_state(&url, &[LOCAL, SONNET]);
    let call = json!({"type": "function_call", "call_id": 7, "name": "t", "arguments": "{}"});
    let body = json!({"model": "x", "stream": true, "input": [call]});
    let reply = send(&state, RESPONSES, &body).await;
    assert!(reply.text.contains("invalid_prompt"), "{}", reply.text);
    assert_eq!(calls.lock().unwrap().len(), 0);
}

/// An un-gated relay carries the credential of the vendor it goes to and no other: every inbound
/// API, buffered and streamed, whether the route observes or the ladder could not carry it.
#[tokio::test]
async fn a_relay_carries_only_its_own_vendors_credential() {
    let (url, calls) = strict_upstream(openai_ok(), anthropic_ok()).await;
    let user = |content: Value| json!({"model": "x", "max_tokens": 9, "messages": [{"role": "user", "content": content}]});
    let (hi, document) = (
        user(json!("hi")),
        user(json!([{"type": "document", "source": {"type": "text", "data": "d"}}])),
    );
    let image = user(json!([{"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}]));
    let responses_image = json!({"model": "x", "input": [{"type": "message", "role": "user",
        "content": [{"type": "input_image", "image_url": "https://x.test/a.png"}]}]});
    let contents = |part: Value| json!({"contents": [{"role": "user", "parts": [part]}]});
    let gem = contents(json!({"text": "hi"}));
    let gem_image = contents(json!({"inlineData": {"mimeType": "image/png", "data": "AA=="}}));
    let gem_path = "/v1beta/models/gemini-2.0-flash:generateContent";
    let gem_stream = "/v1beta/models/gemini-2.0-flash:streamGenerateContent?alt=sse";
    let (anthropic, openai, google) = (
        ("x-api-key", "caller-anthropic"),
        ("authorization", "Bearer caller-bearer"),
        ("x-goog-api-key", "caller-google"),
    );
    for (uri, ladder, body, observe, own) in [
        (MESSAGES, LEGACY_GPT, &hi, true, anthropic),
        (MESSAGES, LEGACY_GPT, &document, false, anthropic),
        (
            "/v1/messages/count_tokens",
            LEGACY_GPT,
            &hi,
            true,
            anthropic,
        ),
        (CHAT, SONNET, &hi, true, openai),
        (CHAT, SONNET, &image, false, openai),
        (
            RESPONSES,
            SONNET,
            &json!({"model": "x", "input": "hi"}),
            true,
            openai,
        ),
        (RESPONSES, SONNET, &responses_image, false, openai),
        (gem_path, SONNET, &gem, true, google),
        (gem_path, SONNET, &gem_image, false, google),
        (gem_stream, SONNET, &gem, true, google),
        (gem_stream, SONNET, &gem_image, false, google),
    ] {
        let (state, _rx) = state(&url, &[ladder], "");
        for stream in [false, true] {
            let mut body = body.clone();
            if uri.starts_with("/v1/") && !uri.ends_with("count_tokens") {
                body["stream"] = json!(stream);
            }
            let mut request = axum::http::Request::post(uri)
                .header("x-api-key", "caller-anthropic")
                .header("authorization", "Bearer caller-bearer")
                .header("x-goog-api-key", "caller-google")
                .header("anthropic-version", "2023-06-01")
                .header("anthropic-beta", "b");
            if observe {
                request = request.header("x-firstpass-mode", "observe");
            }
            let app = crate::proxy::app(state.clone()).unwrap();
            let request = request.body(Body::from(body.to_string())).unwrap();
            let reply = app.oneshot(request).await.unwrap();
            let case = format!("{uri} stream={stream} observe={observe}");
            assert_eq!(reply.status(), 200, "{case}");
            let sent = std::mem::take(&mut *calls.lock().unwrap());
            assert_eq!(sent.len(), 1, "{case}");
            let got: Vec<(&str, &str)> = sent[0]
                .1
                .iter()
                .map(|(k, v)| (k.as_str(), v.to_str().unwrap()))
                .filter(|(_, v)| v.contains("caller"))
                .collect();
            assert_eq!(got, [own], "{case}");
            assert_eq!(
                sent[0]
                    .1
                    .keys()
                    .any(|k| k.as_str().starts_with("anthropic-")),
                own == anthropic,
                "{case}"
            );
        }
    }

    // Claude Code signed in by OAuth sends a bearer and nothing else: that is its credential.
    let (state, _rx) = state(&url, &[LEGACY_GPT], "");
    for body in [&hi, &document] {
        let request = axum::http::Request::post(MESSAGES)
            .header("authorization", "Bearer caller-oauth")
            .header("x-firstpass-mode", "observe")
            .body(Body::from(body.to_string()))
            .unwrap();
        let app = crate::proxy::app(state.clone()).unwrap();
        assert_eq!(app.oneshot(request).await.unwrap().status(), 200);
        let sent = std::mem::take(&mut *calls.lock().unwrap());
        assert_eq!(sent[0].1["authorization"], "Bearer caller-oauth");
    }
}

/// The relay after a rejected translation: only when every rung called rejected it, in any order,
/// and only on a route with nothing to withhold.
#[tokio::test]
async fn a_rejected_translation_is_relayed_only_when_nothing_else_went_wrong() {
    let status = |s: u16| json!({"__status": s, "error": {"message": "no"}});
    let overflow = json!({"__status": 400, "error": {"message": "prompt is too long"}});
    let (guard, other) = (
        "[guard]\nblock_on_fail = [\"non-empty\"]\n",
        "[guard]\nblock_on_fail = [\"json-valid\"]\n",
    );
    let relayed = (200, "");
    let mut wrong = Vec::new();
    for (first, second, extra, (want, says)) in [
        (status(400), status(422), "", relayed),
        (status(422), status(400), "", relayed),
        // A guard this route does not run withholds nothing here.
        (status(400), status(400), other, relayed),
        (
            status(400),
            status(400),
            guard,
            (400, "invalid_request_error"),
        ),
        (status(400), status(503), "", (502, "")),
        (status(503), status(400), "", (502, "")),
        (status(400), status(429), "", (502, "")),
        (status(429), status(400), "", (502, "")),
        (status(400), overflow.clone(), "", (400, "too long")),
        (overflow.clone(), status(400), "", (400, "too long")),
        (status(400), status(401), "", (401, "credential")),
    ] {
        for (speculation, stream) in [(0, false), (1, false), (0, true)] {
            let chat = json!({"qwen3-coder": first, "gpt-4.1-mini": second});
            let (url, calls) = strict_upstream(chat, anthropic_ok()).await;
            let extra = format!(
                "{PRICE}{extra}[escalation]\nrate_limit_retries = 0\nspeculation = {speculation}\n"
            );
            let (state, mut rx) = state(&url, &[LOCAL, LEGACY_GPT], &extra);
            let mut turn = claude_code_turn();
            turn["stream"] = json!(stream);
            let reply = send(&state, MESSAGES, &turn).await;
            let case = format!(
                "[{first}, {second}] {extra}: {} {}",
                reply.status, reply.text
            );
            let relayed = calls.lock().unwrap().len() == 3;
            if relayed != (want == 200) {
                wrong.push(case);
                continue;
            }
            assert!(stream || reply.status == want, "{case}");
            assert!(
                !stream || (want == 200) != reply.text.contains("event: error"),
                "{case}"
            );
            assert!(reply.text.contains(says), "{case}");
            let trace = rx.recv().await.unwrap();
            assert!(rx.try_recv().is_err(), "one receipt: {case}");
            if want != 200 {
                assert_eq!(trace.ungated_reason, None, "{case}");
                assert_eq!(trace.attempts.len(), 2, "{case}");
                continue;
            }
            assert_eq!(
                trace.ungated_reason.as_deref(),
                Some("translation_rejected")
            );
            let told: Vec<_> = trace
                .skipped_rungs
                .iter()
                .map(|s| (s.rung, s.model.clone(), s.reason.clone()))
                .collect();
            let reason = |r: &Value| format!("rejected_{}", r["__status"]);
            let want = [
                (0, LOCAL.to_owned(), reason(&first)),
                (1, LEGACY_GPT.to_owned(), reason(&second)),
            ];
            if told != want {
                wrong.push(format!("{told:?} {case}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A blocking guard does not stop a relay decided before any rung is called: refusing would turn
/// away every document and hosted-tool request on a guarded route. The caller is told instead.
#[tokio::test]
async fn content_no_rung_can_carry_is_relayed_on_a_guarded_route_and_says_so() {
    let mut empty = anthropic_ok();
    empty["content"] = json!([]);
    let (url, calls) = strict_upstream(openai_ok(), empty).await;
    let extra = "[guard]\nblock_on_fail = [\"non-empty\"]\n";
    let (state, mut rx) = state(&url, &[LEGACY_GPT], extra);
    let document = json!([{"type": "document", "source": {"type": "text", "data": "d"}}]);
    let messages = json!({"model": "x", "max_tokens": 9,
        "messages": [{"role": "user", "content": document}]});
    let responses = json!({"model": "x", "input": "hi", "previous_response_id": "resp_1"});
    for (uri, body, why) in [
        (MESSAGES, &messages, "untranslatable_document"),
        (RESPONSES, &responses, "untranslatable_content"),
    ] {
        for stream in [false, true] {
            let mut body = body.clone();
            body["stream"] = json!(stream);
            let reply = send(&state, uri, &body).await;
            assert_eq!(reply.status, 200, "{why}: {}", reply.text);
            assert_eq!(reply.header("x-firstpass-gated"), "false", "{why} {stream}");
            assert_eq!(reply.header("x-firstpass-ungated-reason"), why);
            let trace = rx.recv().await.unwrap();
            assert_eq!(trace.ungated_reason.as_deref(), Some(why));
            assert!(trace.attempts.iter().all(|a| a.gates.is_empty()), "{why}");
            let calls = std::mem::take(&mut *calls.lock().unwrap());
            assert_eq!(calls.len(), 1, "no rung was called: {why}");
            assert_eq!(calls[0].2, body, "relayed unchanged");
        }
    }
}

/// An `@batch` rung this request may not use carries nothing for it.
#[tokio::test]
async fn a_request_only_an_idle_batch_rung_could_carry_is_relayed() {
    let (url, calls) = strict_upstream(json!({"__status": 400}), anthropic_ok()).await;
    let (state, mut rx) = gated_state(&url, &[LEGACY_GPT, "anthropic/claude-sonnet-5@batch"]);
    let user = |content: Value| json!({"model": "x", "max_tokens": 9, "messages": [{"role": "user", "content": content}]});
    let document = user(json!([{"type": "document", "source": {"type": "text", "data": "d"}}]));
    for (body, why, sent) in [
        (document, "untranslatable_document", 1),
        // And one the other rung rejects falls back as if the ladder were that rung alone.
        (user(json!("hi")), "translation_rejected", 2),
    ] {
        let reply = send(&state, MESSAGES, &body).await;
        assert_eq!(reply.status, 200, "{}", reply.text);
        assert_eq!(reply.header("x-firstpass-ungated-reason"), why);
        assert_eq!(
            rx.recv().await.unwrap().ungated_reason.as_deref(),
            Some(why)
        );
        let calls = std::mem::take(&mut *calls.lock().unwrap());
        assert_eq!(calls.len(), sent);
        assert_eq!(calls.last().unwrap().2, body, "relayed unchanged");
    }
}

/// The receipt of a relay hashes what the client sent, streamed or not.
#[tokio::test]
async fn a_relayed_receipt_hashes_the_clients_own_body() {
    let (url, _) = strict_upstream(json!({"__status": 400}), anthropic_ok()).await;
    let (state, mut rx) = gated_state(&url, &[LOCAL]);
    for stream in [false, true] {
        let mut turn = claude_code_turn();
        turn["stream"] = json!(stream);
        let reply = send(&state, MESSAGES, &turn).await;
        assert_eq!(reply.status, 200, "{}", reply.text);
        let want =
            crate::proxy::prompt_hash(&state.config.prompt_salt, turn.to_string().as_bytes());
        let trace = rx.recv().await.unwrap();
        assert_eq!(trace.request.prompt_hash, want, "stream={stream}");
        // Read as the buffered answer it is, so its tokens are metered.
        assert_eq!(trace.attempts[0].in_tokens, 1, "stream={stream}");
    }
}

/// A start rung drawn at random but not runnable: the draw's probability is not that of the rung
/// that ran, so none is logged.
#[tokio::test]
async fn no_propensity_is_logged_when_the_drawn_rung_is_not_what_ran() {
    let (url, _) = strict_upstream(openai_ok(), anthropic_ok()).await;
    let extra = "[escalation.exploration]\nepsilon = 0.5\n";
    let (state, mut rx) = state(&url, &[LEGACY_GPT, SONNET], extra);
    let user = |content: Value| json!({"model": "x", "max_tokens": 9, "messages": [{"role": "user", "content": content}]});
    let document = user(json!([{"type": "document", "source": {"type": "text", "data": "d"}}]));
    for _ in 0..12 {
        assert_eq!(send(&state, MESSAGES, &document).await.status, 200);
        let trace = rx.recv().await.unwrap();
        assert_eq!(trace.attempts[0].rung, 1);
        // Rung 1 ran whichever rung was drawn, so neither draw's own probability is right.
        assert_eq!(trace.policy.propensity, None);
    }
    assert_eq!(send(&state, MESSAGES, &user(json!("hi"))).await.status, 200);
    let trace = rx.recv().await.unwrap();
    let want = [0.75, 0.25][trace.attempts[0].rung as usize];
    assert_eq!(trace.policy.propensity, Some(want));
}

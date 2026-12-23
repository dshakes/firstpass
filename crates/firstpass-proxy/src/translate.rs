//! Cross-dialect request translation: Anthropic Messages ⇄ OpenAI Chat Completions, built per rung
//! from the client's own body so a same-dialect rung still gets it verbatim.
//!
//! [`to_chat`] and [`for_rebuild`] are total and record what they drop in the loss ledger
//! ([`crate::loss`]). What must never be dropped (a document, a server tool, a data-residency
//! field) is caught before the call by [`refusal`]: the rung is skipped, or the whole request is
//! passed through when no rung can carry it.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use firstpass_core::Dialect;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::loss::{self, Kind};
use crate::provider::{ModelRequest, Provider, Wire};

const NO_BLOCK: &str = "untranslatable_block";
const NO_DOCUMENT: &str = "untranslatable_document";
const NO_FIELD: &str = "untranslatable_field";
const NO_IMAGE: &str = "untranslatable_image";
const NO_TOOL: &str = "untranslatable_server_tool";
const NO_IMAGE_URL: &str = "image_url_untranslatable";

fn kind_of(v: &Value) -> Option<&str> {
    v.get("type").and_then(Value::as_str)
}

fn items(v: Option<&Value>) -> &[Value] {
    v.and_then(Value::as_array).map_or(&[][..], Vec::as_slice)
}

/// Whether `provider` would be sent `req` rebuilt in another dialect rather than verbatim.
pub(crate) fn is_translated(provider: &dyn Provider, req: &ModelRequest) -> bool {
    req.raw.is_object()
        && !crate::responses::is_responses_body(&req.raw)
        && !provider.carries_structured_verbatim(inbound(req.raw_chat))
}

fn inbound(raw_chat: bool) -> Dialect {
    if raw_chat {
        Dialect::Openai
    } else {
        Dialect::Anthropic
    }
}

/// Why `provider` cannot be sent `req` without losing something that changes the question, as the
/// token recorded on the receipt. `None` = it can.
pub(crate) fn refusal(provider: &dyn Provider, req: &ModelRequest) -> Option<&'static str> {
    if crate::responses::is_responses_body(&req.raw) {
        return None;
    }
    if req.raw.is_object() {
        return refusal_of(provider, &req.raw, req.raw_chat);
    }
    // Condensed or synthesized: only the Anthropic-shaped normalized fields are left.
    let messages: Vec<Value> = req.messages.iter().map(|m| json!(m)).collect();
    // An image URL kept from a Chat request: only a Chat rung has a place for it.
    let part_urls = |m: &Value| {
        items(m.get("content"))
            .iter()
            .any(|b| kind_of(b) == Some("image_url"))
    };
    if messages.iter().any(part_urls) {
        let chat = provider.carries_structured_verbatim(Dialect::Openai);
        return (!chat).then_some(NO_IMAGE_URL);
    }
    refusal_of(provider, &json!({ "messages": messages }), false)
}

/// [`refusal`] for a wire body.
pub(crate) fn refusal_of(
    provider: &dyn Provider,
    raw: &Value,
    raw_chat: bool,
) -> Option<&'static str> {
    if provider.carries_structured_verbatim(inbound(raw_chat)) {
        return None;
    }
    if raw_chat {
        return chat_refusal(raw);
    }
    messages_refusal(raw, provider.translates_structured())
}

fn messages_refusal(raw: &Value, gemini: bool) -> Option<&'static str> {
    let set = |k: &str| {
        raw.get(k)
            .is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty()))
    };
    // Server-side execution, and where inference may run: no other vendor can honour either.
    if ["container", "mcp_servers", "inference_geo"]
        .into_iter()
        .any(set)
    {
        return Some(NO_FIELD);
    }
    if items(raw.get("tools"))
        .iter()
        .any(|t| kind_of(t).is_some_and(|k| k != "custom" && k != "function"))
    {
        return Some(NO_TOOL);
    }
    let image = |b: &Value, in_result: bool| {
        let source = b.pointer("/source/type").and_then(Value::as_str);
        let sendable = match source {
            Some("base64") => !(gemini && in_result),
            Some("url") => !gemini,
            _ => false,
        };
        (!sendable).then_some(NO_IMAGE)
    };
    for m in items(raw.get("messages")) {
        for b in items(m.get("content")) {
            let no = match kind_of(b) {
                Some("text" | "tool_use" | "thinking" | "redacted_thinking") => None,
                Some("image") => image(b, false),
                Some("tool_result") => {
                    items(b.get("content"))
                        .iter()
                        .find_map(|inner| match kind_of(inner) {
                            Some("text") => None,
                            Some("image") => image(inner, true),
                            Some("document") => Some(NO_DOCUMENT),
                            _ => Some(NO_BLOCK),
                        })
                }
                Some("document") => Some(NO_DOCUMENT),
                _ => Some(NO_BLOCK),
            };
            if no.is_some() {
                return no;
            }
        }
    }
    None
}

fn chat_refusal(raw: &Value) -> Option<&'static str> {
    if raw.get("web_search_options").is_some_and(|v| !v.is_null()) {
        return Some(NO_FIELD);
    }
    if items(raw.get("tools"))
        .iter()
        .any(|t| kind_of(t).is_some_and(|k| k != "function"))
    {
        return Some(NO_TOOL);
    }
    items(raw.get("messages"))
        .iter()
        .filter(|m| !matches!(m["role"].as_str(), Some("system" | "developer")))
        .flat_map(|m| items(m.get("content")))
        .find_map(|part| match kind_of(part) {
            Some("text" | "refusal") => None,
            Some("image_url") => part
                .pointer("/image_url/url")
                .and_then(Value::as_str)
                .and_then(crate::proxy::parse_data_url)
                .is_none()
                .then_some(NO_IMAGE_URL),
            Some("file") => Some(NO_DOCUMENT),
            _ => Some(NO_BLOCK),
        })
}

// ── Chat → Anthropic-shaped ──────────────────────────────────────────────────

/// `req` in the Anthropic shape the Anthropic and Gemini wire builders read. Borrowed unless its
/// raw body is Chat.
pub(crate) fn for_rebuild(req: &ModelRequest, wire: Wire) -> Cow<'_, ModelRequest> {
    let Some(chat) = req.raw.as_object().filter(|_| req.raw_chat) else {
        return Cow::Borrowed(req);
    };
    let rebuilt = crate::proxy::openai_request_from(req.raw.clone(), false);
    // `None` is an image no rebuilt body can carry, which `refusal` catches first. The normalized
    // view still holds the original part, so the upstream rejects it instead of missing it.
    let mut out = rebuilt.unwrap_or_else(|| req.clone());
    out.model.clone_from(&req.model);
    out.cache_prefix = req.cache_prefix;
    out.reasoning_effort = req.reasoning_effort;
    out.raw = Value::Object(messages_body(chat, &out, wire));
    out.raw_chat = false;
    Cow::Owned(out)
}

/// The Messages body for a Chat request whose content is already normalized in `out`.
fn messages_body(chat: &Map<String, Value>, out: &ModelRequest, wire: Wire) -> Map<String, Value> {
    let mut body = Map::new();
    let messages: Vec<Value> = out
        .messages
        .iter()
        .map(|m| json!({ "role": m.role, "content": m.content }))
        .collect();
    body.insert("messages".to_owned(), Value::Array(messages));
    body.insert("max_tokens".to_owned(), Value::from(out.max_tokens));
    if let Some(system) = &out.system {
        body.insert("system".to_owned(), Value::from(system.as_str()));
    }
    let has_tools = !items(Some(&out.tools)).is_empty();
    if has_tools {
        body.insert("tools".to_owned(), out.tools.clone());
    }

    // Claude 4.7 and later reject any sampling value but the default.
    let keeps_sampling =
        wire == Wire::Gemini || crate::provider::anthropic_takes_sampling(&out.model);
    let mut sampled = false;
    for key in ["temperature", "top_p"] {
        let Some(v) = chat.get(key).and_then(Value::as_f64) else {
            continue;
        };
        // Anthropic takes at most one of the two, and caps temperature at 1.
        let max = if wire == Wire::Gemini { 2.0 } else { 1.0 };
        if !keeps_sampling || (wire == Wire::Anthropic && sampled) {
            // 1 is the default everywhere: leaving it out changes nothing.
            loss::record(
                Kind::SamplingDropped,
                usize::from((v - 1.0).abs() > f64::EPSILON),
                Some(key),
            );
            continue;
        }
        loss::record(Kind::SamplingDropped, usize::from(v > max), Some(key));
        body.insert(key.to_owned(), json!(v.min(max)));
        sampled = true;
    }

    let stops: Vec<Value> = match chat.get("stop") {
        Some(Value::String(s)) => vec![Value::from(s.as_str())],
        other => items(other).to_vec(),
    };
    let asked = stops.len();
    // Anthropic rejects a whitespace-only stop sequence.
    let stops: Vec<Value> = stops
        .into_iter()
        .filter(|s| wire == Wire::Gemini || s.as_str().is_some_and(|s| !s.trim().is_empty()))
        .collect();
    loss::record(Kind::StopSequencesDropped, asked - stops.len(), None);
    if !stops.is_empty() {
        body.insert("stop_sequences".to_owned(), Value::Array(stops));
    }

    let serial = chat.get("parallel_tool_calls") == Some(&Value::Bool(false));
    let choice = chat.get("tool_choice").filter(|v| !v.is_null());
    let mut translated = match choice {
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Some(json!({ "type": "auto" })),
            "required" => Some(json!({ "type": "any" })),
            "none" => Some(json!({ "type": "none" })),
            _ => None,
        },
        Some(v) => v
            .pointer("/function/name")
            .map(|name| json!({ "type": "tool", "name": name })),
        None => serial.then(|| json!({ "type": "auto" })),
    };
    if !has_tools {
        translated = None;
    }
    let forced = translated
        .as_ref()
        .is_some_and(|c| matches!(kind_of(c), Some("any" | "tool")));
    if let Some(mut c) = translated {
        if serial && kind_of(&c) != Some("none") {
            c["disable_parallel_tool_use"] = Value::Bool(true);
        }
        body.insert("tool_choice".to_owned(), c);
    } else {
        let moot = choice.is_none_or(|c| c == "auto" || c == "none");
        loss::record(Kind::ToolChoiceDropped, usize::from(!moot), None);
    }

    for key in ["reasoning_effort", "thinking", "thinkingConfig"] {
        let Some(v) = chat.get(key).filter(|v| !v.is_null()) else {
            continue;
        };
        if forced && wire == Wire::Anthropic {
            // Anthropic rejects thinking beside a forced tool call; the call is the harder ask.
            loss::record(Kind::EffortDropped, 1, Some("tool_choice"));
        } else {
            body.insert(key.to_owned(), v.clone());
        }
    }
    body
}

// ── Anthropic → Chat ─────────────────────────────────────────────────────────

/// Fields [`to_chat`] reads.
const CARRIED: &[&str] = &[
    "model",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "max_tokens",
    "temperature",
    "top_p",
    "stop_sequences",
    "output_config",
];

/// Most `stop` strings Chat Completions accepts.
const MAX_STOPS: usize = 4;

/// Translate an Anthropic Messages body into a Chat Completions body for `rung`. The reasoning
/// request keeps its own spelling; [`crate::provider::normalize_reasoning`] re-spells it.
pub(crate) fn to_chat(raw: &Map<String, Value>, rung: &str) -> Map<String, Value> {
    let model = crate::provider::wire_model(rung);
    let restricted = crate::provider::openai_reasoning_model(model);
    loss::dropped_fields(raw, CARRIED);
    let mut messages: Vec<Value> = Vec::new();
    if let Some(system) = raw.get("system") {
        loss::record(Kind::CacheControlDropped, loss::cache_markers(system), None);
        if let Some(text) = crate::provider::system_text(system) {
            messages.push(json!({ "role": "system", "content": text }));
            loss::record(Kind::SystemRelocated, 1, None);
        }
    }
    for m in items(raw.get("messages")) {
        message_to_chat(m, &mut messages);
    }

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::from(model));
    body.insert("messages".to_owned(), Value::Array(messages));
    if let Some(max) = raw.get("max_tokens") {
        // OpenAI's reasoning models reject `max_tokens`; compatible hosts may know only that.
        let key = if restricted {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        body.insert(key.to_owned(), max.clone());
    }
    for key in ["temperature", "top_p"] {
        if let Some(v) = raw.get(key).filter(|v| !v.is_null()) {
            if restricted {
                let default = v.as_f64().is_some_and(|v| (v - 1.0).abs() < f64::EPSILON);
                loss::record(Kind::SamplingDropped, usize::from(!default), Some(key));
            } else {
                body.insert(key.to_owned(), v.clone());
            }
        }
    }
    let stops = items(raw.get("stop_sequences"));
    let kept = if restricted {
        0
    } else {
        stops.len().min(MAX_STOPS)
    };
    loss::record(Kind::StopSequencesDropped, stops.len() - kept, None);
    if kept > 0 {
        body.insert("stop".to_owned(), Value::from(&stops[..kept]));
    }

    let tools: Vec<Value> = items(raw.get("tools"))
        .iter()
        .filter_map(tool_to_chat)
        .collect();
    if !tools.is_empty() {
        body.insert("tools".to_owned(), Value::Array(tools));
        if let Some(choice) = raw.get("tool_choice") {
            let mapped = match kind_of(choice) {
                Some("auto") => Some(Value::from("auto")),
                Some("any") => Some(Value::from("required")),
                Some("none") => Some(Value::from("none")),
                Some("tool") => Some(
                    json!({ "type": "function", "function": { "name": choice["name"].clone() } }),
                ),
                _ => None,
            };
            match mapped {
                Some(c) => {
                    body.insert("tool_choice".to_owned(), c);
                }
                None => loss::record(Kind::ToolChoiceDropped, 1, None),
            }
            if choice["disable_parallel_tool_use"] == true {
                body.insert("parallel_tool_calls".to_owned(), Value::Bool(false));
            }
        }
    }

    if let Some(format) = raw.get("output_config").and_then(|c| c.get("format")) {
        match format.get("schema") {
            Some(schema) => {
                body.insert(
                    "response_format".to_owned(),
                    json!({ "type": "json_schema",
                            "json_schema": { "name": "output", "schema": schema } }),
                );
            }
            None => loss::record(Kind::ResponseFormatDropped, 1, None),
        }
    }

    // Many models reject a reasoning request outright, so it goes only to names known to take one
    // (or to a rung that pins `@effort`, which is applied after this).
    let wants = |k: &str| raw.get(k).is_some_and(|v| !v.is_null());
    let effort = raw.get("output_config").and_then(|c| c.get("effort"));
    if crate::provider::openai_takes_effort(model, body.contains_key("tools")) {
        for key in ["reasoning_effort", "thinking", "thinkingConfig"] {
            if let Some(v) = raw.get(key).filter(|_| wants(key)) {
                body.insert(key.to_owned(), v.clone());
            }
        }
        if let Some(effort) = effort {
            body.insert("output_config".to_owned(), json!({ "effort": effort }));
        }
    } else {
        let thinks = wants("thinking") && raw["thinking"]["type"] != "disabled";
        let asked = effort.is_some() || thinks || wants("reasoning_effort");
        loss::record(Kind::EffortDropped, usize::from(asked), None);
    }
    body
}

/// One tool definition as a Chat function tool. `None` when it has no name (a hosted tool, which
/// [`refusal`] catches first).
fn tool_to_chat(tool: &Value) -> Option<Value> {
    if tool.get("function").is_some() {
        return Some(tool.clone()); // Already Chat: a condensed Chat-inbound request.
    }
    let Some(name) = tool.get("name") else {
        loss::record(Kind::FieldDropped, 1, Some("tool"));
        return None;
    };
    loss::record(Kind::CacheControlDropped, loss::cache_markers(tool), None);
    loss::record(
        Kind::FieldDropped,
        usize::from(tool["strict"] == true),
        Some("strict"),
    );
    record_unknown_keys(
        tool,
        &[
            "name",
            "description",
            "input_schema",
            "parameters",
            "type",
            "cache_control",
            "strict",
        ],
    );
    let schema = tool
        .get("input_schema")
        .or_else(|| tool.get("parameters"))
        .cloned()
        .unwrap_or_else(|| json!({ "type": "object" }));
    let mut function = json!({ "name": name, "parameters": schema });
    if let Some(d) = tool.get("description") {
        function["description"] = d.clone();
    }
    Some(json!({ "type": "function", "function": function }))
}

fn record_unknown_keys(v: &Value, known: &[&str]) {
    let unknown = v.as_object().map_or(0, |o| {
        o.iter()
            .filter(|(k, v)| !v.is_null() && !known.contains(&k.as_str()))
            .count()
    });
    loss::record(Kind::FieldDropped, unknown, Some("other"));
}

/// An Anthropic (or already Chat-shaped) image block as a Chat `image_url` part.
fn image_part(b: &Value) -> Option<Value> {
    let at = |p: &str| b.pointer(p).and_then(Value::as_str);
    let url = match (kind_of(b)?, at("/source/type")) {
        ("image_url", _) => return Some(b.clone()),
        ("image", Some("url")) => at("/source/url")?.to_owned(),
        ("image", Some("base64")) => format!(
            "data:{};base64,{}",
            at("/source/media_type")?,
            at("/source/data")?
        ),
        _ => return None,
    };
    Some(json!({ "type": "image_url", "image_url": { "url": url } }))
}

fn record_dropped_block(b: &Value) {
    match kind_of(b) {
        Some("thinking" | "redacted_thinking") => loss::record(Kind::ThinkingDropped, 1, None),
        Some("image" | "image_url") => loss::record(Kind::ImageDropped, 1, None),
        Some("document") => loss::record(Kind::ContentPartDropped, 1, Some("document")),
        _ => loss::record(Kind::ContentPartDropped, 1, Some("other")),
    }
}

/// Append one Messages turn as Chat messages: results first (each its own `tool` message), then
/// whatever else the turn carried.
fn message_to_chat(m: &Value, out: &mut Vec<Value>) {
    let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
    let Some(blocks) = m.get("content").and_then(Value::as_array) else {
        let content = m.get("content").cloned().unwrap_or_else(|| Value::from(""));
        out.push(json!({ "role": role, "content": content }));
        return;
    };
    let mut texts: Vec<&str> = Vec::new();
    let mut parts: Vec<Value> = Vec::new();
    let mut calls: Vec<Value> = Vec::new();
    let mut has_image = false;
    for b in blocks {
        loss::record(Kind::CacheControlDropped, loss::cache_markers(b), None);
        match kind_of(b) {
            Some("text") => {
                let text = b.get("text").and_then(Value::as_str).unwrap_or("");
                let cited = !items(b.get("citations")).is_empty();
                loss::record(Kind::CitationsDropped, usize::from(cited), None);
                texts.push(text);
                parts.push(json!({ "type": "text", "text": text }));
            }
            Some("tool_use") => {
                record_unknown_keys(b, &["type", "id", "name", "input", "cache_control"]);
                let args = b
                    .get("input")
                    .map_or_else(|| "{}".to_owned(), Value::to_string);
                calls.push(json!({ "id": b["id"].clone(), "type": "function",
                    "function": { "name": b["name"].clone(), "arguments": args } }));
            }
            Some("tool_result") => {
                let images = result_to_chat(b, out);
                has_image |= !images.is_empty();
                parts.extend(images);
            }
            _ => match image_part(b) {
                Some(p) => {
                    has_image = true;
                    parts.push(p);
                }
                None => record_dropped_block(b),
            },
        }
    }
    if role == "assistant" {
        if texts.is_empty() && calls.is_empty() {
            return; // Only thinking, already recorded.
        }
        let content = if texts.is_empty() {
            Value::Null
        } else {
            Value::from(texts.concat())
        };
        let mut msg = json!({ "role": role, "content": content });
        if !calls.is_empty() {
            msg["tool_calls"] = Value::Array(calls);
        }
        out.push(msg);
    } else if has_image {
        out.push(json!({ "role": role, "content": parts }));
    } else if !texts.is_empty() {
        // A plain string: the form every compatible host's chat template takes.
        out.push(json!({ "role": role, "content": texts.join("\n") }));
    }
}

/// Append a `tool_result` as a `tool` message, whose content is text only. Returns its images, for
/// the user message that follows.
fn result_to_chat(b: &Value, out: &mut Vec<Value>) -> Vec<Value> {
    let mut images = Vec::new();
    let mut text = match b.get("content") {
        Some(Value::String(s)) => s.clone(),
        other => {
            let mut texts = Vec::new();
            for inner in items(other) {
                if let Some(t) = inner.get("text").and_then(Value::as_str) {
                    texts.push(t);
                } else if let Some(p) = image_part(inner) {
                    images.push(p);
                } else {
                    record_dropped_block(inner);
                }
            }
            texts.join("\n")
        }
    };
    if !images.is_empty() {
        loss::record(Kind::ImageRelocated, images.len(), None);
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str("[image output: see the next user message]");
    }
    if b["is_error"] == true {
        // Chat has no error flag, so the text has to say it.
        loss::record(Kind::FieldDropped, 1, Some("is_error"));
        text.insert_str(0, "Error: ");
    }
    out.push(json!({ "role": "tool", "tool_call_id": b["tool_use_id"].clone(), "content": text }));
    images
}

// ── Tool-call ids ────────────────────────────────────────────────────────────

/// What a target accepts as a tool-call id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IdRule {
    /// `^[a-zA-Z0-9_-]+$`, and no two calls in one conversation may share an id.
    Anthropic,
    /// At most 40 bytes (Chat Completions).
    Chat,
    /// Exactly nine alphanumerics (Mistral's models, wherever they are hosted).
    Mistral,
}

impl IdRule {
    pub(crate) fn chat(rung: &str) -> Self {
        if rung.contains("mistral") {
            Self::Mistral
        } else {
            Self::Chat
        }
    }

    pub(crate) fn accepts(self, id: &str) -> bool {
        let alnum = |b: u8| b.is_ascii_alphanumeric();
        match self {
            Self::Anthropic => !id.is_empty() && id.bytes().all(|b| alnum(b) || b"_-".contains(&b)),
            Self::Chat => !id.is_empty() && id.len() <= 40,
            Self::Mistral => id.len() == 9 && id.bytes().all(alnum),
        }
    }

    /// Replacement `n` for the id absorbed in `id` (see [`absorb`]): a pure function of the two, so a conversation re-sent with one
    /// more turn maps its earlier ids the same way and keeps the provider's prompt cache.
    fn mint(self, id: &Sha256, n: usize) -> String {
        #[cfg(test)]
        tests::count_blocks(1);
        let hash = hex::encode(id.clone().chain_update(format!(":{n}")).finalize());
        match self {
            Self::Anthropic => format!("toolu_{}", &hash[..24]),
            Self::Chat => format!("call_{}", &hash[..24]),
            Self::Mistral => hash[..9].to_owned(),
        }
    }
}

/// The hash state after `id`, so that trying another replacement does not read a long id again.
fn absorb(id: &str) -> Sha256 {
    #[cfg(test)]
    tests::count_blocks(id.len() / 64);
    Sha256::new_with_prefix(id)
}

/// Most ids one request may have rewritten: more calls than a million-token context holds at 20
/// tokens each.
const MAX_ID_REWRITES: usize = 65_536;
/// Most taken replacements one request may run into. Replacements are 96-bit hashes (36-bit for
/// Mistral), so a real conversation meets none; a client that computed them in advance meets many.
const MAX_ID_COLLISIONS: usize = 64;

fn items_mut(v: Option<&mut Value>) -> impl Iterator<Item = &mut Value> {
    v.and_then(Value::as_array_mut).into_iter().flatten()
}

/// The tool-call ids in `messages`, in order: whether each names a call (else a result), and where.
fn id_slots(messages: Option<&mut Value>) -> Vec<(bool, &mut Value)> {
    let mut slots = Vec::new();
    for m in items_mut(messages).filter_map(Value::as_object_mut) {
        let (mut result, mut content) = (None, None);
        let is_result = m.get("role").and_then(Value::as_str) == Some("tool");
        for (key, v) in m.iter_mut() {
            match key.as_str() {
                "tool_calls" => {
                    let ids = items_mut(Some(v)).filter_map(|c| c.get_mut("id"));
                    slots.extend(ids.map(|id| (true, id)));
                }
                // Some SDKs write out every unset field.
                "tool_call_id" if is_result || !v.is_null() => result = Some((false, v)),
                "content" => content = Some(v),
                _ => {}
            }
        }
        slots.extend(result);
        slots.extend(items_mut(content).filter_map(|b| match kind_of(b) {
            Some("tool_use") => b.get_mut("id").map(|id| (true, id)),
            Some("tool_result") => b.get_mut("tool_use_id").map(|id| (false, id)),
            _ => None,
        }));
    }
    slots
}

/// The calls that shared one original id.
#[derive(Default)]
struct SameId<'a> {
    /// The id each call is sent with.
    sent: Vec<Cow<'a, str>>,
    /// How many of them have been answered. Results answer calls in order.
    answered: usize,
    /// The next `n` to [`IdRule::mint`] with, so a repeated id never retries what it already used.
    next: usize,
}

/// What each slot becomes (`None` = unchanged), and the new → old map of the calls. One hash per
/// rewritten id plus at most [`MAX_ID_COLLISIONS`]; the error is for the client.
#[allow(clippy::type_complexity)]
fn plan_ids<'a>(
    slots: &'a [(bool, &mut Value)],
    rule: IdRule,
) -> Result<(Vec<Option<String>>, HashMap<String, String>), &'static str> {
    let mut plan = Vec::with_capacity(slots.len());
    let mut back: HashMap<String, String> = HashMap::new();
    let mut used: HashSet<Cow<'a, str>> = HashSet::new();
    let mut calls: HashMap<&'a str, SameId<'a>> = HashMap::new();
    let mut orphans: HashMap<&'a str, Cow<'a, str>> = HashMap::new();
    let (mut rewrites, mut collisions) = (0, 0);
    let mut fresh = |used: &HashSet<Cow<str>>, old: &str, n: &mut usize| {
        rewrites += 1;
        let seed = absorb(old);
        loop {
            if rewrites > MAX_ID_REWRITES || collisions > MAX_ID_COLLISIONS {
                return Err("the conversation has too many tool-call ids that must be rewritten");
            }
            let id = rule.mint(&seed, *n);
            *n += 1;
            if !used.contains(id.as_str()) {
                return Ok(id);
            }
            collisions += 1;
        }
    };
    for (is_call, id) in slots {
        let old = id.as_str().ok_or("a tool-call id is not a string")?;
        let taken = back.contains_key(old);
        let new = if *is_call {
            let same = calls.entry(old).or_default();
            let new =
                if !rule.accepts(old) || taken || (rule == IdRule::Anthropic && used.contains(old))
                {
                    Cow::Owned(fresh(&used, old, &mut same.next)?)
                } else {
                    same.next += 1;
                    Cow::Borrowed(old)
                };
            if new != old {
                back.insert(new.to_string(), old.to_owned());
            }
            same.sent.push(new.clone());
            new
        } else if let Some(same) = calls.get_mut(old) {
            let i = same.answered.min(same.sent.len() - 1);
            same.answered = i + 1;
            same.sent[i].clone()
        } else if let Some(new) = orphans.get(old) {
            new.clone()
        } else {
            // A result whose call is gone (a condensed history). The target rejects it either way,
            // so what matters is that it never answers a call that was given this id.
            let new = if rule.accepts(old) && !taken {
                Cow::Borrowed(old)
            } else {
                Cow::Owned(fresh(&used, old, &mut 0)?)
            };
            orphans.insert(old, new.clone());
            new
        };
        plan.push((new != old).then(|| new.to_string()));
        used.insert(new);
    }
    Ok((plan, back))
}

/// Why this request's tool-call ids cannot be sent to some rung of `ladder`, for a 400 before any
/// upstream call.
pub(crate) fn check_ids<'a>(
    raw: &mut Value,
    ladder: impl Iterator<Item = &'a String>,
) -> Result<(), &'static str> {
    let slots = id_slots(raw.get_mut("messages"));
    if slots.is_empty() {
        return Ok(());
    }
    // A rung's wire dialect is its provider's business, so each is checked under both rules.
    let mut rules = vec![IdRule::Anthropic];
    for rule in ladder.map(|rung| IdRule::chat(rung)) {
        if !rules.contains(&rule) {
            rules.push(rule);
        }
    }
    rules
        .into_iter()
        .try_for_each(|rule| plan_ids(&slots, rule).map(|_| ()))
}

/// Rewrite the tool-call ids in a finished wire body's `messages` that `rule` rejects, keeping
/// every result paired with its call. Ids it accepts are untouched. Returns the new → old map,
/// which is one-to-one per call, so the rewrite can be undone.
///
/// Ids [`check_ids`] refuses are left as they are, for the target to reject.
pub(crate) fn fit_ids(messages: Option<&mut Value>, rule: IdRule) -> HashMap<String, String> {
    let mut slots = id_slots(messages);
    let Ok((plan, back)) = plan_ids(&slots, rule) else {
        return HashMap::new();
    };
    for ((_, id), new) in slots.iter_mut().zip(plan) {
        if let Some(new) = new {
            **id = Value::from(new);
        }
    }
    loss::record(Kind::ToolIdRewritten, back.len(), None);
    back
}

#[cfg(test)]
#[path = "translate_tests.rs"]
mod tests;

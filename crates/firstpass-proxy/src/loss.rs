//! The loss ledger: translation never loses silently. Every translator records what it dropped,
//! rewrote or synthesized; the router puts the result on the attempt that sent it.
//!
//! The ledger is a task-local (like [`crate::note`]) rather than a `&mut` argument: the
//! translators are pure functions behind the [`crate::provider::Provider`] trait, so threading a
//! collector would change the trait and every caller. [`record`] is a no-op outside a
//! [`collect`] scope, so the same translator is free to call for feature extraction.
//!
//! Only kinds, counts and `&'static str` details are recordable: client content cannot get in.

use std::cell::RefCell;
use std::future::Future;

pub(crate) use firstpass_core::LossKind as Kind;
use firstpass_core::{LossDirection, LossEntry};
use serde_json::{Map, Value};

tokio::task_local! {
    static LEDGER: RefCell<Vec<LossEntry>>;
}

/// Add `add` to `into`, summing counts of the same (kind, direction, detail).
pub(crate) fn merge(into: &mut Vec<LossEntry>, add: impl IntoIterator<Item = LossEntry>) {
    for e in add {
        match into
            .iter_mut()
            .find(|x| x.kind == e.kind && x.direction == e.direction && x.detail == e.detail)
        {
            Some(x) => x.count = x.count.saturating_add(e.count),
            None => into.push(e),
        }
    }
}

fn entry(
    kind: Kind,
    direction: LossDirection,
    n: usize,
    detail: Option<&'static str>,
) -> LossEntry {
    LossEntry {
        kind,
        direction,
        count: u32::try_from(n).unwrap_or(u32::MAX),
        detail: detail.map(str::to_owned),
    }
}

/// Record `n` request-direction losses. No-op for `n == 0` or outside a scope.
pub(crate) fn record(kind: Kind, n: usize, detail: Option<&'static str>) {
    if n > 0 {
        let _ = LEDGER.try_with(|l| {
            merge(
                &mut l.borrow_mut(),
                [entry(kind, LossDirection::Request, n, detail)],
            );
        });
    }
}

/// Run `f` and return what it recorded.
pub(crate) fn collect<R>(f: impl FnOnce() -> R) -> (R, Vec<LossEntry>) {
    LEDGER.sync_scope(RefCell::default(), || {
        let out = f();
        (out, LEDGER.with(RefCell::take))
    })
}

/// As [`collect`], for a future.
pub(crate) async fn collect_async<F: Future>(f: F) -> (F::Output, Vec<LossEntry>) {
    LEDGER
        .scope(RefCell::default(), async {
            let out = f.await;
            (out, LEDGER.with(RefCell::take))
        })
        .await
}

/// Run an inbound translation and keep what it lost on the request's note, for every rung that
/// is sent the translated form.
pub(crate) fn inbound<R>(f: impl FnOnce() -> R) -> R {
    let (out, losses) = collect(f);
    crate::note::add_inbound_losses(losses);
    out
}

/// Field names that may appear as a `detail`; anything else is `other`.
const FIELD_NAMES: &[&str] = &[
    "anthropic_version",
    "audio",
    "candidates",
    "choices",
    "client_metadata",
    "container",
    "context_management",
    "frequency_penalty",
    "include",
    "logit_bias",
    "logprobs",
    "mcp_servers",
    "modalities",
    "n",
    "output_config",
    "parallel_tool_calls",
    "prediction",
    "presence_penalty",
    "prompt_cache_key",
    "reasoning",
    "seed",
    "service_tier",
    "store",
    "temperature",
    "text",
    "top_k",
    "top_logprobs",
    "top_p",
    "verbosity",
];

fn field_name(name: &str) -> &'static str {
    FIELD_NAMES
        .iter()
        .find(|k| **k == name)
        .copied()
        .unwrap_or("other")
}

/// Record every top-level field of `body` that a rebuilt wire body does not carry. `carried`
/// lists the fields the builder does read.
pub(crate) fn dropped_fields(body: &Map<String, Value>, carried: &[&str]) {
    for (key, v) in body {
        let k = key.as_str();
        let empty = v.is_null() || v.as_array().is_some_and(Vec::is_empty);
        if empty || carried.contains(&k) {
            continue;
        }
        match k {
            // Spellings of the effort request, carried by `ModelRequest::effort`.
            "reasoning_effort" | "thinking" | "thinkingConfig" | "stream" | "stream_options" => {}
            "temperature" | "top_p" | "top_k" | "frequency_penalty" | "presence_penalty"
            | "seed" => record(Kind::SamplingDropped, 1, Some(field_name(k))),
            "stop" | "stop_sequences" => record(Kind::StopSequencesDropped, 1, None),
            // `output_config.effort` is carried by `ModelRequest::effort`.
            "output_config" if v.get("format").is_none() => {}
            "response_format" | "output_config" => record(Kind::ResponseFormatDropped, 1, None),
            "metadata" | "user" | "safety_identifier" => record(Kind::MetadataDropped, 1, None),
            "tool_choice" => {
                if v.as_str().or_else(|| v.get("type").and_then(Value::as_str)) != Some("auto") {
                    record(Kind::ToolChoiceDropped, 1, None);
                }
            }
            _ => record(Kind::FieldDropped, 1, Some(field_name(k))),
        }
    }
}

/// How many objects anywhere under `v` carry a `cache_control` marker.
pub(crate) fn cache_markers(v: &Value) -> usize {
    match v {
        Value::Array(a) => a.iter().map(cache_markers).sum(),
        Value::Object(o) => {
            usize::from(o.contains_key("cache_control"))
                + o.values().map(cache_markers).sum::<usize>()
        }
        _ => 0,
    }
}

/// What rendering the served upstream response in the client's `api` cannot carry. Mirrors the
/// renderers (`proxy::anthropic_response_json`, `proxy::openai_response_json`,
/// `responses::response_from_chat`, `gemini::response_from_chat`).
#[must_use]
pub(crate) fn response(raw: &Value, api: &str) -> Vec<LossEntry> {
    let mut out = Vec::new();
    let mut add = |kind, n: usize, detail| {
        if n > 0 {
            merge(&mut out, [entry(kind, LossDirection::Response, n, detail)]);
        }
    };
    // A native Responses object is returned verbatim.
    if raw.get("object").and_then(Value::as_str) == Some("response") {
        return out;
    }
    let anthropic = api == "anthropic.messages";
    let gemini = api == "gemini.generate_content";
    let responses = api == "openai.responses";
    let has = |v: Option<&Value>| {
        v.is_some_and(|v| match v {
            Value::Null => false,
            Value::Array(a) => !a.is_empty(),
            Value::String(s) => !s.is_empty(),
            _ => true,
        })
    };
    let n_at = |p: &str| raw.pointer(p).and_then(Value::as_u64).unwrap_or(0);
    let str_at = |p: &str| raw.pointer(p).and_then(Value::as_str);
    let usage = |n: u64| usize::from(n > 0);

    if let Some(blocks) = raw.get("content").and_then(Value::as_array) {
        // Anthropic-shaped upstream.
        if anthropic {
            for k in ["container", "context_management"] {
                add(Kind::FieldDropped, usize::from(has(raw.get(k))), Some(k));
            }
            let server_tools = has(raw.pointer("/usage/server_tool_use"));
            let hour = n_at("/usage/cache_creation/ephemeral_1h_input_tokens");
            add(
                Kind::UsageDetailDropped,
                usize::from(server_tools || hour > 0),
                None,
            );
            return out;
        }
        for b in blocks {
            match b.get("type").and_then(Value::as_str) {
                Some("text") => add(
                    Kind::CitationsDropped,
                    usize::from(has(b.get("citations"))),
                    None,
                ),
                Some("tool_use") => add(Kind::ToolIdDropped, usize::from(gemini), None),
                Some("thinking" | "redacted_thinking") => add(Kind::ThinkingDropped, 1, None),
                _ => add(Kind::ContentPartDropped, 1, Some("server_block")),
            }
        }
        let known = ["end_turn", "max_tokens", "tool_use", "stop_sequence"];
        add(
            Kind::StopReasonMapped,
            usize::from(str_at("/stop_reason").is_some_and(|r| !known.contains(&r))),
            None,
        );
        let mut detail = n_at("/usage/cache_creation_input_tokens");
        if responses || gemini {
            detail += n_at("/usage/cache_read_input_tokens");
        }
        add(Kind::UsageDetailDropped, usage(detail), None);
    } else if let Some(cand) = raw.pointer("/candidates/0") {
        let parts = cand
            .pointer("/content/parts")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        for p in parts {
            let signed = has(p.get("thoughtSignature"));
            if let Some(call) = p.get("functionCall") {
                let id = has(call.get("id"));
                add(Kind::ToolIdSynthesized, usize::from(!id && !gemini), None);
                add(Kind::ToolIdDropped, usize::from(id && gemini), None);
                // Chat keeps it in `extra_content` and Gemini restores it from there.
                add(
                    Kind::ThinkingSignatureDropped,
                    usize::from(signed && (anthropic || responses)),
                    None,
                );
            } else if p.get("text").is_some() {
                add(Kind::ThinkingSignatureDropped, usize::from(signed), None);
            } else {
                add(Kind::ContentPartDropped, 1, Some("media"));
            }
        }
        add(
            Kind::SafetyRatingsDropped,
            usize::from(has(cand.get("safetyRatings"))),
            None,
        );
        let cited = has(cand.get("citationMetadata")) || has(cand.get("groundingMetadata"));
        add(Kind::CitationsDropped, usize::from(cited), None);
        // Anthropic clients get Gemini's own value passed through.
        let mapped = !anthropic
            && str_at("/candidates/0/finishReason")
                .is_some_and(|r| r != "STOP" && r != "MAX_TOKENS");
        add(Kind::StopReasonMapped, usize::from(mapped), None);
        let extra = raw
            .get("candidates")
            .and_then(Value::as_array)
            .map_or(0, |c| c.len().saturating_sub(1));
        add(Kind::FieldDropped, extra, Some("candidates"));
        let mut detail = n_at("/usageMetadata/thoughtsTokenCount");
        if gemini || responses {
            detail += n_at("/usageMetadata/cachedContentTokenCount");
        }
        add(Kind::UsageDetailDropped, usage(detail), None);
    } else if let Some(msg) = raw.pointer("/choices/0/message") {
        add(
            Kind::RefusalDropped,
            // Chat clients get it verbatim; the others get the stop reason only.
            usize::from(has(msg.get("refusal")) && (anthropic || responses || gemini)),
            None,
        );
        add(
            Kind::ThinkingDropped,
            usize::from(has(msg.get("reasoning_content")) || has(msg.get("reasoning"))),
            None,
        );
        add(
            Kind::CitationsDropped,
            usize::from(has(msg.get("annotations"))),
            None,
        );
        add(
            Kind::ContentPartDropped,
            usize::from(has(msg.get("audio"))),
            Some("audio"),
        );
        add(
            Kind::FieldDropped,
            usize::from(has(raw.pointer("/choices/0/logprobs"))),
            Some("logprobs"),
        );
        let extra = raw
            .get("choices")
            .and_then(Value::as_array)
            .map_or(0, |c| c.len().saturating_sub(1));
        add(Kind::FieldDropped, extra, Some("choices"));
        let mut seen = std::collections::HashSet::new();
        for call in msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice)
        {
            let args_ok = call
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .is_some_and(|v| v.is_object());
            add(
                Kind::ToolArgumentsRewritten,
                usize::from(!args_ok && (anthropic || gemini)),
                None,
            );
            add(
                Kind::ToolIdSynthesized,
                usize::from(anthropic && !has(call.get("id"))),
                None,
            );
            let id = call.get("id").and_then(Value::as_str).unwrap_or_default();
            let fits = crate::translate::IdRule::Anthropic.accepts(id) && seen.insert(id);
            add(
                Kind::ToolIdRewritten,
                usize::from(anthropic && !id.is_empty() && !fits),
                None,
            );
            add(
                Kind::ToolIdDropped,
                usize::from(gemini && has(call.get("id"))),
                None,
            );
            add(
                Kind::ContentPartDropped,
                usize::from(anthropic && !has(call.pointer("/function/name"))),
                Some("tool_call"),
            );
            add(
                Kind::ThinkingSignatureDropped,
                usize::from((anthropic || responses) && has(call.get("extra_content"))),
                None,
            );
        }
        let mapped = str_at("/choices/0/finish_reason").is_some_and(|r| {
            if anthropic {
                r == "content_filter"
            } else {
                let chat = !(responses || gemini);
                let kept = chat && r == "content_filter";
                !(kept || matches!(r, "stop" | "length" | "tool_calls"))
            }
        });
        add(Kind::StopReasonMapped, usize::from(mapped), None);
        let mut detail = n_at("/usage/completion_tokens_details/reasoning_tokens");
        if responses || gemini {
            detail += n_at("/usage/prompt_tokens_details/cached_tokens");
        }
        add(Kind::UsageDetailDropped, usage(detail), None);
    }
    out
}

/// Edits the provider says it made to the input it was sent: Anthropic's `input_transformations`
/// and the `applied_edits` of its context management. Counts only.
///
/// LIVE-UNVERIFIED: no recorded response carrying `input_transformations` was available, so it is
/// looked for at the top level and in `usage`, and counted whatever its entries look like.
pub(crate) fn upstream_edits(raw: &Value) -> Vec<LossEntry> {
    let mut out = Vec::new();
    for (path, detail) in [
        ("/input_transformations", "input_transformations"),
        ("/usage/input_transformations", "input_transformations"),
        ("/context_management/applied_edits", "context_management"),
    ] {
        let n = match raw.pointer(path) {
            None | Some(Value::Null | Value::Bool(false)) => 0,
            Some(Value::Array(a)) => a.len(),
            Some(Value::Object(o)) => o.len(),
            Some(_) => 1,
        };
        if n > 0 {
            let e = entry(
                Kind::UpstreamTransformed,
                LossDirection::Request,
                n,
                Some(detail),
            );
            merge(&mut out, [e]);
        }
    }
    out
}

/// The `x-firstpass-losses` value: `kind=count,…`. Bounded by the closed set of kinds.
#[must_use]
pub(crate) fn header_value(losses: &[LossEntry]) -> Option<String> {
    let mut totals = std::collections::BTreeMap::new();
    for e in losses {
        *totals.entry(e.kind).or_insert(0_u64) += u64::from(e.count);
    }
    (!totals.is_empty()).then(|| {
        totals
            .iter()
            .map(|(k, n)| format!("{}={n}", k.as_str()))
            .collect::<Vec<_>>()
            .join(",")
    })
}

#[cfg(test)]
#[path = "loss_tests.rs"]
pub(crate) mod tests;

//! End to end: real wire builders against a local upstream that records what it was sent.
//! Each case pins the exact (kind, direction) set, so removing any `record` call fails one.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use axum::body::{Body, Bytes};
use axum::http::StatusCode;
use firstpass_core::{LossDirection, LossKind as K, Trace};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

use crate::config::ProxyConfig;
use crate::provider::{GeminiProvider, Provider, ProviderRegistry};
use crate::proxy::{AppState, app};

pub(crate) const HAIKU: &str = "anthropic/claude-haiku-4-5";
pub(crate) const SONNET: &str = "anthropic/claude-sonnet-5";
pub(crate) const GPT: &str = "openai/gpt-5.5";
pub(crate) const GEM: &str = "google/gemini-2.5-pro";

pub(crate) const MESSAGES: &str = "/v1/messages";
pub(crate) const CHAT: &str = "/v1/chat/completions";
pub(crate) const RESPONSES: &str = "/v1/responses";
const GEMINI: &str = "/v1beta/models/gemini-2.5-pro:generateContent";

/// Raw bodies the upstream received, in order.
type Seen = Arc<Mutex<Vec<String>>>;

/// Answers the Nth call with `replies[N]` (the last one repeats). `{"__status": n}` sets a status.
async fn upstream(replies: Vec<Value>) -> (String, Seen) {
    let seen: Seen = Seen::default();
    let log = seen.clone();
    let service = axum::Router::new().fallback(move |body: String| {
        let (log, replies) = (log.clone(), replies.clone());
        async move {
            let n = {
                let mut l = log.lock().unwrap();
                l.push(body);
                l.len() - 1
            };
            let reply = replies[n.min(replies.len() - 1)].clone();
            let status = reply["__status"].as_u64().unwrap_or(200);
            (
                StatusCode::from_u16(u16::try_from(status).unwrap()).unwrap(),
                axum::Json(reply),
            )
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener, service).await;
    });
    (url, seen)
}

pub(crate) fn state(url: &str, ladder: &[&str], extra: &str) -> (AppState, mpsc::Receiver<Trace>) {
    let ladder: Vec<String> = ladder.iter().map(|m| format!("\"{m}\"")).collect();
    let toml = format!(
        "[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [{}]\ngates = [\"non-empty\"]\n{extra}",
        ladder.join(", ")
    );
    let config = ProxyConfig::from_lookup(|k| match k {
        "FIRSTPASS_CONFIG_TOML" => Some(toml.clone()),
        // A passthrough must reach the mock, never a real provider.
        "FIRSTPASS_UPSTREAM_ANTHROPIC"
        | "FIRSTPASS_UPSTREAM_OPENAI"
        | "FIRSTPASS_UPSTREAM_GEMINI" => Some(url.to_owned()),
        _ => None,
    })
    .unwrap();
    let real = ProviderRegistry::new(url, url);
    let google = GeminiProvider {
        id: "google".to_owned(),
        base_url: url.to_owned(),
        api_key_env: None,
        http: reqwest::Client::new(),
    };
    let providers = ProviderRegistry::from_map(HashMap::from([
        ("anthropic".to_owned(), real.get("anthropic").unwrap()),
        ("openai".to_owned(), real.get("openai").unwrap()),
        ("google".to_owned(), Arc::new(google) as Arc<dyn Provider>),
    ]));
    let (traces, rx) = mpsc::channel(64);
    let state = AppState {
        config: Arc::new(config),
        http: reqwest::Client::new(),
        providers,
        gate_health: Arc::default(),
        shadow_ledger: Arc::new(crate::shadow::ShadowLedger::new()),
        byok: Default::default(),
        sessions: Default::default(),
        mcp_gateway: None,
        paired_ledger: Arc::new(crate::shadow::ShadowLedger::new()),
        experiments: Arc::default(),
        guardrails: Arc::new(crate::guard::GuardrailRegistry::new()),
        traces,
        adaptive: None,
        eprocess: None,
        bandit: None,
        promoter: None,
        verified_cache: None,
        predictor: None,
        prior: None,
        tenant_rate_limiter: None,
        spill: None,
        vk: None,
    };
    (state, rx)
}

pub(crate) struct Out {
    pub(crate) header: Option<String>,
    pub(crate) body: String,
    pub(crate) trace: Trace,
    pub(crate) sent: Vec<String>,
    metrics: String,
}

impl Out {
    fn losses(&self) -> BTreeSet<(K, &'static str)> {
        self.trace
            .attempts
            .iter()
            .flat_map(|a| &a.losses)
            .map(|l| (l.kind, l.direction.as_str()))
            .collect()
    }

    pub(crate) fn sent_json(&self, n: usize) -> Value {
        serde_json::from_str(&self.sent[n]).unwrap()
    }
}

/// One request through the app, with a metrics recorder of its own.
pub(crate) fn run_with(
    uri: &str,
    ladder: &[&str],
    extra: &str,
    body: &str,
    replies: Vec<Value>,
) -> Out {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&recorder, || {
        rt.block_on(async {
            let (url, seen) = upstream(replies).await;
            let (state, mut rx) = state(&url, ladder, extra);
            let request = axum::http::Request::post(uri)
                .header("content-type", "application/json")
                .body(Body::from(Bytes::from(body.to_owned())))
                .unwrap();
            let response = app(state).unwrap().oneshot(request).await.unwrap();
            let status = response.status();
            let header = response
                .headers()
                .get("x-firstpass-losses")
                .map(|v| v.to_str().unwrap().to_owned());
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(status.is_success(), "{status}: {text}");
            let trace = rx.recv().await.unwrap();
            let sent = seen.lock().unwrap().clone();
            Out {
                header,
                body: text,
                trace,
                sent,
                metrics: handle.render(),
            }
        })
    })
}

pub(crate) fn run(uri: &str, ladder: &[&str], body: &Value, reply: Value) -> Out {
    run_with(uri, ladder, "", &body.to_string(), vec![reply])
}

/// Receipt, header and metric all say exactly `want`.
fn check(name: &str, out: &Out, direction: LossDirection, want: &[K]) {
    let dir = direction.as_str();
    let want: BTreeSet<_> = want.iter().map(|k| (*k, dir)).collect();
    let got: BTreeSet<_> = out
        .losses()
        .into_iter()
        .filter(|(_, d)| *d == dir)
        .collect();
    assert_eq!(got, want, "{name}: receipt {:#?}", out.trace.attempts);
    let header = out.header.clone().unwrap_or_default();
    for (kind, _) in &want {
        let kind = kind.as_str();
        assert!(
            header.contains(&format!("{kind}=")),
            "{name}: header {header}"
        );
        let total: u32 = out
            .trace
            .attempts
            .iter()
            .flat_map(|a| &a.losses)
            .filter(|l| l.kind.as_str() == kind && l.direction.as_str() == dir)
            .map(|l| l.count)
            .sum();
        let series = format!(
            "firstpass_translation_losses_total{{kind=\"{kind}\",direction=\"{dir}\"}} {total}\n"
        );
        assert!(out.metrics.contains(&series), "{name}: {}", out.metrics);
    }
}

pub(crate) fn anthropic_ok() -> Value {
    json!({"model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn",
           "usage":{"input_tokens":1,"output_tokens":1}})
}

pub(crate) fn openai_ok() -> Value {
    json!({"model":"m","choices":[{"message":{"role":"assistant","content":"ok"},
           "finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}})
}

pub(crate) fn gemini_ok() -> Value {
    json!({"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],
           "usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}})
}

pub(crate) fn count(out: &Out, kind: K, detail: Option<&str>) -> u32 {
    out.trace
        .attempts
        .iter()
        .flat_map(|a| &a.losses)
        .filter(|l| l.kind == kind && l.detail.as_deref() == detail)
        .map(|l| l.count)
        .sum()
}

// ── no loss ──────────────────────────────────────────────────────────────────

#[test]
fn a_lossless_request_has_no_field_and_no_header() {
    for (uri, model, reply) in [(MESSAGES, HAIKU, anthropic_ok()), (CHAT, GPT, openai_ok())] {
        let body = json!({"model":"x","max_tokens":64,"messages":[{"role":"user","content":"hi"}]});
        let out = run(uri, &[model], &body, reply);
        assert_eq!(out.header, None, "{uri}");
        assert!(out.trace.attempts[0].losses.is_empty(), "{uri}");
        let receipt = serde_json::to_string(&out.trace).unwrap();
        assert!(!receipt.contains("\"losses\""), "{receipt}");
        assert!(!out.metrics.contains("translation_losses"), "{uri}");
    }
}

// ── request direction ────────────────────────────────────────────────────────

#[test]
fn chat_to_anthropic_records_what_the_rebuild_drops() {
    let body = json!({
        "model":"x",
        "temperature":0.2,
        "stop":["END"],
        "response_format":{"type":"json_object"},
        "metadata":{"a":"b"},
        "tool_choice":"required",
        "seed":7,
        "secret_vendor_field":"SECRET-VALUE",
        "tools":[{"type":"function","function":{"name":"t","strict":true,
                  "parameters":{"type":"object"}}}],
        "messages":[
            {"role":"system","content":"a"},
            {"role":"system","content":[{"type":"text","text":"b","cache_control":{"type":"ephemeral"}},
                                        {"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]},
            {"role":"user","content":[{"type":"text","text":"hi"}]},
            {"role":"assistant","content":[{"type":"text","text":"x"},{"type":"refusal","refusal":"r"}],
             "reasoning_content":"SECRET-THOUGHT","refusal":"no",
             "name":"n",
             "tool_calls":[{"id":"call_1","type":"function","extra_content":{"google":{}},
                            "function":{"name":"t","arguments":"not json"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"done"},
            {"role":"function","name":"t","content":"legacy"}
        ]
    });
    let out = run(CHAT, &[HAIKU], &body, anthropic_ok());
    check(
        "chat->anthropic",
        &out,
        LossDirection::Request,
        &[
            K::SamplingDropped,
            K::ResponseFormatDropped,
            K::MetadataDropped,
            K::FieldDropped,
            K::SystemRelocated,
            K::CacheControlDropped,
            K::ContentPartDropped,
            K::ThinkingDropped,
            K::RefusalDropped,
            K::ToolArgumentsRewritten,
            K::ThinkingSignatureDropped,
            K::MessageDropped,
            K::MaxTokensSynthesized,
        ],
    );
    let sent = out.sent_json(0);
    assert_eq!(sent["temperature"], 0.2);
    assert_eq!(sent["stop_sequences"], json!(["END"]));
    assert_eq!(sent["tool_choice"], json!({"type":"any"}));
    assert_eq!(sent["messages"][1]["content"][0]["text"], "x");
    assert_eq!(count(&out, K::SamplingDropped, Some("seed")), 1);
    assert_eq!(count(&out, K::FieldDropped, Some("strict")), 1);
    assert_eq!(count(&out, K::FieldDropped, Some("name")), 1);
    assert_eq!(count(&out, K::ContentPartDropped, Some("system")), 1);
    assert_eq!(count(&out, K::ContentPartDropped, Some("assistant")), 1);
    // A client-named field is never echoed: not its name, not its value, anywhere.
    assert_eq!(count(&out, K::FieldDropped, Some("other")), 1);
    let disclosed = format!(
        "{}{}{}",
        serde_json::to_string(&out.trace).unwrap(),
        out.header.as_deref().unwrap(),
        out.metrics
    );
    for secret in ["SECRET", "secret_vendor_field", "call_1"] {
        assert!(!disclosed.contains(secret), "{secret}: {disclosed}");
    }
}

#[test]
fn chat_parts_and_detail_are_recorded() {
    let body = json!({"model":"x","max_tokens":64,"messages":[{"role":"user","content":[
        {"type":"text","text":"hi","cache_control":{"type":"ephemeral"}},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AA","detail":"high"}}]}]});
    let out = run(CHAT, &[HAIKU], &body, anthropic_ok());
    check(
        "chat parts",
        &out,
        LossDirection::Request,
        &[K::CacheControlDropped, K::FieldDropped],
    );
}

#[test]
fn chat_effort_that_cannot_fit_is_dropped_and_one_that_fits_is_rewritten() {
    let small = json!({"model":"x","max_tokens":64,"reasoning_effort":"high",
                       "messages":[{"role":"user","content":"hi"}]});
    let out = run(CHAT, &[HAIKU], &small, anthropic_ok());
    check("small", &out, LossDirection::Request, &[K::EffortDropped]);

    let big = json!({"model":"x","max_tokens":9000,"reasoning_effort":"low",
                     "messages":[{"role":"user","content":"hi"}]});
    let out = run(CHAT, &[HAIKU], &big, anthropic_ok());
    check("big", &out, LossDirection::Request, &[K::EffortRewritten]);
}

#[test]
fn foreign_effort_on_a_verbatim_openai_body_and_a_pinned_effort_are_recorded() {
    let body = json!({"model":"x","max_tokens":9000,"thinking":{"type":"enabled","budget_tokens":2000},
                      "messages":[{"role":"user","content":"hi"}]});
    let out = run(CHAT, &[GPT], &body, openai_ok());
    check(
        "foreign",
        &out,
        LossDirection::Request,
        &[K::EffortRewritten],
    );

    let body = json!({"model":"x","max_tokens":64,"reasoning_effort":"low",
                      "messages":[{"role":"user","content":"hi"}]});
    let out = run(CHAT, &["openai/gpt-5.5@high"], &body, openai_ok());
    check(
        "pinned",
        &out,
        LossDirection::Request,
        &[K::EffortRewritten],
    );
}

#[test]
fn chat_to_gemini_records_ids_placeholder_signature_and_images_in_results() {
    let body = json!({"model":"x","max_tokens":64,
    "tools":[{"type":"function","function":{"name":"t","parameters":{"type":"object"}}}],
    "messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",
            "function":{"name":"t","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"call_1","content":[
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]}
    ]});
    let out = run(CHAT, &[GEM], &body, gemini_ok());
    check(
        "chat->gemini",
        &out,
        LossDirection::Request,
        &[K::ToolIdDropped, K::SignatureSynthesized, K::ImageDropped],
    );
}

#[test]
fn anthropic_to_gemini_records_what_the_builder_has_no_room_for() {
    let body = json!({"model":"x","max_tokens":64,"top_k":4,"stop_sequences":["x"],
        "system":[{"type":"text","text":"SYS","cache_control":{"type":"ephemeral"}}],
        "messages":[
            {"role":"user","content":[{"type":"text","text":"a"}]},
            {"role":"assistant","content":[{"type":"thinking","thinking":"t","signature":"s"},
                                           {"type":"text","text":"b","cache_control":{}}]},
            {"role":"user","content":"c"}]});
    let out = run(MESSAGES, &[GEM], &body, gemini_ok());
    check(
        "anthropic->gemini",
        &out,
        LossDirection::Request,
        &[K::CacheControlDropped, K::ThinkingDropped],
    );
    assert_eq!(count(&out, K::CacheControlDropped, None), 2);
    let config = &out.sent_json(0)["generationConfig"];
    assert_eq!(config["topK"], 4);
    assert_eq!(config["stopSequences"], json!(["x"]));
    // The block-form system prompt still arrives.
    assert_eq!(
        out.sent_json(0)["systemInstruction"]["parts"][0]["text"],
        "SYS"
    );
}

/// Bug: the Anthropic body went to an OpenAI rung with top-level `system`, which strict hosts
/// reject and lenient ones ignore.
#[test]
fn anthropic_system_prompt_reaches_an_openai_rung_as_a_message() {
    let body = json!({"model":"x","max_tokens":64,"stop_sequences":["END"],
        "system":[{"type":"text","text":"SYS","cache_control":{"type":"ephemeral"}}],
        "messages":[{"role":"user","content":"hi"}]});
    let out = run(MESSAGES, &["openai/gpt-4.1-mini"], &body, openai_ok());
    check(
        "anthropic->openai",
        &out,
        LossDirection::Request,
        &[K::SystemRelocated, K::CacheControlDropped],
    );
    let sent = out.sent_json(0);
    assert_eq!(sent.get("system"), None, "{sent}");
    assert_eq!(sent.get("stop_sequences"), None, "{sent}");
    assert_eq!(sent["stop"][0], "END");
    assert_eq!(
        sent["messages"][0],
        json!({"role":"system","content":"SYS"})
    );
}

#[test]
fn responses_translation_records_reasoning_items_custom_tools_and_removed_controls() {
    let body = json!({"model":"x","max_output_tokens":64,"prompt_cache_key":"k",
        "tools":[{"type":"custom","name":"c"}],
        "input":[
            {"type":"reasoning","encrypted_content":"SECRET","summary":[]},
            {"role":"user","content":[{"type":"input_text","text":"hi"},
                {"type":"input_image","image_url":"data:image/png;base64,AA","detail":"high"}]}]});
    let out = run(RESPONSES, &[HAIKU], &body, anthropic_ok());
    check(
        "responses->anthropic",
        &out,
        LossDirection::Request,
        &[
            K::ReasoningItemDropped,
            K::ToolRewritten,
            K::FieldDropped,
            K::ContentPartDropped,
        ]
        .into_iter()
        .filter(|k| *k != K::ContentPartDropped)
        .collect::<Vec<_>>(),
    );
    assert_eq!(count(&out, K::FieldDropped, Some("prompt_cache_key")), 1);
    assert_eq!(count(&out, K::FieldDropped, Some("detail")), 1);
}

/// A native rung gets the client's body, so translation losses do not apply to it.
#[test]
fn a_native_responses_rung_loses_nothing() {
    let body = json!({"model":"x","store":false,"prompt_cache_key":"k",
        "input":[{"type":"reasoning","encrypted_content":"e","summary":[]},
                 {"role":"user","content":"hi"}]});
    let reply = json!({"object":"response","model":"m","output":[{"type":"message",
        "content":[{"type":"output_text","text":"ok"}]}],
        "usage":{"input_tokens":1,"output_tokens":1}});
    let out = run(RESPONSES, &[GPT], &body, reply);
    assert_eq!(out.header, None);
    assert!(out.trace.attempts[0].losses.is_empty());
}

#[test]
fn gemini_inbound_records_ids_signatures_and_declaration_extras() {
    let body = json!({
    "tools":[{"functionDeclarations":[{"name":"t","response":{}}]}],
    "generationConfig":{"maxOutputTokens":64,"thinkingConfig":{"thinkingBudget":100}},
    "contents":[
        {"role":"user","parts":[{"text":"hi"}]},
        {"role":"model","parts":[{"text":"a","thoughtSignature":"SIG"},
                                 {"functionCall":{"name":"t","args":{}}}]},
        {"role":"user","parts":[{"functionResponse":{"name":"t","response":{}}}]},
        {"role":"model","parts":[{"functionCall":{"id":"g1","name":"t","args":{}}}]},
        {"role":"user","parts":[{"functionResponse":{"name":"t","response":{}}}]}
    ]});
    let out = run(GEMINI, &[GPT], &body, openai_ok());
    check(
        "gemini->openai",
        &out,
        LossDirection::Request,
        &[
            K::ThinkingSignatureDropped,
            K::ToolIdSynthesized,
            K::ToolIdRewritten,
            K::FieldDropped,
            K::EffortRewritten,
        ],
    );
}

#[test]
fn prompt_cache_markers_the_proxy_adds_are_recorded() {
    let long = "x".repeat(4000);
    let body = json!({"model":"x","max_tokens":64,"system":long,
                      "messages":[{"role":"user","content":"hi"}]});
    let out = run_with(
        MESSAGES,
        &[HAIKU],
        "\n[escalation]\nprompt_cache = true\n",
        &body.to_string(),
        vec![anthropic_ok()],
    );
    check(
        "prompt_cache",
        &out,
        LossDirection::Request,
        &[K::CacheControlSynthesized],
    );
}

#[test]
fn a_condensed_retry_records_the_elided_history() {
    let messages: Vec<Value> = (0..12)
        .map(|i| json!({"role": if i % 2 == 0 {"user"} else {"assistant"}, "content":"m"}))
        .collect();
    let body = json!({"model":"x","max_tokens":64,"temperature":0.1,"messages":messages,
        "system":[{"type":"text","text":"s","cache_control":{"type":"ephemeral"}}]});
    let overflow = json!({"__status":400,"error":{"message":"prompt is too long"}});
    let out = run_with(
        MESSAGES,
        &[HAIKU],
        "\n[escalation.condense]\nkeep_head = 1\nkeep_tail = 2\n",
        &body.to_string(),
        vec![overflow, anthropic_ok()],
    );
    check(
        "condense",
        &out,
        LossDirection::Request,
        &[
            K::HistoryCondensed,
            K::SamplingDropped,
            K::CacheControlDropped,
        ],
    );
    assert!(out.trace.attempts[0].losses.is_empty(), "sent verbatim");
}

// ── response direction ───────────────────────────────────────────────────────

fn chat_hi() -> Value {
    json!({"model":"x","max_tokens":64,"messages":[{"role":"user","content":"hi"}]})
}

#[test]
fn an_anthropic_answer_to_a_chat_client() {
    let reply = json!({"model":"m","stop_reason":"refusal",
        "content":[
            {"type":"thinking","thinking":"SECRET","signature":"SIG"},
            {"type":"server_tool_use","id":"s","name":"web_search","input":{}},
            {"type":"text","text":"ok","citations":[{"url":"u"}]}],
        "usage":{"input_tokens":1,"output_tokens":1,"cache_creation_input_tokens":5}});
    let out = run(CHAT, &[HAIKU], &chat_hi(), reply);
    check(
        "anthropic->chat",
        &out,
        LossDirection::Response,
        &[
            K::ThinkingDropped,
            K::ContentPartDropped,
            K::CitationsDropped,
            K::StopReasonMapped,
            K::UsageDetailDropped,
        ],
    );
}

#[test]
fn an_anthropic_answer_to_its_own_client_loses_only_the_rebuilt_envelope() {
    let reply = json!({"model":"m","stop_reason":"end_turn","container":{"id":"c"},
        "content":[{"type":"thinking","thinking":"t","signature":"s"},
                   {"type":"text","text":"ok","citations":[{"url":"u"}]}],
        "usage":{"input_tokens":1,"output_tokens":1,"server_tool_use":{"web_search_requests":1}}});
    let out = run(MESSAGES, &[HAIKU], &chat_hi(), reply);
    check(
        "anthropic->anthropic",
        &out,
        LossDirection::Response,
        &[K::FieldDropped, K::UsageDetailDropped],
    );
}

#[test]
fn an_openai_answer_to_a_chat_client() {
    let reply = json!({"model":"m","choices":[
        {"finish_reason":"content_filter","logprobs":{"content":[]},
         "message":{"role":"assistant","content":"ok","refusal":"no","reasoning_content":"r",
                    "annotations":[{}],"audio":{"id":"a"}}},
        {"message":{"content":"second"}}],
        "usage":{"prompt_tokens":1,"completion_tokens":1,
                 "completion_tokens_details":{"reasoning_tokens":3}}});
    let out = run(CHAT, &[GPT], &chat_hi(), reply);
    check(
        "openai->chat",
        &out,
        LossDirection::Response,
        &[
            K::RefusalDropped,
            K::ThinkingDropped,
            K::CitationsDropped,
            K::ContentPartDropped,
            K::FieldDropped,
            K::StopReasonMapped,
            K::UsageDetailDropped,
        ],
    );
}

pub(crate) fn openai_tool_reply(id: &str, args: &str) -> Value {
    json!({"model":"m","choices":[{"finish_reason":"tool_calls","message":{"role":"assistant",
        "content":"ok","tool_calls":[{"id":id,"type":"function","extra_content":{"google":{}},
        "function":{"name":"t","arguments":args}}]}}],
        "usage":{"prompt_tokens":1,"completion_tokens":1}})
}

#[test]
fn an_openai_tool_call_to_an_anthropic_client() {
    let out = run(MESSAGES, &[GPT], &chat_hi(), openai_tool_reply("", "nope"));
    check(
        "openai->anthropic",
        &out,
        LossDirection::Response,
        &[
            K::ToolIdSynthesized,
            K::ToolArgumentsRewritten,
            K::ThinkingSignatureDropped,
        ],
    );
}

#[test]
fn an_openai_tool_call_to_a_gemini_client_loses_its_id() {
    let body = json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                      "generationConfig":{"maxOutputTokens":64}});
    let out = run(GEMINI, &[GPT], &body, openai_tool_reply("call_9", "{}"));
    check(
        "openai->gemini",
        &out,
        LossDirection::Response,
        &[K::ToolIdDropped],
    );
}

#[test]
fn a_gemini_answer_to_a_chat_client() {
    let reply = json!({"candidates":[
        {"finishReason":"SAFETY","safetyRatings":[{}],"citationMetadata":{"citationSources":[{}]},
         "content":{"parts":[{"text":"ok","thoughtSignature":"SIG"},{"inlineData":{}},
                             {"functionCall":{"name":"t","args":{}}}]}},
        {"content":{"parts":[]}}],
        "usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"thoughtsTokenCount":2}});
    let out = run(CHAT, &[GEM], &chat_hi(), reply);
    check(
        "gemini->chat",
        &out,
        LossDirection::Response,
        &[
            K::SafetyRatingsDropped,
            K::CitationsDropped,
            K::ThinkingSignatureDropped,
            K::ContentPartDropped,
            K::ToolIdSynthesized,
            K::StopReasonMapped,
            K::FieldDropped,
            K::UsageDetailDropped,
        ],
    );
}

/// An Anthropic client's OpenAI-spelled effort on its own rung: thinking is enabled, which
/// costs the sampling parameter.
#[test]
fn enabling_thinking_on_a_verbatim_body_records_the_sampling_it_removes() {
    let body = json!({"model":"x","max_tokens":9000,"temperature":0.5,"reasoning_effort":"low",
                      "messages":[{"role":"user","content":"hi"}]});
    let out = run(MESSAGES, &[HAIKU], &body, anthropic_ok());
    check(
        "verbatim effort",
        &out,
        LossDirection::Request,
        &[K::EffortRewritten, K::SamplingDropped],
    );
}

#[test]
fn counts_and_details_of_an_openai_answer() {
    let reply = json!({"model":"m","choices":[
        {"finish_reason":"tool_calls","logprobs":{"content":[]},
         "message":{"role":"assistant","content":"ok",
            "tool_calls":[{"id":"c1","type":"function","function":{"arguments":"{}"}}]}},
        {"message":{"content":"second"}}],
        "usage":{"prompt_tokens":1,"completion_tokens":1}});
    let out = run(MESSAGES, &[GPT], &chat_hi(), reply);
    assert_eq!(count(&out, K::FieldDropped, Some("logprobs")), 1);
    assert_eq!(count(&out, K::FieldDropped, Some("choices")), 1);
    assert_eq!(count(&out, K::ContentPartDropped, Some("tool_call")), 1);
}

#[test]
fn tool_ids_and_signatures_across_dialects() {
    let gemini_body = json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
                             "generationConfig":{"maxOutputTokens":64}});
    let anthropic_tool = json!({"model":"m","stop_reason":"tool_use",
        "content":[{"type":"tool_use","id":"toolu_1","name":"t","input":{}}],
        "usage":{"input_tokens":1,"output_tokens":1}});
    let out = run(GEMINI, &[HAIKU], &gemini_body, anthropic_tool);
    check(
        "anthropic->gemini",
        &out,
        LossDirection::Response,
        &[K::ToolIdDropped],
    );

    let signed = json!({"candidates":[{"finishReason":"STOP","content":{"parts":[
        {"text":"ok"},
        {"thoughtSignature":"SIG","functionCall":{"id":"g1","name":"t","args":{}}}]}}],
        "usageMetadata":{}});
    let out = run(GEMINI, &[GEM], &gemini_body, signed.clone());
    check(
        "gemini->gemini",
        &out,
        LossDirection::Response,
        &[K::ToolIdDropped],
    );
    let out = run(MESSAGES, &[GEM], &chat_hi(), signed);
    check(
        "gemini->anthropic",
        &out,
        LossDirection::Response,
        &[K::ThinkingSignatureDropped],
    );
}

#[test]
fn the_speculative_engine_records_losses_too() {
    let body = json!({"model":"x","max_tokens":64,"seed":1,
                      "messages":[{"role":"user","content":"hi"}]});
    let out = run_with(
        CHAT,
        &[HAIKU, SONNET],
        "\n[escalation]\nspeculation = 1\n",
        &body.to_string(),
        vec![anthropic_ok()],
    );
    check(
        "speculative",
        &out,
        LossDirection::Request,
        &[K::SamplingDropped],
    );
}

// ── streaming ────────────────────────────────────────────────────────────────

#[test]
fn a_stream_discloses_losses_in_the_sse_comment() {
    let body = json!({"model":"x","stream":true,"seed":1,"max_tokens":64,
                      "messages":[{"role":"user","content":"hi"}]});
    let out = run(CHAT, &[HAIKU], &body, anthropic_ok());
    assert_eq!(out.header, None, "headers left before the outcome existed");
    assert!(
        out.body.contains(" losses=sampling_dropped=1"),
        "{}",
        out.body
    );
}

/// Bug: the Anthropic stream renderer turned server-tool blocks into empty text and dropped
/// citations.
#[test]
fn an_anthropic_stream_keeps_server_blocks_and_citations() {
    let body = json!({"model":"x","stream":true,"max_tokens":64,
                      "messages":[{"role":"user","content":"hi"}]});
    let reply = json!({"model":"m","stop_reason":"end_turn",
        "content":[{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}},
                   {"type":"text","text":"ok","citations":[{"url":"https://cited.example"}]}],
        "usage":{"input_tokens":1,"output_tokens":1}});
    let out = run(MESSAGES, &[HAIKU], &body, reply);
    assert!(out.body.contains("srvtoolu_1"), "{}", out.body);
    assert!(out.body.contains("citations_delta"), "{}", out.body);
    assert!(out.body.contains("https://cited.example"), "{}", out.body);
}

// ── fidelity ─────────────────────────────────────────────────────────────────

/// Escalating to another Anthropic model sends the client's `messages`, `system` and `tools`
/// byte for byte: thinking blocks, signatures, cache markers and key order included.
#[test]
fn anthropic_to_anthropic_is_byte_identical_on_both_rungs() {
    let system = r#"[{"type":"text","text":"s","cache_control":{"type":"ephemeral"}}]"#;
    let tools = r#"[{"name":"t","input_schema":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"number"}},"required":["z"]},"description":"d"}]"#;
    let messages = r#"[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"thinking","thinking":"t","signature":"EqoB+/=="},{"type":"redacted_thinking","data":"ZZ"},{"type":"tool_use","id":"toolu_01","name":"t","input":{"z":"1","a":2.5}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_01","content":"r"}]}]"#;
    let body = format!(
        r#"{{"model":"x","max_tokens":64,"system":{system},"tools":{tools},"messages":{messages},"vendor_new_field":1}}"#
    );
    let empty = json!({"model":"m","content":[{"type":"text","text":""}],
                       "usage":{"input_tokens":1,"output_tokens":1}});
    let out = run_with(
        MESSAGES,
        &[HAIKU, SONNET],
        "",
        &body,
        vec![empty, anthropic_ok()],
    );
    assert_eq!(out.sent.len(), 2);
    for sent in &out.sent {
        for (key, want) in [("system", system), ("tools", tools), ("messages", messages)] {
            assert!(sent.contains(&format!("\"{key}\":{want}")), "{key}: {sent}");
        }
        assert!(sent.contains("\"vendor_new_field\":1"), "{sent}");
    }
    assert!(out.sent[1].contains("\"model\":\"claude-sonnet-5\""));
    assert_eq!(out.header, None);
}

/// Bug: an all-OpenAI ladder rejected an http image URL with a 400 although it forwards the
/// client's body verbatim.
#[test]
fn an_http_image_url_reaches_an_openai_ladder() {
    let body = json!({"model":"x","max_tokens":64,"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"https://img.example/a.png"}}]}]});
    let out = run(CHAT, &[GPT], &body, openai_ok());
    assert_eq!(
        out.sent_json(0)["messages"][0]["content"][0]["image_url"]["url"],
        "https://img.example/a.png"
    );
    assert_eq!(out.header, None);
}

// ── tool-call id round trip ──────────────────────────────────────────────────

fn chat_turn(history: &[Value]) -> Value {
    json!({"model":"x","max_tokens":64,"messages":history,
        "tools":[{"type":"function","function":{"name":"t","parameters":{"type":"object"}}}]})
}

pub(crate) fn pairs(sent: &Value) -> (Vec<String>, Vec<String>) {
    let (mut uses, mut results) = (Vec::new(), Vec::new());
    for m in sent["messages"].as_array().unwrap() {
        for c in m["tool_calls"].as_array().into_iter().flatten() {
            uses.push(c["id"].as_str().unwrap().to_owned());
        }
        if let Some(id) = m["tool_call_id"].as_str() {
            results.push(id.to_owned());
        }
        for b in m["content"].as_array().into_iter().flatten() {
            match b["type"].as_str() {
                Some("tool_use") => uses.push(b["id"].as_str().unwrap().to_owned()),
                Some("tool_result") => {
                    results.push(b["tool_use_id"].as_str().unwrap().to_owned());
                }
                _ => {}
            }
        }
    }
    (uses, results)
}

/// Gemini issues a call with no id, the conversation continues on Anthropic, then on OpenAI, then
/// back on Gemini: every result still pairs with its call.
#[test]
fn tool_call_ids_pair_across_providers() {
    let call_reply = json!({"candidates":[{"content":{"parts":[
        {"functionCall":{"name":"t","args":{}}},{"functionCall":{"name":"t","args":{}}}]},
        "finishReason":"STOP"}],"usageMetadata":{}});
    let mut history = vec![json!({"role":"user","content":"hi"})];
    let first = run(CHAT, &[GEM], &chat_turn(&history), call_reply);
    let answer: Value = serde_json::from_str(&first.body).unwrap();
    let message = answer["choices"][0]["message"].clone();
    let ids: Vec<String> = message["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["id"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(ids.len(), 2);
    assert_ne!(ids[0], ids[1]);
    for id in &ids {
        assert!(id.len() <= 40, "{id}");
        assert!(
            id.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
            "{id}"
        );
    }
    history.push(message);
    for id in &ids {
        history.push(json!({"role":"tool","tool_call_id":id,"content":"r"}));
    }
    for (model, reply) in [(HAIKU, anthropic_ok()), (GPT, openai_ok())] {
        let out = run(CHAT, &[model], &chat_turn(&history), reply);
        let (uses, results) = pairs(&out.sent_json(0));
        assert_eq!(uses, ids, "{model}");
        assert_eq!(results, ids, "{model}");
    }
    let back = run(CHAT, &[GEM], &chat_turn(&history), gemini_ok());
    let sent = back.sent_json(0);
    assert_eq!(sent["contents"][1]["parts"].as_array().unwrap().len(), 2);
    assert_eq!(
        sent["contents"][2]["parts"][1]["functionResponse"]["name"],
        "t"
    );
}

#[test]
fn explain_says_what_was_lost_in_plain_words() {
    let body = json!({"model":"x","max_tokens":64,"seed":1,
                      "messages":[{"role":"user","content":"hi"}]});
    let out = run(CHAT, &[HAIKU], &body, anthropic_ok());
    let explained = crate::cli::explain_trace(&out.trace);
    assert_eq!(
        explained.attempts[0].losses,
        ["request: sampling parameter removed (seed), 1 time(s)"]
    );
}

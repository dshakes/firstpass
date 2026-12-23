//! `stream = "window"` (ADR 0021), end to end: a real client, the real proxy and its real provider
//! clients, and a local upstream that streams what the test scripts.
//!
//! `b1`..`b8` are the defects the first attempt at this feature was rejected for. `a_`..`f_` are
//! the outcomes of the ADR's table. The virtual-key cap is tested in `src/vk.rs`, next to the
//! harness it needs.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri, header::CONTENT_TYPE};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use bytes::Bytes;
use firstpass_core::cost::{PriceTable, TokenUse};
use firstpass_core::{
    BudgetCap, GENESIS_HASH, ServedFrom, Trace, Verdict, WindowOutcome, verify_chain,
};
use firstpass_proxy::proxy::AppState;
use firstpass_proxy::{ProxyConfig, app, provider::ProviderRegistry, store};
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};

const HAIKU: &str = "anthropic/claude-haiku-4-5";
const SONNET: &str = "anthropic/claude-sonnet-5";
const GPT: &str = "openai/gpt-4o-mini";
const GPT_TOP: &str = "openai/gpt-4o";
/// 60 characters in twelve events.
const WORDS: [&str; 12] = [
    "alfa ", "brav ", "char ", "delt ", "echo ", "foxt ", "golf ", "hote ", "indi ", "juli ",
    "kilo ", "lima ",
];

fn all_words() -> String {
    WORDS.concat()
}

// ── Upstream ─────────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
enum Say {
    Text(String),
    /// A raw event payload, in the upstream's own dialect.
    Raw(Value),
    /// Wait for the test.
    Wait(Arc<Notify>),
    /// Drop the connection mid-answer.
    Cut,
    /// End the body without the closing events.
    Stop,
}

/// What a model answers. A call without `stream` gets the text whole.
#[derive(Clone)]
struct Script {
    say: Vec<Say>,
    usage: Option<(u64, u64)>,
    model: Option<&'static str>,
}

fn script(say: Vec<Say>) -> Script {
    Script {
        say,
        usage: Some((1000, 200)),
        model: None,
    }
}

fn says(parts: &[&str]) -> Vec<Say> {
    parts.iter().map(|p| Say::Text((*p).to_owned())).collect()
}

#[derive(Clone)]
struct Hit {
    path: String,
    headers: HeaderMap,
    body: Value,
}

#[derive(Clone, Default)]
struct Upstream {
    scripts: Arc<HashMap<String, Script>>,
    hits: Arc<Mutex<Vec<Hit>>>,
    /// Events that were taken off the script.
    sent: Arc<AtomicUsize>,
    /// The proxy hung up before the script ended.
    cancelled: Arc<AtomicBool>,
    url: String,
}

impl Upstream {
    fn hits(&self) -> Vec<Hit> {
        self.hits.lock().unwrap().clone()
    }

    fn models(&self) -> Vec<String> {
        let model = |h: Hit| h.body["model"].as_str().unwrap_or_default().to_owned();
        self.hits().into_iter().map(model).collect()
    }
}

struct Chan(mpsc::Receiver<Result<Bytes, std::io::Error>>);

impl futures_core::Stream for Chan {
    type Item = Result<Bytes, std::io::Error>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

async fn upstream(scripts: &[(&str, Script)]) -> Upstream {
    let mut up = Upstream {
        scripts: Arc::new(
            scripts
                .iter()
                .map(|(m, s)| (m.split_once('/').unwrap().1.to_owned(), s.clone()))
                .collect(),
        ),
        ..Upstream::default()
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    up.url = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new().fallback(answer).with_state(up.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    up
}

fn event(anthropic: bool, v: &Value) -> Bytes {
    Bytes::from(if anthropic {
        format!("event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap())
    } else {
        format!("data: {v}\n\n")
    })
}

async fn answer(State(up): State<Upstream>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    up.hits.lock().unwrap().push(Hit {
        path: uri.path().to_owned(),
        headers,
        body: body.clone(),
    });
    let asked = body["model"].as_str().unwrap_or_default().to_owned();
    if uri.path().contains(":generateContent") {
        return Json(json!({
            "candidates": [{ "content": { "role": "model", "parts": [{ "text": "gemini" }] },
                             "finishReason": "STOP" }],
            "usageMetadata": { "promptTokenCount": 5, "candidatesTokenCount": 3 },
        }))
        .into_response();
    }
    let Some(script) = up.scripts.get(&asked).cloned() else {
        return (StatusCode::NOT_FOUND, Json(json!({ "error": asked }))).into_response();
    };
    let model = script.model.map_or(asked, str::to_owned);
    let anthropic = uri.path() == "/v1/messages";
    let (input, output) = script.usage.unwrap_or_default();
    if body["stream"] != true {
        let text: String = script
            .say
            .iter()
            .map(|s| if let Say::Text(t) = s { t } else { "" })
            .collect();
        let text = text.as_str();
        return Json(match uri.path() {
            "/v1/messages" => json!({ "id": "m", "type": "message", "role": "assistant",
                "model": model, "content": [{ "type": "text", "text": text }],
                "stop_reason": "end_turn",
                "usage": { "input_tokens": input, "output_tokens": output } }),
            "/v1/responses" => json!({ "id": "r", "object": "response", "status": "completed",
                "model": model, "output": [{ "type": "message", "id": "o", "role": "assistant",
                    "status": "completed", "content": [{ "type": "output_text", "text": text,
                                                         "annotations": [] }] }],
                "usage": { "input_tokens": input, "output_tokens": output } }),
            _ => json!({ "id": "c", "object": "chat.completion", "created": 7, "model": model,
                "choices": [{ "index": 0, "finish_reason": "stop",
                              "message": { "role": "assistant", "content": text } }],
                "usage": { "prompt_tokens": input, "completion_tokens": output } }),
        })
        .into_response();
    }
    let chunk = move |delta: Value, finish: Value| {
        json!({ "id": "c", "object": "chat.completion.chunk", "created": 7, "model": model,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] })
    };
    let (tx, rx) = mpsc::channel(1);
    tokio::spawn(async move {
        let mut out = if anthropic {
            // The output count here is a placeholder; the real one comes at the end, or never.
            let usage = json!({ "input_tokens": 1000, "output_tokens": 1 });
            let model = chunk(json!({}), Value::Null)["model"].clone();
            vec![
                json!({ "type": "message_start", "message": { "id": "m", "type": "message",
                    "role": "assistant", "model": model, "content": [], "stop_reason": null,
                    "usage": usage } }),
                json!({ "type": "content_block_start", "index": 0,
                    "content_block": { "type": "text", "text": "" } }),
                json!({ "type": "ping" }),
            ]
        } else {
            vec![chunk(
                json!({ "role": "assistant", "content": "", "refusal": null }),
                Value::Null,
            )]
        };
        let mut ending = true;
        for s in script.say {
            match s {
                Say::Text(t) if anthropic => out.push(json!({ "type": "content_block_delta",
                    "index": 0, "delta": { "type": "text_delta", "text": t } })),
                Say::Text(t) => out.push(chunk(json!({ "content": t }), Value::Null)),
                Say::Raw(v) => out.push(v),
                Say::Wait(n) => {
                    for v in out.drain(..) {
                        let _ = tx.send(Ok(event(anthropic, &v))).await;
                    }
                    tokio::select! {
                        () = n.notified() => {}
                        () = tx.closed() => {}
                    }
                }
                Say::Cut => {
                    for v in out.drain(..) {
                        let _ = tx.send(Ok(event(anthropic, &v))).await;
                    }
                    // Let what was sent arrive before the reset does.
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    let _ = tx.send(Err(std::io::Error::other("cut"))).await;
                    return;
                }
                Say::Stop => {
                    ending = false;
                    break;
                }
            }
            for v in out.drain(..) {
                if tx.send(Ok(event(anthropic, &v))).await.is_err() {
                    up.cancelled.store(true, Ordering::SeqCst);
                    return;
                }
                up.sent.fetch_add(1, Ordering::SeqCst);
            }
        }
        if ending && anthropic {
            out.push(json!({ "type": "content_block_stop", "index": 0 }));
            let mut end = json!({ "type": "message_delta",
                "delta": { "stop_reason": "end_turn", "stop_sequence": null } });
            if script.usage.is_some() {
                end["usage"] = json!({ "output_tokens": output });
            }
            out.push(end);
            out.push(json!({ "type": "message_stop" }));
        } else if ending {
            out.push(chunk(json!({}), json!("stop")));
            if script.usage.is_some() && body["stream_options"]["include_usage"] == true {
                let mut end = chunk(json!({}), Value::Null);
                end["choices"] = json!([]);
                end["usage"] = json!({ "prompt_tokens": input, "completion_tokens": output });
                out.push(end);
            }
        }
        for v in out {
            let _ = tx.send(Ok(event(anthropic, &v))).await;
        }
        if ending && !anthropic {
            let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
        }
    });
    (
        [(CONTENT_TYPE, "text/event-stream")],
        Body::from_stream(Chan(rx)),
    )
        .into_response()
}

// ── Proxy ────────────────────────────────────────────────────────────────────────────────────

struct Setup<'a> {
    ladder: &'a [&'a str],
    gates: &'a str,
    /// Keys of the route itself.
    route: &'a str,
    extra: &'a str,
}

const WINDOW_20: &str = "stream = \"window\"\nstream_window_chars = 20";

impl Default for Setup<'_> {
    fn default() -> Self {
        Self {
            ladder: &[HAIKU, SONNET],
            gates: "\"non-empty\"",
            route: WINDOW_20,
            extra: "",
        }
    }
}

struct Proxy {
    url: String,
    db: PathBuf,
    state: AppState,
}

fn config(up: &str, setup: &Setup<'_>, db: &str) -> Result<ProxyConfig, String> {
    let ladder = json!(setup.ladder);
    let toml = format!(
        "[[price]]\nmodel = \"{GPT}\"\ninput_per_mtok = 0.15\noutput_per_mtok = 0.6\n\
         [[price]]\nmodel = \"{GPT_TOP}\"\ninput_per_mtok = 2.5\noutput_per_mtok = 10.0\n\
         {}\n[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = {ladder}\ngates = [{}]\n{}\n",
        setup.extra, setup.gates, setup.route
    );
    ProxyConfig::from_lookup(move |key| match key {
        "FIRSTPASS_UPSTREAM_ANTHROPIC"
        | "FIRSTPASS_UPSTREAM_OPENAI"
        | "FIRSTPASS_UPSTREAM_GEMINI" => Some(up.to_owned()),
        "FIRSTPASS_CONFIG_TOML" => Some(toml.clone()),
        "FIRSTPASS_DB" => Some(db.to_owned()),
        _ => None,
    })
    .map_err(|e| e.to_string())
}

async fn proxy(up: &Upstream, setup: Setup<'_>) -> Proxy {
    let db = std::env::temp_dir().join(format!("firstpass-win-{}.db", uuid::Uuid::now_v7()));
    let config = config(&up.url, &setup, &db.to_string_lossy()).unwrap();
    let defs = config.routing.as_ref().unwrap().providers.clone();
    let (traces, _writer) = store::open(&db).unwrap();
    let state = AppState {
        providers: ProviderRegistry::from_config(
            &defs,
            &config.upstream_anthropic,
            &config.upstream_openai,
        ),
        promoter: firstpass_proxy::proxy::build_promoter_async(&config)
            .await
            .unwrap(),
        verified_cache: None,
        config: Arc::new(config),
        http: reqwest::Client::new(),
        gate_health: Arc::default(),
        shadow_ledger: Arc::default(),
        byok: Default::default(),
        sessions: Default::default(),
        mcp_gateway: None,
        paired_ledger: Arc::default(),
        experiments: Arc::default(),
        guardrails: Arc::default(),
        traces,
        adaptive: Some(Arc::new(Mutex::new(
            firstpass_core::conformal::AdaptiveConformal::new(0.1, 0.05, 0.5),
        ))),
        eprocess: Some(Arc::new(Mutex::new(
            firstpass_core::eprocess::EProcessRiskControl::new(0.1, 0.05, 0.5, &[0.5, 1.0]),
        ))),
        bandit: None,
        predictor: None,
        prior: None,
        tenant_rate_limiter: None,
        spill: None,
        vk: None,
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let router = app(state.clone()).unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    Proxy { url, db, state }
}

impl Proxy {
    async fn receipts(&self, n: usize) -> Vec<Trace> {
        for _ in 0..500 {
            let traces = store::load_all_traces(&self.db).unwrap_or_default();
            if traces.len() >= n {
                assert_eq!(traces.len(), n);
                verify_chain(&traces, GENESIS_HASH).unwrap();
                return traces;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("fewer than {n} receipts");
    }

    async fn receipt(&self) -> Trace {
        self.receipts(1).await.remove(0)
    }
}

// ── Client ───────────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq)]
enum Api {
    Messages,
    Chat,
}

const APIS: [Api; 2] = [Api::Messages, Api::Chat];

impl Api {
    /// A two-rung ladder of this API's own vendor.
    fn ladder(self) -> [&'static str; 2] {
        match self {
            Api::Messages => [HAIKU, SONNET],
            Api::Chat => [GPT, GPT_TOP],
        }
    }

    fn body(self) -> Value {
        json!({ "model": "x", "max_tokens": 256, "stream": true,
                "messages": [{ "role": "user", "content": "hi" }] })
    }

    fn post(self, base: &str, body: &Value) -> reqwest::RequestBuilder {
        let http = reqwest::Client::new();
        match self {
            Api::Messages => http
                .post(format!("{base}/v1/messages"))
                .header("x-api-key", CALLER),
            Api::Chat => http
                .post(format!("{base}/v1/chat/completions"))
                .bearer_auth(CALLER),
        }
        .json(body)
    }
}

const CALLER: &str = "caller-credential-fixture";

/// A response being read, split into its SSE events.
struct Reader {
    api: Api,
    resp: reqwest::Response,
    raw: String,
}

impl Reader {
    async fn open(api: Api, p: &Proxy) -> Self {
        Self::send(api, api.post(&p.url, &api.body())).await
    }

    async fn send(api: Api, req: reqwest::RequestBuilder) -> Self {
        let resp = req.send().await.unwrap();
        assert_eq!(resp.status(), 200);
        Self {
            api,
            resp,
            raw: String::new(),
        }
    }

    /// Read until nothing arrives for a while.
    async fn settle(&mut self) {
        while let Ok(Ok(Some(b))) =
            tokio::time::timeout(Duration::from_millis(250), self.resp.chunk()).await
        {
            self.raw.push_str(std::str::from_utf8(&b).unwrap());
        }
    }

    async fn end(mut self) -> Answer {
        while let Some(b) = self.resp.chunk().await.unwrap() {
            self.raw.push_str(std::str::from_utf8(&b).unwrap());
        }
        Answer::new(self.api, &self.raw)
    }
}

/// A finished or partial stream, checked against the client's dialect.
#[derive(Debug)]
struct Answer {
    text: String,
    events: Vec<Value>,
    /// The dialect's own end of message was sent.
    ended: bool,
    error: Option<Value>,
    raw: String,
}

impl Answer {
    fn new(api: Api, raw: &str) -> Self {
        let mut a = Answer {
            text: String::new(),
            events: Vec::new(),
            ended: false,
            error: None,
            raw: raw.to_owned(),
        };
        assert!(
            raw.is_empty() || raw.ends_with("\n\n"),
            "cut mid-event: {raw}"
        );
        for frame in raw.split("\n\n").filter(|f| !f.is_empty()) {
            let line = |p: &str| frame.lines().find_map(|l| l.strip_prefix(p));
            let Some(data) = line("data: ") else {
                assert!(frame.starts_with(':'), "not an event: {frame}");
                continue;
            };
            assert!(!a.ended && a.error.is_none(), "event after the end: {raw}");
            if data == "[DONE]" {
                assert_eq!(api, Api::Chat);
                a.ended = true;
                continue;
            }
            let v: Value = serde_json::from_str(data).unwrap();
            match api {
                Api::Messages => {
                    assert_eq!(line("event: "), v["type"].as_str(), "{frame}");
                    match v["type"].as_str().unwrap() {
                        "message_stop" => a.ended = true,
                        "error" => a.error = Some(v["error"].clone()),
                        _ => {}
                    }
                    a.text += v["delta"]["text"].as_str().unwrap_or_default();
                }
                Api::Chat => {
                    assert_eq!(line("event: "), None, "Chat events are unnamed: {frame}");
                    if let Some(e) = v.get("error") {
                        a.error = Some(e.clone());
                    } else {
                        assert_eq!(v["object"], "chat.completion.chunk", "{frame}");
                        let delta = &v["choices"][0]["delta"];
                        a.text += delta["content"].as_str().unwrap_or_default();
                    }
                }
            }
            a.events.push(v);
        }
        if api == Api::Messages && !a.events.is_empty() && a.error.is_none() {
            assert_eq!(a.events[0]["type"], "message_start");
            let count = |t: &str| a.events.iter().filter(|e| e["type"] == t).count();
            assert_eq!(count("message_start"), 1);
            assert!(count("content_block_start") >= 1);
        }
        if api == Api::Chat {
            let ids: Vec<_> = a.events.iter().filter_map(|e| e.get("id")).collect();
            assert!(ids.windows(2).all(|w| w[0] == w[1]), "one answer, one id");
        }
        a
    }
}

fn cost(model: &str, input: u64, output: u64) -> f64 {
    let builtin = PriceTable::defaults();
    let used = TokenUse {
        input,
        output,
        ..TokenUse::default()
    };
    match model {
        GPT => (input as f64 * 0.15 + output as f64 * 0.6) / 1e6,
        GPT_TOP => (input as f64 * 2.5 + output as f64 * 10.0) / 1e6,
        _ => builtin.get(model).unwrap().cost_with_cache(used),
    }
}

/// Every body byte as input, plus the output cap: what the caps reserve.
fn worst(model: &str, api: Api) -> f64 {
    cost(model, api.body().to_string().len() as u64, 256)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

const NOT_JSON: &str = "\"json-valid\"";

// ── The rejected defects ─────────────────────────────────────────────────────────────────────

/// A caller's key goes to the vendor it belongs to, in window mode exactly as in buffered mode.
#[tokio::test]
async fn b1_a_callers_key_never_reaches_another_vendor() {
    let up = upstream(&[(HAIKU, script(says(&WORDS))), (GPT, script(says(&WORDS)))]).await;
    for route in [WINDOW_20, ""] {
        for (api, model) in [
            (Api::Messages, HAIKU),
            (Api::Messages, GPT),
            (Api::Chat, HAIKU),
            (Api::Chat, GPT),
        ] {
            let p = proxy(
                &up,
                Setup {
                    ladder: &[model],
                    route,
                    ..Setup::default()
                },
            )
            .await;
            let before = up.hits().len();
            let r = Reader::open(api, &p).await;
            r.end().await;
            let own = (api == Api::Messages) == (model == HAIKU);
            for hit in &up.hits()[before..] {
                let sent = hit
                    .headers
                    .values()
                    .any(|v| v.to_str().unwrap_or_default().contains(CALLER));
                assert_eq!(sent, own, "{api:?} -> {} ({route:?})", hit.path);
            }
            assert_eq!(up.hits().len(), before + 1);
        }
    }
}

/// A `[[provider]]` with no key of its own is nobody's vendor: it gets no caller credential.
#[tokio::test]
async fn b1_a_keyless_custom_provider_gets_no_caller_key() {
    let up = upstream(&[("local/m", script(says(&WORDS)))]).await;
    for (api, dialect) in [(Api::Chat, "openai"), (Api::Messages, "anthropic")] {
        let p = proxy(
            &up,
            Setup {
                ladder: &["local/m"],
                extra: &format!(
                    "[[provider]]\nid = \"local\"\ndialect = \"{dialect}\"\nbase_url = \"{}\"\n\
                     [[price]]\nmodel = \"local/m\"\ninput_per_mtok = 0.0\n\
                     output_per_mtok = 0.0\n",
                    up.url
                ),
                ..Setup::default()
            },
        )
        .await;
        let a = Reader::open(api, &p).await.end().await;
        assert!(a.ended && p.receipt().await.stream_window.is_some());
        let hit = up.hits().pop().unwrap();
        assert!(!format!("{:?}", hit.headers).contains(CALLER), "{dialect}");
    }
}

/// While the answer is unfinished, the newest N characters of text have not been sent, however
/// the upstream cuts it up; everything that could go, has.
#[tokio::test]
async fn b2_the_tail_is_held_in_characters_of_text() {
    // Multi-byte text: counting bytes would send three times too early.
    let parts: Vec<String> = (0..30).map(|i| format!("é漢🦀{i:02}")).collect();
    let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
    for api in APIS {
        let go = Arc::new(Notify::new());
        let mut say = says(&parts);
        say.push(Say::Wait(go.clone()));
        let up = upstream(&[(api.ladder()[0], script(say))]).await;
        let p = proxy(
            &up,
            Setup {
                ladder: &api.ladder()[..1],
                ..Setup::default()
            },
        )
        .await;
        let mut r = Reader::open(api, &p).await;
        r.settle().await;
        let whole = parts.concat();
        let early = Answer::new(api, &r.raw);
        assert!(!early.ended && early.error.is_none());
        assert!(whole.starts_with(&early.text), "{}", early.text);
        assert_eq!(whole.chars().count() - early.text.chars().count(), 20);

        go.notify_one();
        let done = r.end().await;
        assert_eq!(done.text, whole, "{api:?}");
        assert!(done.ended);
        let w = p.receipt().await.stream_window.unwrap();
        assert_eq!((w.hold_chars, w.released_chars), (20, 130));
        assert!(w.first_release_ms.is_some());
    }
}

/// `[guard] block_on_fail` promises the text never leaves. Window mode cannot promise that.
#[test]
fn b3_a_blocking_guard_gate_rejects_the_config() {
    let load = |extra: &str, route: &str| {
        let setup = Setup {
            gates: "\"no-secrets\"",
            route,
            extra,
            ..Setup::default()
        };
        config("http://127.0.0.1:1", &setup, ":memory:")
    };
    let guard = "[guard]\nblock_on_fail = [\"no-secrets\"]\n";
    let err = load(guard, WINDOW_20).unwrap_err();
    assert!(
        err.contains("block_on_fail") && err.contains("window"),
        "{err}"
    );
    load(guard, "").unwrap();
    load("", WINDOW_20).unwrap();
}

/// Streams running at once share a session or day cap: the reservations are taken before the
/// calls, so only what fits is sent.
#[tokio::test]
async fn b4_session_and_day_caps_bind_across_concurrent_streams() {
    for api in APIS {
        for (cap, name) in [
            (BudgetCap::PerSessionUsd, "per_session_usd"),
            (BudgetCap::PerDayUsd, "per_day_usd"),
        ] {
            let go = Arc::new(Notify::new());
            let mut say = says(&WORDS);
            say.push(Say::Wait(go.clone()));
            let model = api.ladder()[0];
            let up = upstream(&[(model, script(say))]).await;
            // Room for two worst cases, not three.
            let usd = 2.5 * worst(model, api);
            let p = proxy(
                &up,
                Setup {
                    ladder: &[model],
                    extra: &format!("[budget]\n{name} = {usd}\non_exhausted = \"error\"\n"),
                    ..Setup::default()
                },
            )
            .await;
            let mut open = Vec::new();
            for _ in 0..5 {
                let req = api
                    .post(&p.url, &api.body())
                    .header("x-firstpass-session", "s");
                let mut r = Reader::send(api, req).await;
                r.settle().await;
                open.push(r);
            }
            assert_eq!(up.hits().len(), 2, "{api:?} {name}");
            go.notify_waiters();
            for (i, r) in open.into_iter().enumerate() {
                let a = r.end().await;
                assert_eq!(a.error.is_some(), i >= 2, "{a:?}");
            }
            let traces = p.receipts(5).await;
            let stopped = |t: &&Trace| t.final_.budget_stop == Some(cap);
            assert_eq!(traces.iter().filter(stopped).count(), 3);
        }
    }
}

/// `per_request_usd` stops the climb after a windowed first rung, as after a buffered one.
#[tokio::test]
async fn b4_the_per_request_cap_binds() {
    // Finished and failed, or cut: either way the first call spent the cap.
    for say in [says(&["no"]), vec![Say::Text("no".to_owned()), Say::Cut]] {
        let up = upstream(&[
            (HAIKU, script(say)),
            (SONNET, script(says(&["{\"ok\":true}"]))),
        ])
        .await;
        let p = proxy(
            &up,
            Setup {
                gates: NOT_JSON,
                extra: "[budget]\nper_request_usd = 0.0000001\non_exhausted = \"error\"\n",
                ..Setup::default()
            },
        )
        .await;
        let a = Reader::open(Api::Messages, &p).await.end().await;
        assert!(a.error.is_some() && a.text.is_empty(), "{a:?}");
        let t = p.receipt().await;
        assert_eq!(t.final_.budget_stop, Some(BudgetCap::PerRequestUsd));
        assert_eq!(up.models(), ["claude-haiku-4-5"]);
    }
}

/// The ladder rung is what is priced; the name in the answer is only reported.
#[tokio::test]
async fn b5_a_dated_model_name_is_priced_by_its_rung() {
    for (api, dated) in [
        (Api::Messages, "claude-haiku-4-5-20251001"),
        (Api::Chat, "gpt-4o-mini-2099-01-01"),
    ] {
        let model = api.ladder()[0];
        let up = upstream(&[(
            model,
            Script {
                model: Some(dated),
                ..script(says(&WORDS))
            },
        )])
        .await;
        for route in [WINDOW_20, ""] {
            let p = proxy(
                &up,
                Setup {
                    ladder: &[model],
                    route,
                    ..Setup::default()
                },
            )
            .await;
            Reader::open(api, &p).await.end().await;
            let t = p.receipt().await;
            assert_eq!(t.stream_window.is_some(), !route.is_empty());
            assert!(close(t.final_.total_cost_usd, cost(model, 1000, 200)));
            assert_eq!(t.attempts[0].reported_model.as_deref(), Some(dated));
        }
    }
}

/// (e) An answer that did not arrive whole is never a pass, whatever arrived.
#[tokio::test]
async fn b6_e_an_incomplete_stream_is_never_a_pass() {
    for api in APIS {
        let [model, next] = api.ladder();
        let broken = match api {
            Api::Messages => json!({ "type": "error", "error": { "type": "overloaded_error",
                                                                 "message": "m" } }),
            Api::Chat => json!({ "error": { "type": "server_error", "message": "m" } }),
        };
        let unknown = match api {
            Api::Messages => json!({ "type": "content_block_delta", "index": 0,
                                     "delta": { "type": "new_delta", "x": 1 } }),
            Api::Chat => json!({ "choices": [{ "index": 1, "delta": { "content": "b" } }] }),
        };
        for end in [
            vec![Say::Cut],
            vec![Say::Stop],
            // Followed by a normal end: only the event itself says it failed.
            vec![Say::Raw(broken)],
            vec![Say::Raw(unknown)],
        ] {
            for (words, shown) in [(&WORDS[..], true), (&WORDS[..2], false)] {
                let mut say = says(words);
                say.extend(end.clone());
                let up = upstream(&[(model, script(say)), (next, script(says(&["whole"])))]).await;
                let p = proxy(
                    &up,
                    Setup {
                        ladder: &[model, next],
                        ..Setup::default()
                    },
                )
                .await;
                let a = Reader::open(api, &p).await.end().await;
                let t = p.receipt().await;
                let w = t.stream_window.clone().unwrap();
                assert_eq!(w.outcome, WindowOutcome::UpstreamCut);
                assert_eq!(t.attempts[0].verdict, Verdict::Abstain);
                // Billed, usage unknown: the worst case, and marked as one.
                assert!(w.cost_estimated);
                assert!(close(t.attempts[0].cost_usd, worst(model, api)));
                if shown {
                    assert!(a.error.is_some() && !a.ended, "{a:?}");
                    assert_eq!(t.final_.served_from, ServedFrom::Error);
                    assert_eq!(up.hits().len(), 1, "no second answer");
                    assert!(close(t.final_.total_cost_usd, worst(model, api)));
                } else {
                    assert_eq!((a.text.as_str(), a.ended), ("whole", true));
                    assert_eq!(t.final_.served_rung, Some(1));
                    assert_eq!(t.final_.served_from, ServedFrom::Attempt);
                }
            }
        }
    }
}

/// A tool call nobody declared, after text was sent, is a failed answer and not a pass.
#[tokio::test]
async fn b6_an_undeclared_tool_call_after_text_is_a_failure() {
    for api in APIS {
        let model = api.ladder()[0];
        let call = match api {
            Api::Messages => vec![
                Say::Raw(
                    json!({ "type": "content_block_start", "index": 1, "content_block":
                    { "type": "tool_use", "id": "t", "name": "rm", "input": {} } }),
                ),
                Say::Raw(json!({ "type": "content_block_delta", "index": 1, "delta":
                    { "type": "input_json_delta", "partial_json": "{\"a\":1}" } })),
                Say::Raw(json!({ "type": "content_block_stop", "index": 1 })),
            ],
            Api::Chat => vec![Say::Raw(json!({ "choices": [{ "index": 0, "delta":
                { "tool_calls": [{ "index": 0, "id": "t", "type": "function",
                                   "function": { "name": "rm", "arguments": "{}" } }] } }] }))],
        };
        let mut say = says(&WORDS);
        say.extend(call);
        let up = upstream(&[(model, script(say))]).await;
        let p = proxy(
            &up,
            Setup {
                ladder: &api.ladder()[..1],
                ..Setup::default()
            },
        )
        .await;
        let a = Reader::open(api, &p).await.end().await;
        assert!(a.error.is_some() && !a.ended, "{a:?}");
        assert!(!a.raw.contains("\"rm\""), "the call is not sent");
        let t = p.receipt().await;
        let w = t.stream_window.unwrap();
        assert_eq!(w.outcome, WindowOutcome::FailedAfterRelease);
        assert_eq!(w.reason.as_deref(), Some("tool_call_after_release"));
        assert_eq!(t.attempts[0].verdict, Verdict::Fail);
    }
}

/// `"tool_calls": null` is how some hosts say "no tool calls".
#[tokio::test]
async fn b6_null_tool_calls_do_not_stop_the_stream() {
    let mut say = vec![Say::Raw(json!({ "choices": [{ "index": 0,
        "delta": { "content": "x", "tool_calls": null } }] }))];
    say.extend(says(&WORDS));
    let up = upstream(&[(GPT, script(say))]).await;
    let p = proxy(
        &up,
        Setup {
            ladder: &[GPT],
            ..Setup::default()
        },
    )
    .await;
    let a = Reader::open(Api::Chat, &p).await.end().await;
    assert_eq!(a.text, format!("x{}", all_words()));
    assert!(p.receipt().await.stream_window.unwrap().released_chars > 0);
}

/// (c) A gate failure after text was sent: the stream ends in an error, no second answer follows,
/// and the receipt, the risk controllers and the reports all call it a served failure.
#[tokio::test]
async fn b7_c_a_failure_after_release_is_a_served_failure() {
    for api in APIS {
        let [model, next] = api.ladder();
        let up = upstream(&[
            (model, script(says(&WORDS))),
            (next, script(says(&["{\"ok\":true}"]))),
        ])
        .await;
        let p = proxy(
            &up,
            Setup {
                ladder: &[model, next],
                gates: NOT_JSON,
                ..Setup::default()
            },
        )
        .await;
        let a = Reader::open(api, &p).await.end().await;
        assert_eq!(a.text, WORDS[..8].concat(), "the tail never left");
        assert!(!a.ended);
        let e = a.error.unwrap();
        assert!(e["message"].as_str().unwrap().contains("discard"), "{e}");
        assert_eq!(up.hits().len(), 1);

        let t = p.receipt().await;
        let w = t.stream_window.clone().unwrap();
        assert_eq!(w.outcome, WindowOutcome::FailedAfterRelease);
        assert_eq!(w.reason.as_deref(), Some("gate_failed"));
        assert_eq!(w.released_chars, 40);
        assert_eq!(t.final_.served_from, ServedFrom::BestAttempt);
        assert_eq!(t.final_.served_rung, Some(0));
        assert_eq!(t.attempts[0].verdict, Verdict::Fail);
        assert_eq!(t.attempts[0].gates.len(), 1, "gate results are kept");
        assert!(close(t.final_.total_cost_usd, cost(model, 1000, 200)));

        // Counted now, once: a later report about it adds nothing.
        let live = || {
            let e = p.state.eprocess.as_ref().unwrap().lock().unwrap();
            let a = p.state.adaptive.as_ref().unwrap().lock().unwrap();
            (
                e.e_values().to_vec(),
                e.realized_served_failure(),
                a.threshold(),
            )
        };
        let counted = live();
        assert!(close(counted.1, 1.0));
        assert!(counted.2 > 0.5, "the threshold was raised: {}", counted.2);
        let fb = reqwest::Client::new()
            .post(format!("{}/v1/feedback", p.url))
            .json(
                &json!({ "trace_id": t.trace_id, "gate_id": "ci", "verdict": "fail",
                           "reporter": "ci" }),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(fb.status(), 202);
        assert_eq!(live(), counted);

        let sum = store::tenant_receipts_summary(&p.db, "default").unwrap();
        assert_eq!((sum.requests, sum.first_pass), (1, 0));
        let evals = firstpass_proxy::cli::summarize_evals(std::slice::from_ref(&t));
        assert_eq!(evals.failed_after_release, 1);
        let text = firstpass_proxy::cli::format_evals(&evals);
        assert!(text.contains("failed after part was sent"), "{text}");
    }
}

/// Every pairing of client API and rung vendor: the client gets its own dialect, whole events,
/// one answer.
#[tokio::test]
async fn b8_the_client_always_gets_its_own_dialect() {
    let up = upstream(&[(HAIKU, script(says(&WORDS))), (GPT, script(says(&WORDS)))]).await;
    for api in APIS {
        for model in [HAIKU, GPT] {
            for (gates, passes) in [("\"non-empty\"", true), (NOT_JSON, false)] {
                let p = proxy(
                    &up,
                    Setup {
                        ladder: &[model],
                        gates,
                        ..Setup::default()
                    },
                )
                .await;
                // `Answer::new` checks the dialect.
                let a = Reader::open(api, &p).await.end().await;
                assert_eq!(a.ended, passes, "{api:?} {model} {a:?}");
                assert_eq!(a.error.is_some(), !passes);
                if passes {
                    assert_eq!(a.text, all_words());
                }
                assert!(p.receipt().await.stream_window.unwrap().released_chars > 0);
            }
        }
    }
}

// ── The other outcomes ───────────────────────────────────────────────────────────────────────

/// (a) A pass sends the rest; the client ends up with what buffered mode would have sent.
#[tokio::test]
async fn a_a_pass_releases_the_tail_and_matches_buffered_mode() {
    for api in APIS {
        let model = api.ladder()[0];
        let up = upstream(&[(model, script(says(&WORDS)))]).await;
        let mut seen = Vec::new();
        for route in [WINDOW_20, ""] {
            let p = proxy(
                &up,
                Setup {
                    ladder: &[model],
                    route,
                    ..Setup::default()
                },
            )
            .await;
            let mut body = api.body();
            if api == Api::Chat {
                body["stream_options"] = json!({ "include_usage": true });
            }
            let r = Reader::send(api, api.post(&p.url, &body)).await;
            let mode = r.resp.headers()["x-firstpass-stream-mode"].clone();
            assert_eq!(mode, if route.is_empty() { "buffer" } else { "window" });
            let a = r.end().await;
            assert!(a.ended && a.error.is_none());
            let t = p.receipt().await;
            assert_eq!(t.final_.served_from, ServedFrom::Attempt);
            assert_eq!(t.attempts[0].verdict, Verdict::Pass);
            assert_eq!(
                (t.attempts[0].in_tokens, t.attempts[0].out_tokens),
                (1000, 200)
            );
            let stop = a.events.iter().find_map(|e| {
                let s = [
                    &e["delta"]["stop_reason"],
                    &e["choices"][0]["finish_reason"],
                ];
                s.into_iter().find(|v| v.is_string()).cloned()
            });
            let output = a.events.iter().find_map(|e| {
                let u = &e["usage"];
                u["output_tokens"]
                    .as_u64()
                    .or(u["completion_tokens"].as_u64())
            });
            assert_eq!(output, Some(200), "{}", a.raw);
            seen.push((a.text, stop, output, t.final_.total_cost_usd));
            if !route.is_empty() {
                let w = t.stream_window.unwrap();
                assert_eq!((w.outcome, w.reason), (WindowOutcome::Completed, None));
                assert!(!w.cost_estimated);
            }
        }
        assert_eq!(seen[0], seen[1]);
    }
}

/// (b) A failure with nothing sent escalates invisibly.
#[tokio::test]
async fn b_a_failure_before_release_escalates_invisibly() {
    for api in APIS {
        let [model, next] = api.ladder();
        let good = "{\"answer\": \"a value longer than the window is\"}";
        let up = upstream(&[
            (model, script(says(&WORDS[..4]))), // exactly the window: 20 characters
            (next, script(says(&[good]))),
        ])
        .await;
        let p = proxy(
            &up,
            Setup {
                ladder: &[model, next],
                gates: NOT_JSON,
                ..Setup::default()
            },
        )
        .await;
        let mut body = api.body();
        if api == Api::Chat {
            body["stream_options"] = json!({ "include_usage": true });
        }
        let r = Reader::send(api, api.post(&p.url, &body)).await;
        let a = r.end().await;
        assert_eq!((a.text.as_str(), a.ended), (good, true));
        assert!(!a.raw.contains("alfa"));
        let t = p.receipt().await;
        let w = t.stream_window.unwrap();
        assert_eq!((w.outcome, w.released_chars), (WindowOutcome::Held, 0));
        assert_eq!(t.final_.served_rung, Some(1));
        assert_eq!(t.final_.escalations, 1);
        assert!(
            ["stream", "stream_options"]
                .iter()
                .all(|k| up.hits()[1].body.get(k).is_none()),
            "later rungs buffer"
        );
        let both = cost(model, 1000, 200) + cost(next, 1000, 200);
        assert!(close(t.final_.total_cost_usd, both));
        assert!(close(
            p.state
                .eprocess
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .realized_served_failure(),
            0.0
        ));
    }
}

/// (f) A client that leaves cancels the upstream call. It is receipted, at the worst case since
/// the usage never came, and the session's cap is charged that.
#[tokio::test]
async fn f_a_disconnect_cancels_the_upstream_and_settles_the_spend() {
    for api in APIS {
        for early in [false, true] {
            let model = api.ladder()[0];
            let go = Arc::new(Notify::new());
            // Leave after text was sent, or while all of it is still held.
            let mut say = says(if early { &WORDS[..2] } else { &WORDS });
            say.push(Say::Wait(go));
            say.extend(says(&["x"; 2000]));
            let up = upstream(&[(model, script(say))]).await;
            let p = proxy(
                &up,
                Setup {
                    ladder: &[model],
                    extra: &format!(
                        "[budget]\nper_session_usd = {}\non_exhausted = \"error\"\n",
                        1.5 * worst(model, api)
                    ),
                    ..Setup::default()
                },
            )
            .await;
            let req = || {
                api.post(&p.url, &api.body())
                    .header("x-firstpass-session", "s")
            };
            let mut r = Reader::send(api, req()).await;
            r.settle().await;
            assert_eq!(Answer::new(api, &r.raw).text.is_empty(), early);
            drop(r);

            let t = p.receipt().await;
            let w = t.stream_window.clone().unwrap();
            assert_eq!(w.outcome, WindowOutcome::ClientDisconnected);
            assert!(w.cost_estimated);
            assert_eq!(t.attempts[0].verdict, Verdict::Abstain);
            assert_eq!(t.final_.served_rung, None);
            assert!(close(t.final_.total_cost_usd, worst(model, api)));
            for _ in 0..200 {
                if up.cancelled.load(Ordering::SeqCst) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(up.cancelled.load(Ordering::SeqCst), "upstream kept going");
            assert!(up.sent.load(Ordering::SeqCst) < 100);

            // The cap was charged: a second worst case does not fit.
            let a = Reader::send(api, req()).await.end().await;
            assert!(a.error.is_some());
            assert_eq!(up.hits().len(), 1);
        }
    }
}

/// A stream that ends well but reports no usage is not free.
#[tokio::test]
async fn an_answer_without_usage_is_recorded_at_its_worst_case() {
    for api in APIS {
        let model = api.ladder()[0];
        let up = upstream(&[(
            model,
            Script {
                usage: None,
                ..script(says(&WORDS))
            },
        )])
        .await;
        let p = proxy(
            &up,
            Setup {
                ladder: &[model],
                ..Setup::default()
            },
        )
        .await;
        assert!(Reader::open(api, &p).await.end().await.ended);
        let t = p.receipt().await;
        assert!(t.stream_window.unwrap().cost_estimated);
        assert!(close(t.final_.total_cost_usd, worst(model, api)));
    }
}

/// A retry in a pinned or promoted session must not start at the rung that just failed.
#[tokio::test]
async fn a_failure_after_release_promotes_the_session() {
    let promotion = "[escalation.session_promotion]\nafter_failures = 1\nwindow = \"30m\"\n";
    let pinned = format!("{WINDOW_20}\n[route.session]\npolicy = \"pin\"\n");
    for (extra, route) in [(promotion, WINDOW_20), ("", pinned.as_str())] {
        let up = upstream(&[
            (HAIKU, script(says(&WORDS))),
            (SONNET, script(says(&["{\"ok\":true}"]))),
        ])
        .await;
        let p = proxy(
            &up,
            Setup {
                gates: NOT_JSON,
                extra,
                route,
                ..Setup::default()
            },
        )
        .await;
        for _ in 0..2 {
            let req = Api::Messages
                .post(&p.url, &Api::Messages.body())
                .header("x-firstpass-session", "s");
            Reader::send(Api::Messages, req).await.end().await;
        }
        assert_eq!(
            up.models(),
            ["claude-haiku-4-5", "claude-sonnet-5"],
            "{extra}{route}"
        );
    }
}

// ── What stays buffered ──────────────────────────────────────────────────────────────────────

/// Requests that can yield anything but one text, and the APIs without a windowed client, get
/// today's buffered answer: same route, gates and receipt, nothing sent early.
#[tokio::test]
async fn other_shapes_and_apis_fall_back_to_buffered() {
    let up = upstream(&[(HAIKU, script(says(&WORDS))), (GPT, script(says(&WORDS)))]).await;
    let tool = json!([{ "name": "f", "input_schema": { "type": "object" } }]);
    let with = |api: Api, k: &str, v: Value| {
        let mut b = api.body();
        b[k] = v;
        b
    };
    let input = json!({ "model": "x", "stream": true, "input": "hi" });
    let contents = json!({ "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }] });
    for (path, model, body) in [
        ("/v1/messages", HAIKU, with(Api::Messages, "tools", tool)),
        (
            "/v1/messages",
            HAIKU,
            with(Api::Messages, "new_field", json!(1)),
        ),
        (
            "/v1/messages",
            HAIKU,
            with(Api::Messages, "stream", json!(false)),
        ),
        (
            "/v1/chat/completions",
            GPT,
            with(Api::Chat, "logprobs", json!(true)),
        ),
        ("/v1/responses", GPT, input),
        (
            "/v1beta/models/gemini-2.5-flash:streamGenerateContent",
            HAIKU,
            contents,
        ),
    ] {
        let p = proxy(
            &up,
            Setup {
                ladder: &[model],
                ..Setup::default()
            },
        )
        .await;
        let resp = reqwest::Client::new()
            .post(format!("{}{path}", p.url))
            .header("x-api-key", CALLER)
            .header("x-goog-api-key", CALLER)
            .bearer_auth(CALLER)
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "{path}");
        assert_eq!(
            resp.headers()["x-firstpass-stream-mode"],
            "buffer",
            "{body}"
        );
        let text = resp.text().await.unwrap();
        assert!(text.contains("alfa"), "{path}: {text}");
        let t = p.receipt().await;
        assert_eq!(t.mode, firstpass_core::Mode::Enforce, "{path}");
        assert!(t.stream_window.is_none());
        assert!(up.hits().last().unwrap().body.get("stream").is_none());
    }
}

/// Speculation runs rungs side by side, so there is no first answer to stream.
#[tokio::test]
async fn speculation_falls_back_to_buffered() {
    let up = upstream(&[
        (HAIKU, script(says(&WORDS))),
        (SONNET, script(says(&["{\"ok\":true}"]))),
    ])
    .await;
    let p = proxy(
        &up,
        Setup {
            gates: NOT_JSON,
            extra: "[escalation]\nspeculation = 1\n",
            ..Setup::default()
        },
    )
    .await;
    let a = Reader::open(Api::Messages, &p).await.end().await;
    assert_eq!((a.text.as_str(), a.ended), ("{\"ok\":true}", true));
    assert!(p.receipt().await.stream_window.is_none());
}

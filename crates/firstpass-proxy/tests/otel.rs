//! OTLP export through the real proxy, against in-process fake upstream and collector.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::IntoResponse;
use bytes::Bytes;
use firstpass_proxy::otel::{self, OtelConfig};
use firstpass_proxy::provider::ProviderRegistry;
use firstpass_proxy::proxy::AppState;
use firstpass_proxy::{ProxyConfig, app, store};
use serde_json::{Value, json};
use tokio::sync::mpsc;

/// Planted in the prompt, the response, the tool arguments and the credential: must never export.
const CANARY: &str = "CANARY-9f3a";
const SECRET: &str = "collector-s3cret";
const PARENT: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

async fn serve(router: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    url
}

/// `haiku` answers empty (fails `non-empty`); everything else echoes the canary.
async fn upstream() -> String {
    serve(Router::new().fallback(|body: Bytes| async move {
        let body: Value = serde_json::from_slice(&body).unwrap();
        let model = body["model"].as_str().unwrap().to_owned();
        if body["stream"] == true {
            let events = format!(
                "event: message_start\ndata: {}\n\nevent: content_block_delta\ndata: {}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
                json!({"type":"message_start","message":{"model":model,"usage":{"input_tokens":4,"output_tokens":1}}}),
                json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":CANARY}}),
            );
            return ([(header::CONTENT_TYPE, "text/event-stream")], events).into_response();
        }
        let content = if model.contains("haiku") {
            json!([{"type":"text","text":""}])
        } else {
            json!([{"type":"text","text":CANARY},
                   {"type":"tool_use","id":"t1","name":"f","input":{"q":CANARY}}])
        };
        axum::Json(json!({
            "id":"m","type":"message","role":"assistant","model":model,"content":content,
            "usage":{"input_tokens":11,"output_tokens":5}
        }))
        .into_response()
    }))
    .await
}

type Received = mpsc::UnboundedReceiver<(HeaderMap, String)>;

async fn collector(status: StatusCode) -> (String, Received) {
    let (tx, rx) = mpsc::unbounded_channel();
    let url = serve(Router::new().route(
        "/v1/traces",
        axum::routing::post(move |headers: HeaderMap, body: String| async move {
            tx.send((headers, body)).unwrap();
            status
        }),
    ))
    .await;
    (url, rx)
}

fn otel_config(endpoint: &str) -> OtelConfig {
    let mut c = OtelConfig::from_lookup(|k| match k {
        "OTEL_EXPORTER_OTLP_ENDPOINT" => Some(endpoint.to_owned()),
        "OTEL_EXPORTER_OTLP_HEADERS" => Some(format!("authorization=Bearer%20{SECRET}")),
        _ => None,
    })
    .unwrap();
    c.flush_interval = Duration::from_millis(5);
    c
}

/// A real proxy with trace export to `endpoint`. The returned worker must stay alive.
async fn proxy(mode: &str, endpoint: &str) -> (String, otel::Worker) {
    let upstream = upstream().await;
    let db = std::env::temp_dir().join(format!("firstpass-otel-{}.db", uuid::Uuid::now_v7()));
    let db_str = db.to_string_lossy().into_owned();
    let routing = format!(
        "[[route]]\nmatch = {{}}\nmode = \"{mode}\"\nladder = [\"anthropic/claude-haiku-4-5\", \"anthropic/claude-sonnet-5\"]\ngates = [\"non-empty\"]\n"
    );
    let mode = mode.to_owned();
    let config = ProxyConfig::from_lookup(move |k| match k {
        "FIRSTPASS_UPSTREAM_ANTHROPIC" => Some(upstream.clone()),
        "FIRSTPASS_MODE" => Some(mode.clone()),
        "FIRSTPASS_CONFIG_TOML" => Some(routing.clone()),
        "FIRSTPASS_DB" => Some(db_str.clone()),
        _ => None,
    })
    .unwrap();
    let providers =
        ProviderRegistry::from_config(&[], &config.upstream_anthropic, &config.upstream_openai);
    let (traces, _writer) = store::open(&db).unwrap();
    let state = AppState {
        config: Arc::new(config),
        http: reqwest::Client::new(),
        providers,
        gate_health: Arc::new(firstpass_proxy::gate::GateHealthRegistry::new()),
        shadow_ledger: Arc::new(firstpass_proxy::shadow::ShadowLedger::new()),
        byok: Default::default(),
        sessions: Default::default(),
        mcp_gateway: None,
        paired_ledger: Arc::new(firstpass_proxy::shadow::ShadowLedger::new()),
        experiments: Arc::default(),
        guardrails: Arc::new(firstpass_proxy::guard::GuardrailRegistry::new()),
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
    let (exporter, worker) = otel::start(otel_config(endpoint), "salt").unwrap();
    let router = app(state).unwrap().layer(axum::Extension(exporter));
    (serve(router).await, worker)
}

async fn ask(proxy: &str, stream: bool) -> String {
    let res = reqwest::Client::new()
        .post(format!("{proxy}/v1/messages"))
        .header("x-api-key", CANARY)
        .header("traceparent", PARENT)
        .header("x-firstpass-session", "raw-session-7")
        .json(
            &json!({"model":"claude-haiku-4-5","max_tokens":64,"stream":stream,
                      "messages":[{"role":"user","content":CANARY}]}),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    res.text().await.unwrap()
}

async fn next(rx: &mut Received) -> (HeaderMap, Vec<Value>, String) {
    let (headers, body) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .expect("an export")
        .unwrap();
    let parsed: Value = serde_json::from_str(&body).unwrap();
    let spans = parsed["resourceSpans"][0]["scopeSpans"][0]["spans"]
        .as_array()
        .unwrap()
        .clone();
    (headers, spans, body)
}

fn attr<'a>(span: &'a Value, key: &str) -> Option<&'a str> {
    span["attributes"]
        .as_array()?
        .iter()
        .find(|a| a["key"] == key)?["value"]["stringValue"]
        .as_str()
}

fn assert_private_and_continued(spans: &[Value], body: &str) {
    for secret in [CANARY, SECRET, "raw-session-7"] {
        assert!(!body.contains(secret), "{secret} leaked: {body}");
    }
    for s in spans {
        assert_eq!(s["traceId"], "4bf92f3577b34da6a3ce929d0e0e4736");
    }
    assert_eq!(spans[0]["parentSpanId"], "00f067aa0ba902b7");
    assert!(attr(&spans[0], "firstpass.session_id_hash").is_some());
}

#[tokio::test]
async fn an_enforced_request_is_exported_with_its_routing_decision() {
    let (url, mut rx) = collector(StatusCode::OK).await;
    let (proxy, _worker) = proxy("enforce", &url).await;
    assert!(ask(&proxy, false).await.contains(CANARY));

    let (headers, spans, body) = next(&mut rx).await;
    assert_eq!(headers["authorization"], format!("Bearer {SECRET}"));
    assert_eq!(headers["content-type"], "application/json");
    let names: Vec<_> = spans.iter().map(|s| s["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        [
            "firstpass.route",
            "chat claude-haiku-4-5",
            "chat claude-sonnet-5"
        ]
    );
    assert_eq!(
        attr(&spans[0], "firstpass.reason"),
        Some("escalated_gate_fail")
    );
    assert_private_and_continued(&spans, &body);
}

#[tokio::test]
async fn passthrough_is_exported_buffered_and_streamed() {
    let (url, mut rx) = collector(StatusCode::OK).await;
    let (proxy, _worker) = proxy("observe", &url).await;
    // The streamed receipt is built after the request scope has ended.
    for stream in [false, true] {
        assert!(ask(&proxy, stream).await.contains(if stream {
            "message_stop"
        } else {
            "message"
        }));
        let (_, spans, body) = next(&mut rx).await;
        assert_eq!(
            attr(&spans[0], "firstpass.reason"),
            Some("passthrough"),
            "stream={stream}"
        );
        assert_private_and_continued(&spans, &body);
    }
}

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl io::Write for Log {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn a_failing_collector_costs_the_request_nothing_and_logs_no_secret() {
    let log = Log::default();
    let writer = log.clone();
    // Process-global, not scoped: a scoped subscriber loses events whose callsite another test's
    // thread registered first. The other tests' logs must not hold the secret either.
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_writer(move || writer.clone())
            .finish(),
    )
    .unwrap();
    let (url, mut rx) = collector(StatusCode::INTERNAL_SERVER_ERROR).await;
    let (proxy, worker) = proxy("enforce", &url).await;
    ask(&proxy, false).await;
    next(&mut rx).await;
    // Returns once the failed POST has been handled.
    worker.shutdown(Duration::from_secs(5)).await;

    let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(log.contains("OTLP export failed"), "{log}");
    assert!(!log.contains(SECRET), "{log}");
}

#[tokio::test]
async fn a_hanging_collector_does_not_delay_requests() {
    // Accepts connections (the backlog does) and never answers.
    let hung = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", hung.local_addr().unwrap());
    let (proxy, _worker) = proxy("enforce", &url).await;
    for _ in 0..3 {
        // Well under the exporter's own 5 s deadline, which an inline export would wait for.
        tokio::time::timeout(Duration::from_secs(2), ask(&proxy, false))
            .await
            .expect("export must not be on the request path");
    }
}

#[tokio::test]
async fn a_redirecting_collector_is_not_followed() {
    let (target, mut followed) = collector(StatusCode::OK).await;
    let location = format!("{target}/v1/traces");
    let url = serve(Router::new().fallback(move || async move {
        (
            StatusCode::TEMPORARY_REDIRECT,
            [(header::LOCATION, location)],
        )
    }))
    .await;
    let (proxy, worker) = proxy("enforce", &url).await;
    ask(&proxy, false).await;
    // Let the batch leave, then wait for the worker to finish with it.
    tokio::time::timeout(Duration::from_millis(500), followed.recv())
        .await
        .expect_err("credentials must not follow a redirect");
    worker.shutdown(Duration::from_secs(5)).await;
}

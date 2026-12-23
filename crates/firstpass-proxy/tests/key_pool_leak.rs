//! What a key pool leaves behind when it rotates, is refused and runs out: logs at TRACE, the answer,
//! the receipt, metrics and exported spans. None may name a key.
//!
//! One test in a file of its own: it needs the process-global subscriber (a scoped one loses
//! events whose callsite another test's thread registered first).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::http::{HeaderMap, StatusCode, Uri};
use firstpass_proxy::provider::ProviderRegistry;
use firstpass_proxy::proxy::AppState;
use firstpass_proxy::{ProxyConfig, app, otel, store};
use serde_json::{Value, json};

/// Variables Cargo sets for every test process, with values that appear in no output.
const POOL: [&str; 2] = ["CARGO_PKG_REPOSITORY", "CARGO_PKG_DESCRIPTION"];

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

async fn serve(router: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    url
}

#[tokio::test]
async fn a_pool_key_appears_in_no_output() {
    let log = Log::default();
    let writer = log.clone();
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_writer(move || writer.clone())
            .finish(),
    )
    .unwrap();
    let keys = POOL.map(|env| std::env::var(env).unwrap());
    let mut out = String::new();
    for auth in ["", "auth = \"azure_api_key\"\napi_version = \"v1\""] {
        // What the second key gets: served, refused, or limited as well.
        for second in [200, 400, 429] {
            // Upstream and trace collector in one: the first key is always rate limited.
            let spans = Arc::new(Mutex::new(String::new()));
            let (collected, first) = (spans.clone(), keys[0].clone());
            let calls = Arc::new(Mutex::new(0));
            let counted = calls.clone();
            let url = serve(Router::new().fallback(
                move |uri: Uri, headers: HeaderMap, body: String| {
                    let (status, reply) = if uri.path() == "/v1/traces" {
                        collected.lock().unwrap().push_str(&body);
                        (200, json!({}))
                    } else {
                        *counted.lock().unwrap() += 1;
                        let sent = headers.get("authorization").or(headers.get("api-key"));
                        if sent.unwrap().to_str().unwrap().ends_with(&first) {
                            (429, json!({"error": {"message": "slow down"}}))
                        } else if second != 200 {
                            (second, json!({"error": {"message": "refused"}}))
                        } else {
                            (
                                200,
                                json!({"model": "m", "choices": [{"finish_reason": "stop",
                                "message": {"role": "assistant", "content": "ok"}}],
                                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
                            )
                        }
                    };
                    async move { (StatusCode::from_u16(status).unwrap(), axum::Json(reply)) }
                },
            ))
            .await;
            let toml = format!(
                "[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"pool/m\"]\n\
                 gates = [\"non-empty\"]\n\
                 [[provider]]\nid = \"pool\"\ndialect = \"openai\"\nbase_url = \"{url}\"\n\
                 api_key_envs = {POOL:?}\n{auth}\n\
                 [[price]]\nmodel = \"pool/m\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n"
            );
            let db = std::env::temp_dir().join(format!("fp-pool-{}.db", uuid::Uuid::now_v7()));
            let config = ProxyConfig::from_lookup(|k| match k {
                "FIRSTPASS_CONFIG_TOML" => Some(toml.clone()),
                "FIRSTPASS_DB" => Some(db.to_string_lossy().into_owned()),
                _ => None,
            })
            .unwrap();
            let defs = &config.routing.as_ref().unwrap().providers;
            let providers = ProviderRegistry::from_config(defs, &url, &url);
            let (traces, writer) = store::open(&db).unwrap();
            let state = AppState {
                config: Arc::new(config),
                http: reqwest::Client::new(),
                providers,
                gate_health: Arc::default(),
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
            let collector = otel::OtelConfig::from_lookup(|k| {
                (k == "OTEL_EXPORTER_OTLP_ENDPOINT").then(|| url.clone())
            });
            let (exporter, worker) = otel::start(collector.unwrap(), "salt").unwrap();
            let proxy = serve(app(state).unwrap().layer(axum::Extension(exporter))).await;
            let body = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]});
            let answer = reqwest::Client::new()
                .post(format!("{proxy}/v1/chat/completions"))
                .json(&body)
                .send()
                .await
                .unwrap();
            assert_eq!(answer.status(), second);
            assert_eq!(*calls.lock().unwrap(), 2, "both keys were used");
            out += &format!("{:?}", answer.headers());
            out += &answer.text().await.unwrap();
            worker.shutdown(Duration::from_secs(5)).await;
            out += &spans.lock().unwrap();

            let mut receipts: Vec<Value> = Vec::new();
            for _ in 0..200 {
                receipts = store::load_all_traces(&db)
                    .unwrap()
                    .iter()
                    .map(|t| serde_json::to_value(t).unwrap())
                    .collect();
                if !receipts.is_empty() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(receipts.len(), 1);
            out += &receipts[0].to_string();
            drop(writer);
        }
    }
    out += &firstpass_proxy::metrics::install().unwrap().render();
    out += std::str::from_utf8(&log.0.lock().unwrap()).unwrap();
    // The capture holds what it should: the rotation's log line, a span, a metric, a receipt.
    for present in [
        "key of the pool is rate limited",
        "gen_ai",
        "firstpass_attempt_total",
        "prompt_hash",
    ] {
        assert!(out.contains(present), "missing {present}");
    }
    for (env, key) in POOL.iter().zip(&keys) {
        assert!(!out.contains(key.as_str()), "{env} leaked");
    }
}

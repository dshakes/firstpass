//! Providers and relays through the real router, against a local upstream that records everything
//! it was sent. Nothing here proves a real provider accepts these requests.

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use firstpass_core::Trace;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt as _;

use crate::loss::tests::{CHAT, MESSAGES, RESPONSES, SONNET, anthropic_ok, openai_ok, state};
use crate::provider::ProviderRegistry;
use crate::proxy::AppState;

/// One request an upstream received.
#[derive(Clone)]
pub(crate) struct Call {
    pub(crate) method: Method,
    /// Path and query, as sent.
    pub(crate) path: String,
    pub(crate) headers: HeaderMap,
    pub(crate) body: String,
}

impl Call {
    pub(crate) fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(|v| v.to_str().unwrap())
    }

    /// Every credential header any vendor uses, whichever were sent.
    pub(crate) fn credentials(&self) -> Vec<(&'static str, &str)> {
        ["x-api-key", "authorization", "x-goog-api-key", "api-key"]
            .into_iter()
            .filter_map(|h| Some((h, self.header(h)?)))
            .collect()
    }
}

pub(crate) type Calls = Arc<Mutex<Vec<Call>>>;

/// A loopback upstream answering each call with `reply(call)`.
pub(crate) async fn upstream(
    reply: impl Fn(&Call) -> (u16, Value) + Clone + Send + Sync + 'static,
) -> (String, Calls) {
    let calls = Calls::default();
    let log = calls.clone();
    let service = axum::Router::new().fallback(
        move |method: Method, uri: Uri, headers: HeaderMap, body: String| {
            let path = uri.path_and_query().map(ToString::to_string);
            let call = Call {
                method,
                path: path.unwrap_or_default(),
                headers,
                body,
            };
            let (status, body) = reply(&call);
            log.lock().unwrap().push(call);
            async move { (StatusCode::from_u16(status).unwrap(), axum::Json(body)) }
        },
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener, service).await;
    });
    (url, calls)
}

/// An enforce state over `ladder`, with the registry production builds from `extra`'s blocks.
pub(crate) fn app_state(
    url: &str,
    ladder: &[&str],
    extra: &str,
) -> (AppState, mpsc::Receiver<Trace>) {
    let (mut state, rx) = state(url, ladder, extra);
    let defs = &state.config.routing.as_ref().unwrap().providers;
    state.providers = ProviderRegistry::from_config(defs, url, url);
    (state, rx)
}

/// One request through the real router: status and body.
pub(crate) async fn post(
    state: &AppState,
    uri: &str,
    headers: &[(&str, &str)],
    body: &Value,
) -> (StatusCode, String) {
    let mut request = axum::http::Request::post(uri).header("content-type", "application/json");
    for (k, v) in headers {
        request = request.header(*k, *v);
    }
    let request = request.body(Body::from(body.to_string())).unwrap();
    let app = crate::proxy::app(state.clone()).unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

fn hi() -> Value {
    json!({"model": "x", "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}]})
}

/// `[[provider]]` lines for an Azure resource at `url`, its key in `env`, and a price for its
/// deployment `m`.
fn azure(url: &str, env: &str) -> String {
    format!(
        "[[provider]]\nid = \"azure\"\ndialect = \"openai\"\nauth = \"azure_api_key\"\n\
         base_url = \"{url}\"\napi_version = \"2024-10-21\"\napi_key_env = \"{env}\"\n\
         [[price]]\nmodel = \"azure/m\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n"
    )
}

/// Both inbound dialects reach the deployment path with the operator's key in `api-key` and no
/// other credential, whatever keys the caller sent, and the answer is priced on the receipt.
#[tokio::test]
async fn an_azure_rung_serves_through_the_app_with_only_its_own_key() {
    let (url, calls) = upstream(|_| (200, openai_ok())).await;
    // Cargo sets this variable for every test process.
    let (state, mut rx) = app_state(&url, &["azure/m"], &azure(&url, "CARGO_PKG_NAME"));
    let caller = [
        ("authorization", "Bearer caller-openai"),
        ("x-api-key", "caller-anthropic"),
        ("api-key", "caller-azure"),
    ];
    for uri in [CHAT, MESSAGES] {
        let (status, body) = post(&state, uri, &caller, &hi()).await;
        assert_eq!(status, 200, "{uri}: {body}");
        let call = calls.lock().unwrap().pop().unwrap();
        assert_eq!(
            call.path, "/openai/deployments/m/chat/completions?api-version=2024-10-21",
            "{uri}"
        );
        assert_eq!(
            call.credentials(),
            [("api-key", "firstpass-proxy")],
            "{uri}"
        );
        let trace = rx.recv().await.unwrap();
        assert_eq!(trace.attempts[0].provider, "azure");
        assert!(trace.final_.total_cost_usd > 0.0);
    }

    // An `openai` block aimed at Azure: Azure is sent Chat, never `/v1/responses`.
    let block = azure(&url, "CARGO_PKG_NAME")
        .replace("\"azure\"", "\"openai\"")
        .replace("azure/m", "openai/m");
    let (state, _rx) = app_state(&url, &["openai/m"], &block);
    let body = json!({"model": "x", "input": "hi", "store": false});
    let (status, body) = post(&state, RESPONSES, &caller, &body).await;
    assert_eq!(status, 200, "{body}");
    let call = calls.lock().unwrap().pop().unwrap();
    assert_eq!(call.method, "POST");
    let sent: Value = serde_json::from_str(&call.body).unwrap();
    assert!(sent["messages"].is_array(), "{sent}");
    assert!(sent.get("input").is_none(), "{sent}");
}

/// With its variable unset an Azure rung is skipped as `no_credential`, not sent the caller's key.
#[tokio::test]
async fn an_azure_rung_without_its_key_is_skipped() {
    let (url, calls) = upstream(|_| (200, anthropic_ok())).await;
    let block = azure(&url, "FIRSTPASS_TEST_UNSET_KEY");
    let (state, mut rx) = app_state(&url, &["azure/m", SONNET], &block);
    let (status, body) = post(&state, MESSAGES, &[("x-api-key", "caller")], &hi()).await;
    assert_eq!(status, 200, "{body}");
    let trace = rx.recv().await.unwrap();
    assert_eq!(trace.skipped_rungs[0].reason, "no_credential");
    assert_eq!(trace.final_.served_rung, Some(1));
    assert_eq!(calls.lock().unwrap().len(), 1, "only the second rung ran");
}

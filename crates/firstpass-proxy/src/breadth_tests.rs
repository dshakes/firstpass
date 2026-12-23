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

// ── key pools ────────────────────────────────────────────────────────────────

/// Variables Cargo sets for every test process, all different. `tests/key_pool_leak.rs` checks
/// that no output names a key.
const POOL: [&str; 3] = [
    "CARGO_PKG_REPOSITORY",
    "CARGO_PKG_DESCRIPTION",
    "CARGO_MANIFEST_DIR",
];

fn key(env: &str) -> String {
    std::env::var(env).unwrap()
}

/// `[[provider]] id = "pool"` with `keys` as its credential line, and a price for `pool/m`.
fn pool(url: &str, keys: &str) -> String {
    format!(
        "[[provider]]\nid = \"pool\"\ndialect = \"openai\"\nbase_url = \"{url}\"\n{keys}\n\
         [[price]]\nmodel = \"pool/m\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n"
    )
}

fn envs(names: &[&str]) -> String {
    format!("api_key_envs = {names:?}")
}

const AZURE: &str = "\nauth = \"azure_api_key\"\napi_version = \"v1\"";

/// The key each recorded call carried, whichever header the provider uses.
fn keys_sent(calls: &Calls) -> Vec<String> {
    let calls = calls.lock().unwrap();
    let sent = calls.iter().map(|c| {
        let creds = c.credentials();
        assert_eq!(creds.len(), 1, "{creds:?}");
        creds[0].1.trim_start_matches("Bearer ").to_owned()
    });
    sent.collect()
}

/// A 429 on the first key sends the second key, and the caller's own key is never one of them.
#[tokio::test]
async fn a_rate_limited_pool_key_is_followed_by_the_next_key() {
    let (first, second) = (key(POOL[0]), key(POOL[1]));
    assert_ne!(first, second);
    for auth in ["", AZURE] {
        let limited = first.clone();
        let (url, calls) = upstream(move |call| {
            if call.credentials()[0].1.ends_with(&limited) {
                (429, json!({"error": {}}))
            } else {
                (200, openai_ok())
            }
        })
        .await;
        let (state, mut rx) = app_state(&url, &["pool/m"], &pool(&url, &(envs(&POOL) + auth)));
        let caller = [("authorization", "Bearer caller")];
        let (status, body) = post(&state, CHAT, &caller, &hi()).await;
        assert_eq!(status, 200, "{auth}: {body}");
        assert_eq!(keys_sent(&calls), [first.clone(), second.clone()], "{auth}");
        assert_eq!(rx.recv().await.unwrap().final_.served_rung, Some(0));
    }
}

/// One call per key is the bound: the ladder's own 429 retries do not multiply it.
#[tokio::test]
async fn a_pool_makes_one_call_per_key_and_no_more() {
    let (url, calls) = upstream(|_| (429, json!({"error": {}}))).await;
    for (keys, want) in [
        (envs(&POOL), POOL.map(key).to_vec()),
        // The bound counts the keys that are set.
        (
            envs(&["FIRSTPASS_TEST_UNSET_KEY", POOL[1]]),
            vec![key(POOL[1])],
        ),
        // Without a pool, one call and the default two retries.
        (
            format!("api_key_env = \"{}\"", POOL[0]),
            vec![key(POOL[0]); 3],
        ),
    ] {
        let (state, _rx) = app_state(&url, &["pool/m"], &pool(&url, &keys));
        let (status, _) = post(&state, CHAT, &[], &hi()).await;
        assert_eq!(status, 429, "{keys}");
        assert_eq!(keys_sent(&calls), want, "{keys}");
        calls.lock().unwrap().clear();
    }
}

/// Anything but a 429 would fail the same way with another key, so it is not tried.
#[tokio::test]
async fn a_pool_does_not_rotate_on_other_failures() {
    for status in [400, 401, 500] {
        let (url, calls) = upstream(move |_| (status, json!({"error": {}}))).await;
        let (state, _rx) = app_state(&url, &["pool/m"], &pool(&url, &envs(&POOL)));
        post(&state, CHAT, &[], &hi()).await;
        assert_eq!(keys_sent(&calls), [key(POOL[0])], "{status}");
    }
}

/// A pool with nothing set is a missing credential, never a reason to use the caller's key.
#[tokio::test]
async fn a_pool_with_no_key_set_is_skipped() {
    let (url, calls) = upstream(|_| (200, anthropic_ok())).await;
    let unset = envs(&["FIRSTPASS_TEST_UNSET_KEY", "FIRSTPASS_TEST_UNSET_KEY_2"]);
    let (state, mut rx) = app_state(&url, &["pool/m", SONNET], &pool(&url, &unset));
    let caller = [("authorization", "Bearer caller"), ("x-api-key", "caller")];
    assert_eq!(post(&state, CHAT, &caller, &hi()).await.0, 200);
    let trace = rx.recv().await.unwrap();
    assert_eq!(trace.skipped_rungs[0].reason, "no_credential");
    assert_eq!(calls.lock().unwrap().len(), 1);
    assert_eq!(calls.lock().unwrap()[0].path, "/v1/messages");
}

// ── OpenAI-Organization / OpenAI-Project / OpenAI-Beta ───────────────────────

/// They follow the caller's own key to the built-in `openai` provider, and to nothing else: not
/// another vendor, not another OpenAI-dialect host, not a custom block that is trusted with the
/// caller's key, not a call paid with a key the caller did not send.
#[tokio::test]
async fn openai_scope_headers_reach_the_built_in_openai_vendor_only() {
    let (url, calls) = upstream(|call| match call.path.as_str() {
        "/v1/messages" => (200, anthropic_ok()),
        _ => (200, openai_ok()),
    })
    .await;
    let block = |id: &str, line: &str| {
        format!(
            "[[provider]]\nid = \"{id}\"\ndialect = \"openai\"\nbase_url = \"{url}\"\n{line}\n\
             [[price]]\nmodel = \"{id}/m\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n"
        )
    };
    let extra = block("custom", "")
        + &block("trusted", "forward_caller_key = true")
        // An OpenAI-dialect host with a key of its own, as the built-in `groq` is.
        + &block("keyed", "api_key_env = \"CARGO_PKG_NAME\"")
        + &azure(&url, "CARGO_PKG_NAME");
    const SCOPE: [(&str, &str); 3] = [
        ("openai-organization", "org-caller"),
        ("openai-project", "proj-caller"),
        ("openai-beta", "beta-caller"),
    ];
    let bearer = ("authorization", "Bearer caller");
    let responses = json!({"model": "x", "input": "hi", "store": false});
    let mut cases = vec![
        ("openai/gpt-4.1-mini", CHAT, vec![bearer], true),
        ("openai/gpt-4.1-mini", RESPONSES, vec![bearer], true),
        // Whatever key pays here, the caller did not send it.
        ("openai/gpt-4.1-mini", CHAT, vec![], false),
        ("openai/gpt-4.1-mini", MESSAGES, vec![bearer], false),
        (SONNET, CHAT, vec![bearer], false),
    ];
    for rung in ["custom/m", "trusted/m", "keyed/m", "azure/m"] {
        cases.push((rung, CHAT, vec![bearer], false));
    }
    for (rung, uri, mut headers, forwarded) in cases {
        let case = format!("{uri} -> {rung}");
        headers.extend(SCOPE);
        let (state, _rx) = app_state(&url, &[rung], &extra);
        let body = if uri == RESPONSES {
            responses.clone()
        } else {
            hi()
        };
        let (status, text) = post(&state, uri, &headers, &body).await;
        assert_eq!(status, 200, "{case}: {text}");
        let call = calls.lock().unwrap().pop().unwrap();
        for (name, value) in SCOPE {
            let want = forwarded.then_some(value);
            assert_eq!(call.header(name), want, "{case}: {name}");
        }
    }
}

/// An observe relay to OpenAI carries them; one to Anthropic does not.
#[tokio::test]
async fn openai_scope_headers_are_relayed_to_openai_only_in_observe() {
    let (url, calls) = upstream(|_| (200, openai_ok())).await;
    let (mut state, _rx) = app_state(&url, &[SONNET], "");
    let mut config = (*state.config).clone();
    config.routing = None;
    state.config = Arc::new(config);
    let headers = [("authorization", "Bearer k"), ("openai-project", "proj")];
    for (uri, want) in [
        (CHAT, Some("proj")),
        (RESPONSES, Some("proj")),
        (MESSAGES, None),
    ] {
        assert_eq!(post(&state, uri, &headers, &hi()).await.0, 200, "{uri}");
        let call = calls.lock().unwrap().pop().unwrap();
        assert_eq!(call.header("openai-project"), want, "{uri}");
    }
}

// ── Model names with slashes ─────────────────────────────────────────────────

/// A host whose model ids hold slashes: the body gets the whole id, the path is the usual one, the
/// receipt has its price, and a pin names the rung exactly.
#[tokio::test]
async fn a_model_name_with_slashes_is_served_priced_and_pinned() {
    // The built-in hosts' addresses are real, so `openrouter` is pointed here the documented way.
    for (host, model) in [
        ("openrouter", "anthropic/claude-sonnet-5"),
        ("fireworks", "accounts/fireworks/models/m"),
    ] {
        let (url, calls) = upstream(|_| (200, openai_ok())).await;
        let rung = format!("{host}/{model}@low");
        let extra = format!(
            "[[provider]]\nid = \"{host}\"\ndialect = \"openai\"\nbase_url = \"{url}/api\"\n\
             api_key_env = \"CARGO_PKG_NAME\"\n\
             [[price]]\nmodel = \"{host}/{model}\"\ninput_per_mtok = 1e6\noutput_per_mtok = 0.0\n"
        );
        let (state, mut rx) = app_state(&url, &["openai/gpt-4.1-mini", &rung], &extra);
        for uri in [CHAT, MESSAGES] {
            let headers = [("x-firstpass-model", rung.as_str())];
            let (status, text) = post(&state, uri, &headers, &hi()).await;
            assert_eq!(status, 200, "{uri}: {text}");
            let call = calls.lock().unwrap().pop().unwrap();
            assert_eq!(call.path, "/api/v1/chat/completions");
            let body: Value = serde_json::from_str(&call.body).unwrap();
            assert_eq!(body["model"], model);
            assert_eq!(body["reasoning_effort"], "low");
            let trace = rx.recv().await.unwrap();
            let a = &trace.attempts[0];
            assert_eq!((a.model.as_str(), a.provider.as_str()), (&*rung, host));
            // At $1 a token, the price shows as the token count.
            assert!(a.in_tokens > 0);
            assert_eq!(a.cost_usd, a.in_tokens as f64);
        }
        // Not a rung: the same id without its host.
        let headers = [("x-firstpass-model", model)];
        assert_eq!(post(&state, CHAT, &headers, &hi()).await.0, 400);
        assert!(calls.lock().unwrap().is_empty());
    }
}

/// A judge named by a bare provider id is called there, with that id as its model.
#[tokio::test]
async fn a_judge_named_by_a_bare_provider_id_still_judges() {
    let (url, calls) = upstream(|call| match call.path.as_str() {
        MESSAGES => (200, anthropic_ok()),
        _ => (200, openai_ok()),
    })
    .await;
    let extra = format!(
        "[[provider]]\nid = \"qwen\"\ndialect = \"openai\"\nbase_url = \"{url}\"\n\
         [[gate]]\nid = \"j\"\njudge = {{ model = \"qwen\", threshold = 0.5 }}\n"
    );
    let (mut state, _rx) = app_state(&url, &[SONNET], &extra);
    let mut config = (*state.config).clone();
    let mut routing = config.routing.take().unwrap();
    routing.routes[0].gates = vec!["j".to_owned()];
    config.routing = Some(routing);
    state.config = Arc::new(config);
    let body =
        json!({"model": "m", "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}]});
    post(&state, MESSAGES, &[("x-api-key", "k")], &body).await;
    let calls = calls.lock().unwrap();
    let judged = calls
        .iter()
        .find(|c| c.path == CHAT)
        .expect("the judge was called");
    let sent: Value = serde_json::from_str(&judged.body).unwrap();
    assert_eq!(sent["model"], "qwen");
}

// ── The provider, agent and API guides ───────────────────────────────────────

/// Every TOML example in these pages is a config the binary loads, and no OpenAI-dialect base URL
/// ends in the `/v1` the provider appends itself.
#[test]
fn the_toml_in_the_guides_that_show_config_parses() {
    let pages = [
        (include_str!("../../../docs/guide/providers.html"), 4),
        (include_str!("../../../docs/guide/agents.html"), 1),
        (include_str!("../../../docs/guide/api.html"), 1),
        (include_str!("../../../docs/guide/configuration.html"), 18),
    ];
    let mut bad = Vec::new();
    for (page, at_least) in pages {
        let page = page.replace("\r\n", "\n");
        let blocks: Vec<String> = page
            .split("<span>toml</span>")
            .skip(1)
            .map(|rest| {
                let code = rest.split_once("<pre><code>").unwrap().1;
                let code = code.split_once("</code></pre>").unwrap().0;
                // Drop the highlighting tags, then the escapes.
                let text = code.split('<').enumerate().map(|(i, part)| match i {
                    0 => part,
                    _ => part.split_once('>').unwrap().1,
                });
                let text: String = text.collect();
                text.replace("&quot;", "\"")
                    .replace("&#x27;", "'")
                    .replace("&lt;", "<")
                    .replace("&gt;", ">")
                    .replace("&amp;", "&")
            })
            .collect();
        assert!(blocks.len() >= at_least, "{} blocks", blocks.len());
        for toml in blocks {
            let config = firstpass_core::Config::parse(&toml);
            let Ok(config) = config.map_err(|e| bad.push(format!("{e}\n{toml}"))) else {
                continue;
            };
            for def in config.providers {
                assert!(!def.base_url.ends_with("/v1"), "{toml}");
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n---\n"));
}

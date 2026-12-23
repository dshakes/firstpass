//! Relays for SDK calls that are not a question to answer: embeddings, a stored Response, an
//! Anthropic message batch. No ladder and no gate runs; the caller's own key pays its own vendor.
//!
//! Virtual keys are refused here, by [`crate::vk::route_class`]'s default.

use std::time::Instant;

use axum::body::{Body, Bytes};
use axum::extract::{Extension, MatchedPath, Path, RawQuery, State};
use axum::http::{HeaderMap, Method};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};

use crate::error::ProxyError;
use crate::note;
use crate::proxy::{self, AppState};
use crate::tenant_auth::TenantId;
use crate::upstream::{self, Vendor};

/// Most of an embeddings answer held in memory: it is read whole to find its usage. For scale,
/// 2,048 vectors of 3,072 32-bit floats are about 34 MB in base64.
const MAX_EMBEDDINGS_BYTES: usize = 64 * 1024 * 1024;

const EMBEDDINGS: &str = "/v1/embeddings";
const BATCHES: &str = "/v1/messages/batches";

pub(crate) fn routes() -> axum::Router<AppState> {
    axum::Router::new()
        .route(EMBEDDINGS, post(embeddings))
        .route(BATCHES, post(create_batch))
        .route("/v1/messages/batches/{id}", get(stored))
        .route("/v1/messages/batches/{id}/cancel", post(stored))
        .route("/v1/messages/batches/{id}/results", get(stored))
        .route("/v1/responses/{id}", get(stored).delete(stored))
        .route("/v1/responses/{id}/cancel", post(stored))
        .route("/v1/responses/{id}/input_items", get(stored))
}

/// Whether `id` can be put in an upstream path as it is. Decoded, an id may hold `/`, `..` or `?`,
/// which would turn the relay into a request for any path on the vendor's host.
fn is_id(id: &str) -> bool {
    (1..=128).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
}

/// Read, cancel or delete something the vendor already holds. No receipt: the work it names was
/// billed when it was created, and a poll is not another call.
async fn stored(
    State(state): State<AppState>,
    method: Method,
    route: MatchedPath,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !is_id(&id) {
        return ProxyError::BadRequest(
            "malformed id: 1 to 128 letters, digits, `_` or `-`".to_owned(),
        )
        .into_response();
    }
    let mut path = route.as_str().replace("{id}", &id);
    let vendor = if path.starts_with(BATCHES) {
        Vendor::Anthropic
    } else {
        Vendor::Openai
    };
    if let Some(query) = query {
        path = format!("{path}?{query}");
    }
    match send(&state, vendor, method, &path, &headers, body).await {
        // Streamed: a batch's results, or a resumed response, can be any size.
        Ok((status, headers, response)) => {
            (status, headers, Body::from_stream(response.bytes_stream())).into_response()
        }
        Err(e) => e.into_response(),
    }
}

async fn send(
    state: &AppState,
    vendor: Vendor,
    method: Method,
    path: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(axum::http::StatusCode, HeaderMap, reqwest::Response), ProxyError> {
    let base = match vendor {
        Vendor::Anthropic => &state.config.upstream_anthropic,
        Vendor::Openai => &state.config.upstream_openai,
    };
    upstream::relay(&state.http, vendor, base, method, path, headers, body).await
}

/// The parts of an embeddings answer a receipt needs, without building the vectors in memory.
#[derive(serde::Deserialize)]
struct Usage {
    model: Option<String>,
    usage: Option<Value>,
}

/// `POST /v1/embeddings`: held to the same breaker, session and day caps as any other relay, and
/// receipted at its price. A model with no price is relayed and receipted as `cost_unknown`.
async fn embeddings(
    State(state): State<AppState>,
    Extension(TenantId(tenant)): Extension<TenantId>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    const PROVIDER: &str = "openai";
    const API: &str = "openai.embeddings";
    let call = proxy::BreakerRequest {
        headers: &headers,
        body: &body,
        tenant: &tenant,
        provider: PROVIDER,
        api: API,
        vk: None,
    };
    if let Some(refused) = proxy::breaker_check(&state, call) {
        return *refused;
    }
    let mut session = proxy::header_session(&headers, &state.config.prompt_salt);
    let model = proxy::body_model(&body);
    let meter = proxy::observe_meter(
        &state,
        None,
        &headers,
        crate::byok::OPENAI_CREDS,
        proxy::ObserveCall {
            session: &mut session,
            tenant: &tenant,
            body: &body,
            model: model.clone(),
            provider: PROVIDER,
            api: API,
        },
    );
    let meter = match meter {
        Ok(m) => m,
        Err(refused) => return *refused,
    };
    note::passthrough(PROVIDER, model.as_deref());
    let path = query.map_or_else(|| EMBEDDINGS.to_owned(), |q| format!("{EMBEDDINGS}?{q}"));
    let start = Instant::now();
    let answer = async {
        let sent = send(
            &state,
            Vendor::Openai,
            Method::POST,
            &path,
            &headers,
            body.clone(),
        );
        let (status, headers, response) = sent.await?;
        let bytes = upstream::read_bounded(response, MAX_EMBEDDINGS_BYTES).await;
        Ok::<_, ProxyError>((status, headers, bytes))
    }
    .await;
    let latency_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let mut usage = None;
    if let Ok((status, _, bytes)) = &answer
        && status.is_success()
    {
        let bytes = match bytes {
            Ok(bytes) => bytes.clone(),
            Err(_) => Bytes::new(),
        };
        // Megabytes of JSON: not on an async worker.
        let read = tokio::task::spawn_blocking(move || serde_json::from_slice::<Usage>(&bytes));
        let read = read.await.ok().and_then(Result::ok);
        let read = read.map_or_else(
            || json!({}),
            |r| json!({"model": r.model, "usage": r.usage}),
        );
        let read = Bytes::from(read.to_string());
        if proxy::observed_cost(&state.config, PROVIDER, &read, model.as_deref()).is_none() {
            note::ungated(note::COST_UNKNOWN);
        }
        usage = Some(read);
    }
    proxy::spawn_trace(
        &state, body, usage, latency_ms, session, tenant, PROVIDER, API, None, meter,
    );
    match answer {
        Ok((status, headers, Ok(bytes))) => (status, headers, bytes).into_response(),
        Ok((_, _, Err(e))) | Err(e) => e.into_response(),
    }
}

/// `POST /v1/messages/batches`. A batch holds many requests and is billed as they finish, so
/// neither its cost nor a bound on it is known here: it is refused while any `[budget]` cap is
/// set, and receipted as `cost_unknown` otherwise.
async fn create_batch(
    State(state): State<AppState>,
    Extension(TenantId(tenant)): Extension<TenantId>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    const PROVIDER: &str = "anthropic";
    let budget = state.config.routing.as_ref().map(|r| &r.budget);
    if budget.is_some_and(|b| {
        b.per_request_usd
            .or(b.per_session_usd)
            .or(b.per_day_usd)
            .is_some()
    }) {
        return ProxyError::BadRequest(
            "message batches are refused while a [budget] cap is set: what a batch will cost is \
             not known when it is created, so no cap could hold it"
                .to_owned(),
        )
        .into_response();
    }
    note::passthrough(PROVIDER, None);
    let session = proxy::header_session(&headers, &state.config.prompt_salt);
    let path = query.map_or_else(|| BATCHES.to_owned(), |q| format!("{BATCHES}?{q}"));
    let start = Instant::now();
    let answer = send(
        &state,
        Vendor::Anthropic,
        Method::POST,
        &path,
        &headers,
        body.clone(),
    )
    .await;
    let latency_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let status = answer.as_ref().ok().map(|(status, _, _)| *status);
    // Only a complete 4xx says nothing was created.
    if !status.is_some_and(|s| s.is_client_error()) {
        note::ungated(note::COST_UNKNOWN);
    }
    let created = status.is_some_and(|s| s.is_success());
    proxy::spawn_trace(
        &state,
        body,
        created.then(|| Bytes::from_static(b"{}")),
        latency_ms,
        session,
        tenant,
        PROVIDER,
        "anthropic.message_batches",
        None,
        crate::vk::Meter::None,
    );
    match answer {
        Ok((status, headers, response)) => {
            (status, headers, Body::from_stream(response.bytes_stream())).into_response()
        }
        Err(e) => e.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use firstpass_core::Trace;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    use tokio::sync::mpsc;
    use tower::ServiceExt as _;

    use super::*;
    use crate::breadth_tests::{Calls, app_state, post as post_json, upstream};
    use crate::loss::tests::{MESSAGES, SONNET, anthropic_ok};

    /// Every vendor's credential, as a client set up for a mixed ladder sends them.
    const EVERY_KEY: [(&str, &str); 6] = [
        ("x-api-key", "anthropic-caller"),
        ("authorization", "Bearer openai-caller"),
        ("x-goog-api-key", "gemini-caller"),
        ("api-key", "azure-caller"),
        ("openai-project", "proj"),
        ("anthropic-beta", "beta"),
    ];
    const EMBEDDINGS_PRICE: &str = "[[price]]\nmodel = \"openai/text-embedding-3-small\"\n\
        input_per_mtok = 0.02\noutput_per_mtok = 0.0\n";

    /// The id routes: method, path, and the vendor that owns them.
    const STORED: [(Method, &str, Vendor); 7] = [
        (Method::GET, "/v1/responses/ID", Vendor::Openai),
        (Method::DELETE, "/v1/responses/ID", Vendor::Openai),
        (Method::POST, "/v1/responses/ID/cancel", Vendor::Openai),
        (Method::GET, "/v1/responses/ID/input_items", Vendor::Openai),
        (Method::GET, "/v1/messages/batches/ID", Vendor::Anthropic),
        (
            Method::POST,
            "/v1/messages/batches/ID/cancel",
            Vendor::Anthropic,
        ),
        (
            Method::GET,
            "/v1/messages/batches/ID/results",
            Vendor::Anthropic,
        ),
    ];

    async fn call(
        state: &AppState,
        method: Method,
        uri: &str,
        headers: &[(&str, &str)],
    ) -> Response {
        let mut request = axum::http::Request::builder().method(method).uri(uri);
        for (k, v) in headers {
            request = request.header(*k, *v);
        }
        let app = proxy::app(state.clone()).unwrap();
        let request = request.body(Body::empty()).unwrap();
        app.oneshot(request).await.unwrap()
    }

    fn embed() -> Value {
        json!({"model": "text-embedding-3-small", "input": ["a", "b"]})
    }

    fn embedded() -> Value {
        json!({"object": "list", "model": "text-embedding-3-small",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}],
            "usage": {"prompt_tokens": 1000, "total_tokens": 1000}})
    }

    async fn receipt(rx: &mut mpsc::Receiver<Trace>) -> Trace {
        let wait = std::time::Duration::from_secs(5);
        tokio::time::timeout(wait, rx.recv())
            .await
            .unwrap()
            .unwrap()
    }

    /// No receipt was written for the calls made so far: the next one belongs to a call made now.
    async fn assert_no_receipt_before_the_next(
        state: &AppState,
        rx: &mut mpsc::Receiver<Trace>,
        api: &str,
        (uri, body): (&str, Value),
    ) {
        post_json(state, uri, &[], &body).await;
        assert_eq!(receipt(rx).await.request.api, api);
    }

    fn sent(calls: &Calls) -> Vec<String> {
        let calls = calls.lock().unwrap();
        calls
            .iter()
            .map(|c| format!("{} {}", c.method, c.path))
            .collect()
    }

    /// The first four are the review's: decoded, each names another path on the vendor's host.
    #[tokio::test]
    async fn an_id_that_could_change_the_path_is_refused_and_nothing_is_sent() {
        let (url, calls) = upstream(|_| (200, json!({}))).await;
        let (state, _rx) = app_state(&url, &[SONNET], "");
        let long = format!("/v1/responses/{}", "a".repeat(129));
        let cases = [
            (Method::GET, "/v1/responses/..%2Ffiles"),
            (Method::DELETE, "/v1/responses/..%2Ffiles%2Ffile-abc"),
            (Method::DELETE, "/v1/responses/..%2F..%2Fadmin%2Fx"),
            (
                Method::POST,
                "/v1/responses/..%2Fchat%2Fcompletions%3F/cancel",
            ),
            (Method::GET, "/v1/messages/batches/..%2F..%2Fmodels"),
            (Method::GET, "/v1/messages/batches/%2E%2E/results"),
            (Method::GET, "/v1/messages/batches/.."),
            (Method::GET, "/v1/responses/a%23b"),
            (Method::GET, "/v1/responses/a%0Ab"),
            (Method::GET, "/v1/responses/%FF"),
            (Method::GET, "/v1/responses/r%C3%A9"),
            (Method::GET, &long),
        ];
        for (method, uri) in cases {
            let status = call(&state, method, uri, &EVERY_KEY).await.status();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
        }
        assert_eq!(sent(&calls), Vec::<String>::new());
        let longest = "a".repeat(128);
        assert!(is_id(&longest) && is_id("resp_0a-Z") && !is_id(""));
    }

    /// Each reaches its own vendor at the same method, path and query, with that vendor's own
    /// credential and no other, and leaves no receipt.
    #[tokio::test]
    async fn stored_objects_are_relayed_to_their_vendor_without_a_receipt() {
        let (url, calls) = upstream(|call| match call.path.as_str() {
            MESSAGES => (200, anthropic_ok()),
            _ => (418, json!({"from": "upstream"})),
        })
        .await;
        let (state, mut rx) = app_state(&url, &[SONNET], "");
        for (method, path, vendor) in STORED {
            let uri = format!("{}?after=a%2Fb&limit=2", path.replace("ID", "resp_1-a"));
            let response = call(&state, method.clone(), &uri, &EVERY_KEY).await;
            assert_eq!(response.status(), 418, "{uri}");
            let body = axum::body::to_bytes(response.into_body(), 99).await;
            assert_eq!(body.unwrap(), r#"{"from":"upstream"}"#);
            assert_eq!(sent(&calls), [format!("{method} {uri}")]);
            let call = calls.lock().unwrap().pop().unwrap();
            let (key, scope) = match vendor {
                Vendor::Anthropic => (("x-api-key", "anthropic-caller"), "anthropic-beta"),
                Vendor::Openai => (("authorization", "Bearer openai-caller"), "openai-project"),
            };
            assert_eq!(call.credentials(), [key], "{uri}");
            for name in ["anthropic-beta", "openai-project"] {
                assert_eq!(call.header(name).is_some(), name == scope, "{uri}: {name}");
            }
        }
        let hi = json!({"model": "m", "max_tokens": 9,
            "messages": [{"role": "user", "content": "hi"}]});
        let next = (MESSAGES, hi);
        assert_no_receipt_before_the_next(&state, &mut rx, "anthropic.messages", next).await;
    }

    /// A results file is passed on as it arrives: the first line is readable while the upstream
    /// is still holding the rest.
    #[tokio::test]
    async fn batch_results_are_streamed_not_buffered() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            // A reply that arrives before the request was sent is a protocol error.
            assert!(socket.read(&mut [0; 4096]).await.unwrap() > 0);
            let head = "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n6\r\nline1\n\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            // Never ends.
            std::future::pending::<()>().await;
        });
        let (state, _rx) = app_state(&url, &[SONNET], "");
        let first = async {
            let uri = "/v1/messages/batches/b1/results";
            let response = call(&state, Method::GET, uri, &[]).await;
            let mut body = response.into_body().into_data_stream();
            std::future::poll_fn(|cx| {
                futures_core::Stream::poll_next(std::pin::Pin::new(&mut body), cx)
            })
            .await
        };
        let first = tokio::time::timeout(std::time::Duration::from_secs(5), first).await;
        assert_eq!(first.unwrap().unwrap().unwrap(), "line1\n");
    }

    #[tokio::test]
    async fn embeddings_go_to_openai_and_are_receipted_at_their_price() {
        let (url, calls) = upstream(|_| (200, embedded())).await;
        let (state, mut rx) = app_state(&url, &[SONNET], EMBEDDINGS_PRICE);
        let uri = "/v1/embeddings?trace=1";
        let (status, body) = post_json(&state, uri, &EVERY_KEY, &embed()).await;
        assert_eq!(status, 200);
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap(), embedded());
        assert_eq!(sent(&calls), [format!("POST {uri}")]);
        {
            let calls = calls.lock().unwrap();
            let key = ("authorization", "Bearer openai-caller");
            assert_eq!(calls[0].credentials(), [key]);
            assert_eq!(calls[0].body, embed().to_string());
        }
        let trace = receipt(&mut rx).await;
        assert_eq!(trace.request.api, "openai.embeddings");
        assert_eq!(trace.attempts[0].in_tokens, 1000);
        assert!((trace.final_.total_cost_usd - 0.02 / 1000.0).abs() < 1e-12);
        assert_eq!(trace.ungated_reason, None);
    }

    /// A zero in `total_cost_usd` is never the only thing a receipt says about a call that was
    /// billed and could not be priced.
    #[tokio::test]
    async fn an_embeddings_call_that_cannot_be_priced_is_receipted_as_cost_unknown() {
        let mut no_usage = embedded();
        no_usage.as_object_mut().unwrap().remove("usage");
        for (prices, status, reply, want) in [
            ("", 200, embedded(), Some("cost_unknown")),
            (EMBEDDINGS_PRICE, 200, no_usage, Some("cost_unknown")),
            // Refused by the vendor: nothing was billed.
            ("", 400, json!({"error": {}}), None),
        ] {
            let (url, _calls) = upstream(move |_| (status, reply.clone())).await;
            let (state, mut rx) = app_state(&url, &[SONNET], prices);
            assert_eq!(post_json(&state, EMBEDDINGS, &[], &embed()).await.0, status);
            let trace = receipt(&mut rx).await;
            assert_eq!(trace.ungated_reason.as_deref(), want, "{status}");
            assert_eq!(trace.final_.total_cost_usd, 0.0);
        }
    }

    /// `per_day_usd` holds priced embeddings to the caller's key, `per_session_usd` to its session.
    #[tokio::test]
    async fn embeddings_are_held_to_the_day_and_session_caps() {
        for (cap, status, error) in [
            ("per_day_usd = 0.00001", 402, "budget_exceeded"),
            ("per_session_usd = 0.00002", 402, "budget_exceeded"),
        ] {
            let (url, calls) = upstream(|_| (200, embedded())).await;
            let extra = format!("{EMBEDDINGS_PRICE}[budget]\n{cap}\n");
            let (state, mut rx) = app_state(&url, &[SONNET], &extra);
            let headers = [
                ("authorization", "Bearer caller"),
                ("x-firstpass-session", "s1"),
            ];
            let first = post_json(&state, EMBEDDINGS, &headers, &embed()).await;
            assert_eq!(first.0, 200, "{cap}: {}", first.1);
            receipt(&mut rx).await;
            let (got, body) = post_json(&state, EMBEDDINGS, &headers, &embed()).await;
            assert_eq!(got, status, "{cap}: {body}");
            assert!(body.contains(error), "{cap}: {body}");
            assert_eq!(calls.lock().unwrap().len(), 1, "{cap}");
        }
    }

    #[tokio::test]
    async fn an_oversized_embeddings_answer_is_refused_not_held() {
        let huge = json!({"data": "x".repeat(MAX_EMBEDDINGS_BYTES)});
        let (url, _calls) = upstream(move |_| (200, huge.clone())).await;
        let (state, mut rx) = app_state(&url, &[SONNET], EMBEDDINGS_PRICE);
        let (status, body) = post_json(&state, EMBEDDINGS, &[], &embed()).await;
        assert_eq!(status, 502, "{body}");
        let reason = receipt(&mut rx).await.ungated_reason;
        assert_eq!(reason.as_deref(), Some("cost_unknown"));
    }

    #[tokio::test]
    async fn a_batch_is_relayed_and_receipted_as_cost_unknown() {
        for (status, want) in [
            (200, Some("cost_unknown")),
            // It may have been created before the failure.
            (500, Some("cost_unknown")),
            (400, None),
        ] {
            let (url, calls) = upstream(move |_| (status, json!({"id": "msgbatch_1"}))).await;
            let (state, mut rx) = app_state(&url, &[SONNET], "");
            let batch = json!({"requests": []});
            let got = post_json(&state, BATCHES, &EVERY_KEY, &batch).await;
            assert_eq!(
                got,
                (status_of(status), r#"{"id":"msgbatch_1"}"#.to_owned())
            );
            assert_eq!(sent(&calls), [format!("POST {BATCHES}")]);
            let call = calls.lock().unwrap().pop().unwrap();
            assert_eq!(call.credentials(), [("x-api-key", "anthropic-caller")]);
            assert_eq!(call.body, batch.to_string());
            let trace = receipt(&mut rx).await;
            assert_eq!(trace.request.api, "anthropic.message_batches");
            assert_eq!(trace.ungated_reason.as_deref(), want, "{status}");
        }
    }

    fn status_of(code: u16) -> StatusCode {
        StatusCode::from_u16(code).unwrap()
    }

    #[tokio::test]
    async fn a_batch_is_refused_while_any_spend_cap_is_set() {
        for cap in ["per_request_usd", "per_session_usd", "per_day_usd"] {
            let (url, calls) = upstream(|_| (200, json!({}))).await;
            let extra = format!("[budget]\n{cap} = 1000.0\n");
            let (state, _rx) = app_state(&url, &[SONNET], &extra);
            let batch = json!({"requests": []});
            let (status, body) = post_json(&state, BATCHES, &EVERY_KEY, &batch).await;
            assert_eq!(status, 400, "{cap}: {body}");
            assert!(body.contains("[budget] cap"), "{body}");
            assert!(calls.lock().unwrap().is_empty(), "{cap}");
        }
    }

    /// Every relay is behind the same tenant auth and body limit as the model endpoints.
    #[tokio::test]
    async fn relays_need_a_tenant_key_and_take_a_bounded_body() {
        let (url, calls) = upstream(|_| (200, json!({}))).await;
        let (open, _rx) = app_state(&url, &[SONNET], "");
        let mut config = (*open.config).clone();
        config.require_auth = true;
        let mut state = open.clone();
        state.config = std::sync::Arc::new(config);
        let creates = [
            (Method::POST, EMBEDDINGS, Vendor::Openai),
            (Method::POST, BATCHES, Vendor::Anthropic),
        ];
        for (method, path, vendor) in STORED.into_iter().chain(creates) {
            let uri = path.replace("ID", "id1");
            let response = call(&state, method, &uri, &EVERY_KEY).await;
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{uri}");
            // In the envelope the vendor's own client reads.
            let body = axum::body::to_bytes(response.into_body(), 999).await;
            let body: Value = serde_json::from_slice(&body.unwrap()).unwrap();
            let anthropic = body["type"] == "error";
            assert_eq!(anthropic, vendor == Vendor::Anthropic, "{uri}: {body}");
        }
        let big = json!("x".repeat(proxy::MAX_BODY_BYTES));
        for uri in [EMBEDDINGS, BATCHES, "/v1/responses/id1/cancel"] {
            assert_eq!(post_json(&open, uri, &[], &big).await.0, 413, "{uri}");
        }
        assert!(calls.lock().unwrap().is_empty());
    }
}

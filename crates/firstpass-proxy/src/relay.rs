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
use crate::proxy::{self, Answer, AppState};
use crate::tenant_auth::TenantId;
use crate::upstream::{self, Vendor};
use crate::vk::Meter;

/// Most of an embeddings answer held in memory: it is read whole to find its usage. For scale,
/// 2,048 vectors of 3,072 32-bit floats are about 34 MB in base64.
const MAX_EMBEDDINGS_BYTES: usize = upstream::MAX_ANSWER_BYTES;

const EMBEDDINGS: &str = "/v1/embeddings";
const BATCHES: &str = "/v1/messages/batches";

/// The `ungated_reason` of a batch that was, or may have been, created. Its receipt's
/// `total_cost_usd` is 0 because the field is a number, not because the batch was free.
pub(crate) const BATCH_COST_UNKNOWN: &str = "batch_cost_unknown";

/// [`BATCH_COST_UNKNOWN`] for a background response.
pub(crate) const BACKGROUND_COST_UNKNOWN: &str = "background_cost_unknown";

/// The `ungated_reason` of an embeddings call whose cost is the estimate its caps were checked
/// with, because the answer's own usage could not be read.
const EMBEDDINGS_COST_ESTIMATED: &str = "embeddings_cost_estimated";

/// Whether this receipt's cost was not recorded, so that no report shows its 0 as spend.
pub(crate) fn is_cost_unknown(t: &firstpass_core::Trace) -> bool {
    matches!(
        t.ungated_reason.as_deref(),
        Some(BATCH_COST_UNKNOWN | BACKGROUND_COST_UNKNOWN)
    )
}

/// How a report says so.
pub(crate) fn cost_unknown_text(n: u64) -> String {
    let s = if n == 1 { "" } else { "s" };
    format!("{n} batch or background submission{s}, cost not recorded")
}

/// Whether any `[budget]` cap is set.
fn capped(config: &crate::ProxyConfig) -> bool {
    config.routing.as_ref().is_some_and(|r| {
        let b = &r.budget;
        let cap = b.per_request_usd.or(b.per_session_usd).or(b.per_day_usd);
        cap.is_some()
    })
}

/// The refusal, while a cap is set, of `what`: something whose cost is known only after it runs.
fn uncappable(what: &str) -> ProxyError {
    ProxyError::BadRequest(format!(
        "{what} while a [budget] cap is set: what it will cost is not known when it is created, so \
         no cap could hold it"
    ))
}

/// A Responses request asking for `background`, refused while a cap is set. So is one with any
/// value there but a boolean or null, or a body this proxy cannot read and the vendor might.
pub(crate) fn background_refused(config: &crate::ProxyConfig, body: &[u8]) -> Option<ProxyError> {
    if !capped(config) {
        return None;
    }
    let what = match serde_json::from_slice::<Value>(body) {
        Ok(v)
            if matches!(
                v.get("background"),
                None | Some(Value::Null | Value::Bool(false))
            ) =>
        {
            return None;
        }
        Ok(_) => "`background` responses are refused",
        Err(_) => "a body that cannot be read, so may ask for a `background` response, is refused",
    };
    Some(uncappable(what))
}

/// Whether `body`, relayed to `path`, asks for a background response.
pub(crate) fn is_background(path: &str, body: &[u8]) -> bool {
    path == upstream::OPENAI_RESPONSES_PATH
        && serde_json::from_slice::<Value>(body).is_ok_and(|v| v["background"] == true)
}

/// Say on the receipt of a background response that its cost is not known, unless the vendor
/// reported usage.
pub(crate) fn mark_background(trace: &mut firstpass_core::Trace) {
    let used = |a: &firstpass_core::Attempt| a.billable_input() + a.out_tokens > 0;
    if !trace.attempts.iter().any(used) {
        trace.ungated_reason = Some(BACKGROUND_COST_UNKNOWN.to_owned());
    }
}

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

/// The part of an embeddings answer a receipt needs, without building the vectors in memory.
#[derive(serde::Deserialize)]
struct Usage {
    usage: Option<Value>,
}

/// What this embeddings call costs if every byte of its body is an input token, as the session cap
/// assumes ([`crate::vk::floors`]).
///
/// # Errors
/// The model has no price: its receipt would say $0 and no cap would hold it. The same rule a
/// ladder rung is held to when the config is read.
fn estimate(
    config: &crate::ProxyConfig,
    model: Option<&str>,
    body: &[u8],
) -> Result<f64, ProxyError> {
    let Some(model) = model.filter(|m| note::safe(m)) else {
        return Err(ProxyError::BadRequest(
            "`model` must be the name of an embeddings model".to_owned(),
        ));
    };
    let rung = format!("openai/{}", model.strip_prefix("openai/").unwrap_or(model));
    if firstpass_core::cost::split_rung(&rung) != (rung.as_str(), None, false) {
        return Err(ProxyError::BadRequest(format!(
            "embeddings model {model:?} ends in a ladder suffix (`@low`, `@medium`, `@high`, \
             `@batch`), which only a ladder rung may have. Nothing was sent"
        )));
    }
    let input = u64::try_from(body.len()).unwrap_or(u64::MAX);
    let use_ = firstpass_core::TokenUse {
        input,
        ..Default::default()
    };
    config.prices.cost_usd_with_cache(&rung, use_).map_err(|_| {
        ProxyError::BadRequest(format!(
            "embeddings model {rung:?} has no price, so its cost would be recorded as $0.00 and no \
             [budget] cap would hold it. Nothing was sent. Add this to the file FIRSTPASS_CONFIG \
             names and restart:\n\n\
             [[price]]\n\
             model = {rung:?}\n\
             input_per_mtok  = 0.0\n\
             output_per_mtok = 0.0\n\n\
             (use the real price per 1M tokens; 0.0 is correct only for a model you host yourself)"
        ))
    })
}

/// `POST /v1/embeddings`: held to the same breaker, session and day caps as any other relay, and
/// receipted at the price of the model asked for. A model with no price is refused.
async fn embeddings(
    State(state): State<AppState>,
    Extension(TenantId(tenant)): Extension<TenantId>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    const PROVIDER: &str = "openai";
    const API: &str = "openai.embeddings";
    let model = proxy::body_model(&body);
    let estimate = match estimate(&state.config, model.as_deref(), &body) {
        Ok(usd) => usd,
        Err(refused) => return refused.into_response(),
    };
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
    if let Err(e) = meter.dispatch() {
        return e.into_response();
    }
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
        let read = upstream::read_bounded(response, MAX_EMBEDDINGS_BYTES);
        let bytes = crate::detach::within_grace(read).await;
        Ok((status, headers, bytes.unwrap_or(Err(ProxyError::Abandoned))))
    };
    let answer = tokio::time::timeout(upstream::CALL_TIMEOUT, answer).await;
    let answer = answer.unwrap_or(Err(ProxyError::Abandoned));
    let latency_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let ok = matches!(&answer, Ok((status, _, _)) if status.is_success());
    let mut usage = None;
    if let Ok((_, _, Ok(bytes))) = &answer
        && ok
    {
        let bytes = bytes.clone();
        // Megabytes of JSON: not on an async worker.
        let read = tokio::task::spawn_blocking(move || serde_json::from_slice::<Usage>(&bytes));
        let read = read.await.ok().and_then(Result::ok).and_then(|r| r.usage);
        // Without the answer's model name: the price checked above is the one it is billed at.
        usage = read
            .filter(|u| u["prompt_tokens"].as_u64().is_some_and(|n| n > 0))
            .map(|u| Bytes::from(json!({ "usage": u }).to_string()));
    }
    let lost = matches!(&answer, Err(e) if !e.never_sent());
    if lost || (ok && usage.is_none()) {
        tracing::warn!("no readable usage from an embeddings call; charged the estimate");
        let served = matches!(&answer, Ok((_, _, Ok(_))));
        let build = move |c: &crate::ProxyConfig, b: &Bytes, s: Option<&str>, key: &Meter| {
            key.mark_partial();
            let from = (PROVIDER, API);
            let mut trace =
                proxy::build_estimated_trace(c, b, latency_ms, s, from, None, estimate, served);
            trace.ungated_reason = Some(EMBEDDINGS_COST_ESTIMATED.to_owned());
            trace
        };
        proxy::spawn_receipt(&state, body, session, tenant, meter, build);
    } else {
        let answer = usage.map_or(Answer::Free, Answer::Body);
        proxy::spawn_trace(
            &state, body, answer, latency_ms, session, tenant, PROVIDER, API, None, meter,
        );
    }
    match answer {
        Ok((status, headers, Ok(bytes))) => (status, headers, bytes).into_response(),
        Ok((_, _, Err(e))) | Err(e) => e.into_response(),
    }
}

/// `POST /v1/messages/batches`. A batch holds many requests and is billed as they finish, so
/// neither its cost nor a bound on it is known here: it is refused while any `[budget]` cap is
/// set, and receipted as [`BATCH_COST_UNKNOWN`] otherwise.
async fn create_batch(
    State(state): State<AppState>,
    Extension(TenantId(tenant)): Extension<TenantId>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    const PROVIDER: &str = "anthropic";
    if capped(&state.config) {
        return uncappable("message batches are refused").into_response();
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
    // Only a complete 4xx, or never reaching the vendor, says nothing was created.
    let refused = status.is_some_and(|s| s.is_client_error());
    if !refused && !answer.as_ref().is_err_and(ProxyError::never_sent) {
        note::ungated(BATCH_COST_UNKNOWN);
    }
    let created = status.is_some_and(|s| s.is_success());
    proxy::spawn_trace(
        &state,
        body,
        if created {
            Answer::Body(Bytes::from_static(b"{}"))
        } else {
            Answer::Free
        },
        latency_ms,
        session,
        tenant,
        PROVIDER,
        "anthropic.message_batches",
        None,
        Meter::None,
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
    use firstpass_core::{ServedFrom, Trace, Verdict};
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

    /// The message has the block to add: pasted into the config, it makes the same call work.
    #[tokio::test]
    async fn an_embeddings_model_with_no_price_is_refused_and_nothing_is_sent() {
        let (url, calls) = upstream(|_| (200, embedded())).await;
        let (state, mut rx) = app_state(&url, &[SONNET], "");
        for model in ["text-embedding-3-small", "openai/text-embedding-3-small"] {
            let body = json!({"model": model, "input": "a"});
            let (status, text) = post_json(&state, EMBEDDINGS, &EVERY_KEY, &body).await;
            assert_eq!(status, 400, "{text}");
            let error: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(error["error"]["type"], "invalid_request_error", "{text}");
            let message = error["error"]["message"].as_str().unwrap();
            let block = &message[message.find("[[price]]").unwrap()..];
            let block = &block[..block.find("\n\n").unwrap()];
            assert!(
                block.contains("\"openai/text-embedding-3-small\""),
                "{block}"
            );
            let (priced, _rx) = app_state(&url, &[SONNET], &format!("{block}\n"));
            assert!(calls.lock().unwrap().is_empty());
            assert_eq!(post_json(&priced, EMBEDDINGS, &[], &body).await.0, 200);
            calls.lock().unwrap().clear();
        }
        for body in [
            json!({"input": "a"}),
            json!({"model": 3, "input": "a"}),
            json!({"model": "", "input": "a"}),
            json!({"model": "a\"\nb", "input": "a"}),
        ] {
            let (status, text) = post_json(&state, EMBEDDINGS, &[], &body).await;
            assert_eq!(status, 400, "{text}");
            assert!(text.contains("name of an embeddings model"), "{text}");
        }
        // A ladder suffix would be priced as a rung (`@batch` at half) and sent as a name.
        let (priced, _rx) = app_state(&url, &[SONNET], EMBEDDINGS_PRICE);
        for suffix in ["@batch", "@low", "@high@batch"] {
            let body = json!({"model": format!("text-embedding-3-small{suffix}"), "input": "a"});
            let (status, text) = post_json(&priced, EMBEDDINGS, &[], &body).await;
            assert_eq!(status, 400, "{text}");
            assert!(text.contains("ladder suffix"), "{text}");
        }
        assert!(calls.lock().unwrap().is_empty());
        // Refused before it was a call, so there is no receipt either.
        let hi = json!({"model": "m", "max_tokens": 9,
            "messages": [{"role": "user", "content": "hi"}]});
        assert_no_receipt_before_the_next(&state, &mut rx, "anthropic.messages", (MESSAGES, hi))
            .await;
    }

    /// The vendor may name a version that has no price: what was checked is what is billed.
    #[tokio::test]
    async fn embeddings_are_billed_at_the_price_of_the_model_asked_for() {
        let mut renamed = embedded();
        renamed["model"] = json!("text-embedding-3-small-v2");
        let (url, _calls) = upstream(move |_| (200, renamed.clone())).await;
        let (state, mut rx) = app_state(&url, &[SONNET], EMBEDDINGS_PRICE);
        assert_eq!(post_json(&state, EMBEDDINGS, &[], &embed()).await.0, 200);
        let trace = receipt(&mut rx).await;
        assert!((trace.final_.total_cost_usd - 0.02 / 1000.0).abs() < 1e-12);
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

    /// The vendor billed the answer whether or not it could be read here. Under a cap that holds
    /// one and a half estimates, the second call is therefore refused, and never sent.
    #[tokio::test]
    async fn an_embeddings_answer_without_readable_usage_is_charged_the_estimate() {
        let huge = json!({"data": "x".repeat(MAX_EMBEDDINGS_BYTES)});
        let mut no_usage = embedded();
        no_usage.as_object_mut().unwrap().remove("usage");
        let mut empty_usage = embedded();
        empty_usage["usage"] = json!({});
        // Every byte of the body as a token, which is what the cap check assumes.
        let estimate = embed().to_string().len() as f64 * 0.02 / 1e6;
        let headers = [
            ("authorization", "Bearer caller"),
            ("x-firstpass-session", "s1"),
        ];
        for (reply, status, from, verdict) in [
            (huge, 502, ServedFrom::Error, Verdict::Abstain),
            (no_usage, 200, ServedFrom::Attempt, Verdict::Pass),
            (empty_usage, 200, ServedFrom::Attempt, Verdict::Pass),
        ] {
            for cap in ["per_day_usd", "per_session_usd"] {
                let answer = reply.clone();
                let (url, calls) = upstream(move |_| (200, answer.clone())).await;
                let cap = format!("[budget]\n{cap} = {:.12}\n", estimate * 1.5);
                let (state, mut rx) =
                    app_state(&url, &[SONNET], &format!("{EMBEDDINGS_PRICE}{cap}"));
                let first = post_json(&state, EMBEDDINGS, &headers, &embed()).await;
                assert_eq!(first.0, status, "{cap}");
                let t = receipt(&mut rx).await;
                assert!((t.final_.total_cost_usd - estimate).abs() < 1e-15, "{cap}");
                assert_eq!(t.attempts[0].cost_usd, t.final_.total_cost_usd);
                assert_eq!(
                    (t.final_.served_from, t.attempts[0].verdict),
                    (from, verdict)
                );
                assert_eq!(t.final_.served_rung.is_some(), status == 200);
                assert_eq!(
                    t.ungated_reason.as_deref(),
                    Some("embeddings_cost_estimated")
                );
                let second = post_json(&state, EMBEDDINGS, &headers, &embed()).await;
                assert_eq!(second.0, 402, "{cap}: {}", second.1);
                assert_eq!(calls.lock().unwrap().len(), 1, "{cap}");
            }
        }
    }

    /// `[breaker]` counts embeddings like any other call.
    #[tokio::test]
    async fn embeddings_are_held_to_the_breaker() {
        let (url, calls) = upstream(|_| (200, embedded())).await;
        let extra = format!(
            "{EMBEDDINGS_PRICE}[breaker]\nmax_requests_per_session = 1\non_trip = \"refuse\"\n"
        );
        let (state, mut rx) = app_state(&url, &[SONNET], &extra);
        let headers = [("x-firstpass-session", "s1")];
        for want in [200, 402] {
            let (status, text) = post_json(&state, EMBEDDINGS, &headers, &embed()).await;
            assert_eq!(status, want, "{text}");
            let tripped = receipt(&mut rx).await.final_.breaker.is_some();
            assert_eq!(tripped, want == 402);
        }
        assert_eq!(calls.lock().unwrap().len(), 1);
    }

    const RESPONSES: &str = "/v1/responses";

    /// What a background response costs is known only after its receipt is written, so no cap could
    /// hold it, and `GET /v1/responses/{id}` would hand over the answer.
    #[tokio::test]
    async fn a_background_response_is_refused_while_any_spend_cap_is_set() {
        let ask = |background: Value| json!({"model": "m", "input": "a", "background": background});
        for cap in ["per_request_usd", "per_session_usd", "per_day_usd"] {
            let (url, calls) = upstream(|_| (200, json!({"id": "r", "status": "queued"}))).await;
            let (state, _rx) = app_state(&url, &[SONNET], &format!("[budget]\n{cap} = 1000.0\n"));
            let mut stream = ask(json!(true));
            stream["stream"] = json!(true);
            // Not a boolean: what the vendor would make of it is not known here.
            for body in [ask(json!(true)), stream, ask(json!("true")), ask(json!(1))] {
                let (status, text) = post_json(&state, RESPONSES, &EVERY_KEY, &body).await;
                assert_eq!(status, 400, "{cap}: {text}");
                let error: Value = serde_json::from_str(&text).unwrap();
                assert_eq!(error["error"]["type"], "invalid_request_error", "{text}");
                assert!(
                    text.contains("`background`") && text.contains("[budget] cap"),
                    "{text}"
                );
            }
            // JSON a vendor may read and this proxy does not, so it cannot see `background` in it.
            let deep = format!("{}1{}", "[".repeat(200), "]".repeat(200));
            for odd in ["\"\\ud800\"", deep.as_str()] {
                let body = format!(r#"{{"model":"m","background":true,"input":{odd}}}"#);
                let request = axum::http::Request::post(RESPONSES)
                    .body(Body::from(body))
                    .unwrap();
                let response = proxy::app(state.clone()).unwrap().oneshot(request).await;
                assert_eq!(response.unwrap().status(), 400, "{odd}");
            }
            assert!(calls.lock().unwrap().is_empty(), "{cap}");
            for body in [ask(json!(false)), ask(Value::Null)] {
                post_json(&state, RESPONSES, &EVERY_KEY, &body).await;
                assert_eq!(
                    std::mem::take(&mut *calls.lock().unwrap()).len(),
                    1,
                    "{cap}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_background_response_without_a_cap_is_receipted_as_background_cost_unknown() {
        const UNKNOWN: Option<&str> = Some("background_cost_unknown");
        let queued = json!({"id": "resp_1", "status": "queued", "usage": null});
        let done = json!({"id": "resp_1", "status": "completed", "model": "m",
            "usage": {"input_tokens": 5, "output_tokens": 1}});
        for stream in [false, true] {
            for (status, reply, background, marked) in [
                (200, &queued, true, true),
                // It may have been created before the failure.
                (500, &queued, true, true),
                (400, &queued, true, false),
                (200, &done, true, stream),
                (200, &queued, false, false),
            ] {
                let answer = reply.clone();
                let (url, calls) = upstream(move |_| (status, answer.clone())).await;
                let (state, mut rx) = app_state(&url, &[SONNET], "");
                let body = json!({"model": "m", "input": "a", "store": true,
                    "background": background, "stream": stream});
                assert_eq!(
                    post_json(&state, RESPONSES, &EVERY_KEY, &body).await.0,
                    status
                );
                assert_eq!(sent(&calls), [format!("POST {RESPONSES}")]);
                let reason = receipt(&mut rx).await.ungated_reason;
                let case = format!("{stream} {status} {background}: {reason:?}");
                assert_eq!(reason.as_deref() == UNKNOWN, marked, "{case}");
            }
        }
        // Followed to its end, a background stream reports its usage.
        let events = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":\
            {\"model\":\"m\",\"usage\":{\"input_tokens\":5,\"output_tokens\":1}}}\n\n";
        let app = axum::Router::new()
            .fallback(move || async move { ([("content-type", "text/event-stream")], events) });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        let (state, mut rx) = app_state(&url, &[SONNET], "");
        let body = json!({"model": "m", "input": "a", "background": true, "stream": true});
        assert_eq!(post_json(&state, RESPONSES, &[], &body).await.0, 200);
        let t = receipt(&mut rx).await;
        assert_eq!(t.attempts[0].in_tokens, 5);
        assert_ne!(t.ungated_reason.as_deref(), UNKNOWN);
    }

    #[tokio::test]
    async fn a_batch_is_relayed_and_receipted_as_batch_cost_unknown() {
        for (status, want) in [
            (200, Some("batch_cost_unknown")),
            // It may have been created before the failure.
            (500, Some("batch_cost_unknown")),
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

    /// A relay and a model call take slots from the same limit, and wait for one the same way: with
    /// the slot held by either, the other is not sent until it is free.
    #[tokio::test]
    async fn relays_and_model_calls_share_the_concurrency_limit() {
        use std::sync::Arc;
        use std::time::Duration;
        use tokio::sync::Semaphore;

        let (arrived, release) = (Arc::new(Semaphore::new(0)), Arc::new(Semaphore::new(0)));
        let gates = (arrived.clone(), release.clone());
        // Answers a call once `release` has a permit for it.
        let slow = axum::Router::new().fallback(move || {
            let (arrived, release) = gates.clone();
            async move {
                arrived.add_permits(1);
                release.acquire().await.unwrap().forget();
                axum::Json(anthropic_ok())
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, slow).await });

        let (mut state, _rx) = app_state(&url, &[SONNET], EMBEDDINGS_PRICE);
        let mut config = (*state.config).clone();
        config.max_concurrency = 1;
        state.config = Arc::new(config);
        let app = proxy::app(state).unwrap();
        let start = |(method, uri, body): &(Method, &str, Value)| {
            let request = axum::http::Request::builder().method(method).uri(*uri);
            let request = request.header("content-type", "application/json");
            let request = request.body(Body::from(body.to_string())).unwrap();
            tokio::spawn(app.clone().oneshot(request))
        };
        let hi = json!({"model": "m", "max_tokens": 9,
            "messages": [{"role": "user", "content": "hi"}]});
        let model_call = (Method::POST, MESSAGES, hi);
        let calls = [
            model_call.clone(),
            (Method::POST, EMBEDDINGS, embed()),
            (Method::POST, BATCHES, json!({"requests": []})),
            (Method::GET, "/v1/responses/id1", json!({})),
        ];
        let long = Duration::from_secs(5);
        let arrival = || async { arrived.acquire().await.unwrap().forget() };
        let pairs = calls
            .iter()
            .flat_map(|c| [(&model_call, c), (c, &model_call)]);
        for (first, second) in pairs {
            let held = start(first);
            tokio::time::timeout(long, arrival()).await.unwrap();
            let waiting = start(second);
            let sent = tokio::time::timeout(Duration::from_millis(150), arrival()).await;
            assert!(sent.is_err(), "{} was sent past {}", second.1, first.1);
            assert!(!waiting.is_finished(), "{} did not wait", second.1);
            release.add_permits(2);
            for call in [held, waiting] {
                let response = tokio::time::timeout(long, call).await.unwrap().unwrap();
                assert_eq!(response.unwrap().status(), 200, "{} {}", first.1, second.1);
            }
            tokio::time::timeout(long, arrival()).await.unwrap();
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

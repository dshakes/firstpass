//! Forwarding to the upstream Anthropic-compatible provider.
//!
//! Observe mode is a transparent proxy: the request body and BYOK auth headers go upstream
//! byte-for-byte, and the response comes back byte-for-byte. Firstpass never inspects,
//! injects, or logs the API key.

use axum::http::{HeaderMap, Method, StatusCode, header};
use bytes::Bytes;

use crate::error::ProxyError;

/// Request headers relayed verbatim to each vendor: its own credential and version headers. A
/// client may send several vendors' keys at once (a mixed ladder needs them), and each must reach
/// only the vendor it belongs to. Anything else, hop-by-hop headers included, is dropped.
const ANTHROPIC_REQUEST_HEADERS: &[&str] = &[
    "x-api-key",
    "authorization",
    "anthropic-version",
    "anthropic-beta",
    "content-type",
];
const OPENAI_REQUEST_HEADERS: &[&str] = &[
    "authorization",
    "content-type",
    OPENAI_SCOPE_HEADERS[0],
    OPENAI_SCOPE_HEADERS[1],
    OPENAI_SCOPE_HEADERS[2],
];
/// Which organization and project an OpenAI key bills, and which betas it uses. They mean nothing
/// to another vendor, and with a key that is not the caller's they are not the caller's to choose.
pub const OPENAI_SCOPE_HEADERS: [&str; 3] =
    ["openai-organization", "openai-project", "openai-beta"];

/// The vendor a relayed path belongs to, and so whose credential headers it may carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Vendor {
    Anthropic,
    Openai,
}

/// Relay one request to `{base}{path}` with only `vendor`'s own headers, returning the response
/// unread. The caller validates anything from the client that `path` holds.
///
/// # Errors
/// [`ProxyError::Upstream`] on a transport-level failure (see [`forward_anthropic`]).
pub(crate) async fn relay(
    client: &reqwest::Client,
    vendor: Vendor,
    base: &str,
    method: Method,
    path: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, HeaderMap, reqwest::Response), ProxyError> {
    let allowed = match vendor {
        Vendor::Anthropic => ANTHROPIC_REQUEST_HEADERS,
        Vendor::Openai => OPENAI_REQUEST_HEADERS,
    };
    let response = send(with_method(
        client, method, base, path, allowed, headers, body,
    ))
    .await?;
    let status = response.status();
    let out_headers = passthrough_headers(&response);
    Ok((status, out_headers, response))
}

/// Build an upstream POST request to `{base}{path}`, forwarding the headers in `allowed` and the
/// caller's body byte-for-byte. Shared by the buffered and streaming paths of both vendors.
fn build_request(
    client: &reqwest::Client,
    base: &str,
    path: &str,
    allowed: &[&str],
    headers: &HeaderMap,
    body: Bytes,
) -> reqwest::RequestBuilder {
    with_method(client, Method::POST, base, path, allowed, headers, body)
}

fn with_method(
    client: &reqwest::Client,
    method: Method,
    base: &str,
    path: &str,
    allowed: &[&str],
    headers: &HeaderMap,
    body: Bytes,
) -> reqwest::RequestBuilder {
    let url = format!("{}{path}", base.trim_end_matches('/'));
    let mut req = client.request(method, url);
    // An Anthropic client authenticates with `x-api-key` or, signed in by OAuth, with a bearer.
    // Sent beside an `x-api-key` the bearer is another vendor's. Alone it cannot be told apart
    // from one, so it is relayed as the Anthropic credential the path says it is.
    let keyed =
        allowed.contains(&"x-api-key") && headers.get("x-api-key").is_some_and(|v| !v.is_empty());
    for name in allowed {
        if keyed && *name == "authorization" {
            continue;
        }
        if let Some(value) = headers.get(*name) {
            req = req.header(*name, value.clone());
        }
    }
    req.body(body)
}

/// Response headers observe mode relays verbatim. Beyond content-type, agents need the upstream's
/// back-off and correlation signals: Claude Code, Codex and the SDKs honour `retry-after` and the
/// rate-limit headers on a 429/529, and a `request-id` is what a provider's support asks for.
/// Framing headers (content-length, transfer-encoding, content-encoding) are deliberately not
/// relayed: the body is re-framed by this server.
const RELAYED_RESPONSE_HEADERS: &[&str] = &["retry-after", "request-id", "x-request-id"];
const RELAYED_RESPONSE_HEADER_PREFIXES: &[&str] = &["anthropic-ratelimit-", "x-ratelimit-"];

fn relayed(name: &str) -> bool {
    RELAYED_RESPONSE_HEADERS.contains(&name)
        || RELAYED_RESPONSE_HEADER_PREFIXES
            .iter()
            .any(|p| name.starts_with(p))
}

/// Copy the response headers observe mode relays (see [`RELAYED_RESPONSE_HEADERS`]).
fn passthrough_headers(response: &reqwest::Response) -> HeaderMap {
    // reqwest and axum both build on the same `http` crate, so header types carry over
    // without re-encoding.
    let mut out = HeaderMap::new();
    if let Some(content_type) = response.headers().get(header::CONTENT_TYPE) {
        out.insert(header::CONTENT_TYPE, content_type.clone());
    }
    for (name, value) in response.headers() {
        if relayed(name.as_str()) {
            out.append(name.clone(), value.clone());
        }
    }
    out
}

/// Forward one `POST /v1/messages` request and return its response **buffered** (full body).
/// Used for non-streaming requests, where the assembled body also feeds the audit trace.
///
/// # Errors
/// Returns [`ProxyError::Upstream`] if the upstream request fails at the transport level
/// (DNS, connect, timeout). A non-2xx HTTP response from upstream is *not* an error here —
/// it is returned to the caller as-is, matching observe mode's "forward unchanged" contract.
pub async fn forward_anthropic(
    client: &reqwest::Client,
    base: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, HeaderMap, Bytes), ProxyError> {
    forward_anthropic_path(client, base, "/v1/messages", headers, body).await
}

/// Forward one `POST /v1/messages` request and return the raw response for **streaming**
/// relay (`stream: true`) — the caller pipes `response.bytes_stream()` to the client without
/// buffering, preserving SSE chunk-by-chunk and keeping time-to-first-byte low.
///
/// # Errors
/// Returns [`ProxyError::Upstream`] on a transport-level failure (see [`forward_anthropic`]).
pub async fn forward_anthropic_streaming(
    client: &reqwest::Client,
    base: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, HeaderMap, reqwest::Response), ProxyError> {
    let response = send(build_request(
        client,
        base,
        "/v1/messages",
        ANTHROPIC_REQUEST_HEADERS,
        headers,
        body,
    ))
    .await?;
    let status = response.status();
    let out_headers = passthrough_headers(&response);
    Ok((status, out_headers, response))
}

/// Forward one Anthropic request to an explicit upstream path and return its response **buffered**.
///
/// Factored out so sub-paths like `/v1/messages/count_tokens` can be forwarded byte-for-byte
/// without duplicating `build_request` or the header allow-list.
///
/// # Errors
/// Returns [`ProxyError::Upstream`] on a transport-level failure.
pub async fn forward_anthropic_path(
    client: &reqwest::Client,
    base: &str,
    path: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, HeaderMap, Bytes), ProxyError> {
    let response = send(
        build_request(client, base, path, ANTHROPIC_REQUEST_HEADERS, headers, body)
            .timeout(CALL_TIMEOUT),
    )
    .await?;
    let status = response.status();
    let out_headers = passthrough_headers(&response);
    let body = read(response).await?;
    Ok((status, out_headers, body))
}

/// Request headers forwarded verbatim to the upstream Gemini API. The Gemini-specific key header
/// is forwarded only on the Gemini path — never on Anthropic or OpenAI paths.
const FORWARDED_GEMINI_REQUEST_HEADERS: &[&str] = &["x-goog-api-key", "content-type"];

/// Response headers relayed on the Gemini observe path (rate-limit / retry signalling).
const RELAYED_GEMINI_RESPONSE_HEADERS: &[&str] = &["retry-after", "x-request-id"];
const RELAYED_GEMINI_RESPONSE_HEADER_PREFIXES: &[&str] = &["x-ratelimit-", "x-goog-"];

fn relayed_gemini(name: &str) -> bool {
    RELAYED_GEMINI_RESPONSE_HEADERS.contains(&name)
        || RELAYED_GEMINI_RESPONSE_HEADER_PREFIXES
            .iter()
            .any(|p| name.starts_with(p))
}

/// Build an upstream POST request to `{base}{path}` using the Gemini-specific header allow-list
/// (`x-goog-api-key` instead of `authorization`/`x-api-key`). If the API key was supplied as a
/// `?key=` query parameter the caller should strip it and forward it as `x-goog-api-key` before
/// calling this function.
fn build_gemini_request(
    client: &reqwest::Client,
    base: &str,
    model_action: &str,
    query: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<reqwest::RequestBuilder, ProxyError> {
    let mut req = client.post(gemini_url(base, model_action, query)?);
    for name in FORWARDED_GEMINI_REQUEST_HEADERS {
        if let Some(value) = headers.get(*name) {
            req = req.header(*name, value.clone());
        }
    }
    Ok(req.body(body))
}

/// `{base}/v1beta/models/{model_action}?{query}`, with `model_action` appended as ONE encoded
/// path segment (a `/`, `?` or `#` in it can never change the path, query or fragment).
///
/// # Errors
/// [`ProxyError::Internal`] if the configured base URL cannot carry a path.
pub fn gemini_url(base: &str, model_action: &str, query: &str) -> Result<reqwest::Url, ProxyError> {
    let bad = || ProxyError::Internal("invalid Gemini upstream base url".to_owned());
    let mut url = reqwest::Url::parse(base).map_err(|_| bad())?;
    url.path_segments_mut()
        .map_err(|()| bad())?
        .pop_if_empty()
        .extend(["v1beta", "models", model_action]);
    url.set_query((!query.is_empty()).then_some(query));
    Ok(url)
}

/// Copy the response headers observe mode relays on the Gemini path.
fn passthrough_headers_gemini(response: &reqwest::Response) -> HeaderMap {
    let mut out = HeaderMap::new();
    if let Some(content_type) = response.headers().get(header::CONTENT_TYPE) {
        out.insert(header::CONTENT_TYPE, content_type.clone());
    }
    for (name, value) in response.headers() {
        if relayed_gemini(name.as_str()) {
            out.append(name.clone(), value.clone());
        }
    }
    out
}

/// Forward one Gemini `generateContent` request to an explicit upstream path and return its
/// response **buffered**. Observe-mode passthrough — a byte-identical relay.
///
/// `model_action` is the `{model}:{action}` segment; `query` the already-scrubbed query string.
///
/// # Errors
/// Returns [`ProxyError::Upstream`] on a transport-level failure.
pub async fn forward_gemini_path(
    client: &reqwest::Client,
    base: &str,
    model_action: &str,
    query: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, HeaderMap, Bytes), ProxyError> {
    let response = send(
        build_gemini_request(client, base, model_action, query, headers, body)?
            .timeout(CALL_TIMEOUT),
    )
    .await?;
    let status = response.status();
    let out_headers = passthrough_headers_gemini(&response);
    let body = read(response).await?;
    Ok((status, out_headers, body))
}

/// Forward one Gemini `streamGenerateContent` request and return the raw response for streaming
/// relay. Observe-mode passthrough — SSE chunks forwarded without buffering.
///
/// # Errors
/// Returns [`ProxyError::Upstream`] on a transport-level failure.
pub async fn forward_gemini_streaming_path(
    client: &reqwest::Client,
    base: &str,
    model_action: &str,
    query: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, HeaderMap, reqwest::Response), ProxyError> {
    let response = send(build_gemini_request(
        client,
        base,
        model_action,
        query,
        headers,
        body,
    )?)
    .await?;
    let status = response.status();
    let out_headers = passthrough_headers_gemini(&response);
    Ok((status, out_headers, response))
}

/// Most time one buffered vendor call may take, whoever is waiting for it.
pub(crate) const CALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

/// Send a relayed request, for as long as its client is worth waiting for.
async fn send(request: reqwest::RequestBuilder) -> Result<reqwest::Response, ProxyError> {
    let sent = crate::detach::within_grace(request.send()).await;
    Ok(sent.ok_or(ProxyError::Abandoned)??)
}

/// The whole body of `response`, on the same terms as [`send`].
async fn read(response: reqwest::Response) -> Result<Bytes, ProxyError> {
    let body = crate::detach::within_grace(response.bytes()).await;
    Ok(body.ok_or(ProxyError::Abandoned)??)
}

/// Whether a request that failed with `e` cannot have been billed: the vendor was not reached, or
/// the transport says the upload itself broke. Anything else is charged as a lost call. That
/// includes a reset part-way through an upload that surfaces as a plain connection reset (Linux
/// does this), which cannot be told from a reset after the vendor had the whole request.
pub(crate) fn never_sent(e: &reqwest::Error) -> bool {
    // hyper's name for a failed write of the body. Reworded, the call would be charged again.
    let broke_off = |e: &(dyn std::error::Error + 'static)| {
        e.to_string() == "error writing a body to connection"
    };
    e.is_connect()
        || e.is_builder()
        || std::iter::successors(std::error::Error::source(e), |e| e.source()).any(broke_off)
}

/// The base of every provider-facing HTTP client (observe relay and enforce providers): a connect
/// timeout, and NO redirects (finding G). A provider API never needs one, and following one
/// would carry `x-api-key` / `x-goog-api-key` (which the client does not strip, unlike
/// `Authorization`) to whatever host the redirect names.
pub fn client_builder() -> reqwest::ClientBuilder {
    let builder = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none());
    #[cfg(test)]
    let builder = builder
        .dns_resolver(std::sync::Arc::new(NoNetwork))
        .no_proxy();
    builder
}

/// Largest answer read from an upstream where the size is bounded.
pub(crate) const MAX_ANSWER_BYTES: usize = 64 * 1024 * 1024;

/// A response body of at most `max` bytes. A larger one is an error: reading it whole would let an
/// upstream choose how much memory this process uses.
///
/// # Errors
/// [`ProxyError::Upstream`] on a transport failure, [`ProxyError::UpstreamTooLarge`] past `max`.
pub(crate) async fn read_bounded(
    mut response: reqwest::Response,
    max: usize,
) -> Result<Bytes, ProxyError> {
    let mut body = bytes::BytesMut::new();
    while let Some(chunk) = response.chunk().await? {
        if body.len() + chunk.len() > max {
            return Err(ProxyError::UpstreamTooLarge(max));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body.freeze())
}

/// Resolves nothing but `localhost`, so a unit test that ladders a built-in host (`groq/…`) fails
/// instead of calling it.
#[cfg(test)]
struct NoNetwork;

#[cfg(test)]
impl reqwest::dns::Resolve for NoNetwork {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async move {
            if name.as_str() == "localhost" {
                let local: reqwest::dns::Addrs =
                    Box::new(std::iter::once(([127, 0, 0, 1], 0).into()));
                return Ok(local);
            }
            Err(format!("no network in tests: {}", name.as_str()).into())
        })
    }
}

/// The OpenAI-compatible inbound paths this proxy relays for.
pub const OPENAI_CHAT_PATH: &str = "/v1/chat/completions";
/// The Responses API path. A Responses-shaped body relayed to [`OPENAI_CHAT_PATH`] is rejected by
/// the upstream, so the passthrough has to preserve which endpoint the client actually called.
pub const OPENAI_RESPONSES_PATH: &str = "/v1/responses";

/// Forward one OpenAI-compatible request to an explicit upstream path and return its response
/// **buffered**. Observe-mode passthrough — a byte-identical relay.
///
/// The path is explicit because a Responses-shaped body relayed to [`OPENAI_CHAT_PATH`] is
/// rejected upstream; the caller knows which endpoint the client actually called.
///
/// # Errors
/// Returns [`ProxyError::Upstream`] on a transport-level failure.
pub async fn forward_openai_path(
    client: &reqwest::Client,
    base: &str,
    path: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, HeaderMap, Bytes), ProxyError> {
    let response = send(
        build_request(client, base, path, OPENAI_REQUEST_HEADERS, headers, body)
            .timeout(CALL_TIMEOUT),
    )
    .await?;
    let status = response.status();
    let out_headers = passthrough_headers(&response);
    let body = read(response).await?;
    Ok((status, out_headers, body))
}

/// Forward one OpenAI-compatible request to an explicit upstream path and return the raw response
/// for streaming relay.
///
/// # Errors
/// Returns [`ProxyError::Upstream`] on a transport-level failure.
pub async fn forward_openai_streaming_path(
    client: &reqwest::Client,
    base: &str,
    path: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, HeaderMap, reqwest::Response), ProxyError> {
    let response = send(build_request(
        client,
        base,
        path,
        OPENAI_REQUEST_HEADERS,
        headers,
        body,
    ))
    .await?;
    let status = response.status();
    let out_headers = passthrough_headers(&response);
    Ok((status, out_headers, response))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_test_client_resolves_no_real_host() {
        let client = client_builder().build().unwrap();
        for host in ["api.anthropic.com", "api.groq.com"] {
            let e = client.get(format!("https://{host}/")).send().await;
            let e = format!("{:?}", e.unwrap_err());
            assert!(e.contains("no network in tests"), "{host}: {e}");
        }
    }

    #[test]
    fn passthrough_relays_backoff_and_correlation_headers_only() {
        let upstream = axum::http::Response::builder()
            .status(429)
            .header("content-type", "application/json")
            .header("retry-after", "7")
            .header("request-id", "req_123")
            .header("anthropic-ratelimit-requests-remaining", "0")
            .header("x-ratelimit-reset-tokens", "6s")
            .header("content-length", "2")
            .header("set-cookie", "a=b")
            .body("{}")
            .unwrap_or_default();
        let out = passthrough_headers(&reqwest::Response::from(upstream));
        for (k, v) in [
            ("content-type", "application/json"),
            ("retry-after", "7"),
            ("request-id", "req_123"),
            ("anthropic-ratelimit-requests-remaining", "0"),
            ("x-ratelimit-reset-tokens", "6s"),
        ] {
            assert_eq!(out.get(k).and_then(|h| h.to_str().ok()), Some(v), "{k}");
        }
        assert!(
            out.get("content-length").is_none(),
            "framing is not relayed"
        );
        assert!(
            out.get("set-cookie").is_none(),
            "unlisted headers are not relayed"
        );
    }
}

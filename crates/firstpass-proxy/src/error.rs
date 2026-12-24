//! Structured, no-leak errors (SPEC §7.4: "errors are structured, never prose an agent
//! must parse").
//!
//! Every error the proxy returns to a caller is `{"error": {"type": "...", "message": "..."}}`,
//! plus what the inbound API's own SDK looks for on the model endpoints ([`native_errors`]).
//! Nothing here ever includes a stack trace, an API key, or raw prompt text.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use firstpass_core::Dialect;
use serde_json::{Value, json};

/// A rung's provider refused the request for a reason the caller (or operator) has to fix, so
/// sending it again changes nothing. Carries the class only: never the upstream's body or host.
///
/// 408, 409 and 425 are deliberately absent (they are worth a retry), as are 429 and 5xx, which
/// fail over to the next rung.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpstreamRejection {
    /// 400: the request itself is malformed for this model.
    InvalidRequest,
    /// 401.
    Unauthenticated,
    /// 402: the provider account is out of credit.
    Billing,
    /// 403.
    Forbidden,
    /// 404: no such model for this credential.
    ModelNotFound,
    /// 413: the body is over the provider's byte limit.
    TooLarge,
    /// 422.
    Unprocessable,
    /// 400 or 422 on a body Firstpass translated for the rung, so the fault may be the
    /// translation's: every rung that could be tried said so.
    Translation,
    /// 400, 404 or 422 on a native Responses body: every rung that could be tried cannot serve its
    /// shape.
    Shape,
    /// The conversation fits the context window of no rung (400, or 413 naming tokens).
    ContextOverflow,
}

impl UpstreamRejection {
    /// The class of a non-overflow upstream status; `None` when it is not the caller's to fix.
    #[must_use]
    pub fn from_status(status: u16) -> Option<Self> {
        Some(match status {
            400 => Self::InvalidRequest,
            401 => Self::Unauthenticated,
            402 => Self::Billing,
            403 => Self::Forbidden,
            404 => Self::ModelNotFound,
            413 => Self::TooLarge,
            422 => Self::Unprocessable,
            _ => return None,
        })
    }

    /// Whether the client's own model may still take what every rung refused this way, so the
    /// request may be relayed.
    pub(crate) fn is_relayable(self) -> bool {
        matches!(self, Self::Translation | Self::Shape)
    }

    fn status(self) -> StatusCode {
        match self {
            Self::InvalidRequest | Self::Translation | Self::Shape | Self::ContextOverflow => {
                StatusCode::BAD_REQUEST
            }
            Self::Unauthenticated => StatusCode::UNAUTHORIZED,
            Self::Billing => StatusCode::PAYMENT_REQUIRED,
            Self::Forbidden => StatusCode::FORBIDDEN,
            Self::ModelNotFound => StatusCode::NOT_FOUND,
            Self::TooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            Self::Unprocessable => StatusCode::UNPROCESSABLE_ENTITY,
        }
    }

    /// Anthropic's `error.type` for this class.
    fn anthropic_type(self) -> &'static str {
        match self {
            Self::InvalidRequest
            | Self::Translation
            | Self::Shape
            | Self::ContextOverflow
            | Self::Unprocessable => "invalid_request_error",
            Self::Unauthenticated => "authentication_error",
            Self::Billing => "billing_error",
            Self::Forbidden => "permission_error",
            Self::ModelNotFound => "not_found_error",
            Self::TooLarge => "request_too_large",
        }
    }

    /// OpenAI's `error.code` for this class.
    fn openai_code(self) -> &'static str {
        match self {
            Self::InvalidRequest | Self::Translation | Self::Shape | Self::Unprocessable => {
                "invalid_request"
            }
            Self::ContextOverflow => "context_length_exceeded",
            Self::Unauthenticated => "invalid_api_key",
            Self::Billing => "insufficient_quota",
            Self::Forbidden => "permission_denied",
            Self::ModelNotFound => "model_not_found",
            Self::TooLarge => "request_too_large",
        }
    }

    fn message(self) -> &'static str {
        match self {
            Self::InvalidRequest | Self::Shape | Self::Unprocessable => {
                "the model provider rejected the request as invalid. Sending it again will not \
                 help; the provider's reason is in the proxy's log."
            }
            Self::Translation => {
                "the models on this route rejected the request after it was translated to their \
                 API. Sending it again will not help; the provider's reason is in the proxy's log."
            }
            // Opens with the phrase agents look for before they compact a conversation.
            Self::ContextOverflow => {
                "prompt is too long: it does not fit the maximum context length of any model on \
                 this route"
            }
            Self::Unauthenticated | Self::Forbidden => {
                "the model provider rejected the credential. Check the API key this request was \
                 sent with, or the operator's key for that provider."
            }
            Self::Billing => "the model provider refused the call: its account is out of credit",
            Self::ModelNotFound => {
                "the model provider does not know a model on this route, or the credential cannot \
                 use it"
            }
            Self::TooLarge => "the request body is larger than the model provider accepts",
        }
    }
}

/// Errors that can surface on the request path.
#[derive(Debug, thiserror::Error)]
pub enum ProxyError {
    /// The upstream provider could not be reached, or returned something unusable
    /// (connection failure, timeout, decode error).
    #[error("upstream request failed: {0}")]
    Upstream(#[from] reqwest::Error),

    /// The call was sent and given up on: its client left and the grace period ran out, or it
    /// took longer than any call may.
    #[error("gave up waiting for the upstream")]
    Abandoned,

    /// The client did not send its whole request within `FIRSTPASS_BODY_TIMEOUT_SECS`.
    #[error("the request body took too long to arrive")]
    BodyTimeout,

    /// The upstream's response is larger than this many bytes, the most this path will hold.
    #[error("upstream response is over {0} bytes")]
    UpstreamTooLarge(usize),

    /// The inbound request body could not be read (e.g. the connection dropped mid-body).
    #[error("failed to read request body")]
    BadRequestBody,

    /// The request body was malformed for the target wire API (enforce mode parses it).
    #[error("{0}")]
    BadRequest(String),

    /// The escalation engine could not serve any output (every rung errored).
    #[error("{0}")]
    Engine(String),

    /// The provider refused the request itself; the same status class is returned to the caller.
    #[error("upstream rejected the request: {0:?}")]
    UpstreamRejected(UpstreamRejection),

    /// A referenced resource does not exist (e.g. feedback for an unknown trace id).
    #[error("{0}")]
    NotFound(String),

    /// Authentication failed: a missing or invalid tenant API key when `require_auth` is on
    /// (ADR 0004 §D1). The body is intentionally opaque — no "unknown tenant" oracle.
    #[error("unauthorized")]
    Unauthorized,

    /// An internal failure (e.g. the trace store errored). Never leaks internals to the caller.
    #[error("internal error")]
    Internal(String),

    /// The tenant exceeded its configured request rate (ADR 0004 §D6). The body is intentionally
    /// opaque — no bucket state or limit value is disclosed.
    #[error("rate limited")]
    RateLimited,

    /// Every rung the ladder tried was rate limited upstream. Relays the shortest `retry-after`.
    #[error("upstream rate limited")]
    UpstreamRateLimited(Option<std::time::Duration>),

    /// A virtual key, or its team, is out of today's budget or at its in-flight bound (ADR 0017
    /// D4). One message for every cause, so no figure about the key or the team is disclosed.
    #[error("budget exceeded")]
    BudgetExceeded,

    /// A `[budget]` cap refused the request. The second field is how many replicas the cap is
    /// divided between, when there is more than one ([`crate::ProxyConfig::shares`]).
    #[error("budget exceeded: {}", .0.as_str())]
    SpendCap(firstpass_core::BudgetCap, Option<u32>),

    /// A window-streamed answer (ADR 0021) could not be finished.
    #[error("window stream ended: {}", .0.as_str())]
    StreamEnded(firstpass_core::WindowOutcome),

    /// A `[breaker]` circuit breaker refused the request.
    #[error("breaker tripped: {}", .0.as_str())]
    BreakerTripped(firstpass_core::BreakerKind, u64),

    /// A virtual key's allow-list does not cover a model this request can be served by (ADR 0017
    /// D3). The body names no model, so the allow-list is not disclosed.
    #[error("model not allowed")]
    ModelNotAllowed,

    /// The store virtual keys share between replicas did not answer, so nothing is known about the
    /// key (ADR 0025). Nothing is forwarded.
    #[error("virtual key store unavailable")]
    KeyStoreUnavailable,

    /// The operator credential this request needs is not configured (ADR 0017 D2). Nothing is
    /// forwarded.
    #[error("upstream credential unavailable")]
    CredentialUnavailable,
}

impl ProxyError {
    /// The vendor never had the whole request, so there is nothing to bill.
    pub(crate) fn never_sent(&self) -> bool {
        match self {
            ProxyError::Upstream(e) => crate::upstream::never_sent(e),
            ProxyError::UpstreamTooLarge(_) | ProxyError::Abandoned => false,
            _ => true,
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            ProxyError::Upstream(_) | ProxyError::UpstreamTooLarge(_) | ProxyError::Abandoned => {
                "upstream_error"
            }
            ProxyError::BadRequestBody | ProxyError::BadRequest(_) => "bad_request",
            ProxyError::Engine(_) => "engine_error",
            ProxyError::UpstreamRejected(r) => r.anthropic_type(),
            ProxyError::NotFound(_) => "not_found",
            ProxyError::Unauthorized => "unauthorized",
            ProxyError::Internal(_) => "internal_error",
            ProxyError::RateLimited | ProxyError::UpstreamRateLimited(_) => "rate_limited",
            ProxyError::BudgetExceeded | ProxyError::SpendCap(..) => "budget_exceeded",
            ProxyError::BodyTimeout => "request_timeout",
            ProxyError::StreamEnded(_) => "answer_withdrawn",
            ProxyError::BreakerTripped(..) => "breaker_tripped",
            ProxyError::ModelNotAllowed => "model_not_allowed",
            ProxyError::CredentialUnavailable => "upstream_credential_unavailable",
            ProxyError::KeyStoreUnavailable => "key_store_unavailable",
        }
    }

    fn status(&self) -> StatusCode {
        match self {
            ProxyError::Upstream(_)
            | ProxyError::UpstreamTooLarge(_)
            | ProxyError::Engine(_)
            | ProxyError::StreamEnded(_) => StatusCode::BAD_GATEWAY,
            ProxyError::Abandoned | ProxyError::BodyTimeout => StatusCode::REQUEST_TIMEOUT,
            ProxyError::BadRequestBody | ProxyError::BadRequest(_) => StatusCode::BAD_REQUEST,
            ProxyError::UpstreamRejected(r) => r.status(),
            ProxyError::NotFound(_) => StatusCode::NOT_FOUND,
            ProxyError::Unauthorized => StatusCode::UNAUTHORIZED,
            ProxyError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
            ProxyError::RateLimited | ProxyError::UpstreamRateLimited(_) => {
                StatusCode::TOO_MANY_REQUESTS
            }
            ProxyError::BudgetExceeded
            | ProxyError::SpendCap(..)
            | ProxyError::BreakerTripped(..) => StatusCode::PAYMENT_REQUIRED,
            ProxyError::ModelNotAllowed => StatusCode::FORBIDDEN,
            ProxyError::CredentialUnavailable | ProxyError::KeyStoreUnavailable => {
                StatusCode::SERVICE_UNAVAILABLE
            }
        }
    }

    /// The message returned to the caller. Client-actionable errors (validation, not-found) return
    /// their real message; upstream / engine / internal detail is generalized so the response never
    /// leaks the upstream's identity, an internal error string, or server state (the full detail is
    /// logged server-side instead — see [`IntoResponse`]).
    pub(crate) fn client_message(&self) -> String {
        match self {
            ProxyError::BadRequest(m) | ProxyError::NotFound(m) => m.clone(),
            ProxyError::BadRequestBody => "failed to read request body".to_owned(),
            ProxyError::Upstream(_) | ProxyError::Abandoned => "upstream request failed".to_owned(),
            ProxyError::BodyTimeout => self.to_string(),
            ProxyError::UpstreamTooLarge(max) => format!(
                "the provider's response is over {max} bytes, the most this endpoint relays; ask \
                 for less in one request"
            ),
            ProxyError::UpstreamRejected(r) => r.message().to_owned(),
            ProxyError::Engine(_) => "no rung could serve a valid response".to_owned(),
            ProxyError::Unauthorized => "unauthorized".to_owned(),
            ProxyError::Internal(_) => "internal error".to_owned(),
            ProxyError::RateLimited => "rate limited".to_owned(),
            ProxyError::UpstreamRateLimited(_) => "upstream rate limited".to_owned(),
            ProxyError::BudgetExceeded => {
                "this key's daily budget or concurrency limit is reached, or this request's worst \
                 case (body size plus max_tokens) does not fit what the budget has left: send a \
                 smaller max_tokens, or ask the operator to raise the cap; daily budgets reset at \
                 00:00 UTC"
                    .to_owned()
            }
            ProxyError::SpendCap(cap, replicas) => {
                let share = match replicas {
                    Some(n) if *cap != firstpass_core::BudgetCap::PerRequestUsd => {
                        format!(" (this replica's share: 1/{n} of the configured cap)")
                    }
                    _ => String::new(),
                };
                format!(
                    "[budget] {}{share} is reached, or this request's worst case (body size plus \
                     max_tokens) does not fit what it has left",
                    cap.as_str()
                )
            }
            ProxyError::StreamEnded(firstpass_core::WindowOutcome::FailedAfterRelease) => {
                "this answer failed its quality check after part of it was sent: discard what was \
                 received"
                    .to_owned()
            }
            ProxyError::StreamEnded(_) => {
                "the model's answer was cut off before it finished: discard what was received"
                    .to_owned()
            }
            ProxyError::BreakerTripped(kind, limit) => format!(
                "Stop and report to the user. Do not retry: a circuit breaker stopped this \
                 request. [breaker] {} (limit {limit}): {}.",
                kind.as_str(),
                breaker_reason(*kind)
            ),
            ProxyError::ModelNotAllowed => "this key is not allowed to use this model".to_owned(),
            ProxyError::KeyStoreUnavailable => {
                "virtual keys cannot be checked right now; retry shortly".to_owned()
            }
            ProxyError::CredentialUnavailable => {
                "no upstream credential is configured for this endpoint".to_owned()
            }
        }
    }

    /// Whether the full detail must be kept server-side (logged, not returned).
    fn detail_is_internal(&self) -> bool {
        matches!(
            self,
            ProxyError::Upstream(_) | ProxyError::Engine(_) | ProxyError::Internal(_)
        )
    }
}

/// What tripped, in words for the agent reading the refusal.
fn breaker_reason(kind: firstpass_core::BreakerKind) -> &'static str {
    use firstpass_core::BreakerKind as K;
    match kind {
        K::MaxRequestsPerSession => "this session has made its maximum number of requests",
        K::MaxAgentsPerSession => "this session has spawned its maximum number of agents",
        K::MaxAgentDepth => "agents in this session are nested too deeply",
        K::MaxRepeatToolCalls => "the same tool call was repeated too many times in a row",
        K::MaxContextBytes => "the conversation has grown too large",
        K::SessionTableFull => "the proxy is tracking too many sessions to admit a new one",
    }
}

impl ProxyError {
    /// The body in the shape the inbound API's SDK expects. A superset of the plain body, so
    /// `error.type` and `error.message` are readable the same way on every endpoint.
    pub(crate) fn body(&self, dialect: Dialect) -> Value {
        let (kind, message) = (self.kind(), self.client_message());
        match dialect {
            Dialect::Anthropic => {
                let kind = match self {
                    ProxyError::BadRequestBody | ProxyError::BadRequest(_) => {
                        "invalid_request_error"
                    }
                    _ => kind,
                };
                json!({ "type": "error", "error": { "type": kind, "message": message } })
            }
            Dialect::Openai => {
                let (kind, code) = match self {
                    ProxyError::UpstreamRejected(r) => ("invalid_request_error", r.openai_code()),
                    ProxyError::BadRequestBody | ProxyError::BadRequest(_) => {
                        ("invalid_request_error", kind)
                    }
                    _ => (kind, kind),
                };
                json!({ "error": { "type": kind, "code": code, "param": null, "message": message } })
            }
            Dialect::Gemini => {
                let status = self.status();
                json!({ "error": {
                    "code": status.as_u16(),
                    "status": google_status(status),
                    "type": kind,
                    "message": message,
                } })
            }
        }
    }

    /// `error.code` of a `response.failed` event. OpenAI's own values: Codex compacts on the
    /// first, gives up on the second and retries the third.
    pub(crate) fn responses_code(&self) -> &'static str {
        match self {
            ProxyError::UpstreamRejected(UpstreamRejection::ContextOverflow) => {
                "context_length_exceeded"
            }
            ProxyError::UpstreamRejected(_)
            | ProxyError::BadRequestBody
            | ProxyError::BadRequest(_) => "invalid_prompt",
            _ => "server_error",
        }
    }
}

/// The `google.rpc.Code` name for an HTTP status, as Gemini's `error.status`.
fn google_status(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 | 413 | 422 => "INVALID_ARGUMENT",
        401 => "UNAUTHENTICATED",
        402 | 429 => "RESOURCE_EXHAUSTED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        502..=504 => "UNAVAILABLE",
        _ => "INTERNAL",
    }
}

/// Left on an error response so [`native_errors`] can re-render the body.
#[derive(Clone)]
struct Native(std::sync::Arc<ProxyError>);

/// The API a model endpoint speaks; `None` for Firstpass's own endpoints.
fn dialect_of(path: &str) -> Option<Dialect> {
    match path {
        "/v1/chat/completions" | "/v1/embeddings" => Some(Dialect::Openai),
        p if p == "/v1/messages" || p.starts_with("/v1/messages/") => Some(Dialect::Anthropic),
        p if p == "/v1/responses" || p.starts_with("/v1/responses/") => Some(Dialect::Openai),
        p if p.starts_with("/v1beta/models/") => Some(Dialect::Gemini),
        _ => None,
    }
}

/// Middleware: give every [`ProxyError`] on a model endpoint its inbound API's own envelope,
/// wherever it was raised (auth and rate limiting included). Relayed upstream errors carry no
/// [`Native`] and pass through untouched.
pub(crate) async fn native_errors(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let dialect = dialect_of(request.uri().path());
    let mut response = next.run(request).await;
    let (Some(dialect), Some(Native(e))) = (dialect, response.extensions_mut().remove::<Native>())
    else {
        return response;
    };
    *response.body_mut() = axum::body::Body::from(e.body(dialect).to_string());
    response
        .headers_mut()
        .remove(axum::http::header::CONTENT_LENGTH);
    response
}

impl IntoResponse for ProxyError {
    fn into_response(self) -> Response {
        let kind = self.kind();
        // Log the full detail server-side for the variants whose detail must not reach the caller,
        // so operators keep the diagnostic while clients get an opaque message.
        if self.detail_is_internal() {
            tracing::warn!(kind, detail = %self, "request error");
        }
        let body = json!({ "error": { "type": kind, "message": self.client_message() } });
        let mut response = (self.status(), Json(body)).into_response();
        if let ProxyError::UpstreamRateLimited(Some(wait)) = self {
            // Whole seconds, rounded up: `retry-after` has no finer unit.
            let secs = wait.as_secs() + u64::from(wait.subsec_nanos() > 0);
            response
                .headers_mut()
                .insert(axum::http::header::RETRY_AFTER, secs.into());
        }
        response
            .extensions_mut()
            .insert(Native(std::sync::Arc::new(self)));
        response
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn bad_request_body_maps_to_400_with_structured_json() {
        let response = ProxyError::BadRequestBody.into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["type"], "bad_request");
    }

    #[test]
    fn a_rejected_credential_is_named_to_the_caller() {
        for status in [401, 403] {
            let e = ProxyError::UpstreamRejected(UpstreamRejection::from_status(status).unwrap());
            assert_eq!(e.status().as_u16(), status);
            assert!(e.client_message().contains("rejected the credential"));
        }
    }

    #[test]
    fn retryable_upstream_statuses_are_not_rejections() {
        for status in [408, 409, 425, 429, 500, 502, 503, 529] {
            assert_eq!(UpstreamRejection::from_status(status), None, "{status}");
        }
    }

    #[tokio::test]
    async fn engine_error_does_not_leak_internal_detail_to_caller() {
        // The engine detail names a specific upstream host — it must not reach the client body.
        let leaky = "connection refused to https://internal-upstream.acme:8443/v1/messages";
        let response = ProxyError::Engine(leaky.to_owned()).into_response();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["type"], "engine_error");
        let msg = json["error"]["message"].as_str().unwrap();
        assert!(
            !msg.contains("internal-upstream"),
            "leaked upstream host: {msg}"
        );
        assert!(!msg.contains("acme"), "leaked internal detail: {msg}");
    }

    #[tokio::test]
    async fn bad_request_keeps_its_client_actionable_message() {
        // Validation messages ARE client-actionable and should be preserved.
        let response =
            ProxyError::BadRequest("field `model` is required".to_owned()).into_response();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["error"]["message"].as_str().unwrap().contains("model"));
    }
}

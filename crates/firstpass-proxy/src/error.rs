//! Structured, no-leak errors (SPEC §7.4: "errors are structured, never prose an agent
//! must parse").
//!
//! Every error the proxy returns to a caller is `{"error": {"type": "...", "message": "..."}}`.
//! Nothing here ever includes a stack trace, an API key, or raw prompt text.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

/// Errors that can surface on the request path.
#[derive(Debug, thiserror::Error)]
pub enum ProxyError {
    /// The upstream provider could not be reached, or returned something unusable
    /// (connection failure, timeout, decode error).
    #[error("upstream request failed: {0}")]
    Upstream(#[from] reqwest::Error),

    /// The inbound request body could not be read (e.g. the connection dropped mid-body).
    #[error("failed to read request body")]
    BadRequestBody,

    /// The request body was malformed for the target wire API (enforce mode parses it).
    #[error("{0}")]
    BadRequest(String),

    /// The escalation engine could not serve any output (every rung errored).
    #[error("{0}")]
    Engine(String),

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

    /// A `[budget]` cap refused the request.
    #[error("budget exceeded: {}", .0.as_str())]
    SpendCap(firstpass_core::BudgetCap),

    /// A `[breaker]` circuit breaker refused the request.
    #[error("breaker tripped: {}", .0.as_str())]
    BreakerTripped(firstpass_core::BreakerKind, u64),

    /// A virtual key's allow-list does not cover a model this request can be served by (ADR 0017
    /// D3). The body names no model, so the allow-list is not disclosed.
    #[error("model not allowed")]
    ModelNotAllowed,

    /// The operator credential this request needs is not configured (ADR 0017 D2). Nothing is
    /// forwarded.
    #[error("upstream credential unavailable")]
    CredentialUnavailable,
}

impl ProxyError {
    fn kind(&self) -> &'static str {
        match self {
            ProxyError::Upstream(_) => "upstream_error",
            ProxyError::BadRequestBody | ProxyError::BadRequest(_) => "bad_request",
            ProxyError::Engine(_) => "engine_error",
            ProxyError::NotFound(_) => "not_found",
            ProxyError::Unauthorized => "unauthorized",
            ProxyError::Internal(_) => "internal_error",
            ProxyError::RateLimited | ProxyError::UpstreamRateLimited(_) => "rate_limited",
            ProxyError::BudgetExceeded | ProxyError::SpendCap(_) => "budget_exceeded",
            ProxyError::BreakerTripped(..) => "breaker_tripped",
            ProxyError::ModelNotAllowed => "model_not_allowed",
            ProxyError::CredentialUnavailable => "upstream_credential_unavailable",
        }
    }

    fn status(&self) -> StatusCode {
        match self {
            ProxyError::Upstream(_) | ProxyError::Engine(_) => StatusCode::BAD_GATEWAY,
            ProxyError::BadRequestBody | ProxyError::BadRequest(_) => StatusCode::BAD_REQUEST,
            ProxyError::NotFound(_) => StatusCode::NOT_FOUND,
            ProxyError::Unauthorized => StatusCode::UNAUTHORIZED,
            ProxyError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
            ProxyError::RateLimited | ProxyError::UpstreamRateLimited(_) => {
                StatusCode::TOO_MANY_REQUESTS
            }
            ProxyError::BudgetExceeded
            | ProxyError::SpendCap(_)
            | ProxyError::BreakerTripped(..) => StatusCode::PAYMENT_REQUIRED,
            ProxyError::ModelNotAllowed => StatusCode::FORBIDDEN,
            ProxyError::CredentialUnavailable => StatusCode::SERVICE_UNAVAILABLE,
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
            ProxyError::Upstream(_) => "upstream request failed".to_owned(),
            // The status class alone names no host and echoes no body, and it is the one thing
            // the caller can act on: without it a rejected key reads as a broken router.
            ProxyError::Engine(d) if d == "upstream http 401" || d == "upstream http 403" => {
                "no rung could serve a valid response: the model provider rejected the \
                 credential. Check the API key this request was sent with."
                    .to_owned()
            }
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
            ProxyError::SpendCap(cap) => format!(
                "[budget] {} is reached, or this request's worst case (body size plus max_tokens) \
                 does not fit what it has left",
                cap.as_str()
            ),
            ProxyError::BreakerTripped(kind, limit) => format!(
                "Stop and report to the user. Do not retry: a circuit breaker stopped this \
                 request. [breaker] {} (limit {limit}): {}.",
                kind.as_str(),
                breaker_reason(*kind)
            ),
            ProxyError::ModelNotAllowed => "this key is not allowed to use this model".to_owned(),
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

#[derive(Serialize)]
struct ErrorBody<'a> {
    error: ErrorDetail<'a>,
}

#[derive(Serialize)]
struct ErrorDetail<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    message: &'a str,
}

impl IntoResponse for ProxyError {
    fn into_response(self) -> Response {
        let status = self.status();
        let kind = self.kind();
        // Log the full detail server-side for the variants whose detail must not reach the caller,
        // so operators keep the diagnostic while clients get an opaque message.
        if self.detail_is_internal() {
            tracing::warn!(kind, detail = %self, "request error");
        }
        let message = self.client_message();
        let body = ErrorBody {
            error: ErrorDetail {
                kind,
                message: &message,
            },
        };
        let mut response = (status, Json(body)).into_response();
        if let ProxyError::UpstreamRateLimited(Some(wait)) = self {
            // Whole seconds, rounded up: `retry-after` has no finer unit.
            let secs = wait.as_secs() + u64::from(wait.subsec_nanos() > 0);
            response
                .headers_mut()
                .insert(axum::http::header::RETRY_AFTER, secs.into());
        }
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
        let msg = ProxyError::Engine("upstream http 401".to_owned()).client_message();
        assert!(msg.contains("rejected the credential"), "{msg}");
        let other = ProxyError::Engine("upstream http 500".to_owned()).client_message();
        assert_eq!(other, "no rung could serve a valid response");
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

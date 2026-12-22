//! Opt-in OpenTelemetry trace export: finished receipts become spans, sent as OTLP/HTTP JSON.
//!
//! Hand-rolled on purpose (no `opentelemetry` SDK): the proxy exports one fixed span shape built
//! from a finished [`Trace`]. Configured by the standard `OTEL_*` environment variables only; with
//! no endpoint set nothing is built, spawned or computed.
//!
//! The serving path only builds the span values and `try_send`s them; a background task batches and
//! POSTs. A full queue drops (and counts) rather than blocks, and a failed batch is counted and
//! discarded, never retried. **No prompt, completion, tool argument, credential or raw session /
//! agent id is ever read into a span.** Span model and attributes: `docs/observability/opentelemetry.md`.

use std::time::Duration;

use axum::http::{HeaderMap, HeaderName, HeaderValue, header};
use firstpass_core::hashchain::sha256_hex;
use firstpass_core::{Attempt, BreakerAction, ServedFrom, Trace, Verdict};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio::time::Instant;

/// Version of the `firstpass.*` attribute schema (`firstpass.schema_version`).
pub const SCHEMA_VERSION: u64 = 1;

/// Spans per POST (soft: a request's spans are never split).
const MAX_BATCH: usize = 512;
/// Minimum gap between two export-failure log lines.
const LOG_EVERY: Duration = Duration::from_secs(60);

const KIND_SERVER: u8 = 2;
const KIND_CLIENT: u8 = 3;
const STATUS_ERROR: u8 = 2;

/// Exporter settings. [`std::fmt::Debug`] redacts headers and the endpoint, both of which can
/// carry collector credentials.
#[derive(Clone)]
pub struct OtelConfig {
    endpoint: reqwest::Url,
    headers: HeaderMap,
    resource: Vec<(String, String)>,
    /// Requests that may wait for the worker before new spans are dropped.
    pub queue_capacity: usize,
    /// Longest a span waits for its batch to fill.
    pub flush_interval: Duration,
    /// Deadline for one export POST.
    pub timeout: Duration,
}

impl std::fmt::Debug for OtelConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OtelConfig").finish_non_exhaustive()
    }
}

impl OtelConfig {
    /// Read the standard variables through `lookup`. `None` (export off) when no endpoint is set,
    /// or when the endpoint is not a valid `http(s)` URL (warned, without echoing it).
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let var = |k: &str| lookup(k).filter(|v| !v.trim().is_empty());
        let raw = var("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
            .map(|v| v.trim().to_owned())
            .or_else(|| {
                var("OTEL_EXPORTER_OTLP_ENDPOINT")
                    .map(|v| format!("{}/v1/traces", v.trim().trim_end_matches('/')))
            })?;
        let Some(endpoint) = reqwest::Url::parse(&raw)
            .ok()
            .filter(|u| matches!(u.scheme(), "http" | "https"))
        else {
            tracing::warn!("OTLP endpoint is not an http(s) URL; trace export is disabled");
            return None;
        };

        let mut headers = HeaderMap::new();
        for (name, value) in pairs(var("OTEL_EXPORTER_OTLP_HEADERS")) {
            match (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(&value),
            ) {
                (Ok(name), Ok(mut value)) => {
                    value.set_sensitive(true);
                    headers.insert(name, value);
                }
                _ => tracing::warn!("ignoring an invalid OTEL_EXPORTER_OTLP_HEADERS entry"),
            }
        }

        let mut resource: Vec<(String, String)> = pairs(var("OTEL_RESOURCE_ATTRIBUTES")).collect();
        let service = var("OTEL_SERVICE_NAME")
            .or_else(|| {
                resource
                    .iter()
                    .find(|(k, _)| k == "service.name")
                    .map(|(_, v)| v.clone())
            })
            .unwrap_or_else(|| "firstpass".to_owned());
        resource.retain(|(k, _)| k != "service.name");
        resource.insert(0, ("service.name".to_owned(), service));

        Some(Self {
            endpoint,
            headers,
            resource,
            queue_capacity: 1024,
            flush_interval: Duration::from_secs(1),
            timeout: Duration::from_secs(5),
        })
    }
}

/// `k=v,k2=v2` with percent-encoded values, as the OpenTelemetry environment spec defines.
/// Entries without `=` are skipped (and never echoed: one may be a bare secret).
fn pairs(raw: Option<String>) -> impl Iterator<Item = (String, String)> {
    raw.unwrap_or_default()
        .split(',')
        .filter_map(|e| e.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), percent_decode(v.trim())))
        .filter(|(k, _)| !k.is_empty())
        .collect::<Vec<_>>()
        .into_iter()
}

fn percent_decode(v: &str) -> String {
    let mut out = Vec::with_capacity(v.len());
    let mut rest = v.as_bytes();
    while let Some((&b, tail)) = rest.split_first() {
        let decoded = (b == b'%')
            .then(|| tail.get(..2))
            .flatten()
            .filter(|h| h.iter().all(u8::is_ascii_hexdigit))
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match decoded {
            Some(d) => {
                out.push(d);
                rest = &tail[2..];
            }
            None => {
                out.push(b);
                rest = tail;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A validated inbound W3C `traceparent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TraceParent {
    trace_id: [u8; 32],
    span_id: [u8; 16],
}

impl TraceParent {
    /// Version `00` only, lowercase hex, non-zero ids; anything else is ignored.
    pub(crate) fn parse(v: &str) -> Option<Self> {
        fn hex<const N: usize>(s: &str) -> Option<[u8; N]> {
            let b: [u8; N] = s.as_bytes().try_into().ok()?;
            b.iter()
                .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
                .then_some(b)
        }
        let mut parts = v.split('-');
        let (version, trace, span, flags) =
            (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
        if parts.next().is_some() || version != "00" {
            return None;
        }
        hex::<2>(flags)?;
        let trace_id = hex::<32>(trace)?;
        let span_id = hex::<16>(span)?;
        (trace_id != [b'0'; 32] && span_id != [b'0'; 16]).then_some(Self { trace_id, span_id })
    }

    /// The header of a request that carries exactly one valid `traceparent`.
    pub(crate) fn from_headers(headers: &HeaderMap) -> Option<Self> {
        let mut all = headers.get_all("traceparent").iter();
        let first = all.next()?;
        if all.next().is_some() {
            return None;
        }
        Self::parse(first.to_str().ok()?)
    }
}

/// Handle the serving path offers receipts to. Cheap to clone.
#[derive(Debug, Clone)]
pub struct Exporter {
    tx: mpsc::Sender<Vec<Value>>,
    salt: std::sync::Arc<str>,
}

/// The background sender; keep it alive for as long as spans should be exported.
#[derive(Debug)]
pub struct Worker {
    stop: oneshot::Sender<()>,
    task: JoinHandle<()>,
}

impl Worker {
    /// Flush what is queued and stop, giving up (and losing the rest) after `deadline`.
    pub async fn shutdown(mut self, deadline: Duration) {
        let _ = self.stop.send(());
        if tokio::time::timeout(deadline, &mut self.task)
            .await
            .is_err()
        {
            self.task.abort();
            tracing::warn!("OTLP flush did not finish in time; remaining spans are lost");
        }
    }
}

/// Build the exporter and spawn its sender on the current tokio runtime.
///
/// `salt` is mixed into the exported session-id hash.
///
/// # Errors
/// Returns the client build error.
pub fn start(config: OtelConfig, salt: &str) -> Result<(Exporter, Worker), reqwest::Error> {
    // The provider clients' configuration: connect timeout and, above all, no redirects.
    let http = crate::upstream::client_builder()
        .timeout(config.timeout)
        .build()?;
    let (tx, rx) = mpsc::channel(config.queue_capacity.max(1));
    let (stop, stopped) = oneshot::channel();
    let task = tokio::spawn(run(config, http, rx, stopped));
    let exporter = Exporter {
        tx,
        salt: salt.into(),
    };
    Ok((exporter, Worker { stop, task }))
}

async fn run(
    config: OtelConfig,
    http: reqwest::Client,
    mut rx: mpsc::Receiver<Vec<Value>>,
    mut stop: oneshot::Receiver<()>,
) {
    let mut logged = None;
    let mut stopping = false;
    while !stopping {
        let mut batch = tokio::select! {
            first = rx.recv() => match first {
                Some(spans) => spans,
                None => break,
            },
            _ = &mut stop => break,
        };
        let deadline = tokio::time::sleep(config.flush_interval);
        tokio::pin!(deadline);
        while batch.len() < MAX_BATCH {
            tokio::select! {
                more = rx.recv() => match more {
                    Some(spans) => batch.extend(spans),
                    None => break,
                },
                () = &mut deadline => break,
                _ = &mut stop => {
                    stopping = true;
                    break;
                }
            }
        }
        post(&config, &http, batch, &mut logged).await;
    }
    loop {
        let mut batch = Vec::new();
        while batch.len() < MAX_BATCH {
            let Ok(spans) = rx.try_recv() else { break };
            batch.extend(spans);
        }
        if batch.is_empty() {
            return;
        }
        post(&config, &http, batch, &mut logged).await;
    }
}

async fn post(
    config: &OtelConfig,
    http: &reqwest::Client,
    spans: Vec<Value>,
    logged: &mut Option<Instant>,
) {
    let body = envelope(&config.resource, spans).to_string();
    let sent = http
        .post(config.endpoint.clone())
        .headers(config.headers.clone())
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .send()
        .await;
    let failure = match sent {
        Ok(r) if r.status().is_success() => return,
        Ok(r) => format!("collector returned {}", r.status()),
        // The URL may carry credentials.
        Err(e) => e.without_url().to_string(),
    };
    metrics::counter!("firstpass_otel_export_failures_total").increment(1);
    if logged.is_none_or(|at| at.elapsed() >= LOG_EVERY) {
        *logged = Some(Instant::now());
        tracing::debug!(%failure, "OTLP export failed; batch discarded");
    }
}

/// `ExportTraceServiceRequest` in the OTLP JSON encoding.
fn envelope(resource: &[(String, String)], spans: Vec<Value>) -> Value {
    let resource: Vec<Value> = resource.iter().map(|(k, v)| text(k, v)).collect();
    json!({
        "resourceSpans": [{
            "resource": { "attributes": resource },
            "scopeSpans": [{
                "scope": { "name": "firstpass", "version": env!("CARGO_PKG_VERSION") },
                "spans": spans,
            }],
        }],
    })
}

impl Exporter {
    /// Queue the spans of one finished receipt. Never blocks.
    ///
    /// `reason` is the `x-firstpass-reason` token the request was answered with, if any.
    pub(crate) fn export(
        &self,
        trace: &Trace,
        parent: Option<TraceParent>,
        reason: Option<&str>,
        route_ix: Option<usize>,
    ) {
        let spans = spans(trace, parent, reason, route_ix, &self.salt);
        let n = spans.len() as u64;
        if self.tx.try_send(spans).is_err() {
            metrics::counter!("firstpass_otel_spans_dropped_total").increment(n);
        }
    }
}

fn text(key: &str, v: &str) -> Value {
    json!({ "key": key, "value": { "stringValue": v } })
}

fn int(key: &str, v: u64) -> Value {
    json!({ "key": key, "value": { "intValue": v.to_string() } })
}

fn double(key: &str, v: f64) -> Value {
    json!({ "key": key, "value": { "doubleValue": v } })
}

fn boolean(key: &str, v: bool) -> Value {
    json!({ "key": key, "value": { "boolValue": v } })
}

/// The wire token of a unit enum variant.
fn token(v: impl Serialize) -> Option<String> {
    serde_json::to_value(v).ok()?.as_str().map(str::to_owned)
}

/// A model id, only if it looks like one: in observe mode the string is whatever the client sent.
fn model_id(m: &str) -> &str {
    if crate::note::safe(m) { m } else { "unknown" }
}

/// Set when the rung produced no gradable output (the router's abstain attempt, whose single
/// gate result is named after the provider).
fn error_type(a: &Attempt) -> Option<&str> {
    match a.gates.as_slice() {
        [g] if a.verdict == Verdict::Abstain && g.gate_id == a.provider => g.reason.as_deref(),
        _ => None,
    }
}

fn gate_attributes(out: &mut Vec<Value>, a: &Attempt) {
    if error_type(a).is_some() {
        return;
    }
    if let Some(v) = token(a.verdict) {
        out.push(text("firstpass.gate.verdict", &v));
    }
    if !a.gates.is_empty() {
        let ids: Vec<&str> = a.gates.iter().map(|g| g.gate_id.as_str()).collect();
        out.push(text("firstpass.gate.ids", &ids.join(",")));
    }
}

/// The GenAI `gen_ai.provider.name` value for a ladder provider id.
fn provider_name(provider: &str) -> &str {
    match provider {
        "google" | "gemini" => "gcp.gemini",
        "vertex" => "gcp.vertex_ai",
        "bedrock" => "aws.bedrock",
        "mistral" => "mistral_ai",
        "xai" => "x_ai",
        other => other,
    }
}

fn nanos(n: i128) -> String {
    n.max(0).to_string()
}

fn attempt_ms(a: &Attempt) -> u64 {
    a.gates
        .iter()
        .fold(a.latency_ms, |ms, g| ms.saturating_add(g.ms))
}

/// The root span and one child per upstream attempt.
///
/// Times are reconstructed: the receipt is stamped when the request finishes and carries only
/// durations, so attempts are laid end to end and clamped to the root (rungs that ran
/// concurrently under speculation are shown sequentially).
fn spans(
    trace: &Trace,
    parent: Option<TraceParent>,
    reason: Option<&str>,
    route_ix: Option<usize>,
    salt: &str,
) -> Vec<Value> {
    let id = trace.trace_id.to_string();
    let hex = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let trace_id = parent.map_or_else(|| trace.trace_id.simple().to_string(), |p| hex(&p.trace_id));
    let span_id = |n: usize| sha256_hex(format!("{id}/{n}").as_bytes())[..16].to_owned();

    let attempts_ms = trace
        .attempts
        .iter()
        .fold(0_u64, |ms, a| ms.saturating_add(attempt_ms(a)));
    let total_ms = trace.final_.total_latency_ms.max(attempts_ms);
    let end = trace.ts.as_nanosecond();
    let start = end - i128::from(total_ms) * 1_000_000;

    let f = &trace.final_;
    let features = &trace.request.features;
    let served = f
        .served_rung
        .and_then(|r| trace.attempts.iter().find(|a| a.rung == r));
    let route = trace
        .route_ix
        .map(u64::from)
        .or_else(|| route_ix.map(|r| r as u64));
    let reason = reason.or_else(|| match (f.breaker, f.budget_stop) {
        (Some(b), _) if b.action == BreakerAction::Refuse => Some("breaker"),
        (_, Some(_)) => Some("budget_stop"),
        _ => None,
    });

    let mut attrs = vec![
        int("firstpass.schema_version", SCHEMA_VERSION),
        text("firstpass.receipt_id", &id),
        text("firstpass.tenant", &trace.tenant_id),
        boolean("firstpass.served", f.served_from != ServedFrom::Error),
        double("firstpass.cost_usd", f.total_cost_usd),
        int(
            "firstpass.cache.read_tokens",
            trace.attempts.iter().map(|a| a.cache_read_tokens).sum(),
        ),
        int(
            "firstpass.cache.write_tokens",
            trace.attempts.iter().map(|a| a.cache_write_tokens).sum(),
        ),
    ];
    if let Some(r) = route {
        attrs.push(int("firstpass.route", r));
    }
    if let Some(r) = f.served_rung {
        attrs.push(int("firstpass.rung", u64::from(r)));
    }
    if let Some(a) = served {
        gate_attributes(&mut attrs, a);
    }
    if let Some(r) = reason {
        attrs.push(text("firstpass.reason", r));
    }
    if !features.request_class.is_unknown()
        && let Some(c) = token(features.request_class)
    {
        attrs.push(text("firstpass.request_class", &c));
    }
    if let Some(t) = features.agent_type.and_then(token) {
        attrs.push(text("firstpass.agent_type", &t));
    }
    // A request without a session carries its own receipt id there.
    if trace.session_id != id {
        let hash = sha256_hex(format!("{salt}{}", trace.session_id).as_bytes());
        attrs.push(text("firstpass.session_id_hash", &hash[..32]));
    }
    if let Some(cap) = f.budget_stop {
        attrs.push(text("firstpass.budget_stop", cap.as_str()));
    }
    if let Some(b) = f.breaker {
        attrs.push(text("firstpass.breaker", b.name.as_str()));
    }
    if let Some(u) = &trace.ungated_reason {
        attrs.push(text("firstpass.ungated_reason", u));
    }

    let failed = f.served_from == ServedFrom::Error;
    if failed {
        let why = trace.attempts.last().and_then(error_type);
        attrs.push(text("error.type", why.or(reason).unwrap_or("_OTHER")));
    }

    let span = |span_id: String,
                parent_id: Option<String>,
                name: String,
                kind: u8,
                from: i128,
                to: i128,
                attrs: Vec<Value>,
                failed: bool| {
        let mut s = json!({
            "traceId": trace_id,
            "spanId": span_id,
            "name": name,
            "kind": kind,
            "startTimeUnixNano": nanos(from),
            "endTimeUnixNano": nanos(to),
            "attributes": attrs,
            "status": { "code": if failed { STATUS_ERROR } else { 0 } },
        });
        if let Some(p) = parent_id {
            s["parentSpanId"] = Value::String(p);
        }
        s
    };

    let root = span_id(0);
    let mut out = vec![span(
        root.clone(),
        parent.map(|p| hex(&p.span_id)),
        "firstpass.route".to_owned(),
        KIND_SERVER,
        start,
        end,
        attrs,
        failed,
    )];

    let mut at = start;
    for (n, a) in trace.attempts.iter().enumerate() {
        let (base, _, _) = firstpass_core::cost::split_rung(&a.model);
        let model = model_id(base.split_once('/').map_or(base, |(_, m)| m));
        let provider = provider_name(&a.provider);
        let operation = if provider.starts_with("gcp.") {
            "generate_content"
        } else {
            "chat"
        };
        let mut attrs = vec![
            int("firstpass.schema_version", SCHEMA_VERSION),
            text("gen_ai.operation.name", operation),
            text("gen_ai.provider.name", provider),
            text("gen_ai.request.model", model),
            // Semantic conventions count cached prompt tokens as input tokens.
            int("gen_ai.usage.input_tokens", a.billable_input()),
            int("gen_ai.usage.output_tokens", a.out_tokens),
            int("firstpass.rung", u64::from(a.rung)),
            boolean("firstpass.served", f.served_rung == Some(a.rung)),
            double("firstpass.cost_usd", a.cost_usd),
            int("firstpass.cache.read_tokens", a.cache_read_tokens),
            int("firstpass.cache.write_tokens", a.cache_write_tokens),
        ];
        if let Some(m) = &a.reported_model {
            attrs.push(text("gen_ai.response.model", model_id(m)));
        }
        gate_attributes(&mut attrs, a);
        let error = error_type(a);
        if let Some(e) = error {
            attrs.push(text("error.type", e));
        }
        let to = (at + i128::from(attempt_ms(a)) * 1_000_000).min(end);
        out.push(span(
            span_id(n + 1),
            Some(root.clone()),
            // In observe mode the model is the client's string: keep it out of the span name, so
            // a client cannot mint unbounded span names in the operator's tracing backend.
            if trace.mode == firstpass_core::Mode::Enforce {
                format!("{operation} {model}")
            } else {
                operation.to_owned()
            },
            KIND_CLIENT,
            at,
            to,
            attrs,
            error.is_some(),
        ));
        at = to;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARENT: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    const ID: &str = "0190b3c4-1111-7222-8333-444455556666";

    /// Two rungs: a provider error, then a served pass with cached tokens.
    fn receipt() -> Trace {
        let mut features = serde_json::to_value(firstpass_core::Features::new(
            firstpass_core::TaskKind::Other,
        ))
        .unwrap();
        features["request_class"] = json!("subagent");
        features["agent_type"] = json!("general-purpose");
        serde_json::from_value(json!({
            "trace_id": ID,
            "prev_hash": "0",
            "tenant_id": "acme",
            "session_id": "raw-session-id",
            "ts": "2026-01-02T03:04:05Z",
            "mode": "enforce",
            "policy": { "id": "static@v0" },
            "request": { "api": "anthropic.messages", "prompt_hash": "ph", "features": features },
            "attempts": [
                {
                    "rung": 0, "model": "groq/llama", "provider": "groq",
                    "in_tokens": 0, "out_tokens": 0, "cost_usd": 0.0, "latency_ms": 100,
                    "gates": [{ "gate_id": "groq", "verdict": "abstain", "cost_usd": 0.0,
                                "ms": 0, "reason": "provider_error" }],
                    "verdict": "abstain"
                },
                {
                    "rung": 1, "model": "anthropic/claude-sonnet-5@low", "provider": "anthropic",
                    "in_tokens": 10, "cache_write_tokens": 3, "cache_read_tokens": 7,
                    "out_tokens": 5, "cost_usd": 0.25, "latency_ms": 200,
                    "reported_model": "claude-sonnet-5-20260101",
                    "gates": [{ "gate_id": "non-empty", "verdict": "pass", "cost_usd": 0.0,
                                "ms": 2 }],
                    "verdict": "pass"
                }
            ],
            "final": {
                "served_rung": 1, "served_from": "attempt", "total_cost_usd": 0.25,
                "gate_cost_usd": 0.0, "total_latency_ms": 300, "escalations": 1,
                "counterfactual_baseline_usd": 0.5, "savings_usd": 0.25
            }
        }))
        .unwrap()
    }

    fn s(k: &str, v: &str) -> Value {
        json!({"key": k, "value": {"stringValue": v}})
    }
    fn i(k: &str, v: &str) -> Value {
        json!({"key": k, "value": {"intValue": v}})
    }
    fn d(k: &str, v: f64) -> Value {
        json!({"key": k, "value": {"doubleValue": v}})
    }
    fn b(k: &str, v: bool) -> Value {
        json!({"key": k, "value": {"boolValue": v}})
    }

    #[test]
    fn export_body_has_the_exact_otlp_json_shape() {
        let got = envelope(
            &[("service.name".to_owned(), "fp".to_owned())],
            spans(&receipt(), None, Some("first_pass"), Some(2), "salt"),
        );
        // 2026-01-02T03:04:05Z = 1767323045 s; 302 ms of attempts and gates end there.
        let trace_id = "0190b3c4111172228333444455556666";
        let span_id = |n: u8| sha256_hex(format!("{ID}/{n}").as_bytes())[..16].to_owned();
        let session = sha256_hex(b"saltraw-session-id")[..32].to_owned();
        let want = json!({"resourceSpans": [{
            "resource": {"attributes": [s("service.name", "fp")]},
            "scopeSpans": [{
                "scope": {"name": "firstpass", "version": env!("CARGO_PKG_VERSION")},
                "spans": [
                    {
                        "traceId": trace_id, "spanId": span_id(0),
                        "name": "firstpass.route", "kind": 2,
                        "startTimeUnixNano": "1767323044698000000",
                        "endTimeUnixNano": "1767323045000000000",
                        "status": {"code": 0},
                        "attributes": [
                            i("firstpass.schema_version", "1"),
                            s("firstpass.receipt_id", ID),
                            s("firstpass.tenant", "acme"),
                            b("firstpass.served", true),
                            d("firstpass.cost_usd", 0.25),
                            i("firstpass.cache.read_tokens", "7"),
                            i("firstpass.cache.write_tokens", "3"),
                            i("firstpass.route", "2"),
                            i("firstpass.rung", "1"),
                            s("firstpass.gate.verdict", "pass"),
                            s("firstpass.gate.ids", "non-empty"),
                            s("firstpass.reason", "first_pass"),
                            s("firstpass.request_class", "subagent"),
                            s("firstpass.agent_type", "general-purpose"),
                            s("firstpass.session_id_hash", &session),
                        ]
                    },
                    {
                        "traceId": trace_id, "spanId": span_id(1), "parentSpanId": span_id(0),
                        "name": "chat llama", "kind": 3,
                        "startTimeUnixNano": "1767323044698000000",
                        "endTimeUnixNano": "1767323044798000000",
                        "status": {"code": 2},
                        "attributes": [
                            i("firstpass.schema_version", "1"),
                            s("gen_ai.operation.name", "chat"),
                            s("gen_ai.provider.name", "groq"),
                            s("gen_ai.request.model", "llama"),
                            i("gen_ai.usage.input_tokens", "0"),
                            i("gen_ai.usage.output_tokens", "0"),
                            i("firstpass.rung", "0"),
                            b("firstpass.served", false),
                            d("firstpass.cost_usd", 0.0),
                            i("firstpass.cache.read_tokens", "0"),
                            i("firstpass.cache.write_tokens", "0"),
                            s("error.type", "provider_error"),
                        ]
                    },
                    {
                        "traceId": trace_id, "spanId": span_id(2), "parentSpanId": span_id(0),
                        "name": "chat claude-sonnet-5", "kind": 3,
                        "startTimeUnixNano": "1767323044798000000",
                        "endTimeUnixNano": "1767323045000000000",
                        "status": {"code": 0},
                        "attributes": [
                            i("firstpass.schema_version", "1"),
                            s("gen_ai.operation.name", "chat"),
                            s("gen_ai.provider.name", "anthropic"),
                            s("gen_ai.request.model", "claude-sonnet-5"),
                            i("gen_ai.usage.input_tokens", "20"),
                            i("gen_ai.usage.output_tokens", "5"),
                            i("firstpass.rung", "1"),
                            b("firstpass.served", true),
                            d("firstpass.cost_usd", 0.25),
                            i("firstpass.cache.read_tokens", "7"),
                            i("firstpass.cache.write_tokens", "3"),
                            s("gen_ai.response.model", "claude-sonnet-5-20260101"),
                            s("firstpass.gate.verdict", "pass"),
                            s("firstpass.gate.ids", "non-empty"),
                        ]
                    }
                ]
            }]
        }]});
        assert_eq!(got, want);
        for span in got["resourceSpans"][0]["scopeSpans"][0]["spans"]
            .as_array()
            .unwrap()
        {
            assert_eq!(span["traceId"].as_str().unwrap().len(), 32);
            assert_eq!(span["spanId"].as_str().unwrap().len(), 16);
        }
        assert!(!got.to_string().contains("raw-session-id"));
    }

    #[test]
    fn a_traceparent_is_continued() {
        let parent = TraceParent::parse(PARENT).unwrap();
        let out = spans(&receipt(), Some(parent), None, None, "");
        assert_eq!(out[0]["parentSpanId"], "00f067aa0ba902b7");
        for span in &out {
            assert_eq!(span["traceId"], "4bf92f3577b34da6a3ce929d0e0e4736");
        }
        assert_eq!(out[1]["parentSpanId"], out[0]["spanId"]);
    }

    #[test]
    fn malformed_traceparents_are_ignored() {
        let t = "4bf92f3577b34da6a3ce929d0e0e4736";
        let s = "00f067aa0ba902b7";
        for bad in [
            String::new(),
            "garbage".to_owned(),
            format!("01-{t}-{s}-01"),
            format!("ff-{t}-{s}-01"),
            format!("00-{t}-{s}"),
            format!("00-{t}-{s}-01-extra"),
            format!("00-{t}-{s}-1"),
            format!("00-{t}-{s}-zz"),
            format!("00-{}-{s}-01", &t[1..]),
            format!("00-{t}-{}-01", &s[1..]),
            format!("00-{}-{s}-01", t.to_uppercase()),
            format!("00-{}-{s}-01", "g".repeat(32)),
            format!("00-{}-{s}-01", "0".repeat(32)),
            format!("00-{t}-{}-01", "0".repeat(16)),
        ] {
            assert_eq!(TraceParent::parse(&bad), None, "{bad:?}");
        }
        assert!(TraceParent::parse(PARENT).is_some());

        let mut headers = HeaderMap::new();
        headers.append("traceparent", HeaderValue::from_static(PARENT));
        assert!(TraceParent::from_headers(&headers).is_some());
        headers.append("traceparent", HeaderValue::from_static(PARENT));
        assert_eq!(TraceParent::from_headers(&headers), None, "ambiguous");
    }

    #[test]
    fn a_receipt_without_session_or_attempts_is_one_error_span() {
        let mut t = receipt();
        t.session_id = ID.to_owned();
        t.attempts.clear();
        t.final_.served_from = ServedFrom::Error;
        t.final_.served_rung = None;
        t.final_.budget_stop = Some(firstpass_core::BudgetCap::PerDayUsd);
        let out = spans(&t, None, None, None, "");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["status"]["code"], 2);
        let attrs = out[0]["attributes"].as_array().unwrap();
        assert!(attrs.contains(&s("firstpass.budget_stop", "per_day_usd")));
        assert!(attrs.contains(&s("firstpass.reason", "budget_stop")));
        assert!(attrs.contains(&s("error.type", "budget_stop")));
        assert!(!out[0].to_string().contains("session_id_hash"));
    }

    #[test]
    fn a_client_supplied_model_that_is_not_an_id_is_not_exported() {
        let mut t = receipt();
        t.attempts[1].model = "anthropic/please summarise SECRET".to_owned();
        t.attempts[1].reported_model = Some("echo: SECRET".to_owned());
        let out = json!(spans(&t, None, None, None, "")).to_string();
        assert!(!out.contains("SECRET"), "{out}");
    }

    #[test]
    fn observe_mode_span_names_do_not_carry_the_client_model() {
        let mut t = receipt();
        t.mode = firstpass_core::Mode::Observe;
        let out = spans(&t, None, None, None, "");
        let names: Vec<_> = out.iter().map(|s| s["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["firstpass.route", "chat", "chat"]);
        assert_eq!(out[1]["attributes"][3]["value"]["stringValue"], "llama");
    }

    fn lookup<'a>(vars: &'a [(&str, &str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            vars.iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| (*v).to_owned())
        }
    }

    fn counter(name: &str) -> u64 {
        crate::metrics::install()
            .unwrap()
            .render()
            .lines()
            .find_map(|l| l.strip_prefix(name)?.trim().parse().ok())
            .unwrap_or(0)
    }

    /// A collector that accepts connections and never answers.
    fn hung() -> (std::net::TcpListener, OtelConfig) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let vars = [("OTEL_EXPORTER_OTLP_ENDPOINT", url.as_str())];
        let config = OtelConfig::from_lookup(lookup(&vars)).unwrap();
        (listener, config)
    }

    #[tokio::test]
    async fn a_full_queue_drops_and_counts_without_blocking() {
        const DROPPED: &str = "firstpass_otel_spans_dropped_total";
        let before = counter(DROPPED);
        let (_listener, mut config) = hung();
        config.queue_capacity = 1;
        let (exporter, _worker) = start(config, "").unwrap();
        // No await: the worker cannot run, so only the first receipt fits.
        exporter.export(&receipt(), None, None, None);
        assert_eq!(counter(DROPPED), before);
        exporter.export(&receipt(), None, None, None);
        assert_eq!(counter(DROPPED), before + 3, "counted per span");
    }

    #[tokio::test(start_paused = true)]
    async fn a_hung_export_times_out_and_is_counted() {
        const FAILED: &str = "firstpass_otel_export_failures_total";
        let before = counter(FAILED);
        let (_listener, config) = hung();
        let (exporter, _worker) = start(config, "").unwrap();
        exporter.export(&receipt(), None, None, None);
        tokio::time::sleep(Duration::from_secs(10)).await;
        assert!(counter(FAILED) > before);
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_gives_up_at_its_deadline() {
        let (_listener, mut config) = hung();
        config.timeout = Duration::from_secs(3600);
        let (exporter, worker) = start(config, "").unwrap();
        exporter.export(&receipt(), None, None, None);
        let began = Instant::now();
        worker.shutdown(Duration::from_secs(3)).await;
        assert!(began.elapsed() < Duration::from_secs(4));
    }

    #[test]
    fn configuration_follows_the_standard_variables() {
        assert!(OtelConfig::from_lookup(lookup(&[])).is_none());
        assert!(
            OtelConfig::from_lookup(lookup(&[("OTEL_EXPORTER_OTLP_ENDPOINT", "  ")])).is_none()
        );
        for bad in [
            "grpc://c:4317",
            "file:///tmp/x",
            "collector:4318",
            "not a url",
        ] {
            let vars = [("OTEL_EXPORTER_OTLP_ENDPOINT", bad)];
            assert!(OtelConfig::from_lookup(lookup(&vars)).is_none(), "{bad}");
        }

        let c = OtelConfig::from_lookup(lookup(&[("OTEL_EXPORTER_OTLP_ENDPOINT", "http://c/")]))
            .unwrap();
        assert_eq!(c.endpoint.as_str(), "http://c/v1/traces");
        assert_eq!(
            c.resource,
            [("service.name".to_owned(), "firstpass".to_owned())]
        );

        let c = OtelConfig::from_lookup(lookup(&[
            ("OTEL_EXPORTER_OTLP_ENDPOINT", "http://ignored"),
            ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://c/custom"),
            (
                "OTEL_EXPORTER_OTLP_HEADERS",
                "Authorization=Bearer%20tok, x-team = a ,bare",
            ),
            (
                "OTEL_RESOURCE_ATTRIBUTES",
                "service.name=ignored,env=prod%2Ceu",
            ),
            ("OTEL_SERVICE_NAME", "router"),
        ]))
        .unwrap();
        assert_eq!(c.endpoint.as_str(), "https://c/custom");
        assert_eq!(c.headers["authorization"], "Bearer tok");
        assert_eq!(c.headers["x-team"], "a");
        assert_eq!(c.headers.len(), 2);
        assert_eq!(
            c.resource,
            [
                ("service.name".to_owned(), "router".to_owned()),
                ("env".to_owned(), "prod,eu".to_owned()),
            ]
        );
        assert!(!format!("{c:?}").contains("tok"));
        assert_eq!(percent_decode("100%,%zz%+1"), "100%,%zz%+1");

        let c = OtelConfig::from_lookup(lookup(&[
            ("OTEL_EXPORTER_OTLP_ENDPOINT", "http://c"),
            ("OTEL_RESOURCE_ATTRIBUTES", "service.name=from-attrs"),
        ]))
        .unwrap();
        assert_eq!(c.resource[0].1, "from-attrs");
    }
}

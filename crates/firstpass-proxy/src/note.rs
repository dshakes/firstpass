//! Per-request routing disclosure ("no silent routing"): what served, why, and whether it was
//! gated, stamped on the response as `x-firstpass-*` headers, plus the `x-firstpass-model` pin.
//!
//! The note is request-scoped (a tokio task-local set by [`disclose`]) so the serving path records
//! facts where it learns them without threading another argument through every pipeline function.
//! Every setter is a no-op outside a request scope. A spawned task must be wrapped in [`carry`].

use std::future::Future;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use firstpass_core::{Dialect, Route};

/// Request header that pins a request to one rung of the matched route's ladder.
pub(crate) const PIN_HEADER: &str = "x-firstpass-model";

/// What the enforce pipeline served.
#[derive(Debug, Clone)]
pub(crate) struct Served {
    pub model: Option<String>,
    pub rung: Option<u32>,
    pub reason: &'static str,
    pub gated: bool,
    /// `x-firstpass-losses` for the served answer, if translation lost anything.
    pub losses: Option<String>,
}

/// The facts gathered about one request. Each is set at most once.
#[derive(Debug, Default)]
pub(crate) struct Note {
    route_ix: OnceLock<usize>,
    pin: OnceLock<u32>,
    ungated: OnceLock<&'static str>,
    /// Set when the request was relayed un-gated; holds `provider/model` as requested.
    passthrough: OnceLock<String>,
    /// Set when the enforce pipeline takes the request, before it has an outcome (streaming).
    engaged: OnceLock<bool>,
    served: OnceLock<Served>,
    /// Set when the answer may be window-streamed (`stream = "window"`).
    windowed: OnceLock<()>,
    /// A `[breaker]` in warn mode tripped: stamped on this request's receipt.
    breaker: OnceLock<firstpass_core::BreakerTrip>,
    /// What inbound translation lost, for every rung sent the translated form.
    inbound_losses: std::sync::Mutex<Vec<firstpass_core::LossEntry>>,
    /// Rungs skipped, or called and refused, before the request was relayed un-gated.
    passed_over: std::sync::Mutex<Vec<firstpass_core::SkippedRung>>,
    /// The config this request is served with, for `x-firstpass-model-sunset`.
    config: Option<Arc<crate::ProxyConfig>>,
    /// Header signals, so observe traces carry what enforce traces carry.
    wire: crate::wire::WireSignals,
    /// Set only when trace export is on: where to send this request's spans, and its parent.
    otel: Option<(crate::otel::Exporter, Option<crate::otel::TraceParent>)>,
    /// When the request reached the proxy.
    started: Option<Instant>,
    /// Whether its client is still connected.
    client: Option<Arc<crate::detach::Client>>,
}

impl Note {
    /// The client stopped reading a response that was still being made.
    pub(crate) fn client_left(&self) {
        if let Some(client) = &self.client {
            client.leave();
        }
    }
}

tokio::task_local! {
    static NOTE: Arc<Note>;
}

/// Middleware: open a note for the request and stamp what it learned on the response.
pub(crate) async fn disclose(
    State(config): State<Arc<crate::ProxyConfig>>,
    request: Request,
    next: Next,
) -> Response {
    let otel = request
        .extensions()
        .get::<crate::otel::Exporter>()
        .map(|e| {
            let parent = crate::otel::TraceParent::from_headers(request.headers());
            (e.clone(), parent)
        });
    let note = Arc::new(Note {
        wire: crate::wire::WireSignals::from_headers(request.headers()),
        otel,
        started: Some(Instant::now()),
        client: request.extensions().get().cloned(),
        config: Some(config),
        ..Note::default()
    });
    let mut response = NOTE.scope(note.clone(), next.run(request)).await;
    let success = response.status().is_success();
    note.stamp(response.headers_mut(), success);
    response
}

/// Carry the current note into a future that is about to be spawned.
pub(crate) fn carry<F: Future>(f: F) -> impl Future<Output = F::Output> {
    let note = current().unwrap_or_default();
    NOTE.scope(note, f)
}

pub(crate) fn current() -> Option<Arc<Note>> {
    NOTE.try_with(Arc::clone).ok()
}

/// Run `f` under a note captured earlier, for a callback that fires outside its request's scope.
pub(crate) fn within<T>(note: Option<Arc<Note>>, f: impl FnOnce() -> T) -> T {
    match note {
        Some(note) => NOTE.sync_scope(note, f),
        None => f(),
    }
}

/// Offer a finished receipt to the trace exporter, if one is on.
pub(crate) fn export_span(trace: &firstpass_core::Trace) {
    with(|n| {
        if let Some((exporter, parent)) = &n.otel {
            let passthrough = || n.passthrough.get().map(|_| "passthrough");
            let reason = n.served.get().map(|s| s.reason).or_else(passthrough);
            exporter.export(trace, *parent, reason, n.route_ix.get().copied());
        }
    });
}

fn with(f: impl FnOnce(&Note)) {
    let _ = NOTE.try_with(|n| f(n));
}

pub(crate) fn route(ix: usize) {
    with(|n| {
        let _ = n.route_ix.set(ix);
    });
}

pub(crate) fn ungated(reason: &'static str) {
    with(|n| {
        let _ = n.ungated.set(reason);
    });
}

pub(crate) fn ungated_reason() -> Option<String> {
    NOTE.try_with(|n| n.ungated.get().map(|r| (*r).to_owned()))
        .ok()
        .flatten()
}

pub(crate) fn breaker_warned(trip: firstpass_core::BreakerTrip) {
    with(|n| {
        let _ = n.breaker.set(trip);
    });
}

pub(crate) fn breaker() -> Option<firstpass_core::BreakerTrip> {
    NOTE.try_with(|n| n.breaker.get().copied()).ok().flatten()
}

/// Milliseconds since this request reached the proxy; `None` outside a request scope.
pub(crate) fn elapsed_ms() -> Option<u64> {
    let started = NOTE.try_with(|n| n.started).ok().flatten()?;
    Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX))
}

/// Whether the client hung up before its response was complete.
pub(crate) fn client_gone() -> bool {
    client().is_some_and(|c| c.is_gone())
}

/// The client this request is for; `None` for work no client waits on.
pub(crate) fn client() -> Option<Arc<crate::detach::Client>> {
    NOTE.try_with(|n| n.client.clone()).ok().flatten()
}

pub(crate) fn wire() -> crate::wire::WireSignals {
    NOTE.try_with(|n| n.wire.clone()).unwrap_or_default()
}

pub(crate) fn passthrough(provider: &str, model: Option<&str>) {
    with(|n| {
        let model = model.map_or_else(String::new, |m| {
            let prefix = format!("{provider}/");
            format!("{prefix}{}", m.strip_prefix(&prefix).unwrap_or(m))
        });
        let _ = n.passthrough.set(model);
    });
}

pub(crate) fn engaged(route_has_gates: bool) {
    with(|n| {
        let _ = n.engaged.set(route_has_gates);
    });
}

pub(crate) fn windowed() {
    with(|n| {
        let _ = n.windowed.set(());
    });
}

pub(crate) fn served(served: Served) {
    with(|n| {
        let _ = n.served.set(served);
    });
}

pub(crate) fn add_inbound_losses(losses: Vec<firstpass_core::LossEntry>) {
    with(|n| {
        if let Ok(mut l) = n.inbound_losses.lock() {
            crate::loss::merge(&mut l, losses);
        }
    });
}

pub(crate) fn inbound_losses() -> Vec<firstpass_core::LossEntry> {
    NOTE.try_with(|n| {
        n.inbound_losses
            .lock()
            .map(|l| l.clone())
            .unwrap_or_default()
    })
    .unwrap_or_default()
}

/// Record, for the receipt of a relay, the rungs of the ladder that ran before it.
pub(crate) fn passed_over(rungs: impl Iterator<Item = firstpass_core::SkippedRung>) {
    with(|n| {
        if let Ok(mut p) = n.passed_over.lock() {
            *p = rungs.collect();
            p.sort_by_key(|s| s.rung);
        }
    });
}

pub(crate) fn take_passed_over() -> Vec<firstpass_core::SkippedRung> {
    NOTE.try_with(|n| {
        n.passed_over
            .lock()
            .map(|mut p| std::mem::take(&mut *p))
            .unwrap_or_default()
    })
    .unwrap_or_default()
}

/// The pinned rung index (into the matched route's configured ladder), if this request is pinned.
pub(crate) fn pin() -> Option<u32> {
    NOTE.try_with(|n| n.pin.get().copied()).ok().flatten()
}

/// Apply `x-firstpass-model` to an enforcing request: the returned route's ladder holds only the
/// pinned rung (no challenger). Without the header the route is returned unchanged.
///
/// Security boundary: only an exact rung of the matched route's own ladder is accepted, so the
/// header never reaches a model the route could not. Everything else is a 400 (fail closed).
#[allow(clippy::result_large_err)] // the error is the ready-to-send 400
pub(crate) fn apply_pin(
    headers: &HeaderMap,
    mut route: Route,
    dialect: Dialect,
    has_latency: bool,
) -> Result<Route, Response> {
    let Some(value) = headers.get(PIN_HEADER) else {
        return Ok(route);
    };
    let found = value
        .to_str()
        .ok()
        .and_then(|v| route.ladder.iter().position(|rung| rung == v.trim()));
    let Some(ix) = found else {
        return Err(reject_pin(
            dialect,
            "x-firstpass-model is not a rung of the ladder for this request's route",
        ));
    };
    let rung = route.ladder.swap_remove(ix);
    // The ladder walk skips an `@batch` rung without the latency header, which would run a
    // different model than the one pinned.
    if firstpass_core::cost::split_rung(&rung).2 && !has_latency {
        return Err(reject_pin(
            dialect,
            "x-firstpass-model names an @batch rung, which requires x-firstpass-latency",
        ));
    }
    with(|n| {
        let _ = n.pin.set(u32::try_from(ix).unwrap_or(u32::MAX));
    });
    route.ladder = vec![rung];
    route.challenger.clear();
    Ok(route)
}

/// A 400 in the inbound dialect's own error shape.
pub(crate) fn reject_pin(dialect: Dialect, message: &str) -> Response {
    let body = match dialect {
        Dialect::Anthropic => serde_json::json!({
            "type": "error",
            "error": { "type": "invalid_request_error", "message": message }
        }),
        Dialect::Openai => serde_json::json!({
            "error": { "type": "invalid_request_error", "message": message }
        }),
        Dialect::Gemini => serde_json::json!({
            "error": { "code": 400, "status": "INVALID_ARGUMENT", "message": message }
        }),
    };
    (StatusCode::BAD_REQUEST, Json(body)).into_response()
}

/// Model ids only: anything else (spaces, control characters, very long values) is omitted, so a
/// client-supplied `model` field can never inject a header or an SSE line.
pub(crate) fn safe(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 200
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._:/@-".contains(&b))
}

impl Note {
    /// The `(name, value)` pairs known so far.
    fn fields(&self, success: bool) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        let (gated, reason, model, rung) = if let Some(s) = self.served.get() {
            (Some(s.gated), Some(s.reason), s.model.clone(), s.rung)
        } else if let Some(m) = self.passthrough.get() {
            (Some(false), Some("passthrough"), Some(m.clone()), None)
        } else {
            // In flight (streaming), or rejected before anything was proxied.
            let engaged = self.engaged.get().copied().filter(|_| success);
            (engaged, None, None, None)
        };
        if let Some(g) = gated {
            out.push(("x-firstpass-gated", g.to_string()));
            if !g {
                let why = self.ungated.get().copied();
                // Gate-less routes have no passthrough reason; the pipeline found no verdict.
                let why = why.or_else(|| (self.passthrough.get().is_none()).then_some(NO_GATE_RAN));
                if let Some(why) = why {
                    out.push(("x-firstpass-ungated-reason", why.to_owned()));
                }
            }
        }
        if let Some(m) = model.filter(|m| safe(m)) {
            let routing = self.config.as_ref().and_then(|c| c.routing.as_ref());
            if let Some(date) = routing.and_then(|r| r.sunset_of(&m)) {
                out.push(("x-firstpass-model-sunset", date.to_string()));
            }
            out.push(("x-firstpass-served-model", m));
        }
        if let Some(r) = rung {
            out.push(("x-firstpass-rung", r.to_string()));
        }
        if let Some(r) = reason {
            out.push(("x-firstpass-reason", r.to_owned()));
        }
        if let Some(l) = self.served.get().and_then(|s| s.losses.clone()) {
            out.push(("x-firstpass-losses", l));
        }
        if let Some(ix) = self.route_ix.get() {
            out.push(("x-firstpass-route", ix.to_string()));
        }
        out
    }

    fn stamp(&self, headers: &mut HeaderMap, success: bool) {
        // A window is said upfront even when nothing else is: its text is sent before any verdict.
        if self.passthrough.get().is_none()
            && (self.served.get().is_some()
                || (success && self.engaged.get().is_some())
                || self.windowed.get().is_some())
        {
            headers.insert(
                HeaderName::from_static("x-firstpass-stream-mode"),
                HeaderValue::from_static(match self.windowed.get() {
                    Some(()) => "window",
                    None => "buffer",
                }),
            );
        }
        for (name, value) in self.fields(success) {
            if let Ok(value) = HeaderValue::from_str(&value) {
                headers.insert(HeaderName::from_static(name), value);
            }
        }
    }

    /// The same facts as an SSE comment line, for an enforce stream whose headers were sent before
    /// the ladder had an outcome. Empty when nothing is known.
    pub(crate) fn sse_comment(&self) -> String {
        let fields = self.fields(true);
        if fields.is_empty() {
            return String::new();
        }
        let mut out = String::from(": firstpass");
        for (name, value) in fields {
            out.push(' ');
            out.push_str(name.trim_start_matches("x-firstpass-"));
            out.push('=');
            out.push_str(&value);
        }
        out.push_str("\n\n");
        out
    }
}

/// The pipeline ran but no gate returned a verdict on the served answer.
pub(crate) const NO_GATE_RAN: &str = "no_gate_ran";

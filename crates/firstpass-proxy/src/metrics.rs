//! Prometheus metrics: install the global recorder once per process and serve `GET /metrics`
//! for scraping. Real signals only — latency, escalations, what got served, what dropped.

use std::sync::OnceLock;

use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};

use crate::error::ProxyError;

/// Caches the install outcome so every caller (the real server, every test that builds an
/// [`crate::proxy::app`]) observes the same result without racing to install the recorder twice.
static HANDLE: OnceLock<Result<PrometheusHandle, String>> = OnceLock::new();

/// Install the global Prometheus recorder, once per process, and return a handle that renders
/// the scrape payload. Safe to call more than once: `OnceLock::get_or_init` runs the install
/// exactly once even under concurrent callers, so repeat calls (e.g. from every test that builds
/// an [`crate::proxy::app`]) just reuse the cached handle instead of re-installing.
///
/// # Errors
/// Returns [`ProxyError::Internal`] if the first install fails (e.g. a different metrics
/// recorder is already installed in-process).
pub fn install() -> Result<PrometheusHandle, ProxyError> {
    HANDLE
        .get_or_init(|| {
            let handle = PrometheusBuilder::new()
                .install_recorder()
                .map_err(|e| e.to_string())?;
            publish_zeros();
            Ok(handle)
        })
        .clone()
        .map_err(ProxyError::Internal)
}

/// Start the counters that alerts watch at zero. `increase()` cannot see a series appear, so
/// without this the first lost receipt after a start would never page.
fn publish_zeros() {
    metrics::counter!("firstpass_traces_dropped_total").increment(0);
    metrics::counter!("firstpass_receipts_spilled_total").increment(0);
    metrics::counter!("firstpass_mcp_receipt_append_failures_total").increment(0);
    metrics::counter!("firstpass_guardrail_breaches_total").increment(0);
    metrics::counter!("firstpass_guardrail_demotions_total").increment(0);
    metrics::counter!("firstpass_otel_spans_dropped_total").increment(0);
    metrics::counter!("firstpass_otel_export_failures_total").increment(0);
    metrics::gauge!("firstpass_detached_calls").set(0.0);
    metrics::gauge!("firstpass_request_slots_in_use").set(0.0);
}

/// `GET /metrics` — render the current Prometheus scrape payload.
pub async fn handler() -> Response {
    match install() {
        Ok(handle) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
            handle.render(),
        )
            .into_response(),
        Err(err) => err.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use firstpass_core::Trace;

    /// What a scrape shows after `f`, on a recorder of its own.
    fn scrape(f: impl FnOnce()) -> String {
        let recorder = PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, f);
        recorder.handle().render()
    }

    fn receipt() -> Trace {
        serde_json::from_value(serde_json::json!({
            "trace_id": uuid::Uuid::now_v7(), "prev_hash": firstpass_core::GENESIS_HASH,
            "tenant_id": "default", "session_id": "s", "ts": "2026-12-01T00:00:00Z",
            "mode": "observe", "policy": { "id": "p" },
            "request": { "api": "anthropic.messages", "prompt_hash": "h",
                "features": { "version": 4, "task_kind": "other", "prompt_token_bucket": 1,
                    "tool_count": 0, "has_images": false, "session_failure_count": 0,
                    "hour_bucket": 0 } },
            "attempts": [],
            "final": { "served_from": "error", "total_cost_usd": 0.0, "gate_cost_usd": 0.0,
                "total_latency_ms": 1, "escalations": 0, "counterfactual_baseline_usd": 0.0,
                "savings_usd": 0.0 }
        }))
        .unwrap()
    }

    /// The critical alert watches one counter, so every way to lose a receipt must reach it. A dead
    /// writer is the worst of them and used to log only.
    #[test]
    fn a_receipt_lost_to_a_dead_writer_is_counted() {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        drop(rx);
        let body = scrape(|| crate::proxy::offer_trace(&tx, None, receipt()));
        assert!(body.contains("firstpass_traces_dropped_total 1"), "{body}");
    }

    #[test]
    fn a_receipt_the_database_refuses_is_counted() {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        let mut head = firstpass_core::GENESIS_HASH.to_owned();
        let body = scrape(|| crate::store::write_trace(&conn, &mut receipt(), &mut head, None));
        assert!(body.contains("firstpass_traces_dropped_total 1"), "{body}");
        assert_eq!(
            head,
            firstpass_core::GENESIS_HASH,
            "the chain did not advance"
        );
    }

    #[test]
    fn a_gate_switched_off_for_erroring_is_counted_once() {
        let body = scrape(|| {
            let health = crate::gate::GateHealth::new(2, 0.5);
            (0..5).for_each(|_| health.record("tests", true));
        });
        assert!(
            body.contains("firstpass_gate_auto_disabled_total{gate_id=\"tests\"} 1"),
            "{body}"
        );
    }

    #[test]
    fn alerted_counters_exist_before_anything_goes_wrong() {
        assert!(scrape(publish_zeros).contains("firstpass_traces_dropped_total 0"));
    }

    /// The dashboard and alerts read `{quantile=...}`. If someone configures buckets, those
    /// queries go silent, so fail here first.
    #[test]
    fn histograms_are_exported_as_summaries() {
        let body = scrape(|| metrics::histogram!("firstpass_proxy_overhead_ms").record(2.0));
        assert!(
            body.contains("firstpass_proxy_overhead_ms{quantile=\"0.95\"}"),
            "{body}"
        );
        assert!(!body.contains("_bucket"), "{body}");
    }
}

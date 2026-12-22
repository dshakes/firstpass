//! Feeds [`firstpass_core::drift`] from recorded receipts. **Advisory only:** nothing here is
//! read by routing. State is in memory, per process, and resets on restart or when a reload
//! changes what a verdict means.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex, PoisonError};

use firstpass_core::drift::{DriftDetector, DriftWindow};
use firstpass_core::{Trace, Verdict};

/// ponytail: keys are (configured route) x (configured rung) x (gate set), far below this; the
/// cap only bounds a pathological config. Keys past it are not watched.
const MAX_KEYS: usize = 1024;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    route: String,
    model: String,
    gates: String,
}

struct Update {
    route: String,
    model: String,
    window: DriftWindow,
    /// Any gate set of this (route, model) has fired; the gauges carry no gate-set label.
    alarmed: bool,
}

#[derive(Default)]
struct Monitor(HashMap<Key, DriftDetector>);

impl Monitor {
    fn observe(&mut self, trace: &Trace) -> Vec<Update> {
        let route = trace
            .route_ix
            .map_or_else(|| "none".to_owned(), |i| i.to_string());
        let mut out = Vec::new();
        for attempt in &trace.attempts {
            // A gate that could not decide is a gate outage, not model behaviour.
            if attempt.gates.is_empty()
                || attempt.verdict == Verdict::Abstain
                || attempt.gates.iter().any(|g| g.verdict == Verdict::Abstain)
            {
                continue;
            }
            let ids: Vec<&str> = attempt.gates.iter().map(|g| g.gate_id.as_str()).collect();
            let key = Key {
                route: route.clone(),
                model: attempt.model.clone(),
                gates: ids.join(","),
            };
            if self.0.len() >= MAX_KEYS && !self.0.contains_key(&key) {
                continue;
            }
            let detector = self.0.entry(key).or_default();
            let Some(window) = detector.observe(attempt.verdict == Verdict::Pass) else {
                continue;
            };
            let alarmed = self
                .0
                .iter()
                .any(|(k, d)| k.route == route && k.model == attempt.model && d.alarmed());
            out.push(Update {
                route: route.clone(),
                model: attempt.model.clone(),
                window,
                alarmed,
            });
        }
        out
    }
}

static MONITOR: LazyLock<Mutex<Monitor>> = LazyLock::new(Mutex::default);

fn publish(route: &str, model: &str, alarmed: f64, reference: f64, recent: f64) {
    let labels = [("route", route.to_owned()), ("model", model.to_owned())];
    metrics::gauge!("firstpass_gate_drift_alarm", &labels).set(alarmed);
    for (window, rate) in [("reference", reference), ("recent", recent)] {
        metrics::gauge!(
            "firstpass_gate_pass_rate",
            "route" => route.to_owned(),
            "model" => model.to_owned(),
            "window" => window
        )
        .set(rate);
    }
}

/// Per-receipt hook. Gauges appear once a key completes its first recent window.
pub(crate) fn record(trace: &Trace) {
    let updates = MONITOR
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .observe(trace);
    for u in updates {
        let w = u.window;
        publish(
            &u.route,
            &u.model,
            f64::from(u8::from(u.alarmed)),
            w.reference_rate,
            w.recent_rate,
        );
        if w.started {
            tracing::warn!(
                route = %u.route,
                model = %u.model,
                reference_pass_rate = w.reference_rate,
                recent_pass_rate = w.recent_rate,
                "gate pass rate has drifted from its reference (provider change or workload mix; \
                 advisory, routing is unchanged)"
            );
        }
    }
}

/// Forget everything: the gates or ladders changed, so the old reference measures something else.
pub(crate) fn reset() {
    let mut monitor = MONITOR.lock().unwrap_or_else(PoisonError::into_inner);
    for key in monitor.0.keys() {
        publish(&key.route, &key.model, 0.0, f64::NAN, f64::NAN);
    }
    monitor.0.clear();
}

#[cfg(test)]
mod tests {
    use firstpass_core::drift::{DRIFT_REFERENCE, DRIFT_WINDOW};
    use serde_json::json;

    use super::*;

    fn trace(model: &str, verdict: &str, gate_verdict: &str) -> Trace {
        serde_json::from_value(json!({
            "trace_id": uuid::Uuid::now_v7(), "prev_hash": "", "tenant_id": "t",
            "session_id": "s", "ts": "2026-01-02T03:04:05Z", "mode": "enforce",
            "policy": { "id": "p", "explore": false },
            "request": {
                "api": "anthropic.messages", "prompt_hash": "ab",
                "features": firstpass_core::Features::new(firstpass_core::TaskKind::Other),
            },
            "route_ix": 0,
            "attempts": [{
                "rung": 0, "model": model, "provider": "anthropic", "in_tokens": 1,
                "out_tokens": 1, "cost_usd": 0.0, "latency_ms": 1, "verdict": verdict,
                "gates": [{ "gate_id": "g", "verdict": gate_verdict, "cost_usd": 0.0, "ms": 1 }],
            }],
            "final": {
                "served_rung": 0, "served_from": "attempt", "total_cost_usd": 0.0,
                "gate_cost_usd": 0.0, "total_latency_ms": 1, "escalations": 0,
                "counterfactual_baseline_usd": 0.0, "savings_usd": 0.0,
            },
        }))
        .unwrap()
    }

    #[test]
    fn receipts_alarm_per_model_once_and_abstains_are_ignored() {
        let mut m = Monitor::default();
        let (mut started, mut alarmed) = (0, false);
        for _ in 0..DRIFT_REFERENCE {
            assert!(m.observe(&trace("a/m", "pass", "pass")).is_empty());
            assert!(m.observe(&trace("a/other", "pass", "pass")).is_empty());
        }
        // A gate outage, however long, is not evidence.
        for _ in 0..DRIFT_WINDOW * 2 {
            assert!(m.observe(&trace("a/m", "pass", "abstain")).is_empty());
        }
        for _ in 0..DRIFT_WINDOW * 2 {
            for u in m.observe(&trace("a/m", "fail", "fail")) {
                started += u32::from(u.window.started);
                alarmed = u.alarmed;
                assert_eq!((u.route.as_str(), u.model.as_str()), ("0", "a/m"));
            }
            for u in m.observe(&trace("a/other", "pass", "pass")) {
                assert!(!u.alarmed);
            }
        }
        assert_eq!(started, 1);
        assert!(alarmed);
    }

    /// The real recording hook reaches the gauges.
    #[test]
    fn recorded_receipts_set_the_gauges() {
        let handle = crate::metrics::install().unwrap();
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let series = "firstpass_gate_drift_alarm{route=\"0\",model=\"a/hook\"} 1";
        // A reload test running in parallel may reset the shared monitor mid-stream; go again.
        let seen = (0..5).any(|_| {
            for i in 0..DRIFT_REFERENCE + DRIFT_WINDOW {
                let v = if i < DRIFT_REFERENCE { "pass" } else { "fail" };
                crate::proxy::offer_trace(&tx, None, trace("a/hook", v, v));
            }
            handle.render().contains(series)
        });
        assert!(seen, "{}", handle.render());
        assert!(handle.render().contains("window=\"reference\""));
    }
}

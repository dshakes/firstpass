//! `firstpass scorecard`: "is this working for me?" on one screen, from the caller's own receipts.
//!
//! Composes the existing reports ([`cli::summarize_savings`], [`cli::summarize_evals`],
//! [`cli::summarize_overhead`], [`spend::report`]) over one window, so this screen can never
//! disagree with them. The only rule of its own is about quality: wrong answers are either measured
//! by an outcome someone posted, with the sample named, or reported as unmeasured. A gate pass is
//! never presented as quality.

use std::fmt::Write as _;

use firstpass_core::trace::BreakerAction;
use firstpass_core::{Mode, ServedFrom, Trace, clopper_pearson_95};
use jiff::Timestamp;
use serde::Serialize;

use crate::cli::{self, P50P95, SavingsSummary};
use crate::spend;

/// Version of the `--json` document. Fields are only ever added within a version.
pub const SCHEMA_VERSION: u32 = 1;

/// A parsed `firstpass scorecard` invocation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Options {
    /// Only receipts at or after this instant.
    pub since: Option<Timestamp>,
    /// Only receipts of the route at this index in the config.
    pub route: Option<u32>,
    /// Machine-readable output.
    pub json: bool,
    /// Tenant override.
    pub tenant: Option<String>,
}

impl Options {
    /// Parse the arguments after `scorecard`.
    ///
    /// # Errors
    /// Returns a message naming the offending flag.
    pub fn parse(args: &[String], now: Timestamp) -> Result<Self, String> {
        let (pos, flags) = cli::split_flags(args, &["--since", "--route", "--tenant"], &["--json"])
            .map_err(|e| e.to_string())?;
        if let Some(extra) = pos.first() {
            return Err(format!("unexpected argument {extra:?}"));
        }
        Ok(Self {
            since: flags
                .get("--since")
                .map(|v| spend::parse_since(v, now))
                .transpose()?,
            route: flags
                .get("--route")
                .map(|v| {
                    v.parse().map_err(|_| {
                        format!("--route: {v:?} is not a route index (0 is the first [[route]])")
                    })
                })
                .transpose()?,
            json: flags.contains_key("--json"),
            tenant: flags.get("--tenant").map(|t| (*t).to_owned()),
        })
    }
}

/// A count out of a total.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Share {
    /// Items counted.
    pub count: u64,
    /// Items it is a share of. `0` means there is no rate to state.
    pub of: u64,
}

impl Share {
    fn text(self) -> String {
        if self.of == 0 {
            return "none yet".to_owned();
        }
        format!(
            "{:.1}% ({} of {})",
            100.0 * self.count as f64 / self.of as f64,
            self.count,
            self.of
        )
    }
}

/// One gate's verdicts across every attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GateRow {
    /// Gate id.
    pub gate_id: String,
    /// Passed.
    pub pass: u64,
    /// Failed.
    pub fail: u64,
    /// Abstained: the gate could not judge.
    pub abstain: u64,
}

/// Which answers the wrong-answer rate was measured on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sample {
    /// The randomized audit slice, every drawn session labelled: speaks for all gate-passed traffic.
    RandomAudit,
    /// The audit slice with some drawn sessions unlabelled, so no longer a random sample.
    PartialAudit,
    /// Whichever answers someone posted an outcome for. Not a random sample.
    LabelledAnswers,
}

/// Wrong answers among gate-passed answers, judged by posted outcomes and never by the gate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ServedFailure {
    /// No outcome was posted for a gate-passed answer in this window.
    Unmeasured,
    /// Counted against posted outcomes.
    Measured {
        /// Which answers were counted.
        sample: Sample,
        /// Units with an outcome: sessions for an audit, answers otherwise.
        n: u64,
        /// Those whose answer failed.
        failed: u64,
        /// `failed / n`.
        rate: f64,
        /// Lower exact 95% limit.
        lo: f64,
        /// Upper exact 95% limit.
        hi: f64,
    },
}

/// Requests a protection acted on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Stops {
    /// Refused by a circuit breaker.
    pub breaker_refused: u64,
    /// Tripped a breaker that only warns.
    pub breaker_warned: u64,
    /// Refused by a spend cap.
    pub budget_refused: u64,
    /// Kept from escalating further by a spend cap; an answer was still served.
    pub budget_stopped_early: u64,
}

/// The headline, for a machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// No receipts in the window.
    NoData,
    /// Traffic is recorded but not routed.
    ObserveOnly,
    /// Routing costs as much as or more than always calling the top rung.
    NotSaving,
    /// Cheaper, and nobody has checked the answers.
    SavingQualityUnmeasured,
    /// Cheaper, with a measured wrong-answer rate.
    SavingQualityMeasured,
}

/// What the top model cost when it answered a sample of the same requests: a paired challenger
/// whose ladder is the route's top rung alone. A measurement, unlike `savings.baseline_usd`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct MeasuredTop {
    /// Routed requests the cost was averaged over.
    pub routed_requests: u64,
    /// Mean USD per routed request.
    pub routed_usd_per_request: f64,
    /// Requests the top model also answered.
    pub top_requests: u64,
    /// Mean USD per request for the top model alone.
    pub top_usd_per_request: f64,
}

impl MeasuredTop {
    /// Routed cost against the top model's, per request: `-0.4` is 40% less.
    #[must_use]
    pub fn diff(&self) -> f64 {
        self.routed_usd_per_request / self.top_usd_per_request - 1.0
    }
}

/// Everything on the screen.
#[derive(Debug, Clone, Serialize)]
pub struct Scorecard {
    /// [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Start of the window, if limited.
    pub since: Option<Timestamp>,
    /// Route index, if limited.
    pub route: Option<u32>,
    /// Receipts in the window.
    pub requests: u64,
    /// Those on an enforce route.
    pub enforced: u64,
    /// Spend against always calling the top rung, over enforce receipts. The top-rung figure is an
    /// estimate priced from each receipt's tokens, not a bill. `cost_not_recorded` counts every
    /// receipt in the window, since none is ever on an enforce route.
    pub savings: SavingsSummary,
    /// The top model's measured cost, when a paired challenger supplies it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured_top: Option<MeasuredTop>,
    /// Enforced answers served by the cheapest rung.
    pub cheapest_rung: Share,
    /// Enforced requests that needed more than one rung.
    pub escalated: Share,
    /// Verdicts per gate.
    pub gates: Vec<GateRow>,
    /// Wrong answers that got past the gates.
    pub served_failure: ServedFailure,
    /// Window-streamed answers that failed after part of them was sent (ADR 0021). Counted in
    /// `served_failure` too; on the audit slice, those of audited sessions.
    pub failed_after_release: u64,
    /// Answers partly shown and never judged. In no rate: nobody knows whether they were wrong.
    pub shown_unjudged: u64,
    /// Input tokens read from the provider's cache, over the attempts that report it.
    pub cache_read_share: Option<f64>,
    /// Time this proxy adds beyond provider calls and gates; `null` if no receipt can say.
    pub proxy_overhead: Option<P50P95>,
    /// Breaker and budget actions.
    pub stops: Stops,
    /// Headline.
    pub verdict: Verdict,
    /// The headline in words.
    pub summary: String,
}

impl Scorecard {
    /// Build the scorecard from a tenant's receipts with their posted outcomes merged in
    /// ([`crate::store::load_tenant_trace_views`]).
    #[must_use]
    pub fn from_traces(mut traces: Vec<Trace>, opts: &Options) -> Self {
        traces.retain(|t| {
            opts.since.is_none_or(|s| t.ts >= s) && opts.route.is_none_or(|r| t.route_ix == Some(r))
        });
        let mut stops = Stops::default();
        for t in &traces {
            match t.final_.breaker.map(|b| b.action) {
                Some(BreakerAction::Refuse) => stops.breaker_refused += 1,
                Some(BreakerAction::Warn) => stops.breaker_warned += 1,
                None => {}
            }
            if t.final_.budget_stop.is_some() {
                if t.final_.served_from == ServedFrom::Error {
                    stops.budget_refused += 1;
                } else {
                    stops.budget_stopped_early += 1;
                }
            }
        }
        let evals = cli::summarize_evals(&traces);
        let overhead = cli::summarize_overhead(&traces);
        let cache_read_share = spend::report(traces.clone(), &spend::Options::default())
            .total
            .cache_read_share;
        let requests = traces.len() as u64;
        let cost_not_recorded = cli::summarize_savings(&traces).cost_not_recorded;
        traces.retain(|t| t.mode == Mode::Enforce);
        let enforced = traces.len() as u64;
        let savings = SavingsSummary {
            cost_not_recorded,
            ..cli::summarize_savings(&traces)
        };
        let served_failure = served_failure(&evals);
        let (verdict, summary) = verdict(requests, enforced, &savings, served_failure, None);
        Self {
            measured_top: None,
            schema_version: SCHEMA_VERSION,
            since: opts.since,
            route: opts.route,
            requests,
            enforced,
            savings,
            cheapest_rung: Share {
                count: evals.served_by_rung.get(&0).copied().unwrap_or(0),
                of: evals.served_by_rung.values().sum(),
            },
            escalated: Share {
                count: traces.iter().filter(|t| t.final_.escalations > 0).count() as u64,
                of: enforced,
            },
            gates: evals
                .gates
                .into_iter()
                .map(|(gate_id, (pass, fail, abstain))| GateRow {
                    gate_id,
                    pass,
                    fail,
                    abstain,
                })
                .collect(),
            served_failure,
            failed_after_release: evals.failed_after_release,
            shown_unjudged: evals.shown_unjudged,
            cache_read_share,
            proxy_overhead: (overhead.n > 0).then_some(P50P95 {
                p50_ms: overhead.p50_ms,
                p95_ms: overhead.p95_ms,
            }),
            stops,
            verdict,
            summary,
        }
    }

    /// Use the measured top-model cost in place of the estimate, where an experiment has one: a
    /// paired challenger whose ladder is exactly the top rung of its route. Experiments are not
    /// windowed, so a `--since` scorecard keeps the estimate.
    #[must_use]
    pub fn with_measured_top(
        self,
        views: &[crate::experiment::ExperimentView],
        routing: &firstpass_core::config::Config,
    ) -> Self {
        if self.since.is_some() || self.enforced == 0 {
            return self;
        }
        let (mut rn, mut rc, mut tn, mut tc) = (0, 0.0, 0, 0.0);
        for v in views {
            let top_alone = routing
                .routes
                .get(v.route_ix)
                .and_then(|r| r.ladder.last())
                .is_some_and(|top| v.challenger_ladder.as_slice() == [top.clone()]);
            if top_alone && self.route.is_none_or(|r| r as usize == v.route_ix) {
                rn += v.report.incumbent.requests;
                rc += v.report.incumbent.cost_usd;
                tn += v.report.challenger.requests;
                tc += v.report.challenger.cost_usd;
            }
        }
        if rn == 0 || tn == 0 || tc <= 0.0 {
            return self;
        }
        #[expect(clippy::cast_precision_loss, reason = "counts far below 2^52")]
        let m = MeasuredTop {
            routed_requests: rn,
            routed_usd_per_request: rc / rn as f64,
            top_requests: tn,
            top_usd_per_request: tc / tn as f64,
        };
        self.measured(m)
    }

    fn measured(mut self, m: MeasuredTop) -> Self {
        (self.verdict, self.summary) = verdict(
            self.requests,
            self.enforced,
            &self.savings,
            self.served_failure,
            Some(&m),
        );
        self.measured_top = Some(m);
        self
    }

    /// The screen.
    #[must_use]
    pub fn render(&self) -> String {
        let mut o = format!("{}\n", self.summary);
        if self.requests == 0 {
            return o.trim_end().to_owned();
        }
        let mut row = |name: &str, value: String| {
            let _ = writeln!(o, "  {name:<24} {value}");
        };
        let mut window = self
            .since
            .map_or_else(|| "all receipts".to_owned(), |s| format!("since {s}"));
        if let Some(r) = self.route {
            let _ = write!(window, ", route {r}");
        }
        row("window", window);
        row(
            "requests",
            format!("{} ({} routed)", self.requests, self.enforced),
        );
        if self.enforced > 0 {
            let s = &self.savings;
            row(
                "spend",
                format!(
                    "${:.4}, always-top estimated at ${:.4} ({:+.1}%)",
                    s.spent_usd,
                    s.baseline_usd,
                    -100.0 * s.savings_pct
                ),
            );
            if let Some(m) = &self.measured_top {
                row(
                    "always-top, measured",
                    format!(
                        "${:.6} per request against ${:.6} routed ({:+.1}%), over {} requests \
                         the top model also answered",
                        m.top_usd_per_request,
                        m.routed_usd_per_request,
                        100.0 * m.diff(),
                        m.top_requests
                    ),
                );
            }
            row("served by bottom rung", self.cheapest_rung.text());
            row("needed escalation", self.escalated.text());
        }
        let unknown = self.savings.cost_not_recorded;
        if unknown > 0 {
            row("not in spend", crate::relay::cost_unknown_text(unknown));
        }
        for g in &self.gates {
            row(
                &format!("gate {}", g.gate_id),
                format!("{} pass, {} fail, {} abstain", g.pass, g.fail, g.abstain),
            );
        }
        if self.enforced > 0 {
            row("wrong answers served", failure_text(self.served_failure));
            if self.shown_unjudged > 0 {
                row(
                    "shown, never judged",
                    format!("{} (stream = \"window\")", self.shown_unjudged),
                );
            }
            if self.failed_after_release > 0 {
                row(
                    "failed after part sent",
                    format!("{} (stream = \"window\")", self.failed_after_release),
                );
            }
        }
        row(
            "prompt cache reads",
            self.cache_read_share.map_or_else(
                || "not reported by the provider".to_owned(),
                |s| format!("{:.1}% of input tokens", s * 100.0),
            ),
        );
        row(
            "time this proxy adds",
            self.proxy_overhead.map_or_else(
                || "not measurable from these receipts".to_owned(),
                |p| format!("p50 {} ms, p95 {} ms", p.p50_ms, p.p95_ms),
            ),
        );
        let s = self.stops;
        row(
            "stops",
            format!(
                "breaker {} refused, {} warned; budget {} refused, {} stopped early",
                s.breaker_refused, s.breaker_warned, s.budget_refused, s.budget_stopped_early
            ),
        );
        if self.enforced > 0 && self.savings.baseline_usd > 0.0 && self.measured_top.is_none() {
            o.push_str(
                "\nThe always-top figure is an estimate: the tokens that were served, at the top \
                 model's price. The top model may write shorter or longer answers. To measure it, \
                 add the top model alone as a paired challenger: under [route.challenger] set \
                 ladder to the top rung, mode = \"paired\", a small sample_rate and \
                 max_usd_per_day. It then answers that share of the same requests and this \
                 screen shows what it cost.\n",
            );
        }
        if self.enforced > 0 && self.served_failure == ServedFailure::Unmeasured {
            o.push_str(
                "\nTo measure wrong answers, post outcomes to /v1/feedback. A gate pass is not a \
                 measurement.\n",
            );
        }
        o.trim_end().to_owned()
    }
}

/// Prefer the audit slice: it is the only sample drawn at random.
fn served_failure(e: &cli::EvalsSummary) -> ServedFailure {
    let measured = |sample, n: u64, failed: u64| {
        let (lo, hi) = clopper_pearson_95(failed as usize, n as usize);
        ServedFailure::Measured {
            sample,
            n,
            failed,
            rate: failed as f64 / n as f64,
            lo,
            hi,
        }
    };
    // An answer that failed after part of it was shown is a wrong answer served, no feedback needed.
    let (n, failed) = e.gate_passed_labelled;
    let (n, failed) = (n + e.failed_after_release, failed + e.failed_after_release);
    match e.audit {
        Some(a) if a.labelled > 0 && a.labelled == a.sessions => {
            measured(Sample::RandomAudit, a.labelled, a.failed)
        }
        Some(a) if a.labelled > 0 => measured(Sample::PartialAudit, a.labelled, a.failed),
        _ if n > 0 => measured(Sample::LabelledAnswers, n, failed),
        _ => ServedFailure::Unmeasured,
    }
}

fn failure_text(f: ServedFailure) -> String {
    let ServedFailure::Measured {
        sample,
        n,
        failed,
        rate,
        lo,
        hi,
    } = f
    else {
        return "unmeasured (no outcomes posted)".to_owned();
    };
    let over = match sample {
        Sample::RandomAudit => "audited sessions, drawn at random",
        Sample::PartialAudit => "audited sessions with an outcome; others are unlabelled",
        Sample::LabelledAnswers => "answers with an outcome, not a random sample",
    };
    format!(
        "{:.1}% [{:.1}, {:.1}] ({failed} of {n} {over})",
        rate * 100.0,
        lo * 100.0,
        hi * 100.0
    )
}

fn verdict(
    requests: u64,
    enforced: u64,
    s: &SavingsSummary,
    failure: ServedFailure,
    measured: Option<&MeasuredTop>,
) -> (Verdict, String) {
    if requests == 0 {
        return (
            Verdict::NoData,
            "No receipts in this window. Route some traffic through the proxy first.".to_owned(),
        );
    }
    if enforced == 0 {
        return (
            Verdict::ObserveOnly,
            "Watching only: no request was routed, so there is nothing to judge yet.".to_owned(),
        );
    }
    let quality = match failure {
        ServedFailure::Unmeasured => "Whether the answers were right is unmeasured.".to_owned(),
        ServedFailure::Measured {
            sample: Sample::RandomAudit,
            hi,
            ..
        } => format!(
            "At most {:.1}% of gate-passed answers are wrong (95% confidence, random audit).",
            hi * 100.0
        ),
        ServedFailure::Measured { n, failed, .. } => format!(
            "{failed} of the {n} answers with an outcome were wrong; that sample is not random, so \
             it does not speak for the rest."
        ),
    };
    if let Some(m) = measured {
        let (pct, n) = (100.0 * m.diff(), m.top_requests);
        return if pct > -0.5 {
            (
                Verdict::NotSaving,
                format!(
                    "Not saving: routing cost {pct:.0}% more per request than the top model, \
                     measured on {n} requests it also answered. {quality}"
                ),
            )
        } else {
            (
                if failure == ServedFailure::Unmeasured {
                    Verdict::SavingQualityUnmeasured
                } else {
                    Verdict::SavingQualityMeasured
                },
                format!(
                    "Saving {:.0}% per request against the top model, measured on {n} requests \
                     it also answered. {quality}",
                    -pct
                ),
            )
        };
    }
    // No baseline means there was nothing to compare with, which is not a saving.
    if s.savings_usd <= 0.0 || s.baseline_usd <= 0.0 {
        let cost = if s.baseline_usd > 0.0 && s.savings_pct > -0.005 {
            "Not saving: routing cost about what always calling the top model is estimated to."
                .to_owned()
        } else if s.baseline_usd > 0.0 {
            format!(
                "Not saving: routing cost {:.0}% more than the estimate for always calling the \
                 top model.",
                -100.0 * s.savings_pct
            )
        } else {
            "Not saving: there is no always-top cost to compare with.".to_owned()
        };
        return (Verdict::NotSaving, format!("{cost} {quality}"));
    }
    (
        if failure == ServedFailure::Unmeasured {
            Verdict::SavingQualityUnmeasured
        } else {
            Verdict::SavingQualityMeasured
        },
        format!(
            "Saving about {:.0}% against an estimate of always calling the top model. {quality}",
            100.0 * s.savings_pct
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    /// An enforce receipt that cost `cost` against a `baseline`, served by `rung`.
    fn receipt(session: &str, rung: usize, cost: f64, baseline: f64) -> Trace {
        let attempts: Vec<Value> = (0..=rung)
            .map(|r| {
                let verdict = if r == rung { "pass" } else { "fail" };
                json!({ "rung": r, "model": format!("m{r}"), "provider": "anthropic",
                    "in_tokens": 20, "cache_read_tokens": 80, "out_tokens": 5,
                    "cost_usd": cost / (rung + 1) as f64, "latency_ms": 10, "verdict": verdict,
                    "gates": [{ "gate_id": "tests", "verdict": verdict, "cost_usd": 0.0, "ms": 1 }] })
            })
            .collect();
        serde_json::from_value(json!({
            "trace_id": uuid::Uuid::now_v7(), "prev_hash": firstpass_core::GENESIS_HASH,
            "tenant_id": "default", "session_id": session, "ts": "2026-12-10T00:00:00Z",
            "mode": "enforce", "policy": { "id": "p" }, "route_ix": 0,
            "request": { "api": "anthropic.messages", "prompt_hash": "h",
                "features": { "version": 4, "task_kind": "other", "prompt_token_bucket": 1,
                    "tool_count": 0, "has_images": false, "session_failure_count": 0,
                    "hour_bucket": 0 } },
            "attempts": attempts,
            "final": { "served_rung": rung, "served_from": "attempt", "total_cost_usd": cost,
                "gate_cost_usd": 0.0, "total_latency_ms": 10, "escalations": rung,
                "counterfactual_baseline_usd": baseline, "savings_usd": baseline - cost }
        }))
        .unwrap()
    }

    fn outcome(t: &mut Trace, verdict: firstpass_core::Verdict) {
        t.deferred.push(
            serde_json::from_value(json!({ "gate_id": "feedback:ci", "verdict": verdict,
                "reported_at": "2026-12-11T00:00:00Z", "reporter": "ci" }))
            .unwrap(),
        );
    }

    fn card(traces: Vec<Trace>) -> Scorecard {
        Scorecard::from_traces(traces, &Options::default())
    }

    fn mixed() -> Vec<Trace> {
        vec![
            receipt("a", 0, 0.1, 1.0),
            receipt("b", 0, 0.1, 1.0),
            receipt("c", 1, 1.1, 1.0),
        ]
    }

    #[test]
    fn a_measured_top_model_cost_replaces_the_estimate_in_the_headline() {
        let top = |routed, top| MeasuredTop {
            routed_requests: 40,
            routed_usd_per_request: routed,
            top_requests: 10,
            top_usd_per_request: top,
        };
        // The receipts estimate a 57% saving; the top model, measured, cost only a little more.
        let c = card(mixed()).measured(top(0.9, 1.0));
        assert!(
            c.summary
                .starts_with("Saving 10% per request against the top model, measured on 10")
        );
        let text = c.render();
        assert!(text.contains(
            "always-top, measured     $1.000000 per request against $0.900000 routed (-10.0%)"
        ));
        assert!(!text.contains("To measure it"));
        // Measured dearer than the top model: not a saving, whatever the estimate says.
        let c = card(mixed()).measured(top(1.2, 1.0));
        assert_eq!(c.verdict, Verdict::NotSaving);
        assert!(
            c.summary
                .starts_with("Not saving: routing cost 20% more per request")
        );
        assert!(card(mixed()).render().contains("To measure it"));
    }

    #[test]
    fn the_saving_is_called_an_estimate_wherever_it_is_printed() {
        let c = card(mixed());
        assert!(
            c.summary
                .contains("against an estimate of always calling the top model")
        );
        let text = c.render();
        assert!(text.contains("always-top estimated at $3.0000"));
        assert!(text.contains("The always-top figure is an estimate"));
        assert!(text.contains("mode = \"paired\""));
        assert!(!text.contains("always-top, measured"));
        assert!(text.contains("served by bottom rung"));
        // One rung: what was spent is the estimate, which is neither a saving nor "-0% more".
        let one = card(vec![receipt("a", 0, 1.0, 1.0), receipt("b", 0, 1.0, 1.0)]);
        assert_eq!(one.verdict, Verdict::NotSaving);
        assert!(
            one.summary
                .starts_with("Not saving: routing cost about what")
        );
        assert!(!one.summary.contains("-0%"));
        let more = card(vec![receipt("a", 1, 1.5, 1.0)]);
        assert!(more.summary.contains("50% more than the estimate"));
    }

    #[test]
    fn unlabelled_traffic_is_reported_as_unmeasured_never_as_good() {
        let c = card(mixed());
        assert_eq!(c.served_failure, ServedFailure::Unmeasured);
        assert_eq!(c.verdict, Verdict::SavingQualityUnmeasured);
        assert!(c.summary.contains("Saving about 57%") && c.summary.contains("unmeasured"));
        assert_eq!(c.cheapest_rung, Share { count: 2, of: 3 });
        assert_eq!(c.escalated, Share { count: 1, of: 3 });
        assert_eq!((c.gates[0].pass, c.gates[0].fail), (3, 1));
        assert!((c.cache_read_share.unwrap() - 0.8).abs() < 1e-9);
        let text = c.render();
        assert!(text.contains("unmeasured (no outcomes posted)"));
        assert!(text.contains("A gate pass is not a measurement."));
    }

    #[test]
    fn posted_outcomes_are_measured_with_their_sample_named() {
        use firstpass_core::Verdict::{Fail, Pass};
        let mut traces = mixed();
        outcome(&mut traces[0], Pass);
        outcome(&mut traces[1], Fail);
        let c = card(traces.clone());
        let ServedFailure::Measured {
            sample, n, failed, ..
        } = c.served_failure
        else {
            panic!("outcomes were posted: {:?}", c.served_failure);
        };
        assert_eq!((sample, n, failed), (Sample::LabelledAnswers, 2, 1));
        assert!(c.summary.contains("not random"));

        // The audit slice wins, and only a fully labelled one is called random.
        for i in [0, 2] {
            traces[i].audit = Some(firstpass_core::trace::AuditRecord {
                propensity: 0.1,
                bucket: 7,
            });
        }
        let c = card(traces.clone());
        assert!(matches!(
            c.served_failure,
            ServedFailure::Measured {
                sample: Sample::PartialAudit,
                n: 1,
                failed: 0,
                ..
            }
        ));
        assert!(!c.summary.contains("At most"));
        outcome(&mut traces[2], Pass);
        let c = card(traces);
        assert!(matches!(
            c.served_failure,
            ServedFailure::Measured {
                sample: Sample::RandomAudit,
                n: 2,
                failed: 0,
                ..
            }
        ));
        assert!(c.summary.contains("At most 84.2%"), "{}", c.summary);
    }

    #[test]
    fn zero_observe_and_losing_states_say_so() {
        assert_eq!(card(Vec::new()).verdict, Verdict::NoData);
        assert!(!card(Vec::new()).render().contains("requests"));

        let mut watched = receipt("a", 0, 1.0, 1.0);
        watched.mode = Mode::Observe;
        let c = card(vec![watched]);
        assert_eq!(
            (c.verdict, c.requests, c.enforced),
            (Verdict::ObserveOnly, 1, 0)
        );
        assert!(!c.render().contains("always-top"));

        let c = card(vec![receipt("a", 1, 1.5, 1.0)]);
        assert_eq!(c.verdict, Verdict::NotSaving);
        assert!(c.summary.contains("cost 50% more"), "{}", c.summary);
        // Free models have no baseline: no saving to claim, and no division by zero to print.
        let c = card(vec![receipt("a", 0, 0.0, 0.0)]);
        assert_eq!(c.verdict, Verdict::NotSaving);
        assert!(!c.render().contains("NaN"));
    }

    #[test]
    fn observe_receipts_do_not_dilute_the_savings() {
        let mut traces = mixed();
        let mut watched = receipt("w", 0, 100.0, 100.0);
        watched.mode = Mode::Observe;
        traces.push(watched);
        let c = card(traces);
        assert_eq!((c.requests, c.enforced), (4, 3));
        assert!((c.savings.baseline_usd - 3.0).abs() < 1e-9);
    }

    #[test]
    fn stops_split_refusals_from_early_stops() {
        use firstpass_core::trace::{BreakerKind, BreakerTrip, BudgetCap};
        let mut traces = mixed();
        let trip = |action| {
            Some(BreakerTrip {
                name: BreakerKind::MaxAgentDepth,
                action,
            })
        };
        traces[0].final_.breaker = trip(BreakerAction::Refuse);
        traces[1].final_.breaker = trip(BreakerAction::Warn);
        traces[1].final_.budget_stop = Some(BudgetCap::PerDayUsd);
        traces[2].final_.budget_stop = Some(BudgetCap::PerDayUsd);
        traces[2].final_.served_from = ServedFrom::Error;
        assert_eq!(
            card(traces).stops,
            Stops {
                breaker_refused: 1,
                breaker_warned: 1,
                budget_refused: 1,
                budget_stopped_early: 1,
            }
        );
    }

    #[test]
    fn window_and_route_filter_and_bad_flags_are_refused() {
        let now: Timestamp = "2026-12-12T00:00:00Z".parse().unwrap();
        let parse = |s: &str| {
            let args: Vec<String> = s.split_whitespace().map(str::to_owned).collect();
            Options::parse(&args, now)
        };
        let mut traces = mixed();
        traces[0].ts = "2026-12-01T00:00:00Z".parse().unwrap();
        traces[1].route_ix = Some(1);
        let n = |s: &str| Scorecard::from_traces(traces.clone(), &parse(s).unwrap()).requests;
        assert_eq!((n(""), n("--since 7d"), n("--route 1")), (3, 2, 1));
        assert_eq!(n("--since 7d --route 0 --json"), 1);
        for bad in ["--since soon", "--route x", "--nope", "stray", "--route"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    /// The documented `--json` shape. A rename or removal here is a breaking change: bump
    /// [`SCHEMA_VERSION`] and docs/guide/evaluation.html.
    #[test]
    fn json_shape_is_stable() {
        let v = serde_json::to_value(card(mixed())).unwrap();
        let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "cache_read_share",
                "cheapest_rung",
                "enforced",
                "escalated",
                "failed_after_release",
                "gates",
                "proxy_overhead",
                "requests",
                "route",
                "savings",
                "schema_version",
                "served_failure",
                "shown_unjudged",
                "since",
                "stops",
                "summary",
                "verdict",
            ]
        );
        assert_eq!(v["served_failure"], json!({ "status": "unmeasured" }));
        assert_eq!(v["verdict"], "saving_quality_unmeasured");
        assert_eq!(v["cheapest_rung"], json!({ "count": 2, "of": 3 }));
    }
}

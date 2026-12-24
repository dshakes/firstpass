//! The enforce-mode escalation engine (SPEC §7.1) — the crown jewel.
//!
//! Cheapest rung first: call the model, gate the output, serve the first output that passes;
//! escalate exactly one rung on gate failure, up to a ladder/budget/`max_rungs` ceiling. A
//! failover-eligible provider error (transport / 429 after retries / 5xx) abstains and moves to the next rung — so
//! cross-provider failover falls out of the same loop (§7.2). This is the real-typed, async
//! version of the `Firstpass` policy proven in `firstpass-bench`; the semantics are identical.

use crate::calibrate::gate_score;
use crate::detach::within_grace;
use crate::error::UpstreamRejection;
use crate::gate::{Gate, GateHealthRegistry, aggregate_with_policy, evaluate_all};
use crate::note;
use crate::provider::{
    Auth, ModelRequest, ModelResponse, ProviderError, ProviderRegistry, StopReason,
};
use crate::window::Window;
use firstpass_core::WindowOutcome;
use firstpass_core::config::{OnExhausted, OnRefusal};
use firstpass_core::verdict::reason;
use firstpass_core::{
    Attempt, BudgetCap, ElasticAction, ElasticDecision, Features, FinalOutcome, GENESIS_HASH,
    GateResult, LossEntry, Mode, ModelRef, PolicyRef, PriceTable, RequestInfo, ServedFrom,
    SkippedRung, TokenUse, Trace, Verdict,
};
use jiff::Timestamp;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use tokio::task::JoinHandle;
use uuid::Uuid;

/// The outcome of an enforce-mode routing decision.
#[derive(Debug)]
pub enum EngineOutcome {
    /// An output was served (from a passing attempt, or the best attempt when the ladder was
    /// exhausted without a pass).
    Served(ModelResponse),
    /// Nothing could be served because every attempt was rate limited (429) upstream; carries the
    /// shortest `retry-after` any of them sent.
    RateLimited(Option<Duration>),
    /// Nothing could be served — every rung errored, or a hard (non-failover) error occurred.
    Failed(String),
    /// Nothing could be served because a provider refused the request itself. The ladder stops at
    /// such a refusal: see [`hard_error_outcome`] for which statuses these are.
    Rejected(UpstreamRejection),
    /// A `[budget]` cap refused the request.
    OverBudget(BudgetCap),
    /// The answer was being window-streamed and cannot be finished: there is nothing to serve
    /// after what the client already has.
    StreamEnded(WindowOutcome),
}

/// Everything the engine needs for one decision. Borrowed to avoid cloning the ladder/request
/// per call; owned trace-context strings so the resulting [`Trace`] is self-contained.
#[derive(Debug)]
pub struct EnforceCtx<'a> {
    /// Last-resort context condensing. `None` (default) = a prompt that overflows every rung's
    /// window fails, which is today's behaviour. Never fires while a taller rung remains.
    pub condense: Option<&'a firstpass_core::config::CondenseConfig>,
    /// Model ladder, cheapest first, as `provider/model` strings.
    pub ladder: &'a [String],
    /// Gates run against each attempt's output (already resolved).
    pub gates: &'a [Box<dyn Gate>],
    /// Per-gate error budgets: a gate over budget is skipped (auto-disabled) this request.
    pub health: &'a GateHealthRegistry,
    /// The base request; its `model` is overwritten per rung.
    pub base_request: &'a ModelRequest,
    /// Provider lookup.
    pub providers: &'a ProviderRegistry,
    /// BYOK credentials for this request.
    pub auth: &'a Auth,
    /// Price table for cost + counterfactual math.
    pub prices: &'a PriceTable,
    /// Per-request USD cap (`None` = uncapped).
    pub budget_per_request_usd: Option<f64>,
    /// What a cap that stops escalation does (`[budget] on_exhausted`).
    pub on_exhausted: OnExhausted,
    /// What a refusal does to the ladder (`[[route]] on_refusal`).
    pub on_refusal: OnRefusal,
    /// Session and day caps, checked before every upstream call. `None` = neither applies.
    pub hold: Option<&'a crate::budget::Hold>,
    /// Hard ceiling on rungs attempted this request.
    pub max_rungs: u32,
    /// Same-rung retries of an upstream 429 before failing over.
    pub rate_limit_retries: u32,
    /// Most time one rung may wait between those retries.
    pub rate_limit_max_wait: Duration,
    /// Prefetch depth: fire this many rungs ahead concurrently while gating in ladder order.
    /// `0` = serial (the default): one call at a time, byte-identical to the original engine.
    pub speculation: u32,
    /// Calibrated conformal serve threshold (SPEC §10.1): a rung serves iff its aggregate gate
    /// score is `>=` this value. `None` (the default) keeps the original rule — serve iff the
    /// aggregate gate verdict is `Pass` — byte-identical to the original engine.
    pub serve_threshold: Option<f64>,
    /// Elastic verification (ADR 0008 Phase 3): when `Some`, gates named in
    /// [`ElasticConfig::expensive_gates`] are *skipped* on a serve whose visible-gate score clears
    /// the calibrated threshold λ — the conformal bound authorizes the skip. `None` (the default)
    /// runs every gate on every serve, byte-identical to uniform verification. Serial engine only;
    /// the speculative engine ignores it (running more gates never weakens the bound).
    pub elastic: Option<&'a firstpass_core::config::ElasticConfig>,
    /// Where to stream the first rung's text (`stream = "window"`, ADR 0021). `None` = buffered.
    /// Serial engine only; the speculative engine ignores it and answers buffered.
    pub window: Option<&'a Window>,
    /// Feature vector routed on (recorded in the trace).
    pub features: Features,
    /// Index of the first ladder rung to attempt this request (predict-to-start).
    ///
    /// `0` = today's default (every rung eligible). Bandit may set this higher to skip rungs
    /// that are observed to almost always fail for this context. The gate still verifies the
    /// chosen rung's output — prediction only affects where we *start*, never what we *serve*.
    /// If the predicted start rung fails the gate the ladder continues upward as normal; there
    /// is no downward retry (would re-spend money without new information).
    pub start_rung: u32,
    /// The caller named `start_rung` (`x-firstpass-model`): it runs or nothing does.
    pub pinned: bool,
    /// Tenant id.
    pub tenant_id: String,
    /// Session id.
    pub session_id: String,
    /// Salted prompt hash (never the raw prompt).
    pub prompt_hash: String,
    /// Wire API label, e.g. `"anthropic.messages"`.
    pub api: String,
    /// Policy identity, e.g. `"static-ladder@v0"`.
    pub policy_id: String,
}

/// Run the enforce-mode ladder and produce both the outcome and its audit trace.
///
/// The trace's `prev_hash` is left as [`GENESIS_HASH`]; the trace-store writer overwrites it with
/// the real chain head when persisting (keeping the single-writer chain invariant).
/// Run whichever engine is configured, then apply last-resort condensing if the whole ladder
/// overflowed.
///
/// Lives above the engine choice rather than inside one of them, because a feature that silently
/// does nothing under speculation is worse than one that is absent — the config would read as
/// enabled and the receipts would show requests failing anyway.
async fn run_ladder(ctx: &EnforceCtx<'_>) -> LadderRun {
    let run = if ctx.speculation == 0 {
        run_serial(ctx).await
    } else {
        run_speculative(ctx).await
    };

    // Every rung overflowed and nothing was served. The ladder is exhausted, so the choice is no
    // longer "faithful answer vs degraded answer" — it is "degraded answer vs no answer".
    //
    // Re-running with `condense: None` is what makes this provably terminate: the retry cannot
    // condense again, no matter what the provider says.
    let Some(cfg) = ctx.condense else { return run };
    if run.served_rung.is_some()
        || run.stream_ended.is_some()
        || (run.attempts.is_empty() && !run.skipped.iter().any(too_small))
        || !run.attempts.iter().all(overflowed)
    {
        return run;
    }
    let Some(c) = crate::condense::condense(ctx.base_request, cfg.keep_head, cfg.keep_tail) else {
        return run;
    };
    tracing::info!(
        dropped = c.dropped,
        "context overflowed every rung; retrying once with the middle condensed"
    );
    let retry_ctx = EnforceCtx {
        condense: None,
        base_request: &c.request,
        features: ctx.features.clone(),
        tenant_id: ctx.tenant_id.clone(),
        session_id: ctx.session_id.clone(),
        prompt_hash: ctx.prompt_hash.clone(),
        api: ctx.api.clone(),
        policy_id: ctx.policy_id.clone(),
        ladder: ctx.ladder,
        gates: ctx.gates,
        health: ctx.health,
        providers: ctx.providers,
        auth: ctx.auth,
        prices: ctx.prices,
        budget_per_request_usd: ctx.budget_per_request_usd,
        on_exhausted: ctx.on_exhausted,
        on_refusal: ctx.on_refusal,
        hold: ctx.hold,
        max_rungs: ctx.max_rungs,
        rate_limit_retries: ctx.rate_limit_retries,
        rate_limit_max_wait: ctx.rate_limit_max_wait,
        speculation: ctx.speculation,
        serve_threshold: ctx.serve_threshold,
        elastic: ctx.elastic,
        // Only the first call streams, and it was made.
        window: None,
        // Retry on the rung with the largest window, unless the caller named another.
        start_rung: if ctx.pinned {
            ctx.start_rung
        } else {
            (ctx.ladder.len().saturating_sub(1)) as u32
        },
        pinned: ctx.pinned,
    };
    let mut retry = Box::pin(run_ladder(&retry_ctx)).await;
    // The retry is rebuilt from the normalized fields, without the middle of the history.
    let ((), condensed) = crate::loss::collect(|| {
        crate::loss::record(crate::loss::Kind::HistoryCondensed, c.dropped, None);
        if let Some(raw) = ctx.base_request.raw.as_object() {
            crate::loss::dropped_fields(
                raw,
                &[
                    "model",
                    "messages",
                    "input",
                    "instructions",
                    "system",
                    "tools",
                    "max_tokens",
                    "max_completion_tokens",
                    "max_output_tokens",
                ],
            );
            let markers = crate::loss::cache_markers(&ctx.base_request.raw);
            crate::loss::record(crate::loss::Kind::CacheControlDropped, markers, None);
        }
    });
    for a in &mut retry.attempts {
        crate::loss::merge(&mut a.losses, condensed.iter().cloned());
    }
    // Keep the overflow attempts on the receipt: they are WHY the answer is condensed, and a
    // record that hid them would show a served response with no explanation for the elision.
    let mut merged = run.attempts;
    merged.append(&mut retry.attempts);
    LadderRun {
        attempts: merged,
        skipped: run.skipped.into_iter().chain(retry.skipped).collect(),
        spent: run.spent + retry.spent,
        gate_cost_total: run.gate_cost_total + retry.gate_cost_total,
        best: retry.best,
        served_rung: retry.served_rung,
        hard_error: retry.hard_error,
        rejected: retry.rejected,
        rate_limits: RateLimits {
            count: run.rate_limits.count + retry.rate_limits.count,
            retry_after: retry.rate_limits.retry_after,
        },
        elastic: retry.elastic,
        budget_stop: retry.budget_stop,
        stream_ended: retry.stream_ended,
    }
}

pub async fn route_enforce(ctx: EnforceCtx<'_>) -> (EngineOutcome, Trace) {
    // Speculation is off by default (serial); the serial path is the original, proven engine, left
    // untouched. Both paths produce the same ladder state; only the tail (serve + trace) is shared.
    let LadderRun {
        attempts,
        spent,
        gate_cost_total,
        best,
        mut served_rung,
        hard_error,
        rejected,
        rate_limits,
        elastic,
        budget_stop,
        skipped,
        stream_ended,
    } = run_ladder(&ctx).await;
    // A cap stopped the ladder before anything passed: refuse if the operator asked for errors,
    // or if there is no attempt to serve.
    let refused = budget_stop.filter(|_| {
        served_rung.is_none() && (ctx.on_exhausted == OnExhausted::Error || best.is_none())
    });

    // Decide what to serve.
    let (outcome, served_from, served_tokens) = match (served_rung, &best) {
        (Some(_), Some((_, resp))) => (
            EngineOutcome::Served(resp.clone()),
            ServedFrom::Attempt,
            resp.usage(),
        ),
        (None, Some((idx, resp))) => {
            // No pass, but we produced output: serve the best (highest) attempt seen.
            served_rung = Some(*idx);
            (
                EngineOutcome::Served(resp.clone()),
                ServedFrom::BestAttempt,
                resp.usage(),
            )
        }
        (_, None) => {
            // A withheld response outranks a relayable rejection: falling back to passthrough
            // would hand the client an ungated answer in place of the one the guard blocked.
            let withheld = attempts.iter().any(|a| is_blocked(&ctx, &a.gates));
            let outcome = if withheld {
                EngineOutcome::Failed(WITHHELD_BY_GUARD.to_owned())
            } else if !attempts.is_empty() && rate_limits.count == attempts.len() {
                EngineOutcome::RateLimited(rate_limits.retry_after)
            } else if (!attempts.is_empty() || skipped.iter().any(too_small))
                && attempts.iter().all(overflowed)
            {
                // Every rung was tried or sized, and none fits.
                EngineOutcome::Rejected(UpstreamRejection::ContextOverflow)
            } else {
                // A relayable rejection is the outcome only when it is the whole story, in
                // whatever order the rungs answered.
                let fits_none =
                    |a: &Attempt| overflowed(a) || rejected.iter().any(|r| r.rung == a.rung);
                match hard_error {
                    Some(EngineOutcome::Rejected(r))
                        if r.is_relayable() && rejected.len() != attempts.len() =>
                    {
                        if attempts.iter().all(fits_none) {
                            // Shortening the conversation is what can still help.
                            EngineOutcome::Rejected(UpstreamRejection::ContextOverflow)
                        } else {
                            // The rung that failed in passing might serve a retry.
                            EngineOutcome::Failed("all rungs failed".to_owned())
                        }
                    }
                    Some(outcome) => {
                        if matches!(outcome, EngineOutcome::Rejected(r) if r.is_relayable()) {
                            crate::note::passed_over(skipped.iter().cloned().chain(rejected));
                        }
                        outcome
                    }
                    None => EngineOutcome::Failed("all rungs failed".to_owned()),
                }
            };
            (outcome, ServedFrom::Error, TokenUse::default())
        }
    };

    let (outcome, served_from, served_tokens) = match refused {
        Some(cap) => {
            served_rung = None;
            (
                EngineOutcome::OverBudget(cap),
                ServedFrom::Error,
                TokenUse::default(),
            )
        }
        None => (outcome, served_from, served_tokens),
    };
    // What the receipt says was served stands (a prefix of a failed attempt is a best attempt), but
    // there is no whole answer to hand over.
    let outcome = stream_ended.map_or(outcome, EngineOutcome::StreamEnded);

    // Counterfactual: what the top rung would have cost for the served token counts, assuming its
    // prompt cache would have been as warm (see `PriceTable::baseline_usd`).
    let top_model = ctx.ladder.last().map(String::as_str).unwrap_or_default();
    let baseline = ctx
        .prices
        .baseline_usd(top_model, served_tokens)
        .unwrap_or(spent);

    let total_latency_ms = attempts.iter().map(|a| a.latency_ms).sum();
    let escalations = attempts.len().saturating_sub(1) as u32;
    // A cost with no usage is the worst case of a call that was cut or given up on.
    let cost_estimated = attempts
        .iter()
        .any(|a| a.cost_usd > 0.0 && a.in_tokens + a.cache_read_tokens + a.out_tokens == 0);

    let mut trace = Trace {
        trace_id: Uuid::now_v7(),
        prev_hash: GENESIS_HASH.to_owned(),
        tenant_id: ctx.tenant_id,
        session_id: ctx.session_id,
        ts: Timestamp::now(),
        mode: Mode::Enforce,
        policy: PolicyRef {
            id: ctx.policy_id,
            explore: false,
            propensity: None, // patched by handle_enforce when exploration is configured
            mode_profile: None, // patched by handle_enforce when routing_mode != Balanced
        },
        request: RequestInfo {
            api: ctx.api,
            prompt_hash: ctx.prompt_hash,
            features: ctx.features,
            cache_key: None,
        },
        attempts,
        deferred: vec![],
        final_: FinalOutcome {
            ttfb_ms: None,
            served_rung,
            served_from,
            total_cost_usd: spent,
            gate_cost_usd: gate_cost_total,
            total_latency_ms,
            escalations,
            counterfactual_baseline_usd: baseline,
            savings_usd: 0.0,
            cache_source: None,
            cache_similarity: None,
            budget_stop,
            breaker: None,
        },
        probe: None,
        rollout: None,
        shadow: None,
        route_ix: None,
        predicted_pass: None,
        decision_prior: None,
        elastic,
        risk: None,
        experiment: None,
        upstream_provider: String::new(),
        key_id: None,
        ungated_reason: None,
        skipped_rungs: skipped,
        session_pin: None,
        replica: None,
        stream_window: ctx.window.and_then(Window::take_record),
        client_gone: false,
        cost_estimated,
        price_sources: ctx.prices.sources(ctx.ladder.iter().map(String::as_str)),
        audit: None,
    };
    trace.recompute_savings();
    (outcome, trace)
}

/// The rung's provider said the prompt does not fit its context window.
fn overflowed(a: &Attempt) -> bool {
    a.gates
        .iter()
        .any(|g| g.reason.as_deref() == Some(reason::CONTEXT_OVERFLOW))
}

/// The rung and status behind a rejection that [`UpstreamRejection::is_relayable`], for the receipt
/// of the relay that may follow.
fn rejected_rung(
    outcome: &EngineOutcome,
    err: &ProviderError,
    rung: u32,
    model: &str,
) -> Option<SkippedRung> {
    match (outcome, err) {
        (EngineOutcome::Rejected(r), ProviderError::Http { status, .. }) if r.is_relayable() => {
            Some(SkippedRung {
                rung,
                model: model.to_owned(),
                reason: format!("rejected_{status}"),
            })
        }
        _ => None,
    }
}

/// Passed over because the prompt does not fit its window, not for another reason.
fn too_small(s: &SkippedRung) -> bool {
    s.reason == reason::CONTEXT_OVERFLOW
}

/// The ladder state both engine variants produce; the shared tail turns it into a served outcome
/// and audit trace. `spent`/`gate_cost_total` are running USD totals; `best` is the highest attempt
/// that produced gradable output; `served_rung` is `Some` only when a gate actually passed.
struct LadderRun {
    attempts: Vec<Attempt>,
    spent: f64,
    gate_cost_total: f64,
    best: Option<(u32, ModelResponse)>,
    served_rung: Option<u32>,
    hard_error: Option<EngineOutcome>,
    /// Rungs whose provider gave a rejection that [`UpstreamRejection::is_relayable`].
    rejected: Vec<SkippedRung>,
    rate_limits: RateLimits,
    /// Elastic verification decision on the served (or last-attempted) rung, `None` when elastic is
    /// off. Recorded on the trace so an auditor sees *why* the expensive gates were skipped or run.
    elastic: Option<ElasticDecision>,
    /// Rungs not called because the request could not fit them.
    skipped: Vec<SkippedRung>,
    /// The cap that kept a further rung from being called.
    budget_stop: Option<BudgetCap>,
    /// A window-streamed answer ended without anything to serve.
    stream_ended: Option<WindowOutcome>,
}

/// Attempts that ended in a 429 after retries, and the shortest `retry-after` among them.
#[derive(Default)]
struct RateLimits {
    count: usize,
    retry_after: Option<Duration>,
}

impl RateLimits {
    fn record(&mut self, err: &ProviderError) {
        if let ProviderError::Http {
            status: 429,
            retry_after,
            ..
        } = err
        {
            self.count += 1;
            self.retry_after = self.retry_after.into_iter().chain(*retry_after).min();
        }
    }
}

/// The shared serve decision (SPEC §10.1), used by both [`run_serial`] and [`run_speculative`] so
/// they can never disagree.
///
/// - `serve_threshold == None` (the default): serve iff the aggregate gate verdict is `Pass` —
///   byte-identical to the original engine.
/// - `serve_threshold == Some(t)`: serve iff the rung's aggregate gate score is `>= t`, regardless
///   of verdict — a calibrated conformal threshold overrides the pass/fail cutoff. The score is
///   computed by [`gate_score`], the same mean-of-numeric-gate-scores rule `calibrate` uses so
///   calibration and serving agree.
fn should_serve(
    serve_threshold: Option<f64>,
    gate_results: &[GateResult],
    verdict: Verdict,
) -> bool {
    match serve_threshold {
        None => verdict == Verdict::Pass,
        Some(t) => gate_score(gate_results, verdict) >= t,
    }
}

/// True when an attempt FAILED a gate marked blocking (`[guard] block_on_fail`, ADR 0015).
///
/// Such an attempt is never served and never becomes the best attempt, so it cannot reach the
/// client, the verified cache (only served passes are offered), or the best-attempt fallback.
/// Only a `Fail` blocks: an Abstain from a blocking gate follows its `on_abstain` policy. Applied
/// after the serve rule so it overrides `serve_threshold` and elastic `ServeSkip` alike.
fn is_blocked(ctx: &EnforceCtx<'_>, gate_results: &[GateResult]) -> bool {
    gate_results.iter().any(|r| {
        r.verdict == Verdict::Fail
            && ctx
                .gates
                .iter()
                .any(|g| g.blocks_on_fail() && g.id() == r.gate_id)
    })
}

/// Apply the stop-reason rules on top of the serve decision: `(serve, verdict, halt)`, where
/// `halt` ends the ladder and hands the client this answer as the best attempt.
///
/// - **Refusal**, `on_refusal = "serve"` (default): halt, verdict `Abstain`. A pricier model is not
///   asked to overrule a refusal unless the operator says so, and it is neither a pass (so it is
///   not cached) nor a quality failure. `"escalate"`: a `Fail`, so the ladder climbs.
/// - **Paused turn**: serve it if the gates pass; if not, halt with `Abstain`, because only the
///   client can continue the turn and another model would start it over.
/// - Anything else, and any answer a blocking guard gate withheld: unchanged.
fn settle_stop(
    ctx: &EnforceCtx<'_>,
    resp: &ModelResponse,
    blocked: bool,
    serve: bool,
    verdict: Verdict,
) -> (bool, Verdict, bool) {
    match resp.stop_reason() {
        _ if blocked => (serve, verdict, false),
        Some(StopReason::Refusal) => match ctx.on_refusal {
            OnRefusal::Serve => (false, Verdict::Abstain, true),
            OnRefusal::Escalate => (false, Verdict::Fail, false),
        },
        Some(StopReason::PauseTurn) if !serve => (false, Verdict::Abstain, true),
        _ => (serve, verdict, false),
    }
}

/// Why nothing was served when a blocking gate withheld output. Generic on purpose: it reaches
/// logs, and the client only ever sees the engine-error body.
pub const WITHHELD_BY_GUARD: &str = "response withheld by a blocking guard gate";

/// Why an answer that will not be served fell short, for a windowed receipt.
fn shortfall(violation: Option<&'static str>, refused: bool, verdict: Verdict) -> &'static str {
    violation.unwrap_or(match verdict {
        // `on_refusal = "escalate"`: whatever the gates said, the refusal is what failed it.
        _ if refused => "refused",
        Verdict::Fail => "gate_failed",
        Verdict::Abstain => "gate_abstained",
        Verdict::Pass => "below_serve_threshold",
    })
}

/// Evaluate the gates for which `include(id)` holds, concurrently, skipping any the error budget
/// has auto-disabled and feeding each outcome back to the budget. Results are in ladder order.
/// Every included gate runs (no short-circuit), so the elastic two-phase split (visible gates,
/// then expensive gates only if the middle is ambiguous) is two calls, and stays staged.
async fn eval_gates(
    ctx: &EnforceCtx<'_>,
    req: &ModelRequest,
    resp: &ModelResponse,
    include: impl Fn(&str) -> bool,
) -> Vec<GateResult> {
    let active: Vec<&dyn Gate> = ctx
        .gates
        .iter()
        .map(AsRef::as_ref)
        .filter(|g| include(g.id()))
        .filter(|g| {
            let enabled = ctx.health.enabled(&ctx.tenant_id, g.id());
            if !enabled {
                tracing::warn!(gate = %g.id(), "skipping auto-disabled gate");
            }
            enabled
        })
        .collect();
    let Some(out) = within_grace(evaluate_all(&active, req, resp)).await else {
        // Nobody is waiting for the verdict, and no gate is at fault.
        let abstain = |g: &&dyn Gate| GateResult::abstain(g.id(), reason::CLIENT_DISCONNECTED, 0);
        return active.iter().map(abstain).collect();
    };
    for (g, r) in active.iter().zip(&out) {
        ctx.health
            .record(&ctx.tenant_id, g.id(), r.verdict == Verdict::Abstain);
    }
    out
}

/// Outcome of re-running the route's gates against a cached answer for a new request.
#[derive(Debug)]
pub struct Regate {
    /// What was checked, as a receipt attempt: the cached model, zero model cost, the real gate
    /// results.
    pub attempt: Attempt,
    /// Gate spend (judge/consistency calls), already inside `attempt.gates`.
    pub gate_cost_usd: f64,
    /// Whether the answer clears the same serve rule a fresh attempt would face.
    pub serve: bool,
}

/// Re-gate a cached `resp` against the NEW request (`ctx.base_request`) for a similarity hit.
///
/// Uses [`eval_gates`] (all gates, no elastic skipping: a skipped gate would weaken the check) and
/// [`should_serve`], the same rule `run_serial` applies, so the two cannot disagree.
pub async fn regate_cached(ctx: &EnforceCtx<'_>, resp: &ModelResponse) -> Regate {
    let start = Instant::now();
    let mut req = ctx.base_request.clone();
    req.model = resp.model.clone();
    let gate_results = eval_gates(ctx, &req, resp, |_| true).await;
    let gate_ms = (!gate_results.is_empty()).then(|| elapsed_ms(start));
    let fail_closed: std::collections::HashSet<&str> = ctx
        .gates
        .iter()
        .filter(|g| g.abstain_fails_closed())
        .map(|g| g.id())
        .collect();
    let verdict = aggregate_with_policy(&gate_results, &fail_closed);
    // A similar hit is only as good as a check that read THIS request. `eval_gates` skips an
    // auto-disabled gate and a fail-open Abstain still aggregates to Pass, so require that at
    // least one request-reading gate actually ran and passed.
    let request_checked = ctx.gates.iter().any(|g| {
        g.reads_request_text()
            && gate_results
                .iter()
                .any(|r| r.gate_id == g.id() && r.verdict == Verdict::Pass)
    });
    // A blocking gate's Fail withholds a cached answer exactly as it withholds a fresh one
    // (ADR 0015), which matters under `serve_threshold`, where a Fail verdict can still serve.
    let serve = request_checked
        && !is_blocked(ctx, &gate_results)
        && should_serve(ctx.serve_threshold, &gate_results, verdict);
    let gate_cost_usd: f64 = gate_results.iter().map(|g| g.cost_usd).sum();
    let rung = ctx
        .ladder
        .iter()
        .position(|m| *m == resp.model)
        .unwrap_or(0) as u32;
    let provider = ModelRef::parse(&resp.model)
        .map(|m| m.provider)
        .unwrap_or_else(|_| "unknown".to_owned());
    Regate {
        attempt: Attempt {
            rung,
            model: resp.model.clone(),
            provider,
            in_tokens: 0,
            cache_write_tokens: 0,
            cache_write_1h_tokens: 0,
            stop_reason: None,
            cache_read_tokens: 0,
            out_tokens: 0,
            cost_usd: 0.0,
            latency_ms: elapsed_ms(start),
            gate_ms,
            gates: gate_results,
            verdict,
            truncated: false,
            rate_limit_retries: 0,
            losses: Vec::new(),
            reported_model: resp.reported_model(),
        },
        gate_cost_usd,
        serve,
    }
}

/// Serial engine: one rung at a time — call, gate, serve the first pass, escalate on fail. This is
/// the original, proven loop; `speculation == 0` routes here unchanged.
/// Put what each dispatched rung lost on its attempt: its own wire losses, plus the inbound
/// translation's unless the rung was sent the client's native Responses body.
fn attach_losses(
    ctx: &EnforceCtx<'_>,
    attempts: &mut [Attempt],
    mut lost: HashMap<u32, Vec<LossEntry>>,
) {
    let native = crate::responses::is_responses_body(&ctx.base_request.raw);
    let inbound = if native {
        Vec::new()
    } else {
        crate::note::inbound_losses()
    };
    for a in attempts {
        if let Some(wire) = lost.remove(&a.rung) {
            crate::loss::merge(&mut a.losses, inbound.iter().cloned());
            crate::loss::merge(&mut a.losses, wire);
        }
    }
}

/// Charge the caps the worst case of a call to `model` that was sent and whose answer was never
/// read. Its attempt on the receipt records no cost.
fn hold_lost(ctx: &EnforceCtx<'_>, model: &str, called: &Result<ModelResponse, ProviderError>) {
    if let (Some(hold), Err(e)) = (ctx.hold, called)
        && e.may_be_billed()
    {
        hold.cancelled(billable(ctx, model));
    }
}

/// What to hold a call to `model` at: nothing (`""`) when its provider will be sent no credential,
/// so that a call it can only refuse does not use up a cap others share.
fn billable<'m>(ctx: &EnforceCtx<'_>, model: &'m str) -> &'m str {
    let provider = ModelRef::parse(model).ok();
    let provider = provider.and_then(|m| ctx.providers.get(&m.provider));
    match provider {
        Some(p) if p.lacks_credential(ctx.auth) => "",
        _ => model,
    }
}

/// What the receipt of a call to `model` says it cost when its client left and it was given up on.
fn abandoned_cost(ctx: &EnforceCtx<'_>, model: &str) -> f64 {
    let grant = ctx.auth.grant.as_ref();
    let floor = grant.and_then(|g| g.floor_of(Some(model))).unwrap_or(0.0);
    let model = billable(ctx, model);
    let own = ctx.hold.map(|h| h.estimate(model)).or_else(|| {
        let body = serde_json::to_vec(&ctx.base_request.raw).ok()?;
        let floors = crate::vk::floors(ctx.prices, std::iter::once(model), &body, 0).ok()?;
        floors.get(model).copied()
    });
    own.unwrap_or(0.0).max(floor)
}

async fn run_serial(ctx: &EnforceCtx<'_>) -> LadderRun {
    let mut lost: HashMap<u32, Vec<LossEntry>> = HashMap::new();
    let mut attempts: Vec<Attempt> = Vec::new();
    let mut spent = 0.0_f64;
    let mut gate_cost_total = 0.0_f64;
    let mut best: Option<(u32, ModelResponse)> = None;
    let mut served_rung: Option<u32> = None;
    let mut hard_error: Option<EngineOutcome> = None;
    let mut rejected = Vec::new();
    let mut rate_limits = RateLimits::default();
    // Elastic decision on the most recent rung; on serve this is the served rung's decision, which
    // is what the trace records. Stays `None` while elastic is off.
    let mut last_elastic: Option<ElasticDecision> = None;
    let mut budget_stop: Option<BudgetCap> = None;
    let mut stream_ended: Option<WindowOutcome> = None;

    let (rungs, skipped) = eligible_rungs(ctx);
    for (pos, &j) in rungs.iter().enumerate() {
        if note::client_gone() {
            // Nothing new for a client that has left (see `crate::detach`).
            best = None;
            stream_ended = Some(WindowOutcome::ClientDisconnected);
            break;
        }
        let idx = j as u32;
        let model_str = &ctx.ladder[j];
        let start = Instant::now();

        // Resolve provider from `provider/model`. A missing provider/malformed ref is treated as
        // a failover-eligible abstain: record it and try the next rung rather than hard-failing.
        let provider = match ModelRef::parse(model_str) {
            Ok(m) => ctx.providers.get(&m.provider),
            Err(_) => None,
        };
        let Some(provider) = provider else {
            let ms = elapsed_ms(start);
            attempts.push(abstain_attempt(
                idx,
                model_str,
                "unknown",
                reason::PROVIDER_ERROR,
                ms,
            ));
            continue;
        };

        if let Some(hold) = ctx.hold {
            if let Err(cap) = hold.reserve(billable(ctx, model_str), spent) {
                budget_stop = Some(cap);
                break;
            }
            hold.sent();
        }

        let mut req = ctx.base_request.clone();
        req.model = model_str.clone();

        // Only the first call can stream: whatever is sent has to be the start of the answer.
        // A batch cannot be taken back once submitted, and other rungs may not stream at all: those
        // are buffered calls, which a client that leaves does not cancel.
        let batch = firstpass_core::cost::split_rung(model_str).2;
        let window = ctx
            .window
            .filter(|_| pos == 0 && !batch && provider.streams());
        let call = call_rung(
            provider.as_ref(),
            &req,
            ctx.auth,
            ctx.rate_limit_retries,
            ctx.rate_limit_max_wait,
            window,
        );
        let called = match window {
            None => within_grace(call).await,
            // Dropping the call closes its connection, which cancels it upstream.
            Some(w) => tokio::select! {
                biased;
                out = call => (!w.is_gone()).then_some(out),
                () = w.client_gone() => None,
            },
        };
        // What is recorded when the provider may bill a call and its usage never arrived.
        let worst = |w: &Window| w.worst_case(model_str, ctx.auth.grant.as_deref());
        let Some((called, retries, losses)) = called else {
            let ms = elapsed_ms(start);
            let cost_usd = match window {
                Some(w) if !w.may_be_billed() => 0.0,
                Some(w) => worst(w),
                None => abandoned_cost(ctx, model_str),
            };
            spent += cost_usd;
            let outcome = WindowOutcome::ClientDisconnected;
            if let Some(w) = window.filter(|w| w.is_open()) {
                w.record(outcome, None, cost_usd > 0.0);
            }
            attempts.push(Attempt {
                cost_usd,
                ..abstain_attempt(
                    idx,
                    model_str,
                    provider.id(),
                    reason::CLIENT_DISCONNECTED,
                    ms,
                )
            });
            stream_ended = Some(outcome);
            break;
        };
        lost.insert(idx, losses);
        // From here only a call that did stream is special; otherwise this rung was buffered.
        let window = window.filter(|w| w.is_open());
        if window.is_none() {
            // A stream that broke is on the receipt at its worst case.
            hold_lost(ctx, model_str, &called);
        }
        match (called, window) {
            (Err(err), Some(w)) => {
                // The stream broke or ended early. Whatever arrived is never gated, so it can
                // never pass, and it was billed.
                tracing::warn!(%err, model = %model_str, "window stream did not finish");
                let cost_usd = worst(w);
                spent += cost_usd;
                let outcome = WindowOutcome::UpstreamCut;
                w.record(outcome, Some(w.cut_reason()), true);
                attempts.push(Attempt {
                    cost_usd,
                    rate_limit_retries: retries,
                    ..abstain_attempt(
                        idx,
                        model_str,
                        provider.id(),
                        reason::PROVIDER_ERROR,
                        elapsed_ms(start),
                    )
                });
                if w.has_released() {
                    stream_ended = Some(outcome);
                    break;
                }
                if let Some(cap) = ctx.budget_per_request_usd
                    && spent >= cap
                    && pos + 1 < rungs.len()
                {
                    budget_stop = Some(BudgetCap::PerRequestUsd);
                    break;
                }
            }
            (Err(err), None) if err.is_failover_eligible() => {
                // Transport / 429 / 5xx: abstain and fail over to the next rung.
                let ms = elapsed_ms(start);
                rate_limits.record(&err);
                attempts.push(Attempt {
                    rate_limit_retries: retries,
                    ..abstain_attempt(idx, model_str, provider.id(), reason::PROVIDER_ERROR, ms)
                });
                continue;
            }
            (Err(err), None) => {
                let ms = elapsed_ms(start);
                // A prompt that does not fit THIS rung is not a broken request — the rung above
                // may have a window twice the size. Climb instead of aborting, and record the
                // reason as capacity so it is not pooled with quality failures in the statistics.
                if is_context_overflow(&err) {
                    attempts.push(abstain_attempt(
                        idx,
                        model_str,
                        provider.id(),
                        reason::CONTEXT_OVERFLOW,
                        ms,
                    ));
                    continue;
                }
                let (outcome, climb) =
                    hard_error_outcome(&err, provider.as_ref(), ctx.base_request);
                attempts.push(abstain_attempt(
                    idx,
                    model_str,
                    provider.id(),
                    reason::PROVIDER_ERROR,
                    ms,
                ));
                rejected.extend(rejected_rung(&outcome, &err, idx, model_str));
                hard_error = Some(outcome);
                if climb {
                    continue;
                }
                break;
            }
            (Ok(resp), window) => {
                let ms = elapsed_ms(start);
                // Cache-aware: prompt-cache traffic bills at its own rates, and counting only
                // `in_tokens` understates a cached request by orders of magnitude (a 190k cached
                // prefix reports ~20 input tokens). `[budget]` is fed by this same total.
                let model_cost = ctx
                    .prices
                    .cost_usd_with_cache(model_str, resp.usage())
                    .unwrap_or(0.0);
                // A stream can end well and still never report usage.
                let unmetered = window.filter(|_| resp.usage() == TokenUse::default());
                let model_cost = unmetered.map_or(model_cost, worst);
                spent += model_cost;

                // Which gate ids elastic may skip. Elastic off ⇒ empty ⇒ every gate is "visible"
                // and phase 1 below runs all of them: byte-identical to the original single pass.
                let expensive: &[String] = ctx
                    .elastic
                    .map_or(&[][..], |e| e.expensive_gates.as_slice());
                let is_expensive = |id: &str| expensive.iter().any(|x| x == id);

                let fail_closed: std::collections::HashSet<&str> = ctx
                    .gates
                    .iter()
                    .filter(|g| g.abstain_fails_closed())
                    .map(|g| g.id())
                    .collect();

                // Phase 1: the visible (cheap, always-run) gates, concurrently, with
                // auto-disabled ones skipped by the health budget.
                let gate_start = Instant::now();
                let mut gate_results = eval_gates(ctx, &req, &resp, |id| !is_expensive(id)).await;

                // Phase 2 (elastic only): the three-regime rule (ADR 0008). The visible-gate score
                // is the same aggregate `calibrate` fit λ against, so serving and calibration agree.
                let mut elastic_decision: Option<ElasticDecision> = None;
                if let Some(el) = ctx.elastic {
                    let vis_verdict = aggregate_with_policy(&gate_results, &fail_closed);
                    let signal = gate_score(&gate_results, vis_verdict);
                    let action = if signal >= el.lambda {
                        // Cleared λ → the conformal bound authorizes serving without the expensive
                        // gates.
                        ElasticAction::ServeSkip
                    } else if signal <= 0.0 {
                        // Visible floor → doomed; escalate without paying for expensive gates here.
                        ElasticAction::EscalateNow
                    } else {
                        // Ambiguous middle → run the expensive gates and let the gate decide.
                        let mut exp = eval_gates(ctx, &req, &resp, &is_expensive).await;
                        gate_results.append(&mut exp);
                        ElasticAction::Verified
                    };
                    elastic_decision = Some(ElasticDecision {
                        action,
                        signal,
                        lambda: el.lambda,
                        alpha: el.alpha,
                        delta: el.delta,
                        calibration_id: el.calibration_id.clone(),
                    });
                }

                let gate_ms = (!gate_results.is_empty()).then(|| elapsed_ms(gate_start));
                let gc: f64 = gate_results.iter().map(|g| g.cost_usd).sum();
                gate_cost_total += gc;
                spent += gc;

                let verdict = aggregate_with_policy(&gate_results, &fail_closed);
                // ServeSkip already cleared λ over the visible gates → serve without the expensive
                // ones. Every other case (incl. elastic off) uses the normal rule over whatever
                // gates ran: EscalateNow's visible Fail won't serve, Verified saw the full set.
                let blocked = is_blocked(ctx, &gate_results);
                let serve = !blocked
                    && if matches!(
                        elastic_decision.as_ref().map(|d| d.action),
                        Some(ElasticAction::ServeSkip)
                    ) {
                        true
                    } else {
                        should_serve(ctx.serve_threshold, &gate_results, verdict)
                    };
                let violation = window.and_then(|w| w.violation(&resp));
                let refused = resp.stop_reason() == Some(StopReason::Refusal);
                let (serve, verdict, halt) = match violation {
                    Some(_) => (false, Verdict::Fail, false),
                    None => settle_stop(ctx, &resp, blocked, serve, verdict),
                };
                last_elastic = elastic_decision;
                attempts.push(Attempt {
                    losses: Vec::new(),
                    reported_model: resp.reported_model(),
                    rung: idx,
                    model: model_str.clone(),
                    provider: provider.id().to_owned(),
                    in_tokens: resp.in_tokens,
                    cache_write_tokens: resp.cache_write_tokens,
                    cache_write_1h_tokens: resp.usage().cache_write_1h,
                    stop_reason: resp.stop_reason().map(|r| r.as_str().to_owned()),
                    cache_read_tokens: resp.cache_read_tokens,
                    out_tokens: resp.out_tokens,
                    cost_usd: model_cost,
                    latency_ms: ms,
                    gate_ms,
                    gates: gate_results,
                    verdict,
                    truncated: resp.truncated(),
                    rate_limit_retries: retries,
                });
                // A blocked attempt must not become the best-attempt fallback.
                if !blocked {
                    best = Some((idx, resp));
                }

                if let Some(w) = window {
                    let short = Some(shortfall(violation, refused, verdict));
                    let (outcome, why) = if serve || halt {
                        (WindowOutcome::Completed, None)
                    } else if w.has_released() {
                        // Another model's answer cannot follow this one's opening words.
                        stream_ended = Some(WindowOutcome::FailedAfterRelease);
                        (WindowOutcome::FailedAfterRelease, short)
                    } else {
                        (WindowOutcome::Held, short)
                    };
                    w.record(outcome, why, unmetered.is_some());
                }
                if serve {
                    served_rung = Some(idx);
                    break;
                }
                if stream_ended.is_some() {
                    break;
                }
                if halt {
                    break;
                }
                // Gate failed → escalate, unless the budget is already spent and a next rung exists.
                if let Some(cap) = ctx.budget_per_request_usd
                    && spent >= cap
                    && pos + 1 < rungs.len()
                {
                    budget_stop = Some(BudgetCap::PerRequestUsd);
                    break;
                }
            }
        }
    }

    attach_losses(ctx, &mut attempts, lost);
    LadderRun {
        attempts,
        spent,
        gate_cost_total,
        best,
        served_rung,
        hard_error,
        rejected,
        rate_limits,
        elastic: last_elastic,
        budget_stop,
        skipped,
        stream_ended,
    }
}

/// Speculative engine: prefetch up to `speculation` rungs ahead concurrently, but gate strictly in
/// ladder order and serve the first rung whose gate passes. The SERVED result is therefore
/// byte-identical to [`run_serial`] — only latency (prefetched rungs are already in flight) and
/// honest wasted spend (speculative calls that completed but weren't served) differ.
async fn run_speculative(ctx: &EnforceCtx<'_>) -> LadderRun {
    let mut lost: HashMap<u32, Vec<LossEntry>> = HashMap::new();
    let mut attempts: Vec<Attempt> = Vec::new();
    let mut spent = 0.0_f64;
    let mut gate_cost_total = 0.0_f64;
    let mut best: Option<(u32, ModelResponse)> = None;
    let mut served_rung: Option<u32> = None;
    let mut hard_error: Option<EngineOutcome> = None;
    let mut rejected = Vec::new();
    let mut rate_limits = RateLimits::default();
    let mut budget_stop: Option<BudgetCap> = None;
    let mut stream_ended: Option<WindowOutcome> = None;

    let (rungs, skipped) = eligible_rungs(ctx);
    let speculation = ctx.speculation as usize;
    let mut inflight: HashMap<usize, JoinHandle<RungCall>> = HashMap::new();

    let mut pos = 0;
    // `done` = a rung passed or hard-errored: stop consuming, then cancel/harvest the rest.
    let mut done = false;
    while pos < rungs.len() && !done {
        if note::client_gone() {
            // As in the serial engine. What was prefetched is cancelled below.
            best = None;
            stream_ended = Some(WindowOutcome::ClientDisconnected);
            break;
        }
        let idx = rungs[pos];
        // Fire the window [idx ..= idx+speculation] concurrently. The rung we must gate now (idx)
        // always fires; rungs ahead only while under budget, so speculation can't blow the cap.
        let window_end = (pos + speculation).min(rungs.len() - 1);
        for &j in &rungs[pos..=window_end] {
            if inflight.contains_key(&j) {
                continue;
            }
            if j > idx
                && let Some(cap) = ctx.budget_per_request_usd
                && spent >= cap
            {
                continue;
            }
            if let Some(hold) = ctx.hold {
                let committed = spent
                    + inflight
                        .keys()
                        .map(|&k| hold.estimate(billable(ctx, &ctx.ladder[k])))
                        .sum::<f64>();
                if let Err(cap) = hold.reserve(billable(ctx, &ctx.ladder[j]), committed) {
                    // Only the rung due now is a stop; one ahead is just not prefetched.
                    if j == idx {
                        budget_stop = Some(cap);
                    }
                    break;
                }
            }
            if let Some(handle) = spawn_rung(ctx, j) {
                if let Some(hold) = ctx.hold {
                    hold.sent();
                }
                inflight.insert(j, handle);
            }
        }
        if budget_stop.is_some() {
            break;
        }

        let model_str = &ctx.ladder[idx];
        let provider = match ModelRef::parse(model_str) {
            Ok(m) => ctx.providers.get(&m.provider),
            Err(_) => None,
        };
        let Some(provider) = provider else {
            // Malformed ref / unknown provider: abstain and fail over (no task was spawned).
            attempts.push(abstain_attempt(
                idx as u32,
                model_str,
                "unknown",
                reason::PROVIDER_ERROR,
                0,
            ));
            pos += 1;
            continue;
        };
        // Provider resolved ⇒ we spawned a task for `idx`; await it in strict ladder order.
        let Some(mut handle) = inflight.remove(&idx) else {
            attempts.push(abstain_attempt(
                idx as u32,
                model_str,
                provider.id(),
                reason::PROVIDER_ERROR,
                0,
            ));
            pos += 1;
            continue;
        };
        let t0 = Instant::now();
        let joined = within_grace(&mut handle).await;
        let ms = elapsed_ms(t0);
        let Some(joined) = joined else {
            handle.abort();
            let cost_usd = abandoned_cost(ctx, model_str);
            spent += cost_usd;
            attempts.push(Attempt {
                cost_usd,
                ..abstain_attempt(
                    idx as u32,
                    model_str,
                    provider.id(),
                    reason::CLIENT_DISCONNECTED,
                    ms,
                )
            });
            pos += 1;
            continue;
        };
        let (joined, retries) = match joined {
            Ok((called, retries, losses)) => {
                lost.insert(idx as u32, losses);
                hold_lost(ctx, model_str, &called);
                (Ok(called), retries)
            }
            Err(e) => {
                // The task panicked: its call may have been sent.
                if let Some(hold) = ctx.hold {
                    hold.cancelled(billable(ctx, model_str));
                }
                (Err(e), 0)
            }
        };

        match joined {
            // Task panicked or was aborted out from under us: treat as a transport abstain.
            Err(_) => {
                attempts.push(abstain_attempt(
                    idx as u32,
                    model_str,
                    provider.id(),
                    reason::PROVIDER_ERROR,
                    ms,
                ));
                pos += 1;
            }
            Ok(Err(err)) if err.is_failover_eligible() => {
                rate_limits.record(&err);
                attempts.push(Attempt {
                    rate_limit_retries: retries,
                    ..abstain_attempt(
                        idx as u32,
                        model_str,
                        provider.id(),
                        reason::PROVIDER_ERROR,
                        ms,
                    )
                });
                pos += 1;
            }
            Ok(Err(err)) => {
                // Same rule as the serial path: a prompt too large for THIS rung is a capacity
                // fact about the rung, not a broken request, so the ladder climbs.
                if is_context_overflow(&err) {
                    attempts.push(abstain_attempt(
                        idx as u32,
                        model_str,
                        provider.id(),
                        reason::CONTEXT_OVERFLOW,
                        ms,
                    ));
                    pos += 1;
                } else {
                    let (outcome, climb) =
                        hard_error_outcome(&err, provider.as_ref(), ctx.base_request);
                    attempts.push(abstain_attempt(
                        idx as u32,
                        model_str,
                        provider.id(),
                        reason::PROVIDER_ERROR,
                        ms,
                    ));
                    rejected.extend(rejected_rung(&outcome, &err, idx as u32, model_str));
                    hard_error = Some(outcome);
                    pos += 1;
                    done = !climb;
                }
            }
            Ok(Ok(resp)) => {
                // Cache-aware: prompt-cache traffic bills at its own rates, and counting only
                // `in_tokens` understates a cached request by orders of magnitude (a 190k cached
                // prefix reports ~20 input tokens). `[budget]` is fed by this same total.
                let model_cost = ctx
                    .prices
                    .cost_usd_with_cache(model_str, resp.usage())
                    .unwrap_or(0.0);
                spent += model_cost;

                let mut req = ctx.base_request.clone();
                req.model = model_str.clone();
                let gate_start = Instant::now();
                let gate_results = eval_gates(ctx, &req, &resp, |_| true).await;
                let gate_ms = (!gate_results.is_empty()).then(|| elapsed_ms(gate_start));
                let gc: f64 = gate_results.iter().map(|g| g.cost_usd).sum();
                gate_cost_total += gc;
                spent += gc;

                let fail_closed: std::collections::HashSet<&str> = ctx
                    .gates
                    .iter()
                    .filter(|g| g.abstain_fails_closed())
                    .map(|g| g.id())
                    .collect();
                let verdict = aggregate_with_policy(&gate_results, &fail_closed);
                let blocked = is_blocked(ctx, &gate_results);
                let serve = !blocked && should_serve(ctx.serve_threshold, &gate_results, verdict);
                let (serve, verdict, halt) = settle_stop(ctx, &resp, blocked, serve, verdict);
                attempts.push(Attempt {
                    losses: Vec::new(),
                    reported_model: resp.reported_model(),
                    rung: idx as u32,
                    model: model_str.clone(),
                    provider: provider.id().to_owned(),
                    in_tokens: resp.in_tokens,
                    cache_write_tokens: resp.cache_write_tokens,
                    cache_write_1h_tokens: resp.usage().cache_write_1h,
                    stop_reason: resp.stop_reason().map(|r| r.as_str().to_owned()),
                    cache_read_tokens: resp.cache_read_tokens,
                    out_tokens: resp.out_tokens,
                    cost_usd: model_cost,
                    latency_ms: ms,
                    gate_ms,
                    gates: gate_results,
                    verdict,
                    truncated: resp.truncated(),
                    rate_limit_retries: retries,
                });
                // A blocked attempt must not become the best-attempt fallback.
                if !blocked {
                    best = Some((idx as u32, resp));
                }

                if serve {
                    served_rung = Some(idx as u32);
                    done = true;
                } else if halt {
                    done = true;
                } else if let Some(cap) = ctx.budget_per_request_usd
                    && spent >= cap
                    && pos + 1 < rungs.len()
                {
                    budget_stop = Some(BudgetCap::PerRequestUsd);
                    done = true;
                }
                pos += 1;
            }
        }
    }

    // Speculative rungs we never gated: those already finished DID bill us (honest waste, recorded
    // in `spent`); those still in flight are cancelled — `abort()` drops the in-flight reqwest.
    // ponytail: harvest is best-effort — exact wasted spend under cancellation is unknowable, so
    // the receipt does not invent it; session and day caps are debited the call's worst case.
    for (j, handle) in inflight.drain() {
        if handle.is_finished() {
            let done = handle.await;
            match (&done, ctx.hold) {
                (Ok((called, ..)), _) => hold_lost(ctx, &ctx.ladder[j], called),
                (Err(_), Some(hold)) => hold.cancelled(billable(ctx, &ctx.ladder[j])),
                (Err(_), None) => {}
            }
            if let Ok((Ok(resp), ..)) = done {
                // Cache-aware for the same reason the gated path is: this is real, already-billed
                // spend feeding `spent`, which the budget cap reads. A speculative call against a
                // cached prompt bills mostly through the cache counters, so pricing it on
                // `in_tokens` alone would undercount the waste this loop exists to record
                // honestly.
                spent += ctx
                    .prices
                    .cost_usd_with_cache(&ctx.ladder[j], resp.usage())
                    .unwrap_or(0.0);
            }
        } else {
            if let Some(hold) = ctx.hold {
                hold.cancelled(billable(ctx, &ctx.ladder[j]));
            }
            handle.abort();
        }
    }

    attach_losses(ctx, &mut attempts, lost);
    LadderRun {
        attempts,
        spent,
        gate_cost_total,
        best,
        served_rung,
        hard_error,
        rejected,
        rate_limits,
        // The speculative engine intentionally ignores elastic (running every gate is always
        // bound-safe); no skip decision to record.
        elastic: None,
        budget_stop,
        skipped,
        stream_ended,
    }
}

/// Spawn a rung's `complete()` as a concurrent task, or `None` if the model ref is malformed or its
/// provider isn't registered (the consume path records that abstain in ladder order).
fn spawn_rung(ctx: &EnforceCtx<'_>, j: usize) -> Option<JoinHandle<RungCall>> {
    let model_str = ctx.ladder.get(j)?;
    let provider = match ModelRef::parse(model_str) {
        Ok(m) => ctx.providers.get(&m.provider)?,
        Err(_) => return None,
    };
    let mut req = ctx.base_request.clone();
    req.model = model_str.clone();
    let auth = ctx.auth.clone();
    let (retries, max_wait) = (ctx.rate_limit_retries, ctx.rate_limit_max_wait);
    Some(tokio::spawn(note::carry(async move {
        call_rung(provider.as_ref(), &req, &auth, retries, max_wait, None).await
    })))
}

/// Ladder indices this request may attempt, in order: from `start_rung`, dropping ineligible
/// `@batch` rungs, rungs the request cannot be translated for, rungs it cannot fit and rungs with
/// no credential, THEN capped at `max_rungs` — so a skipped rung never uses up a slot of the cap.
/// The second value records the rungs passed over (all but `@batch`). A pinned request has one
/// candidate, whatever keeps it from running.
fn eligible_rungs(ctx: &EnforceCtx<'_>) -> (Vec<usize>, Vec<SkippedRung>) {
    eligible_from(ctx, ctx.start_rung, ctx.max_rungs)
}

fn eligible_from(
    ctx: &EnforceCtx<'_>,
    start: u32,
    max_rungs: u32,
) -> (Vec<usize>, Vec<SkippedRung>) {
    let start = (start as usize).min(ctx.ladder.len().saturating_sub(1));
    let provider = |j: usize| {
        let m = ModelRef::parse(&ctx.ladder[j]).ok()?;
        ctx.providers.get(&m.provider)
    };
    let refusal =
        |j: usize| provider(j).and_then(|p| crate::translate::refusal(&*p, ctx.base_request));
    let mut skipped = Vec::new();
    let skip = |skipped: &mut Vec<SkippedRung>, j: usize, reason: &str| {
        skipped.push(SkippedRung {
            rung: j as u32,
            model: ctx.ladder[j].clone(),
            reason: reason.to_owned(),
        });
    };
    let mut candidates: Vec<usize> = Vec::new();
    let end = if ctx.pinned {
        (start + 1).min(ctx.ladder.len())
    } else {
        ctx.ladder.len()
    };
    for j in start..end {
        match refusal(j) {
            Some(why) => skip(&mut skipped, j, why),
            None => candidates.push(j),
        }
    }
    // Every rung from the start up refused it, so the one that can carry it is below.
    if candidates.is_empty() && !ctx.pinned {
        candidates = (0..start).filter(|&j| refusal(j).is_none()).collect();
    }
    // Sized once, and only if some rung has a known window.
    let mut needed: Option<u64> = None;
    let mut rungs: Vec<usize> = candidates
        .into_iter()
        .filter(|&j| !batch_ineligible(ctx, &ctx.ladder[j]))
        .filter(|&j| {
            let Some(window) = ctx.prices.context_window(&ctx.ladder[j]) else {
                return true;
            };
            let fits = *needed.get_or_insert_with(|| min_tokens(ctx.base_request)) <= window;
            if !fits {
                skip(&mut skipped, j, reason::CONTEXT_OVERFLOW);
            }
            fits
        })
        .collect();
    // With no usable rung at all, call them anyway: the provider's own 401 names the problem. A
    // pinned rung is not called: the caller is told which rung has no key.
    let keyless = |j: &usize| provider(*j).is_some_and(|p| p.lacks_credential(ctx.auth));
    if ctx.pinned || !rungs.iter().all(keyless) {
        rungs.retain(|j| {
            let bare = keyless(j);
            if bare {
                skip(&mut skipped, *j, reason::NO_CREDENTIAL);
            }
            !bare
        });
    }
    if rungs.len() > max_rungs as usize {
        rungs.truncate(max_rungs as usize);
        // Rungs past the cap were never in play, so their skips are not news.
        let last = rungs.last().map_or(0, |&j| j as u32);
        skipped.retain(|s| s.rung <= last);
    }
    (rungs, skipped)
}

/// Whether every rung could be called for this request, so the rung a start-rung draw names is the
/// rung that runs and the draw's probability is that rung's.
pub(crate) fn every_rung_runs(ctx: &EnforceCtx<'_>) -> bool {
    eligible_from(ctx, 0, u32::MAX).0.len() == ctx.ladder.len()
}

/// Bytes of text per token assumed by the pre-flight LOWER bound. English and code run about 3-4
/// and CJK about 3, so 8 under-counts real prompts by half. A skip costs quality or money, while a
/// missed skip only costs the round trip the reactive overflow detection already handles.
/// ponytail: long single-character runs can tokenize denser than this; a tokenizer is the upgrade.
const BYTES_PER_TOKEN: u64 = 8;

/// Keys whose string values are prompt text. An allow-list: anything else (base64 image `data`,
/// data URLs, signatures, encrypted reasoning) counts as nothing, which only lowers the bound.
const TEXT_KEYS: &[&str] = &[
    "text",
    "content",
    "system",
    "instructions",
    "input",
    "output",
    "arguments",
    "description",
];

fn text_bytes(v: &serde_json::Value, is_text: bool) -> u64 {
    use serde_json::Value;
    match v {
        Value::String(s) if is_text => s.len() as u64,
        Value::Array(a) => a.iter().map(|x| text_bytes(x, is_text)).sum(),
        Value::Object(o) => o
            .iter()
            .map(|(k, x)| text_bytes(x, TEXT_KEYS.contains(&k.as_str())))
            .sum(),
        _ => 0,
    }
}

/// Lower bound on the tokens a wire body needs: its text plus the output cap it names.
pub(crate) fn min_body_tokens(body: &serde_json::Value) -> u64 {
    // The provider may trim history server-side, so the body says nothing about the real size.
    if body.get("context_management").is_some() || body["truncation"] == "auto" {
        return 0;
    }
    let cap = [
        "/max_tokens",
        "/max_completion_tokens",
        "/max_output_tokens",
        "/generationConfig/maxOutputTokens",
    ]
    .iter()
    .filter_map(|p| body.pointer(p).and_then(serde_json::Value::as_u64))
    .max()
    .unwrap_or(0);
    (text_bytes(body, false) / BYTES_PER_TOKEN).saturating_add(cap)
}

/// [`min_body_tokens`] for a rung's request: the raw body when there is one, else the normalized
/// fields (translated and condensed requests), whose `max_tokens` is what gets sent.
fn min_tokens(req: &ModelRequest) -> u64 {
    if !req.raw.is_null() {
        return min_body_tokens(&req.raw);
    }
    let bytes = req.system.as_ref().map_or(0, |s| s.len() as u64)
        + req
            .messages
            .iter()
            .map(|m| text_bytes(&m.content, true))
            .sum::<u64>()
        + text_bytes(&req.tools, false);
    (bytes / BYTES_PER_TOKEN).saturating_add(u64::from(req.max_tokens))
}

/// An `@batch` rung only runs when the caller declared latency tolerance (`x-firstpass-latency`);
/// otherwise it is skipped with no attempt recorded, so a ladder without the header behaves as if
/// the rung were not there.
fn batch_ineligible(ctx: &EnforceCtx<'_>, rung: &str) -> bool {
    firstpass_core::cost::split_rung(rung).2 && ctx.auth.latency.is_none()
}

/// A rung call's final result and how many 429s were retried to get it.
/// and what building its wire request lost.
type RungCall = (Result<ModelResponse, ProviderError>, u32, Vec<LossEntry>);

/// [`call_once`], retrying a 429 on the same rung up to `max_retries` times while the waits fit
/// in `max_wait`. `@batch` rungs are never retried: resubmitting a batch could bill it twice. Nor
/// is a provider with a key pool, which has already tried every key.
async fn call_rung(
    provider: &dyn crate::provider::Provider,
    req: &ModelRequest,
    auth: &Auth,
    max_retries: u32,
    max_wait: Duration,
    window: Option<&Window>,
) -> RungCall {
    let once = firstpass_core::cost::split_rung(&req.model).2 || provider.rotates_keys();
    let mut waited = Duration::ZERO;
    let mut retries = 0;
    loop {
        // Each try builds the same body, so the last one's losses stand for the rung.
        let (out, mut losses) =
            crate::loss::collect_async(call_once(provider, req, auth, window)).await;
        if let Ok(resp) = &out {
            crate::loss::merge(&mut losses, crate::loss::upstream_edits(&resp.raw));
        }
        let Err(ProviderError::Http {
            status: 429,
            retry_after,
            ..
        }) = &out
        else {
            return (out, retries, losses);
        };
        let delay = retry_after.unwrap_or_else(|| backoff(retries));
        let spent = retries >= max_retries || delay > max_wait.saturating_sub(waited);
        if once || spent || note::client_gone() {
            return (out, retries, losses);
        }
        tokio::time::sleep(delay).await;
        waited += delay;
        retries += 1;
    }
}

/// Exponential backoff with jitter: uniform in `[step/2, step]`, `step = 250ms * 2^retry`.
fn backoff(retry: u32) -> Duration {
    let half = 125_u64 << retry.min(16);
    // The low bits of a v7 UUID are random; no RNG dependency needed for jitter.
    let jitter = Uuid::now_v7().as_u128() as u64 % (half + 1);
    Duration::from_millis(half + jitter)
}

/// Call a rung on its tier: the provider's Batch API for `@batch` rungs, the sync API otherwise.
async fn call_once(
    provider: &dyn crate::provider::Provider,
    req: &ModelRequest,
    auth: &Auth,
    window: Option<&Window>,
) -> Result<ModelResponse, ProviderError> {
    // A VK records the call, and so its floor, before it is sent (ADR 0017, second review).
    if let Some(grant) = &auth.grant
        && !grant.dispatch(Some(&req.model))
    {
        return Err(ProviderError::NotSent(
            "virtual-key state unavailable; not sent".to_owned(),
        ));
    }
    if firstpass_core::cost::split_rung(&req.model).2 {
        // Frees the floor itself, and only on a refused submit (a later 4xx may follow billing).
        return provider.complete_batch(req, auth).await;
    }
    let out = match window {
        Some(w) => {
            w.set_in_flight(true);
            let out = provider.complete_windowed(req, auth, w).await;
            w.set_in_flight(false);
            out
        }
        None => provider.complete(req, auth).await,
    };
    // A complete 4xx answer is proven free: the provider rejected the call and does not bill it.
    if let (Some(grant), Err(e)) = (&auth.grant, &out)
        && e.is_rejection()
    {
        grant.rejected(Some(&req.model));
    }
    out
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// An attempt that produced no gradable output (provider error / missing provider).
fn abstain_attempt(rung: u32, model: &str, provider: &str, reason: &str, ms: u64) -> Attempt {
    Attempt {
        gate_ms: None,
        reported_model: None,
        rung,
        model: model.to_owned(),
        provider: provider.to_owned(),
        in_tokens: 0,
        // Nothing was served, so there is no cache traffic to account for.
        cache_write_tokens: 0,
        cache_write_1h_tokens: 0,
        stop_reason: None,
        cache_read_tokens: 0,
        out_tokens: 0,
        cost_usd: 0.0,
        latency_ms: ms,
        gates: vec![GateResult::abstain(provider, reason, ms)],
        verdict: Verdict::Abstain,
        truncated: false,
        rate_limit_retries: 0,
        losses: Vec::new(),
    }
}

/// Whether a provider rejection means "this prompt does not fit **this rung**" rather than "this
/// request is broken".
///
/// The distinction decides whether the ladder aborts or climbs, and getting it wrong is expensive
/// in the exact workload Firstpass targets. A long agent conversation eventually outgrows the
/// cheapest rung's context window; the provider answers 400, and treating every 400 as fatal fails
/// the whole request even when the next rung up has a window twice the size and would have served
/// it. The request was never the problem.
///
/// Matched on the message text because that is what providers give us — none of them expose a
/// distinct status for it. Deliberately narrow: an unrecognised 400 stays fatal, because escalating
/// a genuinely malformed request just spends money on the same rejection at a higher price.
fn is_context_overflow(err: &ProviderError) -> bool {
    let ProviderError::Http { status, body, .. } = err else {
        return false;
    };
    says_overflow(*status, body)
}

/// [`is_context_overflow`] over a raw status and body.
fn says_overflow(status: u16, body: &str) -> bool {
    if status != 400 && status != 413 {
        return false;
    }
    let b = body.to_ascii_lowercase();
    // Anthropic: "prompt is too long: 250000 tokens > 200000 maximum"
    // OpenAI:    "This model's maximum context length is 128000 tokens" / context_length_exceeded
    // Gemini:    "input token count exceeds the maximum"
    b.contains("prompt is too long")
        || b.contains("context_length_exceeded")
        || b.contains("maximum context length")
        || b.contains("context window")
        || (b.contains("token count") && b.contains("exceed"))
        || (b.contains("too many tokens"))
}

/// The class of a refused call, for an upstream answer relayed outside the ladder.
pub(crate) fn rejection(status: u16, body: &str) -> Option<UpstreamRejection> {
    if says_overflow(status, body) {
        return Some(UpstreamRejection::ContextOverflow);
    }
    UpstreamRejection::from_status(status)
}

/// Whether a rung's 400/404/422 on a native Responses request means "this rung cannot serve this
/// request shape" (an unsupported `reasoning`/`text.format`/hosted tool, or a base URL with no
/// `/v1/responses`) rather than a fatal error. Only native requests: a Chat-shaped 4xx stays hard,
/// and auth (401/403) and rate limits (429) never match.
fn is_unsupported_shape(err: &ProviderError, base: &ModelRequest) -> bool {
    matches!(
        err,
        ProviderError::Http {
            status: 400 | 404 | 422,
            ..
        }
    ) && crate::responses::is_responses_body(&base.raw)
}

/// What a hard (non-failover) provider error does to the ladder: the outcome if nothing is served
/// after it, and whether to climb. The one place this is decided.
///
/// Which upstream errors do what:
/// - transport errors, 429 and 5xx: fail over to the next rung (429 is retried first)
/// - 400/413 that names the context window: climb, since a taller rung may fit it
/// - 400/404/422 on a native Responses request: climb. If none serves:
///   [`UpstreamRejection::Shape`]
/// - 400/422 on a body Firstpass translated for this rung: climb. The client did not write that
///   body, so the fault may be the translation's or the model's (one without tools, say), and the
///   next rung gets its own. If none serves: [`UpstreamRejection::Translation`]
/// - 400/422 on the client's own body, and 401, 402, 403, 404, 413 on any: stop and return that
///   class to the caller. A taller rung would hide a broken key, model id or request behind a
///   bigger bill, and no translation causes the last five
/// - every other 4xx (408, 409, ...) and an unreadable 2xx body: stop with a retryable 502
///
/// The caller learns only the class (an upstream body can echo request content), so the body is
/// logged here first: it is the only thing that says *why*. A bare "upstream http 404" hid a
/// broken provider for weeks — the body it dropped named the exact model id that did not exist.
fn hard_error_outcome(
    err: &ProviderError,
    provider: &dyn crate::provider::Provider,
    base: &ModelRequest,
) -> (EngineOutcome, bool) {
    if is_unsupported_shape(err, base) {
        return (EngineOutcome::Rejected(UpstreamRejection::Shape), true);
    }
    let outcome = match err {
        ProviderError::Http { status, body, .. } => {
            tracing::warn!(
                status = *status,
                body = %body.chars().take(512).collect::<String>(),
                "provider rejected the call"
            );
            if matches!(status, 400 | 422) && crate::translate::is_translated(provider, base) {
                return (
                    EngineOutcome::Rejected(UpstreamRejection::Translation),
                    true,
                );
            }
            UpstreamRejection::from_status(*status).map_or_else(
                || EngineOutcome::Failed(format!("upstream http {status}")),
                EngineOutcome::Rejected,
            )
        }
        ProviderError::Decode(_) => EngineOutcome::Failed("upstream decode error".to_owned()),
        ProviderError::Transport(_) | ProviderError::NotSent(_) => {
            EngineOutcome::Failed("upstream transport error".to_owned())
        }
    };
    (outcome, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn http(status: u16, body: &str) -> ProviderError {
        ProviderError::Http {
            status,
            body: body.to_owned(),
            retry_after: None,
        }
    }

    #[test]
    fn a_prompt_that_outgrew_this_rung_is_not_a_broken_request() {
        // The real messages, as each provider phrases it. A long agent conversation eventually
        // exceeds the cheapest rung's window; treating that 400 as fatal fails the whole request
        // even when the rung above has a window twice the size.
        assert!(is_context_overflow(&http(
            400,
            r#"{"error":{"type":"invalid_request_error","message":"prompt is too long: 250000 tokens > 200000 maximum"}}"#
        )));
        assert!(is_context_overflow(&http(
            400,
            r#"{"error":{"code":"context_length_exceeded","message":"This model's maximum context length is 128000 tokens"}}"#
        )));
        assert!(is_context_overflow(&http(
            400,
            r#"{"error":{"message":"The input token count exceeds the maximum"}}"#
        )));
        assert!(is_context_overflow(&http(413, "too many tokens")));
    }

    #[test]
    fn an_unrecognised_400_stays_fatal() {
        // Deliberately narrow. Escalating a genuinely malformed request only buys the same
        // rejection at a higher price, so anything not clearly a capacity limit still aborts.
        assert!(!is_context_overflow(&http(
            400,
            r#"{"error":{"message":"messages: field required"}}"#
        )));
        assert!(!is_context_overflow(&http(401, "invalid api key")));
        assert!(!is_context_overflow(&http(500, "prompt is too long")));
        assert!(!is_context_overflow(&ProviderError::Decode("bad".into())));
    }
    use crate::gate::{JsonValidGate, NonEmptyGate};
    use crate::provider::{MockProvider, Provider};
    use firstpass_core::config::ElasticConfig;
    use serde_json::Value;
    use std::collections::HashMap;
    use std::sync::Arc;

    const HAIKU: &str = "anthropic/claude-haiku-4-5";
    const SONNET: &str = "anthropic/claude-sonnet-5";
    const OPUS: &str = "anthropic/claude-opus-4-8";
    const GPT: &str = "openai/gpt-5.5";

    fn resp(model: &str, text: &str) -> ModelResponse {
        ModelResponse {
            model: model.to_owned(),
            text: text.to_owned(),
            in_tokens: 1000,
            cache_write_tokens: 0,
            cache_read_tokens: 0,
            out_tokens: 500,
            raw: Value::Null,
        }
    }

    fn base_request() -> ModelRequest {
        ModelRequest {
            model: String::new(),
            system: None,
            messages: vec![crate::provider::ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            max_tokens: 256,
            tools: Value::Null,
            raw: Value::Null,
            raw_chat: false,
            cache_prefix: false,
            reasoning_effort: None,
        }
    }

    /// Build a registry where each provider id answers a per-model outcome map.
    fn registry(
        outcomes: Vec<(&str, &str, Result<ModelResponse, ProviderError>)>,
    ) -> ProviderRegistry {
        let mut by_provider: HashMap<
            String,
            HashMap<String, Result<ModelResponse, ProviderError>>,
        > = HashMap::new();
        for (provider, model, out) in outcomes {
            by_provider
                .entry(provider.to_owned())
                .or_default()
                .insert(model.to_owned(), out);
        }
        let mut map: HashMap<String, Arc<dyn Provider>> = HashMap::new();
        for (pid, outs) in by_provider {
            map.insert(pid.clone(), Arc::new(MockProvider::new(pid, outs)));
        }
        ProviderRegistry::from_map(map)
    }

    #[allow(clippy::too_many_arguments)]
    fn ctx<'a>(
        ladder: &'a [String],
        gates: &'a [Box<dyn Gate>],
        req: &'a ModelRequest,
        providers: &'a ProviderRegistry,
        auth: &'a Auth,
        prices: &'a PriceTable,
        budget: Option<f64>,
        health: &'a GateHealthRegistry,
    ) -> EnforceCtx<'a> {
        EnforceCtx {
            condense: None,
            ladder,
            gates,
            health,
            base_request: req,
            providers,
            auth,
            prices,
            budget_per_request_usd: budget,
            on_exhausted: OnExhausted::default(),
            on_refusal: OnRefusal::default(),
            hold: None,
            max_rungs: 3,
            rate_limit_retries: 2,
            rate_limit_max_wait: Duration::from_secs(3),
            speculation: 0,
            serve_threshold: None,
            elastic: None,
            window: None,
            features: Features::new(firstpass_core::TaskKind::CodeEdit),
            start_rung: 0,
            pinned: false,
            tenant_id: "acme".into(),
            session_id: "sess-1".into(),
            prompt_hash: "deadbeef".into(),
            api: "anthropic.messages".into(),
            policy_id: "static-ladder@v0".into(),
        }
    }

    /// Haiku stops with `reason`, sonnet answers normally; both engines must agree. Returns the
    /// serving rung, where it came from, and haiku's attempt.
    async fn stop_run(
        reason: &str,
        text: &str,
        on_refusal: OnRefusal,
        gates: &[Box<dyn Gate>],
    ) -> (Option<u32>, ServedFrom, usize, Attempt) {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let req = base_request();
        let mut runs = Vec::new();
        for speculation in [0, 1] {
            let stopped = ModelResponse {
                raw: serde_json::json!({ "stop_reason": reason }),
                ..resp(HAIKU, text)
            };
            let providers = registry(vec![
                ("anthropic", HAIKU, Ok(stopped)),
                ("anthropic", SONNET, Ok(resp(SONNET, "whole answer"))),
            ]);
            let (auth, prices) = (Auth::default(), PriceTable::defaults());
            let health = GateHealthRegistry::new();
            let mut c = ctx(
                &ladder, gates, &req, &providers, &auth, &prices, None, &health,
            );
            c.speculation = speculation;
            c.on_refusal = on_refusal;
            let (out, mut t) = route_enforce(c).await;
            assert!(matches!(out, EngineOutcome::Served(_)), "{reason}: {out:?}");
            let n = t.attempts.len();
            runs.push((
                t.final_.served_rung,
                t.final_.served_from,
                n,
                t.attempts.remove(0),
            ));
        }
        let speculative = runs.remove(1);
        let serial = runs.remove(0);
        assert_eq!(serial.0, speculative.0, "{reason}");
        assert_eq!(serial.1, speculative.1, "{reason}");
        assert_eq!(serial.2, speculative.2, "{reason}");
        assert_eq!(serial.3.verdict, speculative.3.verdict, "{reason}");
        assert_eq!(serial.3.stop_reason, speculative.3.stop_reason, "{reason}");
        serial
    }

    #[tokio::test]
    async fn stop_reasons_decide_whether_the_ladder_climbs() {
        use Verdict::{Abstain, Fail, Pass};
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let serve = OnRefusal::Serve;
        let (first, best) = (ServedFrom::Attempt, ServedFrom::BestAttempt);
        for (reason, text, on_refusal, rung, from, tried, verdict) in [
            // A refusal is served as is: with text the gates would pass, or with none.
            ("refusal", "I can't help", serve, 0, best, 1, Abstain),
            ("refusal", "", serve, 0, best, 1, Abstain),
            ("refusal", "no", OnRefusal::Escalate, 1, first, 2, Fail),
            // A paused turn passes on its merits and never moves to another model.
            ("pause_turn", "so far", serve, 0, first, 1, Pass),
            ("pause_turn", "", serve, 0, best, 1, Abstain),
            // Cut off by the window: `non-empty` fails it although there is text.
            (
                "model_context_window_exceeded",
                "half an ans",
                serve,
                1,
                first,
                2,
                Fail,
            ),
        ] {
            let (r, f, n, a) = stop_run(reason, text, on_refusal, &gates).await;
            assert_eq!((r, f, n), (Some(rung), from, tried), "{reason} {text:?}");
            assert_eq!(a.verdict, verdict, "{reason} {text:?}");
            assert_eq!(a.stop_reason.as_deref(), Some(reason));
            assert_eq!(a.truncated, reason.starts_with("model_context"), "{reason}");
        }
        // The caller's own cap is not a gate failure.
        let (r, f, _, a) = stop_run("max_tokens", "half", serve, &gates).await;
        assert_eq!((r, f), (Some(0), first));
        assert_eq!((a.truncated, a.stop_reason), (true, None));
    }

    /// A refusal a blocking guard gate withheld is a failed attempt: the ladder climbs past it.
    #[tokio::test]
    async fn a_blocked_refusal_is_not_served() {
        let gates = crate::gate::mark_blocking(
            vec![Box::new(crate::gate::JsonValidGate)],
            &["json-valid".to_owned()],
        );
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let refused = ModelResponse {
            raw: serde_json::json!({"stop_reason": "refusal"}),
            ..resp(HAIKU, "no")
        };
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(refused)),
            ("anthropic", SONNET, Ok(resp(SONNET, "{}"))),
        ]);
        let (req, auth, prices) = (base_request(), Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (_, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        assert_eq!(trace.attempts[0].verdict, Verdict::Fail);
        assert_eq!(trace.final_.served_rung, Some(1));
    }

    #[tokio::test]
    async fn serve_first_pass_no_escalation_with_savings() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned(), OPUS.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, r#"{"ok":1}"#)))]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;

        match out {
            EngineOutcome::Served(r) => assert_eq!(r.model, HAIKU),
            other => panic!("expected served, got {other:?}"),
        }
        assert_eq!(trace.attempts.len(), 1);
        assert_eq!(trace.final_.escalations, 0);
        assert_eq!(trace.final_.served_from, ServedFrom::Attempt);
        assert_eq!(trace.final_.served_rung, Some(0));
        assert!(
            trace.final_.savings_usd > 0.0,
            "top-rung baseline should exceed haiku cost"
        );
    }

    /// The provider-reported model lands on the attempt, through `route_enforce` (the entry the
    /// proxy uses), on both the serial and the speculative engine; a body without one stays `None`.
    #[tokio::test]
    async fn reported_model_is_recorded_on_attempts_serial_and_speculative() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        for speculation in [0, 1] {
            let mut served = resp(HAIKU, "ok");
            served.raw = serde_json::json!({"model": "claude-sonnet-5-20260101"});
            let providers = registry(vec![
                ("anthropic", HAIKU, Ok(served)),
                ("anthropic", SONNET, Ok(resp(SONNET, "ok"))),
            ]);
            let mut c = ctx(
                &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
            );
            c.speculation = speculation;
            let (_, trace) = route_enforce(c).await;
            let a = &trace.attempts[0];
            assert_eq!(a.model, HAIKU, "speculation={speculation}");
            assert_eq!(
                a.reported_model.as_deref(),
                Some("claude-sonnet-5-20260101"),
                "speculation={speculation}"
            );
            assert!(a.model_mismatch(), "speculation={speculation}");
        }
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, "ok")))]);
        let (_, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        assert_eq!(trace.attempts[0].reported_model, None);
    }

    #[tokio::test]
    async fn escalate_on_gate_fail() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        // Haiku returns empty (fails non-empty); Sonnet returns text (passes).
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, "   "))),
            ("anthropic", SONNET, Ok(resp(SONNET, "real answer"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;

        assert!(matches!(out, EngineOutcome::Served(r) if r.model == SONNET));
        assert_eq!(trace.attempts.len(), 2);
        assert_eq!(trace.attempts[0].verdict, Verdict::Fail);
        assert_eq!(trace.attempts[1].verdict, Verdict::Pass);
        assert_eq!(trace.final_.escalations, 1);
        assert_eq!(trace.final_.served_rung, Some(1));
    }

    /// Effort/tier rungs (#283): `@low` escalates to `@high` on gate failure and the receipt names
    /// each attempt's effort+tier; an `@batch` rung is skipped without `x-firstpass-latency` and,
    /// with it, goes through `complete_batch` (the mock has none, so it abstains — a sync call would
    /// have served the mock's passing answer).
    #[tokio::test]
    async fn effort_ladder_escalates_and_batch_rung_needs_latency() {
        let (low, batch, high) = (
            format!("{SONNET}@low"),
            format!("{SONNET}@batch"),
            format!("{SONNET}@high"),
        );
        let ladder = vec![low.clone(), batch.clone(), high.clone()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let providers = registry(vec![
            ("anthropic", &low, Ok(resp(&low, "   "))),
            ("anthropic", &batch, Ok(resp(&batch, "sync answer"))),
            ("anthropic", &high, Ok(resp(&high, "real answer"))),
        ]);
        let prices = PriceTable::defaults();
        let health = GateHealthRegistry::new();

        let auth = Auth::default();
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        assert!(matches!(out, EngineOutcome::Served(r) if r.model == high));
        let models: Vec<&str> = trace.attempts.iter().map(|a| a.model.as_str()).collect();
        assert_eq!(models, [low.as_str(), high.as_str()], "batch rung skipped");
        assert_eq!(trace.final_.served_rung, Some(2));
        // sonnet-5 @ $3/$15: 1000 in + 500 out.
        assert!((trace.attempts[0].cost_usd - 0.0105).abs() < 1e-9);

        let auth = Auth {
            latency: Some(std::time::Duration::from_secs(3600)),
            ..Auth::default()
        };
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        assert!(matches!(out, EngineOutcome::Served(r) if r.model == high));
        assert_eq!(trace.attempts.len(), 3);
        assert_eq!(trace.attempts[1].model, batch);
        assert_eq!(trace.attempts[1].verdict, Verdict::Abstain);
    }

    /// A skipped `@batch` rung must not use up a `max_rungs` slot: [cheap, cheap@batch, strong]
    /// with no latency header and a cap of 2 still reaches `strong`, in both engines.
    #[tokio::test]
    async fn skipped_batch_rung_does_not_consume_the_rung_cap() {
        let batch = format!("{HAIKU}@batch");
        let ladder = vec![HAIKU.to_owned(), batch.clone(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, "   "))),
            ("anthropic", SONNET, Ok(resp(SONNET, "real answer"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        for speculation in [0, 1] {
            let mut c = ctx(
                &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
            );
            c.max_rungs = 2;
            c.speculation = speculation;
            let (out, trace) = route_enforce(c).await;
            assert!(
                matches!(out, EngineOutcome::Served(r) if r.model == SONNET),
                "speculation={speculation}"
            );
            assert_eq!(trace.final_.served_rung, Some(2));
        }
    }

    /// A document only an Anthropic rung can carry. Condensing would drop it, so it is never the
    /// answer to a refusal; a carrying rung below the start is.
    #[tokio::test]
    async fn a_refused_request_is_never_condensed_and_may_be_served_below_the_start() {
        let (other, sonnet) = ("other/m".to_owned(), SONNET.to_owned());
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let mut req = base_request();
        req.messages = (0..40)
            .map(|i| crate::provider::ChatMessage::text("user", format!("turn {i}")))
            .collect();
        req.raw = serde_json::json!({ "messages": [{ "role": "user",
            "content": [{ "type": "document" }] }] });
        let other_provider = crate::provider::OpenAiProvider {
            id: "other".to_owned(),
            base_url: "http://127.0.0.1:1".to_owned(),
            ..Default::default()
        };
        let anthropic = crate::provider::AnthropicProvider {
            id: "anthropic".to_owned(),
            base_url: "http://127.0.0.1:1".to_owned(),
            api_key_env: None,
            http: reqwest::Client::new(),
        };
        let providers = ProviderRegistry::from_map(HashMap::from([
            (
                "other".to_owned(),
                Arc::new(other_provider) as Arc<dyn Provider>,
            ),
            ("anthropic".to_owned(), Arc::new(anthropic)),
        ]));
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let cfg = firstpass_core::config::CondenseConfig {
            keep_head: 2,
            keep_tail: 3,
        };

        let ladder = vec![other.clone()];
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.condense = Some(&cfg);
        let (out, trace) = route_enforce(c).await;
        // Nothing overflowed, so the client is not told to shorten its prompt.
        assert!(matches!(out, EngineOutcome::Failed(_)), "{out:?}");
        assert_eq!(trace.skipped_rungs[0].reason, "untranslatable_document");
        assert!(trace.attempts.is_empty());

        let ladder = vec![sonnet, other];
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.start_rung = 1;
        let (_, trace) = route_enforce(c).await;
        let tried: Vec<_> = trace.attempts.iter().map(|a| a.rung).collect();
        assert_eq!(tried, [0], "the rung that can carry it, and no other");

        // Unless the caller named the rung.
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.start_rung = 1;
        c.pinned = true;
        let (_, trace) = route_enforce(c).await;
        assert!(trace.attempts.is_empty());
        assert_eq!(trace.skipped_rungs[0].reason, "untranslatable_document");
    }

    /// Fake `/v1/systemone` server: low probability for a candidate containing `NOT_GOOD_ENOUGH`,
    /// high probability otherwise — enough to drive a real [`crate::decision::DecisionGate`]
    /// through both a Fail (escalate) and a Pass (serve) without a live TypeSafe endpoint.
    async fn spawn_decision_server() -> String {
        use axum::Json;
        use axum::routing::post;
        let app = axum::Router::new().route(
            "/v1/systemone",
            post(|Json(body): Json<Value>| async move {
                let bad = body["state"]["response"]
                    .as_str()
                    .is_some_and(|r| r.contains("NOT_GOOD_ENOUGH"));
                let p = if bad { 0.05 } else { 0.95 };
                Json(serde_json::json!({"ok": {"probability": p}}))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn decision_gate_fail_escalates_and_never_serves_the_failed_rung() {
        // A real DecisionGate (Jev-backed) fused into the enforce loop exactly like any other
        // gate: rung 0's candidate fails the decision gate's threshold, so it must escalate, and
        // the failing rung 0 output must never be the one served.
        let base_url = spawn_decision_server().await;
        let decision_cfg = firstpass_core::DecisionDef {
            provider: "typesafe".to_owned(),
            model: "jev-latest".to_owned(),
            api_key_env: "TYPESAFE_API_KEY".to_owned(),
            base_url,
            timeout_ms: 2_000,
            threshold: 0.5,
            instructions: None,
        };
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(crate::decision::DecisionGate::new(
            "verify",
            reqwest::Client::new(),
            &decision_cfg,
            "test-key".to_owned(),
        ))];
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let req = base_request();
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, "NOT_GOOD_ENOUGH"))),
            ("anthropic", SONNET, Ok(resp(SONNET, "the correct answer"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;

        match out {
            EngineOutcome::Served(r) => {
                assert_eq!(r.model, SONNET, "must serve the passing rung's model");
                assert_eq!(r.text, "the correct answer");
            }
            other => panic!("expected served answer, got error: {other:?}"),
        }
        assert_eq!(trace.attempts.len(), 2);
        assert_eq!(trace.attempts[0].verdict, Verdict::Fail);
        assert_eq!(trace.attempts[1].verdict, Verdict::Pass);
        assert_eq!(trace.final_.escalations, 1);
        assert_eq!(trace.final_.served_rung, Some(1));
    }

    #[tokio::test]
    async fn cross_provider_failover_on_transport_error() {
        // Rung 0 is anthropic (transport error), rung 1 is openai (succeeds).
        let ladder = vec![HAIKU.to_owned(), GPT.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let providers = registry(vec![
            (
                "anthropic",
                HAIKU,
                Err(ProviderError::Transport("connection refused".into())),
            ),
            ("openai", GPT, Ok(resp(GPT, "answer from openai"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;

        assert!(matches!(out, EngineOutcome::Served(r) if r.model == GPT));
        assert_eq!(trace.attempts[0].verdict, Verdict::Abstain);
        assert_eq!(
            trace.attempts[0].gates[0].reason.as_deref(),
            Some(reason::PROVIDER_ERROR)
        );
        assert_eq!(trace.attempts[1].verdict, Verdict::Pass);
        assert_eq!(trace.final_.served_rung, Some(1));
    }

    #[tokio::test]
    async fn budget_cap_stops_escalation() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned(), OPUS.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        // All fail the gate (empty), so it would climb — but a tiny budget cuts it short.
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, ""))),
            ("anthropic", SONNET, Ok(resp(SONNET, ""))),
            ("anthropic", OPUS, Ok(resp(OPUS, ""))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (_out, trace) = route_enforce(ctx(
            &ladder,
            &gates,
            &req,
            &providers,
            &auth,
            &prices,
            Some(0.0),
            &health,
        ))
        .await;
        assert!(
            trace.attempts.len() < 3,
            "budget should cut escalation short, got {}",
            trace.attempts.len()
        );
    }

    #[tokio::test]
    async fn per_request_stop_honours_on_exhausted_and_is_recorded() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(JsonValidGate)];
        let req = base_request();
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, "not json"))),
            ("anthropic", SONNET, Ok(resp(SONNET, "{}"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        for speculation in [0, 1] {
            for on_exhausted in [OnExhausted::ServeBestAttempt, OnExhausted::Error] {
                let mut c = ctx(
                    &ladder,
                    &gates,
                    &req,
                    &providers,
                    &auth,
                    &prices,
                    Some(0.0),
                    &health,
                );
                c.speculation = speculation;
                c.on_exhausted = on_exhausted;
                let (out, trace) = route_enforce(c).await;
                assert_eq!(trace.final_.budget_stop, Some(BudgetCap::PerRequestUsd));
                assert_eq!(trace.attempts.len(), 1);
                match on_exhausted {
                    OnExhausted::ServeBestAttempt => {
                        assert!(matches!(out, EngineOutcome::Served(r) if r.model == HAIKU));
                        assert_eq!(trace.final_.served_from, ServedFrom::BestAttempt);
                    }
                    OnExhausted::Error => {
                        assert!(matches!(
                            out,
                            EngineOutcome::OverBudget(BudgetCap::PerRequestUsd)
                        ));
                        assert_eq!(trace.final_.served_from, ServedFrom::Error);
                        assert_eq!(trace.final_.served_rung, None);
                        assert!(trace.final_.total_cost_usd > 0.0, "spend stays on record");
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn session_cap_is_checked_before_each_prefetch() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(JsonValidGate)];
        let req = base_request();
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, "not json"))),
            ("anthropic", SONNET, Ok(resp(SONNET, "{}"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let body = br#"{"max_tokens":500}"#;
        let worst = crate::vk::floors(&prices, [HAIKU].into_iter(), body, 0).unwrap()[HAIKU];
        for speculation in [0, 1] {
            // Room for the first rung's worst case and nothing else.
            let budget = firstpass_core::config::Budget {
                per_session_usd: Some(worst * 1.01),
                ..Default::default()
            };
            let hold = crate::budget::Hold::new(
                &budget,
                &Arc::default(),
                &Arc::default(),
                &prices,
                crate::budget::HoldRequest {
                    tenant: "acme",
                    session: Some("s"),
                    day_key: None,
                    models: &ladder,
                    body,
                },
            )
            .unwrap();
            let mut c = ctx(
                &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
            );
            c.speculation = speculation;
            c.hold = Some(&hold);
            let (_, trace) = route_enforce(c).await;
            assert_eq!(trace.attempts.len(), 1, "speculation {speculation}");
            assert_eq!(trace.final_.budget_stop, Some(BudgetCap::PerSessionUsd));
        }
    }

    #[tokio::test]
    async fn all_fail_serves_best_attempt() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(JsonValidGate)]; // demand JSON
        let req = base_request();
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, "not json"))),
            ("anthropic", SONNET, Ok(resp(SONNET, "still not json"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;

        assert!(
            matches!(out, EngineOutcome::Served(r) if r.model == SONNET),
            "serves highest attempt"
        );
        assert_eq!(trace.final_.served_from, ServedFrom::BestAttempt);
        assert_eq!(trace.final_.served_rung, Some(1));
    }

    #[tokio::test]
    async fn hard_4xx_does_not_escalate() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let providers = registry(vec![
            (
                "anthropic",
                HAIKU,
                Err(ProviderError::Http {
                    status: 400,
                    body: "bad request".into(),
                    retry_after: None,
                }),
            ),
            ("anthropic", SONNET, Ok(resp(SONNET, "would have worked"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;

        assert!(
            matches!(
                out,
                EngineOutcome::Rejected(UpstreamRejection::InvalidRequest)
            ),
            "4xx is a hard error, not failover"
        );
        assert_eq!(
            trace.attempts.len(),
            1,
            "must not escalate past a client error"
        );
        assert_eq!(trace.final_.served_from, ServedFrom::Error);
    }

    /// Per-model scripted outcomes, consumed in order (the last one repeats), with a call log.
    #[derive(Debug, Default)]
    struct Scripted {
        script: HashMap<String, Vec<Result<ModelResponse, ProviderError>>>,
        calls: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl Scripted {
        fn answer(&self, req: &ModelRequest) -> Result<ModelResponse, ProviderError> {
            let mut calls = self.calls.lock().unwrap();
            let n = calls.iter().filter(|m| **m == req.model).count();
            calls.push(req.model.clone());
            let script = &self.script[&req.model];
            script[n.min(script.len() - 1)].clone()
        }
    }

    #[async_trait::async_trait]
    impl Provider for Scripted {
        async fn complete(
            &self,
            req: &ModelRequest,
            _auth: &Auth,
        ) -> Result<ModelResponse, ProviderError> {
            self.answer(req)
        }
        async fn complete_batch(
            &self,
            req: &ModelRequest,
            _auth: &Auth,
        ) -> Result<ModelResponse, ProviderError> {
            self.answer(req)
        }
        fn id(&self) -> &str {
            "anthropic"
        }
    }

    fn limited(retry_after_secs: Option<u64>) -> Result<ModelResponse, ProviderError> {
        Err(ProviderError::Http {
            status: 429,
            body: "slow down".into(),
            retry_after: retry_after_secs.map(Duration::from_secs),
        })
    }

    /// Route a HAIKU -> SONNET ladder over `script`; returns the outcome, trace, models called
    /// and the (paused) time the ladder spent waiting.
    async fn route_scripted(
        ladder: &[String],
        script: Vec<(&str, Vec<Result<ModelResponse, ProviderError>>)>,
        speculation: u32,
    ) -> (EngineOutcome, Trace, Vec<String>, Duration) {
        let provider = Scripted {
            script: script.into_iter().map(|(m, o)| (m.to_owned(), o)).collect(),
            calls: Arc::default(),
        };
        let calls = Arc::clone(&provider.calls);
        let mut map: HashMap<String, Arc<dyn Provider>> = HashMap::new();
        map.insert("anthropic".into(), Arc::new(provider));
        let providers = ProviderRegistry::from_map(map);
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (auth, prices) = (
            Auth {
                latency: Some(Duration::from_secs(3600)),
                ..Auth::default()
            },
            PriceTable::defaults(),
        );
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.speculation = speculation;
        let start = tokio::time::Instant::now();
        let (out, trace) = route_enforce(c).await;
        let waited = start.elapsed();
        let calls = calls.lock().unwrap().clone();
        (out, trace, calls, waited)
    }

    fn two_rungs() -> Vec<String> {
        vec![HAIKU.to_owned(), SONNET.to_owned()]
    }

    fn count(calls: &[String], model: &str) -> usize {
        calls.iter().filter(|m| *m == model).count()
    }

    #[tokio::test(start_paused = true)]
    async fn a_429_is_retried_on_the_same_rung() {
        for speculation in [0, 1] {
            let (out, trace, calls, waited) = route_scripted(
                &two_rungs(),
                vec![
                    (HAIKU, vec![limited(None), Ok(resp(HAIKU, "ok"))]),
                    (SONNET, vec![Ok(resp(SONNET, "ok"))]),
                ],
                speculation,
            )
            .await;
            assert!(matches!(out, EngineOutcome::Served(r) if r.model == HAIKU));
            assert_eq!(count(&calls, HAIKU), 2, "speculation={speculation}");
            assert_eq!(trace.attempts.len(), 1);
            assert_eq!(trace.attempts[0].rate_limit_retries, 1);
            assert_eq!(trace.final_.escalations, 0);
            // Backoff: jittered within [125ms, 250ms] (timer granularity is 1ms).
            assert!(
                (125..=251).contains(&waited.as_millis()),
                "speculation={speculation}: {waited:?}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_persistent_429_fails_over_to_the_next_rung() {
        for speculation in [0, 1] {
            let (out, trace, calls, _) = route_scripted(
                &two_rungs(),
                vec![
                    (HAIKU, vec![limited(None)]),
                    (SONNET, vec![Ok(resp(SONNET, "ok"))]),
                ],
                speculation,
            )
            .await;
            assert!(matches!(out, EngineOutcome::Served(r) if r.model == SONNET));
            assert_eq!(count(&calls, HAIKU), 3, "speculation={speculation}");
            assert_eq!(trace.attempts[0].verdict, Verdict::Abstain);
            assert_eq!(trace.attempts[0].rate_limit_retries, 2);
            assert_eq!(trace.attempts[0].cost_usd, 0.0);
            assert_eq!(trace.final_.served_rung, Some(1));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn retry_after_is_honoured_within_the_wait_cap() {
        // 60s is past the 3s cap: fail over at once, without sleeping.
        // 2s fits once; a second 2s would total 4s, so it fails over after one retry.
        for (secs, haiku_calls, want_wait) in [(60, 1, 0), (2, 2, 2)] {
            let (out, _, calls, waited) = route_scripted(
                &two_rungs(),
                vec![
                    (HAIKU, vec![limited(Some(secs))]),
                    (SONNET, vec![Ok(resp(SONNET, "ok"))]),
                ],
                0,
            )
            .await;
            assert!(matches!(out, EngineOutcome::Served(r) if r.model == SONNET));
            assert_eq!(count(&calls, HAIKU), haiku_calls, "retry-after {secs}");
            assert_eq!(waited.as_secs(), want_wait, "retry-after {secs}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn every_rung_429_is_reported_as_rate_limited() {
        for speculation in [0, 1] {
            let (out, trace, _, _) = route_scripted(
                &two_rungs(),
                vec![
                    (HAIKU, vec![limited(Some(60))]),
                    (SONNET, vec![limited(Some(30))]),
                ],
                speculation,
            )
            .await;
            assert!(
                matches!(out, EngineOutcome::RateLimited(Some(d)) if d.as_secs() == 30),
                "speculation={speculation}: {out:?}"
            );
            assert_eq!(trace.attempts.len(), 2);
            assert_eq!(trace.final_.served_from, ServedFrom::Error);
        }
        // A mix of 429 and another failure keeps the existing engine error.
        let (out, ..) = route_scripted(
            &two_rungs(),
            vec![
                (HAIKU, vec![limited(Some(60))]),
                (SONNET, vec![Err(ProviderError::Transport("down".into()))]),
            ],
            0,
        )
        .await;
        assert!(matches!(out, EngineOutcome::Failed(_)), "{out:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_batch_rung_429_is_not_resubmitted() {
        let batch = format!("{HAIKU}@batch");
        let (_, trace, calls, _) = route_scripted(
            &[batch.clone(), SONNET.to_owned()],
            vec![
                (&batch, vec![limited(None)]),
                (SONNET, vec![Ok(resp(SONNET, "ok"))]),
            ],
            0,
        )
        .await;
        assert_eq!(count(&calls, &batch), 1);
        assert_eq!(trace.final_.served_rung, Some(1));
    }

    #[tokio::test]
    async fn counterfactual_and_savings_math() {
        let ladder = vec![HAIKU.to_owned(), OPUS.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let served = resp(HAIKU, "answer");
        let (in_t, out_t) = (served.in_tokens, served.out_tokens);
        let providers = registry(vec![("anthropic", HAIKU, Ok(served))]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (_out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;

        let expected_baseline = prices.cost_usd(OPUS, in_t, out_t).unwrap();
        assert!((trace.final_.counterfactual_baseline_usd - expected_baseline).abs() < 1e-12);
        let expected_savings = expected_baseline - trace.final_.total_cost_usd;
        assert!((trace.final_.savings_usd - expected_savings).abs() < 1e-12);
        assert!(trace.final_.savings_usd > 0.0);
    }

    #[tokio::test]
    async fn produced_trace_is_chain_verifiable() {
        let ladder = vec![HAIKU.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, "ok")))]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (_out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;

        // A single trace with the genesis prev_hash must form a valid 1-long chain.
        assert!(firstpass_core::verify_chain(std::slice::from_ref(&trace), GENESIS_HASH).is_ok());
        // And it must round-trip through JSON (wire/audit contract).
        let json = serde_json::to_string(&trace).unwrap();
        let _back: Trace = serde_json::from_str(&json).unwrap();
    }

    #[tokio::test]
    async fn auto_disabled_gate_is_skipped_by_the_engine() {
        // An empty candidate would FAIL the non-empty gate — but once that gate is auto-disabled
        // (over its error budget), the engine skips it, so rung 0 serves with no gate verdict.
        let ladder = vec![HAIKU.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, "")))]); // empty text
        let (auth, prices) = (Auth::default(), PriceTable::defaults());

        // Drive the "non-empty" budget over threshold so it is disabled before the run, for the
        // same tenant `ctx()` below uses ("acme") — the budget is per-(tenant, gate).
        let health = GateHealthRegistry::new().with_budget("non-empty", 4, 0.5);
        for _ in 0..4 {
            health.record("acme", "non-empty", true);
        }
        assert!(
            !health.enabled("acme", "non-empty"),
            "precondition: gate is auto-disabled"
        );

        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        assert!(matches!(out, EngineOutcome::Served(_)));
        assert_eq!(trace.final_.served_rung, Some(0));
        assert!(
            trace.attempts[0].gates.is_empty(),
            "disabled gate must be skipped, not run"
        );
    }

    /// Like [`registry`], but every model is served by one `anthropic` mock, and its shared call
    /// log is returned so a test can see which rungs `complete()` actually fired.
    fn counted_registry(
        outcomes: Vec<(&str, Result<ModelResponse, ProviderError>)>,
    ) -> (
        ProviderRegistry,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) {
        let mut outs = HashMap::new();
        for (model, out) in outcomes {
            outs.insert(model.to_owned(), out);
        }
        let mock = MockProvider::new("anthropic", outs);
        let log = mock.call_log();
        let mut map: HashMap<String, Arc<dyn Provider>> = HashMap::new();
        map.insert("anthropic".to_owned(), Arc::new(mock));
        (ProviderRegistry::from_map(map), log)
    }

    #[tokio::test]
    async fn a_context_overflow_climbs_the_ladder_instead_of_failing_the_request() {
        // The workload this matters for: a long agent conversation outgrows the cheap rung's
        // window. Before this, the 400 aborted the whole request even though sonnet — configured
        // directly above, with a larger window — would have served it.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let (providers, log) = counted_registry(vec![
            (
                HAIKU,
                Err(http(
                    400,
                    r#"{"error":{"message":"prompt is too long: 250000 tokens > 200000 maximum"}}"#,
                )),
            ),
            (SONNET, Ok(resp(SONNET, "served by the bigger window"))),
        ]);
        let health = GateHealthRegistry::new();

        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;

        assert!(
            matches!(out, EngineOutcome::Served(_)),
            "must serve from the rung that fits, not fail the request: {out:?}"
        );
        assert_eq!(
            *log.lock().unwrap(),
            vec![HAIKU.to_owned(), SONNET.to_owned()],
            "the ladder must climb past the rung that could not hold the prompt"
        );
        assert_eq!(trace.final_.served_rung, Some(1));
        // The receipt must say the escalation was forced by capacity, not by a quality judgement —
        // otherwise the two are pooled in every statistic computed over gate outcomes.
        assert_eq!(
            trace.attempts[0].gates[0].reason.as_deref(),
            Some(firstpass_core::verdict::reason::CONTEXT_OVERFLOW),
            "{:?}",
            trace.attempts[0].gates
        );
    }

    /// A native Responses request a cheap rung rejects (400/404/422) climbs instead of aborting;
    /// if every rung rejects it the outcome is the rejection the proxy may relay. Auth, rate
    /// limit and Chat-shaped 4xx stay hard errors, so the second rung is never tried for them.
    #[tokio::test]
    async fn native_responses_shape_rejection_climbs_but_other_4xx_stay_hard() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let mut native = base_request();
        native.raw = serde_json::json!({"input": "hi", "store": false});
        let reject = |s| {
            http(
                s,
                r#"{"error":{"message":"Unsupported parameter: 'reasoning'"}}"#,
            )
        };

        for spec in [0, 1] {
            for s in [400, 404, 422] {
                let (providers, log) = counted_registry(vec![
                    (HAIKU, Err(reject(s))),
                    (SONNET, Ok(resp(SONNET, "served"))),
                ]);
                let mut c = ctx(
                    &ladder, &gates, &native, &providers, &auth, &prices, None, &health,
                );
                c.speculation = spec;
                let (out, trace) = route_enforce(c).await;
                assert!(
                    matches!(out, EngineOutcome::Served(_)),
                    "{s}/{spec}: {out:?}"
                );
                assert_eq!(trace.final_.served_rung, Some(1), "{s}/{spec}");
                assert_eq!(log.lock().unwrap().len(), 2);
            }
            let (providers, _) =
                counted_registry(vec![(HAIKU, Err(reject(400))), (SONNET, Err(reject(422)))]);
            let mut c = ctx(
                &ladder, &gates, &native, &providers, &auth, &prices, None, &health,
            );
            c.speculation = spec;
            let (out, _) = route_enforce(c).await;
            assert!(
                matches!(out, EngineOutcome::Rejected(UpstreamRejection::Shape)),
                "spec={spec}: {out:?}"
            );

            // 401/403 stay hard on a native request; a Chat-shaped 400 stays hard too.
            for (req, s) in [(&native, 401), (&native, 403), (&base_request(), 400)] {
                let (providers, log) = counted_registry(vec![
                    (HAIKU, Err(reject(s))),
                    (SONNET, Ok(resp(SONNET, "served"))),
                ]);
                let mut c = ctx(
                    &ladder, &gates, req, &providers, &auth, &prices, None, &health,
                );
                c.speculation = spec;
                let (out, _) = route_enforce(c).await;
                assert!(
                    matches!(&out, EngineOutcome::Rejected(_)),
                    "{s}/spec={spec}: {out:?}"
                );
                if spec == 0 {
                    assert_eq!(log.lock().unwrap().len(), 1, "{s}: ladder must stop");
                }
            }
        }
    }

    /// A provider that overflows on a long conversation and answers a short one — which is what a
    /// real context window does, and what a fixed-outcome mock cannot express. Without this the
    /// condensed retry would hit the same canned error and the test would prove nothing.
    #[derive(Debug)]
    struct CondenseAwareProvider {
        outcomes: HashMap<String, Result<ModelResponse, ProviderError>>,
        max_messages: usize,
    }

    impl CondenseAwareProvider {
        fn new(
            outcomes: HashMap<String, Result<ModelResponse, ProviderError>>,
            max_messages: usize,
        ) -> Self {
            Self {
                outcomes,
                max_messages,
            }
        }
    }

    #[async_trait::async_trait]
    impl Provider for CondenseAwareProvider {
        fn id(&self) -> &str {
            "anthropic"
        }

        fn carries_structured_verbatim(&self, _inbound: firstpass_core::Dialect) -> bool {
            true
        }

        async fn complete(
            &self,
            req: &ModelRequest,
            _auth: &Auth,
        ) -> Result<ModelResponse, ProviderError> {
            if req.messages.len() > self.max_messages {
                return Err(http(
                    400,
                    "prompt is too long: 900000 tokens > 200000 maximum",
                ));
            }
            match self.outcomes.get(&req.model) {
                Some(Ok(r)) => Ok(r.clone()),
                _ => Ok(resp(&req.model, "served after condensing")),
            }
        }
    }

    #[tokio::test]
    async fn condensing_is_a_last_resort_and_never_fires_while_a_taller_rung_remains() {
        // Rung 0 overflows, rung 1 serves. Condensing must NOT happen: climbing costs the client
        // nothing in fidelity, so it is strictly better than dropping their history.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let mut req = base_request();
        req.messages = (0..40)
            .map(|i| crate::provider::ChatMessage::text("user", format!("turn {i}")))
            .collect();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let cfg = firstpass_core::config::CondenseConfig {
            keep_head: 2,
            keep_tail: 3,
        };
        let (providers, _log) = counted_registry(vec![
            (HAIKU, Err(http(400, "prompt is too long"))),
            (SONNET, Ok(resp(SONNET, "served whole"))),
        ]);
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.condense = Some(&cfg);

        let (out, trace) = route_enforce(c).await;

        assert!(matches!(out, EngineOutcome::Served(_)), "{out:?}");
        assert_eq!(
            trace.attempts.len(),
            2,
            "overflow then serve — no condensed retry"
        );
        assert_eq!(trace.final_.served_rung, Some(1));
    }

    #[tokio::test]
    async fn condensing_rescues_a_request_that_overflowed_every_rung() {
        // Both rungs overflow. Without condensing this request simply fails; the trade here is not
        // a faithful answer versus a degraded one, it is a degraded answer versus none.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let mut req = base_request();
        req.messages = (0..40)
            .map(|i| crate::provider::ChatMessage::text("user", format!("turn {i}")))
            .collect();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let cfg = firstpass_core::config::CondenseConfig {
            keep_head: 2,
            keep_tail: 3,
        };
        let health = GateHealthRegistry::new();

        // Without condense configured: the request fails.
        let (providers, _l) = counted_registry(vec![
            (HAIKU, Err(http(400, "prompt is too long"))),
            (SONNET, Err(http(400, "prompt is too long"))),
        ]);
        let (bare_out, _t) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        assert!(
            !matches!(bare_out, EngineOutcome::Served(_)),
            "{bare_out:?}"
        );

        // With condense: the retry is a DIFFERENT (smaller) request, so the mock's overflow no
        // longer applies — the provider answers and the ladder serves it.
        let mut outs: HashMap<String, Result<ModelResponse, ProviderError>> = HashMap::new();
        outs.insert(HAIKU.to_owned(), Err(http(400, "prompt is too long")));
        outs.insert(SONNET.to_owned(), Err(http(400, "prompt is too long")));
        let overflow_until_small = CondenseAwareProvider::new(outs, 10);
        let mut map: HashMap<String, Arc<dyn Provider>> = HashMap::new();
        map.insert("anthropic".to_owned(), Arc::new(overflow_until_small));
        let providers = ProviderRegistry::from_map(map);
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.condense = Some(&cfg);

        let (out, trace) = route_enforce(c).await;

        assert!(
            matches!(out, EngineOutcome::Served(_)),
            "condensing must rescue a request that fits nowhere: {out:?}"
        );
        // The overflow attempts stay on the receipt — they are WHY the answer is condensed.
        assert!(
            trace.attempts.len() >= 3,
            "the overflows must remain visible: {:?}",
            trace.attempts.iter().map(|a| a.rung).collect::<Vec<_>>()
        );
        assert!(trace.attempts[0].gates[0].reason.as_deref() == Some(reason::CONTEXT_OVERFLOW));
    }

    #[tokio::test]
    async fn condensing_works_under_speculation_too() {
        // Found in review: condensing lived inside the serial engine, so with speculation on the
        // config read as enabled and did nothing — the receipts would show requests failing
        // anyway, with no signal that the feature had opted out.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let mut req = base_request();
        req.messages = (0..40)
            .map(|i| crate::provider::ChatMessage::text("user", format!("turn {i}")))
            .collect();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let cfg = firstpass_core::config::CondenseConfig {
            keep_head: 2,
            keep_tail: 3,
        };
        let mut map: HashMap<String, Arc<dyn Provider>> = HashMap::new();
        map.insert(
            "anthropic".to_owned(),
            Arc::new(CondenseAwareProvider::new(HashMap::new(), 10)),
        );
        let providers = ProviderRegistry::from_map(map);
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.condense = Some(&cfg);
        c.speculation = 1; // the path that silently skipped condensing

        let (out, _trace) = route_enforce(c).await;

        assert!(
            matches!(out, EngineOutcome::Served(_)),
            "condensing must work under speculation, not just serial: {out:?}"
        );
    }

    #[tokio::test]
    async fn a_malformed_request_still_aborts_without_paying_the_next_rung() {
        // The other half: escalating a genuinely broken request only buys the same rejection at a
        // higher price, so an unrecognised 400 must still stop the ladder.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let (providers, log) = counted_registry(vec![
            (
                HAIKU,
                Err(http(
                    400,
                    r#"{"error":{"message":"messages: field required"}}"#,
                )),
            ),
            (SONNET, Ok(resp(SONNET, "never reached"))),
        ]);
        let health = GateHealthRegistry::new();

        let (out, _trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;

        assert!(!matches!(out, EngineOutcome::Served(_)), "{out:?}");
        assert_eq!(
            *log.lock().unwrap(),
            vec![HAIKU.to_owned()],
            "a broken request must not be re-sent at a higher price"
        );
    }

    #[tokio::test]
    async fn speculation_prefetches_next_rung_but_serves_identically() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());

        // Serial baseline: rung 0 passes → rung 1 is never even called.
        let (providers, log) = counted_registry(vec![
            (HAIKU, Ok(resp(HAIKU, "answer"))),
            (SONNET, Ok(resp(SONNET, "other"))),
        ]);
        let health = GateHealthRegistry::new();
        let (serial_out, serial_trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        assert_eq!(
            *log.lock().unwrap(),
            vec![HAIKU.to_owned()],
            "serial must not touch rung 1 when rung 0 passes"
        );

        // Speculative (k=1): rung 1 fires concurrently, but rung 0 still serves.
        let (providers, log) = counted_registry(vec![
            (HAIKU, Ok(resp(HAIKU, "answer"))),
            (SONNET, Ok(resp(SONNET, "other"))),
        ]);
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.speculation = 1;
        let (spec_out, spec_trace) = route_enforce(c).await;

        assert!(
            log.lock().unwrap().contains(&SONNET.to_owned()),
            "speculation must fire rung 1 ahead: {:?}",
            *log.lock().unwrap()
        );

        // Served result is byte-identical to serial (same rung, same bytes).
        let (a, b) = match (serial_out, spec_out) {
            (EngineOutcome::Served(a), EngineOutcome::Served(b)) => (a, b),
            _ => panic!("both variants must serve"),
        };
        assert_eq!(
            (a.model, a.text, a.out_tokens),
            (b.model, b.text, b.out_tokens)
        );
        assert_eq!(spec_trace.final_.served_rung, Some(0));
        assert_eq!(spec_trace.attempts.len(), 1, "only rung 0 is gated");
        // Honest waste: the completed speculative rung's cost is recorded in the total.
        assert!(
            spec_trace.final_.total_cost_usd > serial_trace.final_.total_cost_usd,
            "speculative waste must show in total cost: spec={} serial={}",
            spec_trace.final_.total_cost_usd,
            serial_trace.final_.total_cost_usd
        );
    }

    #[tokio::test]
    async fn speculation_preserves_escalation_result() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        // Rung 0 empty (fails non-empty), rung 1 real (passes) — prefetched concurrently.
        let (providers, _log) = counted_registry(vec![
            (HAIKU, Ok(resp(HAIKU, ""))),
            (SONNET, Ok(resp(SONNET, "real answer"))),
        ]);
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.speculation = 2; // window wider than the ladder must clamp, not panic
        let (out, trace) = route_enforce(c).await;
        match out {
            EngineOutcome::Served(r) => assert_eq!(r.model, SONNET),
            other => panic!("expected served, got {other:?}"),
        }
        assert_eq!(trace.final_.served_rung, Some(1));
        assert_eq!(trace.attempts.len(), 2);
        assert_eq!(trace.final_.escalations, 1);
        assert_eq!(trace.attempts[0].verdict, Verdict::Fail);
        assert_eq!(trace.attempts[1].verdict, Verdict::Pass);
    }

    /// Latency A/B: p50/p95/p99 of serial vs speculative escalation over many requests. Every request
    /// escalates (rung 0 fails the gate) and each rung costs ~DELAY ms; serial pays both rungs
    /// sequentially while speculation prefetches rung 1 during rung 0's gate. Run with `--nocapture`
    /// to see the distribution. Offline (mock delays) but the exact shape a live serial-vs-spec A/B
    /// produces — swap the mock for a live provider for real-provider numbers.
    // Paused virtual time: the mock's delays are `tokio::time::sleep`, so the clock advances by
    // exactly the simulated latency. A wall-clock p95 on a shared CI runner flaked on one
    // scheduler hiccup (macOS, 2026-10-29) while measuring nothing about the router.
    #[tokio::test(start_paused = true)]
    async fn latency_ab_speculative_beats_serial_p95() {
        const DELAY: u64 = 40;
        const N: usize = 30;
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());

        fn pctl(sorted: &[u64], p: f64) -> u64 {
            let i = (((sorted.len() - 1) as f64) * p).round() as usize;
            sorted[i]
        }

        let mut serial = Vec::with_capacity(N);
        let mut spec = Vec::with_capacity(N);
        for run in 0..(2 * N) {
            let speculation = u32::from(run >= N); // first N serial, next N speculative
            let mut outs: HashMap<String, Result<ModelResponse, ProviderError>> = HashMap::new();
            outs.insert(HAIKU.to_owned(), Ok(resp(HAIKU, ""))); // empty → fails gate → escalate
            outs.insert(SONNET.to_owned(), Ok(resp(SONNET, "ok")));
            let mut map: HashMap<String, Arc<dyn Provider>> = HashMap::new();
            map.insert(
                "anthropic".to_owned(),
                Arc::new(MockProvider::new("anthropic", outs).with_delay(DELAY)),
            );
            let providers = ProviderRegistry::from_map(map);
            let health = GateHealthRegistry::new();
            let mut c = ctx(
                &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
            );
            c.speculation = speculation;
            let start = tokio::time::Instant::now();
            let _ = route_enforce(c).await;
            let ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
            if speculation == 0 {
                serial.push(ms);
            } else {
                spec.push(ms);
            }
        }
        serial.sort_unstable();
        spec.sort_unstable();
        println!(
            "latency A/B (per-rung {DELAY}ms, escalate every request):\n  serial     p50={} p95={} p99={}\n  spec(k=1)  p50={} p95={} p99={}",
            pctl(&serial, 0.5),
            pctl(&serial, 0.95),
            pctl(&serial, 0.99),
            pctl(&spec, 0.5),
            pctl(&spec, 0.95),
            pctl(&spec, 0.99),
        );
        // Speculation runs rung 0 + rung 1 concurrently → ~1 rung of latency vs ~2 serial.
        assert!(
            pctl(&spec, 0.95) * 4 < pctl(&serial, 0.95) * 3,
            "spec p95 {}ms should beat serial p95 {}ms by >25%",
            pctl(&spec, 0.95),
            pctl(&serial, 0.95)
        );
    }

    #[tokio::test]
    async fn speculation_never_fires_past_max_rungs() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned(), OPUS.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        // All fail the gate → best-attempt fallback serves the highest reached rung.
        let (providers, log) = counted_registry(vec![
            (HAIKU, Ok(resp(HAIKU, ""))),
            (SONNET, Ok(resp(SONNET, ""))),
            (OPUS, Ok(resp(OPUS, ""))),
        ]);
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.max_rungs = 2;
        c.speculation = 5; // huge window, but the ceiling is 2 rungs
        let (out, trace) = route_enforce(c).await;

        assert!(
            !log.lock().unwrap().contains(&OPUS.to_owned()),
            "must not fire beyond max_rungs: {:?}",
            *log.lock().unwrap()
        );
        assert_eq!(trace.attempts.len(), 2);
        assert_eq!(trace.final_.served_from, ServedFrom::BestAttempt);
        assert_eq!(trace.final_.served_rung, Some(1));
        match out {
            EngineOutcome::Served(r) => assert_eq!(r.model, SONNET),
            other => panic!("expected best-attempt served, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn speculation_cuts_wall_clock_vs_serial() {
        // The latency payoff, verified offline: rung 0 fails the gate, so serial pays rung 0 + rung
        // 1 latency *sequentially*; speculation fires both concurrently and finishes in ~one rung's
        // time. Timing-based, but the margin (a full 80ms rung) dwarfs scheduler jitter. This proves
        // the overlap mechanism — absolute live p95 still needs a real-provider run.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());

        let build = || {
            let mut outs = HashMap::new();
            outs.insert(HAIKU.to_owned(), Ok(resp(HAIKU, ""))); // fails non-empty
            outs.insert(SONNET.to_owned(), Ok(resp(SONNET, "real answer"))); // passes
            let mock = MockProvider::new("anthropic", outs).with_delay(80);
            let mut map: HashMap<String, Arc<dyn Provider>> = HashMap::new();
            map.insert("anthropic".to_owned(), Arc::new(mock));
            ProviderRegistry::from_map(map)
        };

        let providers = build();
        let health = GateHealthRegistry::new();
        let t = std::time::Instant::now();
        let _ = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        let serial = t.elapsed();

        let providers = build();
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.speculation = 1;
        let t = std::time::Instant::now();
        let _ = route_enforce(c).await;
        let spec = t.elapsed();

        assert!(
            spec < serial * 3 / 4,
            "speculation must overlap rung latencies: serial={serial:?} spec={spec:?}"
        );
    }

    /// A gate that always passes but scores by parsing the candidate text as `f64` — lets a test
    /// drive an exact aggregate score without depending on a real gate's scoring internals.
    #[derive(Debug)]
    struct ScoreGate;

    #[async_trait::async_trait]
    impl Gate for ScoreGate {
        fn id(&self) -> &str {
            "score"
        }

        async fn evaluate(&self, _req: &ModelRequest, resp: &ModelResponse) -> GateResult {
            let score = resp.text.trim().parse::<f64>().unwrap_or(0.0);
            GateResult {
                gate_id: self.id().to_owned(),
                verdict: Verdict::Pass,
                score: Some(firstpass_core::Score::clamped(score)),
                cost_usd: 0.0,
                ms: 0,
                reason: None,
                evidence_ref: None,
            }
        }
    }

    #[tokio::test]
    async fn serve_threshold_escalates_past_low_scoring_rung() {
        // Both rungs pass ScoreGate's verdict; only score decides. Haiku scores 0.5 (< 0.8, must
        // escalate even though it "passed"); Sonnet scores 0.9 (>= 0.8, serves).
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(ScoreGate)];
        let req = base_request();
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, "0.5"))),
            ("anthropic", SONNET, Ok(resp(SONNET, "0.9"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.serve_threshold = Some(0.8);
        let (out, trace) = route_enforce(c).await;

        assert!(matches!(out, EngineOutcome::Served(r) if r.model == SONNET));
        assert_eq!(trace.attempts.len(), 2);
        // Both rungs actually passed the gate's verdict — proving escalation was score-driven.
        assert_eq!(trace.attempts[0].verdict, Verdict::Pass);
        assert_eq!(trace.attempts[1].verdict, Verdict::Pass);
        assert_eq!(trace.final_.escalations, 1);
        assert_eq!(trace.final_.served_rung, Some(1));
        assert_eq!(trace.final_.served_from, ServedFrom::Attempt);
    }

    #[tokio::test]
    async fn serve_threshold_does_not_serve_a_pass_below_threshold() {
        // A single-rung ladder: the gate passes it, but its score (0.3) is below the 0.8
        // threshold, so it must NOT serve as a normal pass — it can only be reached via the
        // best-attempt fallback once the ladder is exhausted.
        let ladder = vec![HAIKU.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(ScoreGate)];
        let req = base_request();
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, "0.3")))]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.serve_threshold = Some(0.8);
        let (out, trace) = route_enforce(c).await;

        assert!(matches!(out, EngineOutcome::Served(r) if r.model == HAIKU));
        assert_eq!(
            trace.attempts[0].verdict,
            Verdict::Pass,
            "gate verdict was Pass"
        );
        assert_eq!(
            trace.final_.served_from,
            ServedFrom::BestAttempt,
            "score below threshold must fall back, not serve as a normal pass"
        );
    }

    #[tokio::test]
    async fn serve_threshold_none_serves_on_verdict_regardless_of_score() {
        // Same low-scoring rung as above, but with no threshold configured: today's rule (verdict
        // alone) must serve it as a normal pass.
        let ladder = vec![HAIKU.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(ScoreGate)];
        let req = base_request();
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, "0.1")))]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        assert_eq!(c.serve_threshold, None);
        let (out, trace) = route_enforce(c).await;

        assert!(matches!(out, EngineOutcome::Served(r) if r.model == HAIKU));
        assert_eq!(trace.final_.served_from, ServedFrom::Attempt);
    }

    // ---- Bandit start_rung integration tests ----------------------------------------

    /// Bandit off (default start_rung=0): `ctx()` already sets start_rung=0, and all existing
    /// tests pass — this test just makes the invariant explicit.
    #[tokio::test]
    async fn bandit_off_start_rung_zero_is_byte_identical() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (providers, log) = counted_registry(vec![
            (HAIKU, Ok(resp(HAIKU, "answer"))),
            (SONNET, Ok(resp(SONNET, "other"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        assert_eq!(c.start_rung, 0, "default start_rung must be 0 (bandit off)");
        let (out, trace) = route_enforce(c).await;
        // Rung 0 (haiku) serves; rung 1 is never called.
        assert!(matches!(out, EngineOutcome::Served(r) if r.model == HAIKU));
        assert_eq!(trace.final_.served_rung, Some(0));
        assert_eq!(*log.lock().unwrap(), vec![HAIKU.to_owned()]);
    }

    /// start_rung=1 skips rung 0 (haiku is never called), gates rung 1 (sonnet), serves on pass.
    #[tokio::test]
    async fn start_rung_1_skips_rung_0_and_serves_rung_1() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (providers, log) = counted_registry(vec![
            (HAIKU, Ok(resp(HAIKU, "haiku answer"))),
            (SONNET, Ok(resp(SONNET, "sonnet answer"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.start_rung = 1; // bandit would set this
        let (out, trace) = route_enforce(c).await;

        // Served from rung 1; rung 0 was never called.
        assert!(matches!(out, EngineOutcome::Served(r) if r.model == SONNET));
        assert_eq!(trace.final_.served_rung, Some(1));
        assert_eq!(trace.attempts.len(), 1, "only rung 1 attempted");
        assert_eq!(trace.attempts[0].rung, 1);
        assert!(
            !log.lock().unwrap().contains(&HAIKU.to_owned()),
            "rung 0 must never fire when start_rung=1: {:?}",
            *log.lock().unwrap()
        );
    }

    /// start_rung=1, rung 1 fails the gate → escalates to rung 2, serves rung 2 on pass.
    #[tokio::test]
    async fn start_rung_1_escalates_to_rung_2_on_gate_fail() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned(), OPUS.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        // Rung 1 (sonnet) returns empty → fails non-empty; rung 2 (opus) passes.
        let (providers, log) = counted_registry(vec![
            (HAIKU, Ok(resp(HAIKU, "haiku"))),
            (SONNET, Ok(resp(SONNET, ""))), // fails non-empty
            (OPUS, Ok(resp(OPUS, "real answer"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.start_rung = 1;
        let (out, trace) = route_enforce(c).await;

        assert!(matches!(out, EngineOutcome::Served(r) if r.model == OPUS));
        assert_eq!(trace.final_.served_rung, Some(2));
        assert_eq!(trace.attempts.len(), 2); // rungs 1 and 2 only
        assert_eq!(trace.attempts[0].rung, 1);
        assert_eq!(trace.attempts[0].verdict, Verdict::Fail);
        assert_eq!(trace.attempts[1].rung, 2);
        assert_eq!(trace.attempts[1].verdict, Verdict::Pass);
        // Rung 0 (haiku) must never have been called.
        assert!(
            !log.lock().unwrap().contains(&HAIKU.to_owned()),
            "rung 0 must not fire with start_rung=1"
        );
    }

    /// max_rungs is still respected when start_rung > 0: if start_rung=1 and max_rungs=1,
    /// only rung 1 is attempted even if it fails the gate.
    #[tokio::test]
    async fn max_rungs_respected_with_nonzero_start_rung() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned(), OPUS.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        // All fail the gate (empty) but max_rungs=1 limits us to one attempt.
        let (providers, _log) = counted_registry(vec![
            (HAIKU, Ok(resp(HAIKU, ""))),
            (SONNET, Ok(resp(SONNET, ""))),
            (OPUS, Ok(resp(OPUS, ""))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.start_rung = 1;
        c.max_rungs = 1;
        let (_out, trace) = route_enforce(c).await;

        assert_eq!(
            trace.attempts.len(),
            1,
            "max_rungs=1 must limit to one attempt even with start_rung=1"
        );
        assert_eq!(trace.attempts[0].rung, 1, "the one attempt must be rung 1");
    }

    /// Guarantee invariant: bandit selects start_rung=1, but rung 1 fails the gate →
    /// the engine escalates to rung 2 and serves its passing output, never the failing one.
    #[tokio::test]
    async fn invariant_failed_start_rung_never_served_escalates_to_passing_rung() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned(), OPUS.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let (providers, _log) = counted_registry(vec![
            (HAIKU, Ok(resp(HAIKU, "haiku"))),
            (SONNET, Ok(resp(SONNET, "  "))), // fails non-empty (whitespace only)
            (OPUS, Ok(resp(OPUS, "the correct answer"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.start_rung = 1;
        let (out, trace) = route_enforce(c).await;

        // The served answer must be the passing higher rung's output, never the failing one.
        match out {
            EngineOutcome::Served(r) => {
                assert_eq!(r.model, OPUS, "must serve the passing rung's model");
                assert_eq!(
                    r.text, "the correct answer",
                    "served text must be from the passing rung"
                );
            }
            other => panic!("expected served answer, got error: {other:?}"),
        }
        assert_eq!(trace.final_.served_rung, Some(2));
        assert_eq!(trace.final_.served_from, ServedFrom::Attempt);
        // The whitespace-only answer from rung 1 must never have been served.
        assert_eq!(trace.attempts[0].rung, 1);
        assert_eq!(trace.attempts[0].verdict, Verdict::Fail);
    }

    /// A gate that always abstains; `fail_closed` controls its §7.2 abstain policy.
    #[derive(Debug)]
    struct AbstainGate {
        fail_closed: bool,
    }

    #[async_trait::async_trait]
    impl Gate for AbstainGate {
        fn id(&self) -> &str {
            "flaky"
        }
        async fn evaluate(&self, _req: &ModelRequest, _resp: &ModelResponse) -> GateResult {
            GateResult::abstain(self.id(), "timeout", 0)
        }
        fn abstain_fails_closed(&self) -> bool {
            self.fail_closed
        }
    }

    #[tokio::test]
    async fn fail_open_abstain_serves_fail_closed_abstain_escalates() {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let req = base_request();
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();

        // Fail-open (default): the abstain never blocks — rung 0 serves.
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(AbstainGate { fail_closed: false })];
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, "cheap answer"))),
            ("anthropic", SONNET, Ok(resp(SONNET, "expensive answer"))),
        ]);
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        assert!(matches!(out, EngineOutcome::Served(r) if r.model == HAIKU));
        assert_eq!(trace.final_.served_rung, Some(0));

        // Fail-closed: the same abstain blocks serving like a Fail — escalate to rung 1. The
        // receipt still records the *abstain* (honest), only the aggregate verdict fails.
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(AbstainGate { fail_closed: true })];
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, "cheap answer"))),
            ("anthropic", SONNET, Ok(resp(SONNET, "expensive answer"))),
        ]);
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        // Both rungs abstain under fail-closed, so nothing passes: best-attempt fallback serves
        // the last rung after full escalation — the point is the escalation happened.
        assert_eq!(trace.attempts.len(), 2, "fail-closed abstain must escalate");
        assert_eq!(trace.final_.escalations, 1);
        assert_eq!(
            trace.attempts[0].gates[0].verdict,
            Verdict::Abstain,
            "receipt records the honest abstain, not a rewritten Fail"
        );
        assert!(matches!(out, EngineOutcome::Served(_)));
    }

    // ── ADR 0008 Phase 3: elastic verification serving path ──────────────────────────────────
    // A realistic elastic config: λ plus the calibration provenance every real λ carries.
    fn elastic_cfg(expensive: &[&str], lambda: f64) -> firstpass_core::config::ElasticConfig {
        firstpass_core::config::ElasticConfig {
            expensive_gates: expensive.iter().map(|s| (*s).to_owned()).collect(),
            lambda,
            alpha: Some(0.10),
            delta: Some(0.05),
            calibration_id: Some("cal-mbpp-v1".to_owned()),
        }
    }

    #[tokio::test]
    async fn elastic_off_records_no_elastic_field() {
        // Wire/hash-chain contract: with elastic unconfigured the trace carries no decision and the
        // field serializes away entirely (no JSON key), so the canonical hash is byte-identical to a
        // pre-elastic build. This is what keeps every existing audit chain valid.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let req = base_request();
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, "answer")))]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (_out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        assert!(trace.elastic.is_none());
        let json = serde_json::to_string(&trace).unwrap();
        assert!(
            !json.contains("elastic"),
            "elastic must not appear in the wire form when off"
        );
    }

    #[tokio::test]
    async fn elastic_serve_skip_skips_expensive_gate_and_records_receipt() {
        // Visible ScoreGate scores 0.9 ≥ λ=0.5 → the conformal bound authorizes serving WITHOUT the
        // expensive gate. Proof it was skipped: the expensive gate id never appears in the receipt.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(ScoreGate), Box::new(JsonValidGate)];
        let req = base_request();
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, "0.9")))]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let el = elastic_cfg(&["json-valid"], 0.5);
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.elastic = Some(&el);
        let (out, trace) = route_enforce(c).await;

        assert!(matches!(out, EngineOutcome::Served(r) if r.model == HAIKU));
        assert_eq!(trace.final_.served_rung, Some(0));
        // Only the visible gate ran; the expensive one was skipped.
        assert_eq!(trace.attempts[0].gates.len(), 1);
        assert_eq!(trace.attempts[0].gates[0].gate_id, "score");
        let d = trace.elastic.expect("elastic decision recorded");
        assert_eq!(d.action, ElasticAction::ServeSkip);
        assert!((d.signal - 0.9).abs() < 1e-9);
        assert!((d.lambda - 0.5).abs() < 1e-9);
        // Receipt records WHY the skip was authorized: the calibration provenance.
        assert_eq!(d.alpha, Some(0.10));
        assert_eq!(d.delta, Some(0.05));
        assert_eq!(d.calibration_id.as_deref(), Some("cal-mbpp-v1"));
    }

    #[tokio::test]
    async fn elastic_escalate_now_skips_expensive_and_escalates() {
        // Visible NonEmptyGate fails on empty text → signal 0 → escalate WITHOUT paying for the
        // expensive gate. Sonnet's non-empty answer clears λ → serve-skip at rung 1.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate), Box::new(JsonValidGate)];
        let req = base_request();
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, "   "))),
            ("anthropic", SONNET, Ok(resp(SONNET, "real answer"))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let el = elastic_cfg(&["json-valid"], 0.5);
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.elastic = Some(&el);
        let (out, trace) = route_enforce(c).await;

        assert!(matches!(out, EngineOutcome::Served(r) if r.model == SONNET));
        assert_eq!(trace.final_.escalations, 1);
        assert_eq!(trace.final_.served_rung, Some(1));
        // Rung 0: only the visible gate ran (expensive skipped), and it escalated.
        assert_eq!(trace.attempts[0].gates.len(), 1);
        assert_eq!(trace.attempts[0].gates[0].gate_id, "non-empty");
        assert_eq!(trace.attempts[0].verdict, Verdict::Fail);
        // The served rung's decision is what the trace records.
        assert_eq!(trace.elastic.unwrap().action, ElasticAction::ServeSkip);
    }

    #[tokio::test]
    async fn elastic_ambiguous_middle_runs_expensive_gate() {
        // Visible score 0.3 is between the floor (0) and λ=0.8 → ambiguous → run the expensive gate
        // and let the full verdict decide. Proof it ran: both gate ids appear in the receipt.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(ScoreGate), Box::new(JsonValidGate)];
        let req = base_request();
        // "0.3" scores 0.3 on ScoreGate AND parses as valid JSON → expensive gate passes → serve.
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, "0.3")))]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let el = elastic_cfg(&["json-valid"], 0.8);
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.elastic = Some(&el);
        let (out, trace) = route_enforce(c).await;

        assert!(matches!(out, EngineOutcome::Served(r) if r.model == HAIKU));
        assert_eq!(trace.final_.served_rung, Some(0));
        // Both the visible and the expensive gate ran.
        assert_eq!(trace.attempts[0].gates.len(), 2);
        let ids: Vec<&str> = trace.attempts[0]
            .gates
            .iter()
            .map(|g| g.gate_id.as_str())
            .collect();
        assert!(ids.contains(&"score") && ids.contains(&"json-valid"));
        let d = trace.elastic.unwrap();
        assert_eq!(d.action, ElasticAction::Verified);
        assert!((d.signal - 0.3).abs() < 1e-9);
    }

    /// Reads the request; verdict is the candidate text (`pass` / `abstain` / anything else fails).
    #[derive(Debug)]
    struct ReqGate;

    #[async_trait::async_trait]
    impl Gate for ReqGate {
        fn id(&self) -> &str {
            "req"
        }
        fn reads_request_text(&self) -> bool {
            true
        }
        async fn evaluate(&self, _req: &ModelRequest, resp: &ModelResponse) -> GateResult {
            let verdict = match resp.text.as_str() {
                "pass" => Verdict::Pass,
                "abstain" => Verdict::Abstain,
                _ => Verdict::Fail,
            };
            GateResult::deterministic(self.id(), verdict, 0)
        }
    }

    /// Reads the request and always passes.
    #[derive(Debug)]
    struct PassReqGate;

    #[async_trait::async_trait]
    impl Gate for PassReqGate {
        fn id(&self) -> &str {
            "pass-req"
        }
        fn reads_request_text(&self) -> bool {
            true
        }
        async fn evaluate(&self, _req: &ModelRequest, _resp: &ModelResponse) -> GateResult {
            GateResult::deterministic(self.id(), Verdict::Pass, 0)
        }
    }

    /// ADR 0016: a similar hit is served only when a request-reading gate ran and passed. A
    /// skipped (auto-disabled) or abstaining one leaves only response-only gates, which is not a
    /// check of the new request.
    #[tokio::test]
    async fn regate_needs_a_request_reading_gate_to_run_and_pass() {
        let ladder = vec![HAIKU.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate), Box::new(ReqGate)];
        let req = base_request();
        let providers = registry(vec![]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());

        let health = GateHealthRegistry::new();
        let c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        assert!(regate_cached(&c, &resp(HAIKU, "pass")).await.serve);
        assert!(!regate_cached(&c, &resp(HAIKU, "fail")).await.serve);
        // Fail-open abstain aggregates to Pass, but nothing checked the request.
        assert!(!regate_cached(&c, &resp(HAIKU, "abstain")).await.serve);

        // Auto-disable `req` for this tenant: one abstain over a window of 1.
        let health = GateHealthRegistry::new().with_budget("req", 1, 0.5);
        health.record("acme", "req", true);
        assert!(!health.enabled("acme", "req"));
        let c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        let rg = regate_cached(&c, &resp(HAIKU, "pass")).await;
        assert_eq!(rg.attempt.verdict, Verdict::Pass, "non-empty alone passes");
        assert!(!rg.serve, "served with the request-reading gate skipped");

        // A blocking gate's Fail withholds the cached answer even when the score rule would serve.
        let leak = format!("pass {}{}", "AKIA", "IOSFODNN7EXAMPLE");
        let health = GateHealthRegistry::new();
        for (block, served) in [(false, true), (true, false)] {
            let gates: Vec<Box<dyn Gate>> = vec![
                Box::new(crate::output_guard::NoSecretsGate),
                Box::new(PassReqGate),
            ];
            let ids = if block {
                vec!["no-secrets".to_owned()]
            } else {
                vec![]
            };
            let gates = crate::gate::mark_blocking(gates, &ids);
            let mut c = ctx(
                &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
            );
            c.serve_threshold = Some(0.0);
            assert_eq!(regate_cached(&c, &resp(HAIKU, &leak)).await.serve, served);
        }
    }

    // ── ADR 0015: blocking guard gates ───────────────────────────────────────────────────────
    // The credential is assembled at runtime so no realistic secret sits in the source.
    fn leak() -> String {
        format!("here {}{}", "AKIA", "IOSFODNN7EXAMPLE")
    }

    async fn guard_run(
        speculation: u32,
        block: bool,
        threshold: Option<f64>,
        rung_texts: [&str; 2],
        extra: Vec<Box<dyn Gate>>,
    ) -> (EngineOutcome, Trace) {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let mut gates: Vec<Box<dyn Gate>> = vec![Box::new(crate::output_guard::NoSecretsGate)];
        gates.extend(extra);
        let blocking = if block {
            vec!["no-secrets".to_owned()]
        } else {
            vec![]
        };
        let gates = crate::gate::mark_blocking(gates, &blocking);
        let req = base_request();
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, rung_texts[0]))),
            ("anthropic", SONNET, Ok(resp(SONNET, rung_texts[1]))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.speculation = speculation;
        c.serve_threshold = threshold;
        route_enforce(c).await
    }

    #[tokio::test]
    async fn blocking_gate_withholds_when_every_rung_leaks() {
        let l = leak();
        for spec in [0, 1] {
            for threshold in [None, Some(0.0)] {
                let (out, trace) = guard_run(spec, true, threshold, [&l, &l], vec![]).await;
                assert!(
                    matches!(&out, EngineOutcome::Failed(m) if m == WITHHELD_BY_GUARD),
                    "spec {spec} threshold {threshold:?}: {out:?}"
                );
                assert_eq!(trace.final_.served_from, ServedFrom::Error);
                assert_eq!(trace.final_.served_rung, None);
                // The verdict and rule id are on the receipt, the secret is not.
                assert_eq!(trace.attempts.len(), 2);
                assert_eq!(trace.attempts[0].gates[0].verdict, Verdict::Fail);
                assert_eq!(
                    trace.attempts[0].gates[0].reason.as_deref(),
                    Some("secret:aws-access-key-id")
                );
                let json = serde_json::to_string(&trace).unwrap();
                assert!(!json.contains("IOSFODNN7EXAMPLE"));
            }
        }
    }

    #[tokio::test]
    async fn without_block_on_fail_the_best_attempt_is_still_served() {
        let l = leak();
        for spec in [0, 1] {
            let (out, trace) = guard_run(spec, false, None, [&l, &l], vec![]).await;
            assert!(
                matches!(&out, EngineOutcome::Served(r) if r.model == SONNET),
                "spec {spec}: record-only keeps today's best-attempt serve"
            );
            assert_eq!(trace.final_.served_from, ServedFrom::BestAttempt);
            // ... and the verdict is still recorded.
            assert_eq!(trace.attempts[1].gates[0].verdict, Verdict::Fail);
        }
    }

    #[tokio::test]
    async fn blocking_gate_escalates_past_a_leaking_rung_to_a_clean_one() {
        let l = leak();
        for spec in [0, 1] {
            let (out, trace) = guard_run(spec, true, None, [&l, "all clear"], vec![]).await;
            assert!(
                matches!(&out, EngineOutcome::Served(r) if r.model == SONNET && r.text == "all clear")
            );
            assert_eq!(trace.final_.served_from, ServedFrom::Attempt);
            assert_eq!(trace.final_.served_rung, Some(1));
        }
    }

    #[tokio::test]
    async fn blocked_rung_never_becomes_the_best_attempt() {
        // Rung 0 is clean but fails json-valid; rung 1 leaks. Nothing passes, so the best attempt
        // is served -- and it must be rung 0, not the leaking rung 1 that is "higher".
        let l = leak();
        for spec in [0, 1] {
            let extra: Vec<Box<dyn Gate>> = vec![Box::new(JsonValidGate)];
            let (out, trace) = guard_run(spec, true, None, ["not json", &l], extra).await;
            assert!(
                matches!(&out, EngineOutcome::Served(r) if r.model == HAIKU),
                "spec {spec}: {out:?}"
            );
            assert_eq!(trace.final_.served_from, ServedFrom::BestAttempt);
            assert_eq!(trace.final_.served_rung, Some(0));
        }
    }

    #[tokio::test]
    async fn serve_threshold_cannot_serve_a_blocked_attempt() {
        // threshold 0.0 serves any attempt on score alone (verdict ignored); a record-only guard
        // therefore serves the leak, a blocking one must not.
        let l = leak();
        let (out, _) = guard_run(0, false, Some(0.0), [&l, &l], vec![]).await;
        assert!(matches!(out, EngineOutcome::Served(_)));
        let (out, _) = guard_run(0, true, Some(0.0), [&l, &l], vec![]).await;
        assert!(matches!(out, EngineOutcome::Failed(_)));
    }

    #[tokio::test]
    async fn elastic_serve_skip_cannot_serve_a_blocked_attempt() {
        // lambda 0.0: every visible score clears it, so ServeSkip fires even for a failing rung.
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates = crate::gate::mark_blocking(
            vec![Box::new(crate::output_guard::NoSecretsGate) as Box<dyn Gate>],
            &["no-secrets".to_owned()],
        );
        let req = base_request();
        let l = leak();
        let providers = registry(vec![
            ("anthropic", HAIKU, Ok(resp(HAIKU, &l))),
            ("anthropic", SONNET, Ok(resp(SONNET, &l))),
        ]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let el = elastic_cfg(&["json-valid"], 0.0);
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.elastic = Some(&el);
        let (out, _) = route_enforce(c).await;
        assert!(matches!(out, EngineOutcome::Failed(_)), "{out:?}");
    }

    #[tokio::test]
    async fn abstain_from_a_blocking_gate_is_not_a_block() {
        // The blocking marker applies to Fail only; an abstain follows on_abstain (fail-open here).
        #[derive(Debug)]
        struct Flaky;
        #[async_trait::async_trait]
        impl Gate for Flaky {
            fn id(&self) -> &str {
                "classifier"
            }
            async fn evaluate(&self, _: &ModelRequest, _: &ModelResponse) -> GateResult {
                GateResult::abstain(self.id(), "timeout", 0)
            }
        }
        let ladder = vec![HAIKU.to_owned()];
        let gates = crate::gate::mark_blocking(
            vec![Box::new(Flaky) as Box<dyn Gate>],
            &["classifier".to_owned()],
        );
        let req = base_request();
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, "fine")))]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let (out, trace) = route_enforce(ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        ))
        .await;
        assert!(matches!(out, EngineOutcome::Served(_)));
        assert_eq!(trace.attempts[0].gates[0].verdict, Verdict::Abstain);
    }

    fn windows(rungs: &[(&str, u64)]) -> PriceTable {
        rungs.iter().fold(PriceTable::defaults(), |t, (m, w)| {
            t.with_context_window(m, Some(*w))
        })
    }

    /// Every rung answers; the returned attempts show which were actually called.
    async fn run_sized(req: &ModelRequest, prices: &PriceTable, speculation: u32) -> Trace {
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let calls = Arc::new(CallLog::default());
        let providers = ProviderRegistry::from_map(HashMap::from([(
            "anthropic".to_owned(),
            calls.clone() as Arc<dyn Provider>,
        )]));
        let auth = Auth::default();
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, &gates, req, &providers, &auth, prices, None, &health,
        );
        c.speculation = speculation;
        let (_, trace) = route_enforce(c).await;
        // Upstream calls, not attempts: a skipped rung must never reach the provider.
        let called = calls.0.lock().unwrap().clone();
        for skip in &trace.skipped_rungs {
            assert!(!called.contains(&skip.model), "called a skipped rung");
        }
        trace
    }

    #[derive(Debug, Default)]
    struct CallLog(std::sync::Mutex<Vec<String>>);

    #[async_trait::async_trait]
    impl Provider for CallLog {
        fn id(&self) -> &str {
            "anthropic"
        }
        async fn complete(
            &self,
            req: &ModelRequest,
            _auth: &Auth,
        ) -> Result<ModelResponse, ProviderError> {
            self.0.lock().unwrap().push(req.model.clone());
            Ok(resp(&req.model, "ok"))
        }
    }

    fn sized_request(text_len: usize, max_tokens: u64) -> ModelRequest {
        let mut req = base_request();
        req.raw = serde_json::json!({
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "a".repeat(text_len)}],
        });
        req
    }

    #[tokio::test]
    async fn a_rung_the_request_cannot_fit_is_skipped_without_a_call() {
        let prices = windows(&[(HAIKU, 1000)]);
        for speculation in [0, 1] {
            // 7208 bytes / 8 = 901 tokens, plus max_tokens 100 = 1001 > 1000.
            let trace = run_sized(&sized_request(7208, 100), &prices, speculation).await;
            assert_eq!(trace.attempts.len(), 1, "speculation={speculation}");
            assert_eq!(trace.attempts[0].model, SONNET);
            assert_eq!(trace.final_.served_rung, Some(1));
            assert_eq!(trace.final_.escalations, 0);
            assert_eq!(
                trace.skipped_rungs,
                [SkippedRung {
                    rung: 0,
                    model: HAIKU.to_owned(),
                    reason: reason::CONTEXT_OVERFLOW.to_owned(),
                }]
            );
            // Exactly the window fits, even though the bytes upper bound is far over it.
            let trace = run_sized(&sized_request(7200, 100), &prices, speculation).await;
            assert_eq!(trace.attempts[0].model, HAIKU);
            assert!(trace.skipped_rungs.is_empty());
        }
    }

    #[tokio::test]
    async fn an_unknown_window_is_never_skipped() {
        // Priced by the operator with no window, and no catalog behind the table.
        let no_window = [HAIKU, SONNET]
            .iter()
            .fold(PriceTable::new(), |t, m| t.with_rates(m, 1.0, 1.0, None));
        let huge = sized_request(10_000_000, 100);
        let trace = run_sized(&huge, &no_window, 0).await;
        assert_eq!(trace.attempts[0].model, HAIKU);
        assert!(trace.skipped_rungs.is_empty());
        assert_eq!(trace.price_sources[HAIKU], "operator");

        // The catalog's window is used without any `[[price]]`: 10 MB is over 1.2M tokens, and
        // both models take fewer.
        let trace = run_sized(&huge, &PriceTable::defaults(), 0).await;
        assert!(trace.attempts.is_empty());
        assert_eq!(trace.skipped_rungs.len(), 2);
        // The receipt names both rungs' catalog entry, called or not.
        for rung in [HAIKU, SONNET] {
            assert!(
                trace.price_sources[rung].starts_with("catalog:20"),
                "{rung}"
            );
        }
    }

    #[tokio::test]
    async fn every_rung_too_small_takes_the_overflow_path_including_condense() {
        let prices = windows(&[(HAIKU, 500), (SONNET, 500)]);
        let trace = run_sized(&sized_request(8000, 100), &prices, 0).await;
        assert!(trace.attempts.is_empty());
        assert_eq!(trace.skipped_rungs.len(), 2);
        assert_eq!(trace.final_.served_from, ServedFrom::Error);

        // With condense, the smaller retry fits the last rung and is served.
        let mut req = base_request();
        req.messages = (0..20)
            .map(|i| crate::provider::ChatMessage {
                role: if i % 2 == 0 { "user" } else { "assistant" }.into(),
                content: "a".repeat(400).into(),
            })
            .collect();
        let ladder = vec![HAIKU.to_owned(), SONNET.to_owned()];
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(NonEmptyGate)];
        let providers = registry(vec![("anthropic", SONNET, Ok(resp(SONNET, "ok")))]);
        let auth = Auth::default();
        let health = GateHealthRegistry::new();
        let cfg = firstpass_core::config::CondenseConfig {
            keep_head: 1,
            keep_tail: 1,
        };
        let mut c = ctx(
            &ladder, &gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.condense = Some(&cfg);
        let (out, trace) = route_enforce(c).await;
        assert!(matches!(out, EngineOutcome::Served(r) if r.model == SONNET));
        assert_eq!(trace.attempts.len(), 1);
        assert_eq!(trace.skipped_rungs.len(), 2);
    }

    #[test]
    fn the_lower_bound_ignores_base64_payloads() {
        let blob = "A".repeat(80_000);
        for body in [
            serde_json::json!({"messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "data": blob}},
                {"type": "text", "text": "12345678"}]}]}),
            serde_json::json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{blob}")}},
                {"type": "text", "text": "12345678"}]}]}),
            serde_json::json!({"contents": [{"parts": [
                {"inlineData": {"mimeType": "image/png", "data": blob}},
                {"text": "12345678"}]}]}),
        ] {
            assert_eq!(min_body_tokens(&body), 1, "{}", &body.to_string()[..60]);
            // The translated path (no raw body) ignores them too.
            let mut req = base_request();
            req.max_tokens = 0;
            req.messages[0].content = body["messages"][0]["content"].clone();
            assert!(min_tokens(&req) <= 1);
        }
        let trimmed = serde_json::json!({"context_management": {}, "system": "a".repeat(80)});
        assert_eq!(min_body_tokens(&trimmed), 0);
    }

    /// Sleeps `delay_ms`, then returns `verdict`; counts calls and records when each started.
    #[derive(Debug)]
    struct TimedGate {
        id: &'static str,
        verdict: Verdict,
        delay_ms: u64,
        cost_usd: f64,
        fail_closed: bool,
        started: Arc<std::sync::Mutex<Vec<tokio::time::Instant>>>,
    }

    #[async_trait::async_trait]
    impl Gate for TimedGate {
        fn id(&self) -> &str {
            self.id
        }
        fn abstain_fails_closed(&self) -> bool {
            self.fail_closed
        }
        async fn evaluate(&self, _: &ModelRequest, _: &ModelResponse) -> GateResult {
            self.started
                .lock()
                .unwrap()
                .push(tokio::time::Instant::now());
            tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
            GateResult {
                cost_usd: self.cost_usd,
                ..GateResult::deterministic(self.id, self.verdict, self.delay_ms)
            }
        }
    }

    fn timed(id: &'static str, verdict: Verdict, delay_ms: u64) -> TimedGate {
        TimedGate {
            id,
            verdict,
            delay_ms,
            cost_usd: 0.0,
            fail_closed: false,
            started: Arc::default(),
        }
    }

    async fn route_one(gates: &[Box<dyn Gate>], elastic: Option<&ElasticConfig>) -> Trace {
        let ladder = vec![HAIKU.to_owned()];
        let req = base_request();
        let providers = registry(vec![("anthropic", HAIKU, Ok(resp(HAIKU, "ok")))]);
        let (auth, prices) = (Auth::default(), PriceTable::defaults());
        let health = GateHealthRegistry::new();
        let mut c = ctx(
            &ladder, gates, &req, &providers, &auth, &prices, None, &health,
        );
        c.elastic = elastic;
        route_enforce(c).await.1
    }

    #[tokio::test(start_paused = true)]
    async fn concurrent_gates_match_sequential_order_and_aggregate() {
        const V: [Verdict; 3] = [Verdict::Pass, Verdict::Fail, Verdict::Abstain];
        const IDS: [&str; 3] = ["a", "b", "c"];
        for combo in 0..27_usize {
            for closed in 0..8_usize {
                let gates: Vec<Box<dyn Gate>> = (0..3)
                    .map(|i| {
                        // Later gates finish first, so completion order is the reverse.
                        let mut g = timed(
                            IDS[i],
                            V[combo / 3_usize.pow(i as u32) % 3],
                            30 - 10 * i as u64,
                        );
                        g.fail_closed = closed & (1 << i) != 0;
                        Box::new(g) as Box<dyn Gate>
                    })
                    .collect();
                let mut reference = Vec::new();
                for g in &gates {
                    reference.push(g.evaluate(&base_request(), &resp(HAIKU, "ok")).await);
                }
                let fail_closed = gates
                    .iter()
                    .filter(|g| g.abstain_fails_closed())
                    .map(|g| g.id())
                    .collect();
                let trace = route_one(&gates, None).await;
                let a = &trace.attempts[0];
                assert_eq!(a.gates, reference, "combo {combo} closed {closed}");
                assert_eq!(a.verdict, aggregate_with_policy(&reference, &fail_closed));
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn gates_take_the_slowest_not_the_sum() {
        let gates: Vec<Box<dyn Gate>> = ["a", "b", "c"]
            .into_iter()
            .map(|id| Box::new(timed(id, Verdict::Pass, 100)) as Box<dyn Gate>)
            .collect();
        let t0 = tokio::time::Instant::now();
        let trace = route_one(&gates, None).await;
        assert_eq!(t0.elapsed(), Duration::from_millis(100));
        assert!(trace.attempts[0].gate_ms.is_some());
    }

    /// Sequential evaluation never short-circuited, so a free gate's Fail does not skip a costly
    /// gate: spend and receipt are what they were.
    #[tokio::test(start_paused = true)]
    async fn a_failing_free_gate_does_not_change_gate_spend() {
        let mut judge = timed("judge", Verdict::Pass, 10);
        judge.cost_usd = 0.25;
        let calls = judge.started.clone();
        let gates: Vec<Box<dyn Gate>> =
            vec![Box::new(timed("free", Verdict::Fail, 0)), Box::new(judge)];
        let trace = route_one(&gates, None).await;
        assert_eq!(calls.lock().unwrap().len(), 1);
        assert_eq!(trace.final_.gate_cost_usd, 0.25);
        assert_eq!(trace.attempts[0].verdict, Verdict::Fail);
    }

    #[tokio::test(start_paused = true)]
    async fn elastic_stages_stay_staged_and_each_runs_concurrently() {
        let elastic = ElasticConfig {
            // Above any score, so a passing cheap stage is "ambiguous" and verifies.
            lambda: 2.0,
            alpha: Some(0.1),
            delta: Some(0.05),
            expensive_gates: vec!["x".into(), "y".into()],
            calibration_id: Some("c".into()),
        };
        let x = timed("x", Verdict::Pass, 100);
        let y = timed("y", Verdict::Pass, 100);
        let (xs, ys) = (x.started.clone(), y.started.clone());
        let gates: Vec<Box<dyn Gate>> = vec![
            Box::new(x),
            Box::new(timed("a", Verdict::Pass, 100)),
            Box::new(y),
            Box::new(timed("b", Verdict::Pass, 100)),
        ];
        let t0 = tokio::time::Instant::now();
        let trace = route_one(&gates, Some(&elastic)).await;
        assert_eq!(t0.elapsed(), Duration::from_millis(200));
        assert_eq!(xs.lock().unwrap()[0] - t0, Duration::from_millis(100));
        assert_eq!(ys.lock().unwrap()[0] - t0, Duration::from_millis(100));
        let ids: Vec<&str> = trace.attempts[0]
            .gates
            .iter()
            .map(|g| g.gate_id.as_str())
            .collect();
        assert_eq!(ids, ["a", "b", "x", "y"], "cheap stage, then expensive");

        // A failing cheap stage escalates without ever starting the expensive one.
        let x = timed("x", Verdict::Pass, 100);
        let xs = x.started.clone();
        let gates: Vec<Box<dyn Gate>> = vec![Box::new(x), Box::new(timed("a", Verdict::Fail, 1))];
        let _ = route_one(&gates, Some(&elastic)).await;
        assert!(xs.lock().unwrap().is_empty());
    }
}

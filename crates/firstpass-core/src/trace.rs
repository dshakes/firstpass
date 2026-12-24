//! The audit trace (SPEC §9.1) — the tamper-evident record of one routing decision.
//!
//! A trace captures *why* a request went where it did and *what it cost*: the features it was
//! routed on, every attempt and its gate verdicts, the final served outcome, and the savings
//! versus always calling the top rung. Each record links to the previous via [`Trace::prev_hash`]
//! (see [`crate::hashchain`]), so the log is append-only and any tampering is detectable.
//!
//! **The serde field names in this module are the wire/audit contract.** External auditors
//! parse them and re-derive the hash chain; renaming one is a breaking change that requires a
//! schema/version bump, never a silent edit.

use crate::Result;
use crate::config::Mode;
use crate::features::Features;
use crate::hashchain::{Chained, record_hash};
use crate::select::Arm;
use crate::verdict::{GateResult, Score, Verdict};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use uuid::Uuid;

/// Regime classification from the k-sample visible-pass count (ADR 0008).
///
/// The three regimes are validated on MBPP (k=5, n=150): 0/5 pass → 0% oracle-correct (12% of
/// traffic); 5/5 pass → 99% oracle-correct (65%); 1–4/5 → mixed (23%). Keyed on the pass
/// *count*, not entropy — the entropy AUC (0.431) was falsified; the count AUC is decisive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeRegime {
    /// All k samples passed — oracle-correct ≈99% (validated on MBPP).
    ConfidentPass,
    /// Zero of k samples passed — oracle-correct ≈0%.
    ConfidentFail,
    /// 1..k-1 samples passed — mixed signal; verification information is worth its cost.
    Ambiguous,
}

impl ProbeRegime {
    /// Classify a pass-count into one of three regimes.
    ///
    /// - `0` → `ConfidentFail`
    /// - `pass_count >= k` → `ConfidentPass`
    /// - otherwise → `Ambiguous`
    #[must_use]
    pub fn classify(pass_count: u32, k: u32) -> Self {
        if pass_count == 0 {
            Self::ConfidentFail
        } else if pass_count >= k {
            Self::ConfidentPass
        } else {
            Self::Ambiguous
        }
    }
}

/// The shadow-probe signal recorded on a sampled receipt (ADR 0008 Phase 1). Records the k-sample
/// gate-pass-count signal and its cost separately from the served cost, so savings math is clean.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeSignal {
    /// Number of parallel probe samples drawn.
    pub k: u32,
    /// How many of the k samples would have been served under the route's gate/threshold rule.
    pub gate_pass_count: u32,
    /// Which of the three validated regimes this request falls into.
    pub regime: ProbeRegime,
    /// USD cost of the k shadow model calls — **separate** from `trace.final_.total_cost_usd`
    /// so per-request savings math is not polluted by measurement cost.
    pub probe_cost_usd: f64,
}

/// The action elastic verification (ADR 0008 Phase 3) took on the served rung.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElasticAction {
    /// Visible signal cleared λ → served **without** running the expensive gates (skip authorized
    /// by the conformal bound). This is the un-verified serve the bound must cover.
    ServeSkip,
    /// Visible gates failed (signal at the floor) → escalated **without** paying for the expensive
    /// gates on a doomed attempt.
    EscalateNow,
    /// Ambiguous middle → the expensive gates ran as usual; the gate decided.
    Verified,
}

/// Why elastic verification (ADR 0008 Phase 3) skipped or ran the expensive gates on the served
/// rung — recorded so an auditor can see *why* verification was skipped and check the conformal
/// bound authorized it. Absent when elastic is off (the default), keeping pre-elastic traces
/// byte-identical and hash-chain compatible.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticDecision {
    /// Which of the three regimes fired.
    pub action: ElasticAction,
    /// The visible-gate score that drove the decision (`gate_score` over the cheap gates).
    pub signal: f64,
    /// The calibrated skip threshold λ the signal was compared against.
    pub lambda: f64,
    /// Target served-failure α the λ was calibrated at (provenance, from config).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// Confidence (1−δ) the λ was calibrated at (provenance, from config).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Provenance id of the calibration run that produced λ (from config).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_id: Option<String>,
}

/// The rollout arm this request landed in (ADR 0009 D1), recorded so an auditor can re-derive
/// arm membership from the receipt alone. Absent when the route has no rollout — byte-identical
/// What Firstpass *would* have done for an observed request (ADR 0009 D2).
///
/// This describes a counterfactual that was never served, so it must never enter the conformal
/// calibration set for served failures — it is a separate estimate with its own sample size.
/// Pooling it with served outcomes would let a projection contaminate the published bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowSignal {
    /// Rung that would have been served, if any gate passed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub would_serve_rung: Option<u32>,
    /// Whether the ladder would have produced a servable answer at all.
    pub would_pass: bool,
    /// What the shadow evaluation cost to run.
    pub projected_cost_usd: f64,
    /// What the request actually cost upstream, for comparison.
    pub actual_cost_usd: f64,
    /// Present when shadow did not run, saying why — a skipped measurement is recorded rather
    /// than silently absent, so a projection that has stopped tracking is visible in the record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
}

/// to pre-rollout traces and hash-chain compatible.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutRecord {
    /// Configured percent at decision time. Recorded because it changes as an operator ramps,
    /// and a bound computed over a window spanning a ramp must be able to see that.
    pub percent: f64,
    /// Which identity was held constant (`session` / `request` / `tenant`).
    pub key: String,
    /// The bucket this request fell in, within `0..10_000`.
    pub bucket: u32,
    /// Whether this request enforced. The observed arm is not a failure — it is the control.
    pub enforced: bool,
}

/// Which arm of a certified-selection experiment served this request (ADR 0014).
///
/// Present on every request of a route that has a `[route.challenger]`, in *both* arms: the
/// incumbent arm is the control, and a log that only marked the challenger could not be split back
/// into the two populations. `arm` is the ladder that actually served — once an experiment halts,
/// sessions that would have gone to the challenger are served by the incumbent and are recorded
/// as such, so per-arm cost is never blended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentRecord {
    /// The ladder that served this request.
    pub arm: Arm,
    /// Configured challenger percent at decision time.
    pub percent: f64,
    /// The session's bucket within `0..10_000` (domain-tagged `challenger`).
    pub bucket: u32,
    /// Identity of the experiment configuration this request ran under (ladders, margin, alpha;
    /// see `Challenger::fingerprint`). Evidence is only pooled across receipts that share it.
    pub fingerprint: String,
    /// The family of challengers this request is evidence for, when the route has more than one
    /// (ADR 0019 §A); `fingerprint` is then the first of them. Absent for a single challenger, so
    /// those receipts serialize byte-identically to before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<FamilyRecord>,
}

/// The challengers registered together on a route, and the family-wise error they share. The Holm
/// certify threshold at rank `i` is `(k − i + 1) / alpha`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FamilyRecord {
    /// Number of challengers registered (`K`).
    pub k: u32,
    /// Family-wise error rate of certification.
    pub alpha: f64,
    /// Each challenger's fingerprint, in config order (see `Challenger::family_fingerprint`).
    pub fingerprints: Vec<String>,
}

impl ExperimentRecord {
    /// The fingerprint of every experiment this request is evidence for.
    pub fn fingerprints(&self) -> impl Iterator<Item = &str> {
        let one = self.family.is_none().then_some(self.fingerprint.as_str());
        let many = self.family.iter().flat_map(|f| &f.fingerprints);
        one.into_iter().chain(many.map(String::as_str))
    }
}

/// The randomized audit mark on a request (ADR 0019 §D).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AuditRecord {
    /// Probability with which this session was drawn into the slice.
    pub propensity: f64,
    /// The session's bucket within `0..10_000` (domain-tagged `audit`); drawn when below
    /// `propensity × 10_000`.
    pub bucket: u32,
}

/// A single routing decision, start to finish.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    /// Time-ordered unique id (UUIDv7).
    pub trace_id: Uuid,
    /// Hash of the previous record in this chain (or [`crate::hashchain::GENESIS_HASH`]).
    pub prev_hash: String,
    /// Tenant this trace belongs to.
    pub tenant_id: String,
    /// Session (e.g. an agent run) this request is part of.
    pub session_id: String,
    /// When the decision was made.
    pub ts: Timestamp,
    /// Serving mode in effect.
    pub mode: Mode,
    /// Which policy produced this decision.
    pub policy: PolicyRef,
    /// The request that was routed.
    pub request: RequestInfo,
    /// Every attempt made, cheapest rung first.
    pub attempts: Vec<Attempt>,
    /// Verdicts that arrived after serving (deferred gates, feedback API). Attach over time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deferred: Vec<DeferredVerdict>,
    /// The final served outcome and its economics.
    #[serde(rename = "final")]
    pub final_: FinalOutcome,
    /// Shadow probe signal (ADR 0008 Phase 1). Absent when probe is off (the default) or when
    /// this request was not in the configured `sample_rate` — byte-identical to pre-probe traces
    /// and hash-chain compatible (the `skip_serializing_if` keeps absent = absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<ProbeSignal>,
    /// Which rollout arm this request was in (ADR 0009 D1). Absent when the route has no
    /// rollout configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollout: Option<RolloutRecord>,
    /// Counterfactual signal from shadow scoring (ADR 0009 D2). Absent unless shadow is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow: Option<ShadowSignal>,
    /// Index of the route that handled this request, so a downstream outcome arriving later can
    /// be attributed to the route that actually produced it (ADR 0009 D3).
    ///
    /// Without this the guardrail has to pool every tenant's outcomes onto one route, which in a
    /// multi-route config means a failing route can be masked by healthy siblings — the guard
    /// would sit green while the thing it guards degrades. Absent on traces written before this
    /// field existed; the guardrail treats absent as route 0, its prior behaviour.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route_ix: Option<u32>,
    /// Shadow prediction of `P(gate-pass)` for the start rung (ADR 0008 Phase 2), from the
    /// per-query predictor. Absent when the predictor is off (the default) — byte-identical to
    /// pre-predictor traces and hash-chain compatible. Recorded but never acted on in this phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_pass: Option<f64>,
    /// Cumulative gate-pass prior per ladder rung from the pre-generation decision-model prior
    /// (verified predictive routing), in ladder order: `decision_prior[r]` is `P(rung r fully
    /// handles this request)`. Absent when `[escalation.prior]` is off (the default) —
    /// byte-identical to pre-prior traces and hash-chain compatible. Feeds the start-rung
    /// expected-cost argmin; the gate still verifies every output regardless.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_prior: Option<Vec<f64>>,
    /// Elastic verification decision (ADR 0008 Phase 3) on the served rung: why the expensive gates
    /// were skipped or run, plus the λ / calibration provenance the skip was authorized under.
    /// Absent when elastic is off (the default) — byte-identical to pre-elastic traces and
    /// hash-chain compatible (the `skip_serializing_if` keeps absent = absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elastic: Option<ElasticDecision>,
    /// The risk-control certificate the serve threshold was taken from: which controller, the
    /// threshold, and the evidence behind it. Inside the hash chain, so an auditor can check from
    /// the receipt alone which guarantee this answer was served under — and a later edit to it
    /// breaks the chain. Absent when no serve threshold was in force (plain pass/fail serving) —
    /// byte-identical to earlier traces and hash-chain compatible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risk: Option<RiskCertificate>,
    /// Which certified-selection arm served this request (ADR 0014). Absent unless the route has
    /// a `[route.challenger]` — byte-identical to earlier traces and hash-chain compatible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<ExperimentRecord>,
    /// Present when this request's session is in the randomized audit slice (ADR 0019 §D). Absent
    /// otherwise — byte-identical to earlier traces and hash-chain compatible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<AuditRecord>,
    /// The upstream provider that was contacted when the request ended in an error and there
    /// are no attempts to read the provider from. Absent (empty) on successful traces — the
    /// provider is then authoritative on the attempt. `skip_serializing_if` keeps old hashes
    /// intact: an absent field serializes as absent, not as `""`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub upstream_provider: String,
    /// The virtual key that made this request (ADR 0017). Absent for every request that did not
    /// authenticate with a virtual key — byte-identical to earlier traces and hash-chain
    /// compatible. An identifier, not a secret: it names the spender and does not authenticate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_id: Option<String>,
    /// Why this request was served WITHOUT gating although an `enforce` route matched it (e.g.
    /// `ladder_dialect_mismatch`, `mode_observe`), or `no_gate_ran` when no gate reached a verdict
    /// on the served answer. `batch_cost_unknown` and `background_cost_unknown` mark a message
    /// batch and a background response, whose `total_cost_usd` is 0 without being the cost;
    /// `embeddings_cost_estimated` marks one that is an estimate. Absent otherwise, and skipped when absent, so
    /// a receipt written before this field existed still deserializes and re-derives the same hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ungated_reason: Option<String>,
    /// Rungs passed over without an upstream call because the request could not run on them. Not
    /// attempts: nothing was billed. On a relay that followed rejected translations, also the rungs
    /// that were called and refused (`rejected_<status>`). Absent when empty, so earlier receipts re-derive the
    /// same hash.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_rungs: Vec<SkippedRung>,
    /// Cache-aware session pin decision (ADR 0020). Absent when no `[route.session]` is configured
    /// or the route's `policy` is not `pin` — byte-identical to earlier traces and hash-chain
    /// compatible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_pin: Option<SessionPinDecision>,
    /// Which replica wrote this receipt, and how many there were (ADR 0022). Absent unless
    /// `FIRSTPASS_REPLICA_ID` is set — byte-identical to earlier traces and hash-chain compatible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replica: Option<ReplicaRef>,
    /// This answer was streamed to the client while it was being generated (ADR 0021): how much
    /// left before the verdict, and how it ended. Absent unless the route is `stream = "window"`
    /// and the upstream streamed, so earlier receipts re-derive the same hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_window: Option<WindowRecord>,
    /// The client hung up before its response was complete. Absent otherwise, so earlier receipts
    /// re-derive the same hash.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub client_gone: bool,
    /// `total_cost_usd` holds an estimate, because the vendor never said what a call used: the
    /// call's worst case, or the input it reported plus the request's output cap. Absent
    /// otherwise, so earlier receipts re-derive the same hash.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cost_estimated: bool,
    /// Where the price of each model on this receipt came from (ADR 0024): `operator` for a
    /// `[[price]]` block, `catalog:<date>` for the bundled catalog's entry of that date. In enforce
    /// mode, one entry per ladder rung, so the baseline's model is covered too; a passthrough
    /// receipt names the model it was billed as. An attempt whose model is missing here had no price,
    /// so its zero cost is "unknown", not "free"; a cache hit called no model and has no entry. Absent when empty, so earlier receipts re-derive the same hash.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub price_sources: BTreeMap<String, String>,
}

/// Most replicas one deployment may be configured with. Also bounds what an auditor's tool will
/// enumerate for a `replica.of` read from an untrusted export.
pub const MAX_REPLICAS: u32 = 1000;

/// The replica that wrote a receipt, and the number configured at the time (ADR 0022). Each replica
/// keeps its own hash chain; `of` commits, inside every receipt, to how many chains exist.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaRef {
    /// A stable name ending in `-<ordinal>`, e.g. the StatefulSet pod name `fp-1`.
    pub id: String,
    /// How many replicas were configured.
    pub of: u32,
}

impl ReplicaRef {
    /// A validated reference.
    ///
    /// # Errors
    /// [`crate::Error::BadReplica`] if `id` is not a DNS label ending in `-<ordinal>`, `of` is not
    /// in `1..=`[`MAX_REPLICAS`], or the ordinal is not below `of`.
    pub fn new(id: &str, of: u32) -> Result<Self> {
        let r = Self {
            id: id.to_owned(),
            of,
        };
        r.check().map(|()| r)
    }

    /// The rules of [`Self::new`], for a reference read from a stored receipt.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn check(&self) -> Result<()> {
        let bad = |why: &str| {
            crate::Error::BadReplica(format!("replica {:?} of {}: {why}", self.id, self.of))
        };
        let (_, ordinal) = split_replica_id(&self.id)
            .ok_or_else(|| bad("the id must be a DNS label ending in `-<ordinal>`, like `fp-0`"))?;
        if !(1..=MAX_REPLICAS).contains(&self.of) {
            return Err(bad("the number of replicas must be from 1 to 1000"));
        }
        if ordinal >= self.of {
            return Err(bad(
                "ordinals start at 0, so this one must be below the number of replicas",
            ));
        }
        Ok(())
    }
}

/// Split a replica id into its name and ordinal: `fp-1` is `("fp", 1)`. `None` for anything that
/// is not a DNS label ending in `-<ordinal>` (no leading zeros, so an ordinal has one spelling).
#[must_use]
pub fn split_replica_id(id: &str) -> Option<(&str, u32)> {
    let (name, ordinal) = id.rsplit_once('-')?;
    let label = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-';
    let canonical = ordinal.bytes().all(|b| b.is_ascii_digit())
        && (ordinal.len() == 1 || !ordinal.starts_with('0'));
    if id.len() > 63 || name.is_empty() || name.starts_with('-') || !id.bytes().all(label) {
        return None;
    }
    canonical
        .then(|| ordinal.parse().ok())
        .flatten()
        .map(|n| (name, n))
}

/// How a window-streamed answer ended (ADR 0021).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowOutcome {
    /// The held tail was released and the client got the whole answer.
    Completed,
    /// The answer was not servable and none of it had left; the ladder went on as in buffered mode.
    Held,
    /// The answer was not servable and part of it had already left: a served failure.
    FailedAfterRelease,
    /// The upstream stream broke or ended without its final event.
    UpstreamCut,
    /// The client went away, so the upstream call was cancelled.
    ClientDisconnected,
}

impl WindowOutcome {
    /// The name as serialized.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Held => "held",
            Self::FailedAfterRelease => "failed_after_release",
            Self::UpstreamCut => "upstream_cut",
            Self::ClientDisconnected => "client_disconnected",
        }
    }
}

/// The window-streaming part of a receipt (see [`Trace::stream_window`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowRecord {
    /// The route's `stream_window_chars`.
    pub hold_chars: u32,
    /// Characters of answer text sent to the client before the verdict.
    pub released_chars: u64,
    /// How it ended.
    pub outcome: WindowOutcome,
    /// Why, for anything but `completed`: a fixed token, e.g. `gate_failed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Milliseconds from the request reaching the proxy to the first text leaving it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_release_ms: Option<u64>,
    /// The provider's usage never arrived, so the attempt's `cost_usd` is the call's worst case.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cost_estimated: bool,
}

/// A rung the request did not run on (see [`Trace::skipped_rungs`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkippedRung {
    /// Ladder rung (0 = cheapest).
    pub rung: u32,
    /// `provider/model`.
    pub model: String,
    /// Why, e.g. [`crate::verdict::reason::CONTEXT_OVERFLOW`].
    pub reason: String,
}

/// Which rule the session pinner applied for this request (ADR 0020).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinRule {
    /// No prior pin in this session; set the pin to whatever rung served this request.
    Cold,
    /// Mid-turn tool-loop: stay on the pinned rung.
    PinnedToolLoop,
    /// Arithmetic did not authorise a switch; stay on the pinned rung.
    Stay,
    /// Cache arithmetic authorised a downgrade to a cheaper rung.
    Downgrade,
    /// A gate failure on the pinned rung triggered an escalation; re-pinned to the rung that passed.
    UpgradeGateFail,
}

/// The session pin decision written to the receipt for this request (ADR 0020).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionPinDecision {
    /// Which of the five rules fired.
    pub rule: PinRule,
    /// Rung the session was pinned to entering this request (absent if cold start).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_before: Option<String>,
    /// Rung the session is pinned to leaving this request.
    pub pinned_after: String,
    /// Arithmetic when a switch was considered (downgrade, upgrade, or cold with an alternative).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch: Option<SwitchArithmetic>,
}

/// The numbers behind a switch/stay decision (ADR 0020).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwitchArithmetic {
    /// `L`: cached tokens on the current (from) rung.
    pub cached_tokens: f64,
    /// `d`: estimated new uncached input tokens per call.
    pub new_tokens_per_call: f64,
    /// `o`: estimated output tokens per call.
    pub output_tokens_per_call: f64,
    /// USD / 1M input tokens of the current (from) rung.
    pub from_input_per_mtok: f64,
    /// USD / 1M input tokens of the candidate (to) rung.
    pub to_input_per_mtok: f64,
    /// One-off cache re-write penalty in USD.
    pub penalty_usd: f64,
    /// USD saved per call once warm on the target rung.
    pub per_call_saving_usd: f64,
    /// Calls to repay the penalty.
    pub break_even_calls: crate::switch::BreakEven,
    /// Estimate of remaining calls the pinner used.
    pub expected_remaining_calls: f64,
    /// How that estimate was derived (`"config_override"`, `"session_mean"`, or `"default"`).
    pub expected_remaining_calls_basis: String,
    /// Safety margin applied to `break_even_calls`.
    pub safety_margin: f64,
    /// Whether the arithmetic authorised the switch.
    pub decided_switch: bool,
    /// Actual cache write cost billed on the first call after the switch (reconciliation). Absent
    /// when no model switch occurred on this request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub penalty_billed_usd: Option<f64>,
    /// `penalty_billed_usd − penalty_usd` (reconciliation delta). Absent when no switch occurred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub penalty_delta_usd: Option<f64>,
}

/// Which controller supplied the serve threshold. Precedence is e-process > ACI > fixed
/// (ADR 0011): only the e-process's bound holds at the round it is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThresholdSource {
    /// Anytime-valid e-process: served-failure ≤ α at every round, with probability ≥ 1−δ.
    Eprocess,
    /// Adaptive conformal: long-run average served-failure → α. No per-round guarantee.
    Aci,
    /// A configured constant. No guarantee is claimed.
    Fixed,
}

/// The guarantee a served answer was decided under (see [`Trace::risk`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RiskCertificate {
    /// Which controller supplied the threshold.
    pub source: ThresholdSource,
    /// The serve threshold in force: a gate score at or above it was servable.
    pub threshold: f64,
    /// Target served-failure rate (e-process, ACI).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// Family-wise error budget (e-process only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// E-value backing the threshold; `>= 1/delta` whenever certified (e-process only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e_value: Option<f64>,
    /// Round at which the threshold was first certified (e-process only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certified_at_round: Option<u64>,
    /// Outcomes the e-value was computed from (e-process only). Absent on receipts written before
    /// the field existed, which re-derive the same hash; so is `calibration_digest`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_n: Option<u64>,
    /// Commitment to those outcomes, in order, and the controller's parameters (e-process only).
    /// See [`crate::eprocess::EProcessRiskControl::digest`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_digest: Option<String>,
}

/// Reference to the policy that produced a decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyRef {
    /// Policy identity/version, e.g. `"static@v0"` or `"bandit@v3"`.
    pub id: String,
    /// Whether this decision was a deliberate exploration draw (bounded, §, only in enforce).
    #[serde(default)]
    pub explore: bool,
    /// The probability the logging policy assigned to the start rung it chose — the
    /// Horvitz-Thompson denominator for IPS / SNIPS off-policy evaluation.
    ///
    /// `None` for deterministic (non-exploring) policies. `skip_serializing_if` keeps old
    /// trace bytes byte-identical when `None`, preserving hash-chain compatibility with
    /// existing logs. Only populated when `[escalation.exploration]` is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub propensity: Option<f64>,
    /// Resolved routing-mode profile when it was explicitly set (header / route / global env).
    /// `None` means `Balanced` was in effect (the default, no override active). Absent from
    /// the JSON when `None` → byte-identical serialization for all existing traces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_profile: Option<String>,
}

/// The routed request, described without its raw content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestInfo {
    /// Wire API the caller used, e.g. `"anthropic.messages"` / `"openai.chat"`.
    pub api: String,
    /// Salted hash of the prompt — never the prompt text itself.
    pub prompt_hash: String,
    /// The versioned feature vector routing keyed on.
    pub features: Features,
    /// The verified-cache key this decision was filed under (or looked up by), when it is not
    /// `prompt_hash`: set only for `[escalation.verified_cache] key = "canonical"`, where the key
    /// hashes a canonical projection of the body rather than its raw bytes. Recorded on both the
    /// decision that fills the cache and the hit, so an auditor can match the two. Absent
    /// otherwise, so pre-existing receipts serialize byte-identically and re-derive the same hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
}

/// One attempt at a rung: the model call plus the gates run against its output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attempt {
    /// Ladder rung (0 = cheapest).
    pub rung: u32,
    /// Model called, `provider/model`.
    pub model: String,
    /// Provider segment (denormalized for cheap querying).
    pub provider: String,
    /// Input tokens consumed, **uncached only**.
    ///
    /// When the caller uses prompt caching this is the small remainder; the bulk of the prompt is
    /// reported separately below and billed at different rates. Read `billable_input()` rather
    /// than this field for anything cost-shaped.
    pub in_tokens: u64,
    /// Prompt tokens written to the provider's cache on this call, billed at a **premium**
    /// (Anthropic: 1.25× base input).
    ///
    /// Defaults to 0, so a receipt written before this field existed still deserializes and still
    /// re-derives the same hash — the field is skipped when zero.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_write_tokens: u64,
    /// The part of `cache_write_tokens` written with a one-hour lifetime, billed at a higher
    /// premium (Anthropic: 2x base input). Skipped when zero, so a receipt written before this
    /// field existed still re-derives the same hash and the same cost.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_write_1h_tokens: u64,
    /// Prompt tokens served from the provider's cache, billed at a **discount** (Anthropic: 0.1×
    /// base input). Same zero-default reasoning as `cache_write_tokens`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_read_tokens: u64,
    /// Output tokens produced.
    pub out_tokens: u64,
    /// USD cost of this model call (excludes gate cost).
    pub cost_usd: f64,
    /// Wall-clock latency of the model call.
    pub latency_ms: u64,
    /// Wall-clock time spent evaluating this attempt's gates. Gates run concurrently, so this is
    /// not the sum of each [`GateResult::ms`]. Absent when no gate ran, and on receipts written
    /// before the field existed, which re-derive the same hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_ms: Option<u64>,
    /// Gate verdicts for this attempt's output.
    pub gates: Vec<GateResult>,
    /// The attempt's overall verdict (the aggregate that drove escalate-or-serve).
    pub verdict: Verdict,
    /// The model stopped at the request's output-token limit, so the answer is cut off and a gate
    /// failure on it may describe the cap rather than the model. Skipped when false, so a receipt
    /// written before this field existed still re-derives the same hash.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// Why the model stopped, when it neither finished nor hit the caller's own output cap:
    /// `refusal`, `pause_turn` or `model_context_window_exceeded` (Anthropic's names, used for
    /// every provider's equivalent). Skipped otherwise, so a receipt written before this field
    /// existed still re-derives the same hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    /// The model id the provider's response body *said* it served (Anthropic/OpenAI `model`,
    /// Gemini `modelVersion`), as opposed to [`Attempt::model`], the id Firstpass asked for.
    ///
    /// **Provider self-report, not verification.** It pins the snapshot an alias resolved to and
    /// exposes substitution the provider (or a gateway/base-URL override) declares; a provider
    /// that misreports its model is not detected. Skipped when absent, so a receipt written before
    /// this field existed still deserializes and re-derives the same hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported_model: Option<String>,
    /// Upstream 429s retried on this rung before the recorded outcome. Skipped when zero, so a
    /// receipt written before this field existed still re-derives the same hash.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub rate_limit_retries: u32,
    /// What translation dropped, rewrote or synthesized for this rung: its request, and for the
    /// served rung the rendered response. Kinds and counts only, never content. Skipped when
    /// empty, so a receipt written before this field existed still re-derives the same hash.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub losses: Vec<LossEntry>,
}

/// Which way the element was travelling when it was lost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LossDirection {
    /// Client request to upstream.
    Request,
    /// Upstream response to client.
    Response,
}

impl LossDirection {
    /// The wire token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Response => "response",
        }
    }
}

macro_rules! loss_kinds {
    ($($variant:ident => $token:literal, $plain:literal;)*) => {
        /// What translation did to an element. The tokens are the audit, header and metric
        /// contract: add kinds, never rename them.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
        pub enum LossKind {
            $(#[doc = $plain] #[serde(rename = $token)] $variant,)*
        }

        impl LossKind {
            /// The stable snake_case token.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $token,)* }
            }

            /// The same thing in plain words, for `firstpass explain`.
            #[must_use]
            pub const fn describe(self) -> &'static str {
                match self { $(Self::$variant => $plain,)* }
            }
        }
    };
}

loss_kinds! {
    ThinkingDropped => "thinking_dropped", "thinking or reasoning content removed";
    ThinkingSignatureDropped => "thinking_signature_dropped", "thought signature removed";
    ReasoningItemDropped => "reasoning_item_dropped", "reasoning item removed";
    SignatureSynthesized => "signature_synthesized", "placeholder thought signature added";
    ToolIdRewritten => "tool_id_rewritten", "tool call id replaced";
    ToolIdSynthesized => "tool_id_synthesized", "tool call id made up";
    ToolIdDropped => "tool_id_dropped", "tool call id removed";
    ToolArgumentsRewritten => "tool_arguments_rewritten", "unparseable tool arguments replaced with {}";
    ToolRewritten => "tool_rewritten", "freeform tool re-declared as a function tool";
    ToolChoiceDropped => "tool_choice_dropped", "tool_choice removed";
    SystemRelocated => "system_relocated", "system prompt moved or merged";
    MessageDropped => "message_dropped", "message removed";
    ContentPartDropped => "content_part_dropped", "content part removed";
    ImageDropped => "image_dropped", "image removed";
    ImageRelocated => "image_relocated", "tool-result image moved to the next user message";
    CacheControlDropped => "cache_control_dropped", "cache marker removed";
    CacheControlSynthesized => "cache_control_synthesized", "cache marker added";
    EffortRewritten => "effort_rewritten", "reasoning effort re-spelled";
    EffortDropped => "effort_dropped", "reasoning request removed";
    SamplingDropped => "sampling_dropped", "sampling parameter removed";
    StopSequencesDropped => "stop_sequences_dropped", "stop sequences removed";
    ResponseFormatDropped => "response_format_dropped", "response format constraint removed";
    MetadataDropped => "metadata_dropped", "request metadata removed";
    FieldDropped => "field_dropped", "field removed";
    MaxTokensSynthesized => "max_tokens_synthesized", "output token cap made up";
    HistoryCondensed => "history_condensed", "middle of the conversation removed";
    StopReasonMapped => "stop_reason_mapped", "stop reason collapsed to another value";
    CitationsDropped => "citations_dropped", "citations removed";
    SafetyRatingsDropped => "safety_ratings_dropped", "safety ratings removed";
    RefusalDropped => "refusal_dropped", "refusal text removed";
    UsageDetailDropped => "usage_detail_dropped", "token usage detail removed";
    UpstreamTransformed => "upstream_transformed", "input edited by the provider, as it reported";
}

/// One kind of loss, how often it happened, and at most a short fixed token naming the field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LossEntry {
    /// What happened.
    pub kind: LossKind,
    /// Request or response.
    pub direction: LossDirection,
    /// How many elements.
    pub count: u32,
    /// A field or block name from a fixed vocabulary; never client content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde's skip_serializing_if passes a reference
fn is_zero_u32(n: &u32) -> bool {
    *n == 0
}

/// `skip_serializing_if` helper: keeps zero-valued cache fields out of the canonical JSON, so a
/// receipt written before those fields existed hashes identically to one written after.
#[allow(clippy::trivially_copy_pass_by_ref)] // serde requires the &-taking shape
fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl Trace {
    /// Whether the client was shown part of an answer that then failed its gates: a served failure
    /// whatever anyone reports later (ADR 0021).
    #[must_use]
    pub fn failed_after_release(&self) -> bool {
        self.window_outcome() == Some(WindowOutcome::FailedAfterRelease)
    }

    /// Whether nothing was served because the client went away, which is no provider's failure.
    #[must_use]
    pub fn client_disconnected(&self) -> bool {
        if self.client_gone && self.final_.served_from == ServedFrom::Error {
            return true;
        }
        // Read off the attempt: there is no `stream_window` when the upstream had not answered yet.
        let gone = Some(crate::verdict::reason::CLIENT_DISCONNECTED);
        let mut gates = self.attempts.iter().flat_map(|a| &a.gates);
        gates.any(|g| g.reason.as_deref() == gone)
    }

    /// Whether the client was sent part of an answer that no gate ever judged: it left, or the
    /// upstream broke off.
    #[must_use]
    pub fn shown_unjudged(&self) -> bool {
        self.stream_window.as_ref().is_some_and(|w| {
            w.released_chars > 0
                && matches!(
                    w.outcome,
                    WindowOutcome::ClientDisconnected | WindowOutcome::UpstreamCut
                )
        })
    }

    /// Whether this is charged as a served failure without waiting for feedback (ADR 0021): text
    /// was shown, and the answer then failed or was never judged. No threshold prevents either.
    #[must_use]
    pub fn charged_as_shown(&self) -> bool {
        self.failed_after_release() || self.shown_unjudged()
    }

    fn window_outcome(&self) -> Option<WindowOutcome> {
        self.stream_window.as_ref().map(|w| w.outcome)
    }

    /// Milliseconds this proxy added on top of the work it actually dispatched — provider calls
    /// plus gates. The number a gateway is judged on, and the one Firstpass could not previously
    /// state about itself.
    ///
    /// Returns `None` rather than a wrong figure when it cannot be computed honestly. Under
    /// speculation, rungs run concurrently, so the summed work legitimately exceeds wall-clock and
    /// the subtraction is meaningless; a receipt like that is excluded from an overhead
    /// distribution instead of being floored to zero, which would silently drag a p95 down.
    ///
    /// Deliberately derived rather than stored: a recorded overhead field could disagree with the
    /// timings beside it, and this way an auditor recomputes it from the same numbers we do.
    #[must_use]
    pub fn overhead_ms(&self) -> Option<u64> {
        // A cache replay called no model: its attempt's latency is the re-gate itself.
        let called_model = self.final_.served_from != ServedFrom::Cache;
        let dispatched: u64 = self
            .attempts
            .iter()
            .map(|a| {
                let upstream = if called_model { a.latency_ms } else { 0 };
                upstream.saturating_add(a.gate_wall_ms())
            })
            .sum();
        // Receipts without `ttfb_ms` keep the figure they always had.
        self.final_
            .ttfb_ms
            .unwrap_or(self.final_.total_latency_ms)
            .checked_sub(dispatched)
    }
}

impl Attempt {
    /// Wall-clock gate time. Receipts without `gate_ms` ran gates one at a time, so for them it
    /// is the sum of the per-gate timings.
    #[must_use]
    pub fn gate_wall_ms(&self) -> u64 {
        self.gate_ms
            .unwrap_or_else(|| self.gates.iter().map(|g| g.ms).sum())
    }

    /// Whether the provider-reported model disagrees with the requested one.
    ///
    /// Compares the requested model (`self.model` without its `provider/` prefix, rung suffix and
    /// a trailing `-latest`) with `reported_model` (without a leading `models/`). Not a mismatch:
    /// an absent report, equal ids, or the requested id plus a separator (`-` or `@`) and a
    /// version/date suffix made only of ASCII digits, `-` and `.` with at least one digit
    /// (`-20251001`, `-2026-01-01`, `@20250101`, `-001`). A model variant such as `gpt-5-mini` or
    /// `gemini-3.5-flash-lite` is a mismatch.
    ///
    /// The rule errs toward flagging: a provider that names snapshots some other way will show up
    /// as a mismatch, which is a metric and a log line, never a routing change. Provider
    /// self-report only: a provider that misreports its model is not caught.
    #[must_use]
    pub fn model_mismatch(&self) -> bool {
        let Some(reported) = self.reported_model.as_deref() else {
            return false;
        };
        let (base, _, _) = crate::cost::split_rung(&self.model);
        let requested = base.split_once('/').map_or(base, |(_, m)| m);
        if reported == requested {
            return false;
        }
        let reported = reported.strip_prefix("models/").unwrap_or(reported);
        if reported == requested {
            return false;
        }
        let requested = requested.strip_suffix("-latest").unwrap_or(requested);
        let Some(rest) = reported.strip_prefix(requested) else {
            return true;
        };
        let Some(suffix) = rest.strip_prefix(['-', '@']) else {
            return !rest.is_empty();
        };
        !(suffix.bytes().any(|b| b.is_ascii_digit())
            && suffix
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b'-' || b == b'.'))
    }

    /// Total prompt tokens this call actually consumed, cached or not.
    ///
    /// `in_tokens` alone is **not** the prompt size when the caller uses prompt caching: providers
    /// report the cached portion in separate fields, and a 190k-token cached prefix shows up as an
    /// `in_tokens` of about 20. Anything reporting prompt volume wants this, not the raw field.
    #[must_use]
    pub const fn billable_input(&self) -> u64 {
        self.in_tokens
            .saturating_add(self.cache_write_tokens)
            .saturating_add(self.cache_read_tokens)
    }
}

/// A verdict that arrived after the response was served (deferred gate or downstream feedback).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeferredVerdict {
    /// Gate/source identity, e.g. `"tests"` or `"feedback:ci"`.
    pub gate_id: String,
    /// The late verdict.
    pub verdict: Verdict,
    /// Optional score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<Score>,
    /// When it arrived.
    pub reported_at: Timestamp,
    /// Who reported it (a deferred gate, or a feedback-API caller identity).
    pub reporter: String,
}

/// Where the served response came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServedFrom {
    /// A passing attempt (the normal path).
    Attempt,
    /// The best attempt seen, served because budget/ladder was exhausted without a pass.
    BestAttempt,
    /// No output served; a structured error was returned.
    Error,
    /// Replayed from the verified cache: this exact prompt was answered before, that answer
    /// **passed its gate**, and the receipt names the decision that proved it.
    ///
    /// Distinct from [`ServedFrom::Attempt`] because no model was called — a receipt that reported
    /// this as a normal attempt would claim a verification that did not run today, and inflate
    /// every pass-rate computed over receipts. `cache_source` carries the trace it came from, so
    /// the proof is one lookup away rather than asserted.
    Cache,
}

/// A `[budget]` spend cap, named as its config key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetCap {
    /// `per_request_usd`.
    PerRequestUsd,
    /// `per_session_usd`.
    PerSessionUsd,
    /// `per_day_usd`.
    PerDayUsd,
}

impl BudgetCap {
    /// The config key, as serialized.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerRequestUsd => "per_request_usd",
            Self::PerSessionUsd => "per_session_usd",
            Self::PerDayUsd => "per_day_usd",
        }
    }
}

/// A `[breaker]` circuit breaker, named as its config key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakerKind {
    /// `max_requests_per_session`.
    MaxRequestsPerSession,
    /// `max_agents_per_session`.
    MaxAgentsPerSession,
    /// `max_agent_depth`.
    MaxAgentDepth,
    /// `max_repeat_tool_calls`.
    MaxRepeatToolCalls,
    /// `max_context_bytes`.
    MaxContextBytes,
    /// The session table is full, so a new session cannot be tracked (fail closed).
    SessionTableFull,
}

impl BreakerKind {
    /// The name as serialized.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MaxRequestsPerSession => "max_requests_per_session",
            Self::MaxAgentsPerSession => "max_agents_per_session",
            Self::MaxAgentDepth => "max_agent_depth",
            Self::MaxRepeatToolCalls => "max_repeat_tool_calls",
            Self::MaxContextBytes => "max_context_bytes",
            Self::SessionTableFull => "session_table_full",
        }
    }
}

/// `[breaker] on_trip`, and what a recorded trip did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakerAction {
    /// The request was not forwarded.
    #[default]
    Refuse,
    /// The request was forwarded; the trip is only recorded.
    Warn,
}

impl BreakerAction {
    /// The name as serialized.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Refuse => "refuse",
            Self::Warn => "warn",
        }
    }
}

/// A circuit breaker that tripped on a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BreakerTrip {
    /// Which breaker (the first, if several tripped).
    pub name: BreakerKind,
    /// Whether the request was refused.
    pub action: BreakerAction,
}

/// The final outcome and economics of a decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinalOutcome {
    /// Rung whose output was served (`None` if `served_from = error`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_rung: Option<u32>,
    /// Provenance of the served response.
    pub served_from: ServedFrom,
    /// Total USD spent (all model calls + all gates).
    pub total_cost_usd: f64,
    /// USD portion spent on gates alone.
    pub gate_cost_usd: f64,
    /// Sum of the attempts' model-call latencies (gates and proxy time excluded).
    pub total_latency_ms: u64,
    /// Time from the request reaching the proxy to the gated answer being ready to send: the
    /// time-to-first-byte of the answer (SSE keepalive comments do not count). Absent outside
    /// the enforce serving path and on older receipts, which re-derive the same hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttfb_ms: Option<u64>,
    /// Number of rung escalations taken.
    pub escalations: u32,
    /// What always calling the top rung would have cost (§9.1 counterfactual).
    pub counterfactual_baseline_usd: f64,
    /// The decision this answer was replayed from, when `served_from = cache`.
    ///
    /// The whole point of a verified cache: the receipt does not merely say "cached", it names the
    /// earlier decision whose gate passed, so an auditor can follow the link and check that the
    /// thing being replayed was actually proven. Absent otherwise, so pre-cache receipts serialize
    /// byte-identically and re-derive the same hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_source: Option<Uuid>,
    /// Jaccard similarity between this request and the one `cache_source` answered, when the hit
    /// came from `[escalation.verified_cache.similar]` rather than an exact/canonical key match.
    /// Absent for exact hits and non-cache decisions, so existing receipts re-derive the same hash.
    /// A similar hit carries one re-gate `Attempt` (the cached model, zero model cost) showing the
    /// gates that were re-run for *this* request before the answer was served.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_similarity: Option<f64>,
    /// The `[budget]` cap that stopped escalation or refused this request. `served_from` says
    /// which: `best_attempt` means escalation stopped and the best attempt was served, `error`
    /// means the request was refused. Absent when no cap intervened, so earlier receipts
    /// re-derive the same hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_stop: Option<BudgetCap>,
    /// The `[breaker]` circuit breaker that tripped on this request. Absent when none did, so
    /// earlier receipts re-derive the same hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub breaker: Option<BreakerTrip>,
    /// `counterfactual_baseline_usd - total_cost_usd` — the savings this decision proves.
    pub savings_usd: f64,
}

impl Chained for Trace {
    fn prev_hash(&self) -> &str {
        &self.prev_hash
    }
}

impl Trace {
    /// This record's own hash (SHA-256 over its canonical JSON) — the value the *next*
    /// record stores as its `prev_hash`.
    ///
    /// # Errors
    /// Returns [`crate::Error::Json`] if the trace cannot be serialized.
    pub fn hash(&self) -> Result<String> {
        record_hash(self)
    }

    /// Compute `savings_usd = baseline - total` and store it, keeping the field consistent
    /// with the two it is derived from. Returns the savings.
    pub fn recompute_savings(&mut self) -> f64 {
        let s = self.final_.counterfactual_baseline_usd - self.final_.total_cost_usd;
        self.final_.savings_usd = s;
        s
    }
}

impl std::fmt::Display for Trace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "trace {} rung {:?} served_from {:?} cost ${:.4} saved ${:.4}",
            self.trace_id,
            self.final_.served_rung,
            self.final_.served_from,
            self.final_.total_cost_usd,
            self.final_.savings_usd,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{Features, TaskKind};
    use crate::hashchain::{GENESIS_HASH, verify_chain};
    use crate::verdict::Verdict;

    fn sample_trace(prev_hash: &str, id: u128) -> Trace {
        let mut t = Trace {
            trace_id: Uuid::from_u128(id),
            prev_hash: prev_hash.to_owned(),
            tenant_id: "acme".into(),
            session_id: "agent-run-4417".into(),
            ts: "2026-07-08T15:04:05Z".parse().unwrap(),
            mode: Mode::Enforce,
            policy: PolicyRef {
                id: "static@v0".into(),
                explore: false,
                propensity: None,
                mode_profile: None,
            },
            request: RequestInfo {
                api: "anthropic.messages".into(),
                prompt_hash: "deadbeef".into(),
                features: Features::new(TaskKind::CodeEdit),
                cache_key: None,
            },
            attempts: vec![
                Attempt {
                    gate_ms: None,
                    reported_model: None,
                    rung: 0,
                    model: "anthropic/claude-haiku-4-5".into(),
                    provider: "anthropic".into(),
                    in_tokens: 2000,
                    cache_write_tokens: 0,
                    cache_write_1h_tokens: 0,
                    stop_reason: None,
                    cache_read_tokens: 0,
                    out_tokens: 700,
                    cost_usd: 0.0007,
                    latency_ms: 900,
                    gates: vec![GateResult::deterministic("cargo-test", Verdict::Fail, 3100)],
                    verdict: Verdict::Fail,
                    truncated: false,
                    rate_limit_retries: 0,
                    losses: Vec::new(),
                },
                Attempt {
                    gate_ms: None,
                    reported_model: None,
                    rung: 1,
                    model: "anthropic/claude-sonnet-5".into(),
                    provider: "anthropic".into(),
                    in_tokens: 2000,
                    cache_write_tokens: 0,
                    cache_write_1h_tokens: 0,
                    stop_reason: None,
                    cache_read_tokens: 0,
                    out_tokens: 800,
                    cost_usd: 0.0121,
                    latency_ms: 1200,
                    gates: vec![GateResult::deterministic("cargo-test", Verdict::Pass, 2950)],
                    verdict: Verdict::Pass,
                    truncated: false,
                    rate_limit_retries: 0,
                    losses: Vec::new(),
                },
            ],
            deferred: vec![],
            final_: FinalOutcome {
                ttfb_ms: None,
                served_rung: Some(1),
                served_from: ServedFrom::Attempt,
                total_cost_usd: 0.0128,
                gate_cost_usd: 0.0,
                total_latency_ms: 2100,
                escalations: 1,
                counterfactual_baseline_usd: 0.0630,
                savings_usd: 0.0,
                cache_source: None,
                cache_similarity: None,
                budget_stop: None,
                breaker: None,
            },
            probe: None,
            rollout: None,
            shadow: None,
            route_ix: None,
            predicted_pass: None,
            decision_prior: None,
            elastic: None,
            risk: None,
            experiment: None,
            upstream_provider: String::new(),
            key_id: None,
            ungated_reason: None,
            skipped_rungs: Vec::new(),
            session_pin: None,
            replica: None,
            stream_window: None,
            client_gone: false,
            cost_estimated: false,
            price_sources: Default::default(),
            audit: None,
        };
        t.recompute_savings();
        t
    }

    #[test]
    fn wire_field_names_are_the_contract() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(j.contains("\"prev_hash\":"));
        assert!(
            j.contains("\"final\":"),
            "the outcome key must serialize as `final`"
        );
        assert!(j.contains("\"served_from\":\"attempt\""));
        assert!(j.contains("\"verdict\":\"fail\""));
        assert!(j.contains("\"verdict\":\"pass\""));
        assert!(j.contains("\"counterfactual_baseline_usd\":"));
    }

    #[test]
    fn savings_is_baseline_minus_total() {
        let t = sample_trace(GENESIS_HASH, 1);
        assert!((t.final_.savings_usd - (0.0630 - 0.0128)).abs() < 1e-12);
    }

    #[test]
    fn traces_chain_and_verify() {
        let t0 = sample_trace(GENESIS_HASH, 1);
        let t1 = sample_trace(&t0.hash().unwrap(), 2);
        let chain = [t0, t1];
        assert!(verify_chain(&chain, GENESIS_HASH).is_ok());
    }

    #[test]
    fn tampering_a_served_trace_is_detectable() {
        let t0 = sample_trace(GENESIS_HASH, 1);
        let t1 = sample_trace(&t0.hash().unwrap(), 2);
        let mut chain = [t0, t1];
        chain[0].final_.total_cost_usd = 0.0; // forge a cheaper decision after the fact
        assert!(verify_chain(&chain, GENESIS_HASH).is_err());
    }

    #[test]
    fn roundtrips_through_json() {
        let t = sample_trace(GENESIS_HASH, 7);
        let j = serde_json::to_string(&t).unwrap();
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(t, back);
    }

    /// Three receipts written by the binary built before `replica` existed (commit 5172655). Each
    /// must re-serialize to the same canonical text and hash as that binary stored.
    #[test]
    fn receipts_from_before_replicas_keep_their_hashes() {
        let stored = include_str!("../tests/fixtures/receipts-before-replicas.jsonl");
        let hashes = [
            "97ea3a3904e83a7bf7e51dde1ada81cc4dac86efe51e86664e888a6e5328b5eb",
            "09f44a99b34ea5292c9cfa59b65e5ba47a73f56dc134c12edbd022895385ad65",
            "11eec5bbf1094b853ae5025b061c43f72e2dbc3a144272a7cb1cca36032b0983",
        ];
        let traces: Vec<Trace> = stored
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(traces.len(), hashes.len());
        for (t, want) in traces.iter().zip(hashes) {
            assert_eq!(t.hash().unwrap(), want);
        }
        assert!(verify_chain(&traces, GENESIS_HASH).is_ok());
    }

    /// Without a replica the key is absent; with one it is inside the hash.
    #[test]
    fn replica_is_absent_when_unset_and_hashed_when_set() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("\"replica\""), "{j}");
        let mut set = t.clone();
        set.replica = Some(ReplicaRef::new("fp-1", 3).unwrap());
        assert_ne!(set.hash().unwrap(), t.hash().unwrap());
        let j = serde_json::to_string(&set).unwrap();
        assert!(j.contains(r#""replica":{"id":"fp-1","of":3}"#), "{j}");
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.hash().unwrap(), set.hash().unwrap());
    }

    /// Receipts written before `stream_window` existed. The hash was computed at commit e087294.
    #[test]
    fn stream_window_is_additive_and_old_receipts_hash_identically() {
        let mut t = sample_trace(GENESIS_HASH, 1);
        assert_eq!(
            t.hash().unwrap(),
            "f513037a5587f7f877143e0b55130110ca9a70ea3a19af4eb0a9d6d00a60172e"
        );
        t.stream_window = Some(WindowRecord {
            hold_chars: 400,
            released_chars: 12,
            outcome: WindowOutcome::FailedAfterRelease,
            reason: None,
            first_release_ms: None,
            cost_estimated: false,
        });
        let j = serde_json::to_string(&t).unwrap();
        assert!(
            j.contains(
                r#""stream_window":{"hold_chars":400,"released_chars":12,"outcome":"failed_after_release"}"#
            ),
            "{j}"
        );
        assert!(t.failed_after_release());
        assert_eq!(serde_json::from_str::<Trace>(&j).unwrap(), t);
    }

    /// A trace with no upstream provider recorded serializes without the key and hashes exactly as
    /// a receipt written before the field existed; one that carries it hashes differently.
    #[test]
    fn upstream_provider_empty_is_absent_and_hash_neutral() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(
            !j.contains("upstream_provider"),
            "empty must be omitted: {j}"
        );
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.hash().unwrap(), t.hash().unwrap());
        let mut with = t.clone();
        with.upstream_provider = "openai".to_owned();
        assert_ne!(with.hash().unwrap(), t.hash().unwrap());
        let rt: Trace = serde_json::from_str(&serde_json::to_string(&with).unwrap()).unwrap();
        assert_eq!(rt.upstream_provider, "openai");
        assert_eq!(rt.hash().unwrap(), with.hash().unwrap());
    }

    /// An attempt with no losses serializes without `losses` and hashes exactly as a receipt
    /// written before the field existed; a lossy one carries it inside the chain.
    #[test]
    fn empty_losses_are_absent_and_hash_neutral() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("losses"), "empty must be omitted: {j}");
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert!(back.attempts[0].losses.is_empty());
        assert_eq!(back.hash().unwrap(), t.hash().unwrap());

        let mut lossy = t.clone();
        lossy.attempts[0].losses = vec![LossEntry {
            kind: LossKind::ThinkingDropped,
            direction: LossDirection::Response,
            count: 2,
            detail: None,
        }];
        assert_ne!(lossy.hash().unwrap(), t.hash().unwrap());
        let jl = serde_json::to_string(&lossy).unwrap();
        assert!(
            jl.contains(
                r#""losses":[{"kind":"thinking_dropped","direction":"response","count":2}]"#
            ),
            "{jl}"
        );
        let rt: Trace = serde_json::from_str(&jl).unwrap();
        assert_eq!(rt.hash().unwrap(), lossy.hash().unwrap());
    }

    /// The one-hour share and the stop reason are absent when unset and hash-neutral, so receipts
    /// written before them still verify.
    #[test]
    fn one_hour_writes_and_stop_reason_are_absent_and_hash_neutral() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("cache_write_1h"), "{j}");
        assert!(!j.contains("stop_reason"), "{j}");
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.hash().unwrap(), t.hash().unwrap());
        let mut set = t.clone();
        set.attempts[0].cache_write_1h_tokens = 1;
        assert_ne!(set.hash().unwrap(), t.hash().unwrap());
        let mut set = t.clone();
        set.attempts[0].stop_reason = Some("refusal".to_owned());
        assert_ne!(set.hash().unwrap(), t.hash().unwrap());
    }

    /// An attempt that was not cut off serializes without `truncated` and hashes exactly as a
    /// receipt written before the field existed; a cut-off one carries it inside the chain.
    #[test]
    fn truncated_false_is_absent_and_hash_neutral() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("truncated"), "false must be omitted: {j}");
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert!(!back.attempts[0].truncated);
        assert_eq!(back.hash().unwrap(), t.hash().unwrap());

        let mut cut = t.clone();
        cut.attempts[0].truncated = true;
        assert_ne!(cut.hash().unwrap(), t.hash().unwrap());
        let jc = serde_json::to_string(&cut).unwrap();
        assert!(jc.contains("\"truncated\":true"), "{jc}");
        let rt: Trace = serde_json::from_str(&jc).unwrap();
        assert_eq!(rt.hash().unwrap(), cut.hash().unwrap());
    }

    /// Provider-reported model vs the requested rung, table-driven.
    #[test]
    fn model_mismatch_table() {
        let cases: [(&str, Option<&str>, bool); 25] = [
            (
                "openrouter/openai/gpt-5@low",
                Some("openai/gpt-5-2026-01-01"),
                false,
            ),
            ("openrouter/openai/gpt-5", Some("anthropic/gpt-5"), true),
            ("host/models/m", Some("models/m"), false),
            ("anthropic/claude-haiku-4-5", None, false),
            (
                "anthropic/claude-haiku-4-5",
                Some("claude-haiku-4-5"),
                false,
            ),
            (
                "anthropic/claude-haiku-4-5",
                Some("claude-haiku-4-5-20251001"),
                false,
            ),
            ("openai/gpt-x", Some("gpt-x-2026-01-01"), false),
            ("anthropic/claude-x", Some("claude-x@20250514"), false),
            (
                "google/gemini-2.5-pro",
                Some("models/gemini-2.5-pro"),
                false,
            ),
            ("openai/gpt-5@high", Some("gpt-5"), false),
            ("openai/gpt-5@batch", Some("gpt-5-2026-01-01"), false),
            ("anthropic/claude-haiku-4-5", Some("claude-sonnet-5"), true),
            ("openai/gpt-5", Some("gpt-50"), true),
            ("openai/gpt-5", Some("gpt-"), true),
            ("openai/gpt-5", Some("gpt-5-mini"), true),
            ("openai/gpt-5", Some("gpt-5-preview"), true),
            ("openai/gpt-5", Some("gpt-5-"), true),
            ("openai/gpt-5", Some("gpt-5-2026-01-01"), false),
            ("openai/gpt-5", Some("gpt-5-001"), false),
            ("openai/gpt-5", Some("gpt-5-v2"), true),
            ("anthropic/claude-x", Some("claude-x@20250101"), false),
            (
                "google/gemini-3.5-flash",
                Some("models/gemini-3.5-flash-lite"),
                true,
            ),
            (
                "anthropic/claude-3-5-sonnet-latest",
                Some("claude-3-5-sonnet-20241022"),
                false,
            ),
            (
                "anthropic/claude-3-5-sonnet-latest",
                Some("claude-3-5-sonnet-latest"),
                false,
            ),
            (
                "anthropic/claude-3-5-sonnet-latest",
                Some("claude-3-5-haiku-20241022"),
                true,
            ),
        ];
        for (model, reported, want) in cases {
            let mut a = sample_trace(GENESIS_HASH, 1).attempts.remove(0);
            a.model = model.into();
            a.reported_model = reported.map(str::to_owned);
            assert_eq!(a.model_mismatch(), want, "{model} vs {reported:?}");
        }
    }

    #[test]
    fn rate_limit_retries_is_omitted_when_zero_and_hashed_when_set() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("rate_limit_retries"), "0 must be omitted: {j}");
        let mut with = t.clone();
        with.attempts[0].rate_limit_retries = 2;
        assert_ne!(with.hash().unwrap(), t.hash().unwrap());
        let back: Trace = serde_json::from_str(&serde_json::to_string(&with).unwrap()).unwrap();
        assert_eq!(back, with);
    }

    /// `reported_model: None` is absent from the wire and hash-neutral; `Some` is inside the chain
    /// and survives serialize -> deserialize -> verify_chain.
    #[test]
    fn reported_model_none_is_absent_and_some_round_trips_through_chain() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("reported_model"), "None must be omitted: {j}");
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.hash().unwrap(), t.hash().unwrap());

        let mut with = t.clone();
        with.attempts[0].reported_model = Some("claude-haiku-4-5-20251001".into());
        assert_ne!(with.hash().unwrap(), t.hash().unwrap());
        let jw = serde_json::to_string(&with).unwrap();
        assert!(jw.contains("\"reported_model\":\"claude-haiku-4-5-20251001\""));
        let rt: Trace = serde_json::from_str(&jw).unwrap();
        assert_eq!(rt, with);
        let next = sample_trace(&rt.hash().unwrap(), 2);
        assert!(verify_chain(&[rt, next], GENESIS_HASH).is_ok());
    }

    /// A receipt written before `ungated_reason` existed still verifies; `Some` is inside the
    /// chain.
    #[test]
    fn ungated_reason_none_is_absent_and_some_is_chained() {
        // Same contract for `skipped_rungs`: empty is absent, recorded is chained.
        let mut t = sample_trace(GENESIS_HASH, 7);
        let json = serde_json::to_string(&t).unwrap();
        assert!(!json.contains("skipped_rungs"));
        let back: Trace = serde_json::from_str(&json).unwrap();
        assert_eq!(back.hash().unwrap(), t.hash().unwrap());
        let plain = t.hash().unwrap();
        t.skipped_rungs.push(SkippedRung {
            rung: 0,
            model: "a/b".to_owned(),
            reason: crate::verdict::reason::CONTEXT_OVERFLOW.to_owned(),
        });
        assert_ne!(t.hash().unwrap(), plain);

        let old = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&old).unwrap();
        assert!(!j.contains("ungated_reason"), "None must be omitted: {j}");
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.hash().unwrap(), old.hash().unwrap());

        let mut with = sample_trace(&back.hash().unwrap(), 2);
        let plain = with.hash().unwrap();
        with.ungated_reason = Some("ladder_dialect_mismatch".into());
        assert_ne!(with.hash().unwrap(), plain);
        let rt: Trace = serde_json::from_str(&serde_json::to_string(&with).unwrap()).unwrap();
        assert_eq!(rt, with);
        assert!(verify_chain(&[back, rt], GENESIS_HASH).is_ok());
    }

    // ── experiment backward-compat ───────────────────────────────────────────

    /// A trace without an experiment record must serialize without the key and hash exactly as it
    /// did before the field existed; a trace with one must differ (it is inside the chain).
    #[test]
    fn experiment_none_is_absent_and_hash_neutral() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("experiment"), "None must be omitted: {j}");
        // Re-derive the hash from the pre-field wire form: same JSON, so same hash.
        let mut v: serde_json::Value = serde_json::from_str(&j).unwrap();
        assert!(v.as_object_mut().unwrap().remove("experiment").is_none());
        let back: Trace = serde_json::from_value(v).unwrap();
        assert_eq!(back.hash().unwrap(), t.hash().unwrap());

        let mut with = t.clone();
        with.experiment = Some(ExperimentRecord {
            arm: Arm::Challenger,
            percent: 10.0,
            bucket: 42,
            fingerprint: "0123456789abcdef".to_owned(),
            family: None,
        });
        assert_ne!(with.hash().unwrap(), t.hash().unwrap());
        let jw = serde_json::to_string(&with).unwrap();
        assert!(jw.contains("\"arm\":\"challenger\""), "{jw}");
        // The record's field names are the audit contract: a rename is a schema change.
        for key in ["\"percent\":", "\"bucket\":", "\"fingerprint\":"] {
            assert!(jw.contains(key), "missing {key} in {jw}");
        }
        let rt: Trace = serde_json::from_str(&jw).unwrap();
        assert_eq!(rt, with);
    }

    /// The ADR 0019 additions are omitted when absent, so receipts without them hash as before,
    /// and are inside the chain when present.
    #[test]
    fn family_and_audit_are_absent_unless_set() {
        let mut t = sample_trace(GENESIS_HASH, 1);
        t.experiment = Some(ExperimentRecord {
            arm: Arm::Incumbent,
            percent: 0.0,
            bucket: 42,
            fingerprint: "aa".to_owned(),
            family: None,
        });
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("family") && !j.contains("audit"), "{j}");
        let one: Vec<&str> = t.experiment.as_ref().unwrap().fingerprints().collect();
        assert_eq!(one, ["aa"]);

        let mut with = t.clone();
        with.audit = Some(AuditRecord {
            propensity: 0.01,
            bucket: 7,
        });
        with.experiment.as_mut().unwrap().family = Some(FamilyRecord {
            k: 2,
            alpha: 0.05,
            fingerprints: vec!["aa".to_owned(), "bb".to_owned()],
        });
        assert_ne!(with.hash().unwrap(), t.hash().unwrap());
        let j = serde_json::to_string(&with).unwrap();
        assert!(
            j.contains(r#""family":{"k":2,"alpha":0.05,"fingerprints":["aa","bb"]}"#),
            "{j}"
        );
        assert!(
            j.contains(r#""audit":{"propensity":0.01,"bucket":7}"#),
            "{j}"
        );
        assert_eq!(serde_json::from_str::<Trace>(&j).unwrap(), with);
        let all: Vec<&str> = with.experiment.as_ref().unwrap().fingerprints().collect();
        assert_eq!(all, ["aa", "bb"], "each fingerprint once");
    }

    // ── price_sources backward-compat ────────────────────────────────────────

    /// A receipt with no price sources is the bytes it always was: the hash below was pinned before
    /// the field existed. Recorded sources are inside the chain.
    #[test]
    fn price_sources_empty_is_absent_and_recorded_ones_are_chained() {
        const PRE_CHANGE_HASH: &str =
            "f852fae7fb684dd1ae81b5e700cac7460d8a764977f64cb1e9f960380025607d";
        let mut t = sample_trace(GENESIS_HASH, 1);
        t.request.features.version = 3;
        let old_wire = serde_json::to_string(&t).unwrap();
        assert!(!old_wire.contains("price_sources"), "{old_wire}");
        let old: Trace = serde_json::from_str(&old_wire).unwrap();
        assert_eq!(old.hash().unwrap(), PRE_CHANGE_HASH);

        t.price_sources = crate::PriceTable::defaults()
            .with_rates("a/b", 1.0, 1.0, None)
            .sources(["a/b", "anthropic/claude-haiku-4-5@low", "no/price"]);
        let wire = serde_json::to_string(&t).unwrap();
        assert!(
            wire.contains(
                r#""price_sources":{"a/b":"operator","anthropic/claude-haiku-4-5@low":"catalog:20"#
            ),
            "{wire}"
        );
        assert!(!wire.contains("no/price"));
        assert_ne!(t.hash().unwrap(), PRE_CHANGE_HASH);
        assert_eq!(serde_json::from_str::<Trace>(&wire).unwrap(), t);
    }

    // ── key_id backward-compat ───────────────────────────────────────────────

    /// `key_id: None` must be absent from the wire form and hash to the value `sample_trace`
    /// hashed to BEFORE the field existed (pinned from the pre-change code, so adding the field
    /// without `skip_serializing_if` -- which would emit `"key_id":null` -- fails here). A set
    /// `key_id` is inside the chain: it changes the hash.
    #[test]
    fn key_id_none_is_absent_and_hash_neutral() {
        const PRE_CHANGE_HASH: &str =
            "f852fae7fb684dd1ae81b5e700cac7460d8a764977f64cb1e9f960380025607d";
        let mut t = sample_trace(GENESIS_HASH, 1);
        // The pinned hash was taken from a v3 vector; the version is part of the record.
        t.request.features.version = 3;
        assert!(t.key_id.is_none());
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("key_id"), "None must be omitted: {j}");
        assert_eq!(t.hash().unwrap(), PRE_CHANGE_HASH);

        let mut with = t.clone();
        with.key_id = Some("vk_0123456789abcdef".to_owned());
        assert_ne!(with.hash().unwrap(), PRE_CHANGE_HASH);
        let jw = serde_json::to_string(&with).unwrap();
        assert!(jw.contains("\"key_id\":\"vk_0123456789abcdef\""), "{jw}");
        let rt: Trace = serde_json::from_str(&jw).unwrap();
        assert_eq!(rt, with);
        // An old record (no key) still parses.
        let old: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(old, t);
    }

    // ── propensity backward-compat ────────────────────────────────────────────

    /// Traces where propensity is None must serialize byte-identically to pre-field traces:
    /// the field must be absent from the JSON, not serialized as `null`.
    #[test]
    fn propensity_none_absent_from_json() {
        let pr = PolicyRef {
            id: "static@v0".into(),
            explore: false,
            propensity: None,
            mode_profile: None,
        };
        let j = serde_json::to_string(&pr).unwrap();
        assert!(
            !j.contains("propensity"),
            "propensity=None must be omitted (skip_serializing_if): {j}"
        );
    }

    /// Old JSON without a `propensity` field must deserialize to `propensity: None`
    /// (via `#[serde(default)]`), keeping old traces readable without schema migration.
    #[test]
    fn old_trace_without_propensity_deserializes_to_none() {
        let old_json = r#"{"id":"static@v0","explore":false}"#;
        let pr: PolicyRef = serde_json::from_str(old_json).unwrap();
        assert_eq!(pr.propensity, None);
    }

    /// New JSON with a propensity value round-trips correctly.
    #[test]
    fn propensity_some_roundtrips() {
        let pr = PolicyRef {
            id: "bandit@v1+eps".into(),
            explore: true,
            propensity: Some(0.3),
            mode_profile: None,
        };
        let j = serde_json::to_string(&pr).unwrap();
        assert!(
            j.contains("\"propensity\":0.3"),
            "expected propensity in: {j}"
        );
        let back: PolicyRef = serde_json::from_str(&j).unwrap();
        assert_eq!(back, pr);
    }

    // ── mode_profile backward-compat ─────────────────────────────────────────

    /// `mode_profile = None` must not appear in the serialized JSON — byte-identical for
    /// existing traces (Balanced is the default and must be invisible).
    #[test]
    fn mode_profile_none_absent_from_json() {
        let pr = PolicyRef {
            id: "static@v0".into(),
            explore: false,
            propensity: None,
            mode_profile: None,
        };
        let j = serde_json::to_string(&pr).unwrap();
        assert!(
            !j.contains("mode_profile"),
            "mode_profile=None must be omitted (skip_serializing_if): {j}"
        );
    }

    /// Old JSON without a `mode_profile` field deserializes to `mode_profile: None`.
    #[test]
    fn old_trace_without_mode_profile_deserializes_to_none() {
        let old_json = r#"{"id":"static@v0","explore":false}"#;
        let pr: PolicyRef = serde_json::from_str(old_json).unwrap();
        assert_eq!(pr.mode_profile, None);
    }

    /// `mode_profile = Some(...)` round-trips correctly.
    #[test]
    fn mode_profile_some_roundtrips() {
        let pr = PolicyRef {
            id: "static@v0".into(),
            explore: false,
            propensity: None,
            mode_profile: Some("quality".into()),
        };
        let j = serde_json::to_string(&pr).unwrap();
        assert!(
            j.contains("\"mode_profile\":\"quality\""),
            "expected mode_profile in: {j}"
        );
        let back: PolicyRef = serde_json::from_str(&j).unwrap();
        assert_eq!(back, pr);
    }

    // ── ProbeRegime::classify ─────────────────────────────────────────────────

    #[test]
    fn classify_zero_is_confident_fail() {
        assert_eq!(ProbeRegime::classify(0, 5), ProbeRegime::ConfidentFail);
    }

    #[test]
    fn classify_all_pass_is_confident_pass() {
        assert_eq!(ProbeRegime::classify(5, 5), ProbeRegime::ConfidentPass);
    }

    #[test]
    fn classify_above_k_is_confident_pass() {
        // pass_count > k is technically impossible but the rule handles it gracefully.
        assert_eq!(ProbeRegime::classify(6, 5), ProbeRegime::ConfidentPass);
    }

    #[test]
    fn classify_mixed_is_ambiguous() {
        assert_eq!(ProbeRegime::classify(1, 5), ProbeRegime::Ambiguous);
        assert_eq!(ProbeRegime::classify(2, 5), ProbeRegime::Ambiguous);
        assert_eq!(ProbeRegime::classify(4, 5), ProbeRegime::Ambiguous);
    }

    #[test]
    fn classify_k_equals_2_boundaries() {
        assert_eq!(ProbeRegime::classify(0, 2), ProbeRegime::ConfidentFail);
        assert_eq!(ProbeRegime::classify(1, 2), ProbeRegime::Ambiguous);
        assert_eq!(ProbeRegime::classify(2, 2), ProbeRegime::ConfidentPass);
    }

    // ── ProbeSignal serde backward-compat ────────────────────────────────────

    /// `probe = None` must be absent from the JSON — byte-identical to pre-probe traces.
    #[test]
    fn probe_none_absent_from_json() {
        let t = sample_trace(GENESIS_HASH, 1);
        assert!(t.probe.is_none());
        let j = serde_json::to_string(&t).unwrap();
        assert!(
            !j.contains("\"probe\""),
            "probe=None must be omitted (skip_serializing_if): {j}"
        );
    }

    /// Old JSON without a `probe` field deserializes cleanly (probe defaults to None).
    #[test]
    fn old_trace_without_probe_deserializes_to_none() {
        // Use the canonical JSON of a probe-None trace as a stand-in for old traces.
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("probe"));
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.probe, None);
    }

    /// `probe = Some(...)` round-trips correctly.
    #[test]
    fn probe_signal_some_roundtrips() {
        let mut t = sample_trace(GENESIS_HASH, 1);
        t.probe = Some(ProbeSignal {
            k: 5,
            gate_pass_count: 5,
            regime: ProbeRegime::ConfidentPass,
            probe_cost_usd: 0.0003,
        });
        let j = serde_json::to_string(&t).unwrap();
        assert!(j.contains("\"probe\""), "probe=Some must be present: {j}");
        assert!(j.contains("\"regime\":\"confident_pass\""));
        assert!(j.contains("\"gate_pass_count\":5"));
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.probe, t.probe);
    }

    /// Hash chain still verifies when `probe` is present — field participates in the hash.
    #[test]
    fn verify_chain_passes_with_probe_field_present() {
        let mut t0 = sample_trace(GENESIS_HASH, 10);
        t0.probe = Some(ProbeSignal {
            k: 3,
            gate_pass_count: 0,
            regime: ProbeRegime::ConfidentFail,
            probe_cost_usd: 0.0001,
        });
        let t1 = sample_trace(&t0.hash().unwrap(), 11);
        let chain = [t0, t1];
        assert!(
            verify_chain(&chain, GENESIS_HASH).is_ok(),
            "chain must verify when probe is present"
        );
    }

    /// Tampering the probe field is detectable via the hash chain.
    #[test]
    fn tampering_probe_field_is_detectable() {
        let mut t0 = sample_trace(GENESIS_HASH, 20);
        t0.probe = Some(ProbeSignal {
            k: 5,
            gate_pass_count: 5,
            regime: ProbeRegime::ConfidentPass,
            probe_cost_usd: 0.0005,
        });
        let t1 = sample_trace(&t0.hash().unwrap(), 21);
        let mut chain = [t0, t1];
        // Tamper the probe field.
        chain[0].probe.as_mut().unwrap().gate_pass_count = 0;
        assert!(
            verify_chain(&chain, GENESIS_HASH).is_err(),
            "tampered probe must break the chain"
        );
    }

    // ── decision_prior serde backward-compat (verified predictive routing) ──────

    /// `decision_prior = None` (the default, prior off) must be absent from the JSON — a trace
    /// serializes byte-identically to before this field existed, so the hash chain is unchanged.
    #[test]
    fn decision_prior_none_serializes_byte_identically_to_before() {
        let t = sample_trace(GENESIS_HASH, 1);
        assert!(t.decision_prior.is_none());
        let j = serde_json::to_string(&t).unwrap();
        assert!(
            !j.contains("decision_prior"),
            "decision_prior=None must be omitted (skip_serializing_if): {j}"
        );
        // Chained with a successor, exactly as any pre-prior trace would be.
        let t1 = sample_trace(&t.hash().unwrap(), 2);
        assert!(verify_chain(&[t, t1], GENESIS_HASH).is_ok());
    }

    /// Old JSON without a `decision_prior` field deserializes cleanly (defaults to `None`).
    #[test]
    fn old_trace_without_decision_prior_deserializes_to_none() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.decision_prior, None);
    }

    /// `decision_prior = Some(...)` round-trips and participates in the hash chain.
    #[test]
    fn decision_prior_some_roundtrips_and_hashes() {
        let mut t0 = sample_trace(GENESIS_HASH, 30);
        t0.decision_prior = Some(vec![0.2, 0.6, 1.0]);
        let j = serde_json::to_string(&t0).unwrap();
        assert!(j.contains("\"decision_prior\":[0.2,0.6,1.0]"), "{j}");
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.decision_prior, t0.decision_prior);

        let t1 = sample_trace(&t0.hash().unwrap(), 31);
        let mut chain = [t0, t1];
        assert!(verify_chain(&chain, GENESIS_HASH).is_ok());
        // Tampering the field is detectable via the hash chain.
        chain[0].decision_prior = Some(vec![0.9, 0.95, 1.0]);
        assert!(verify_chain(&chain, GENESIS_HASH).is_err());
    }

    // ── risk certificate in the receipt ─────────────────────────────────────────

    /// No threshold in force ⇒ no `risk` key: pre-certificate traces hash exactly as before.
    #[test]
    fn risk_none_serializes_byte_identically_to_before() {
        let t = sample_trace(GENESIS_HASH, 1);
        let j = serde_json::to_string(&t).unwrap();
        assert!(!j.contains("\"risk\""), "risk=None must be omitted: {j}");
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.risk, None);
    }

    /// The certificate round-trips with its wire names, and editing it after the fact — e.g.
    /// claiming a tighter α than the answer was served under — breaks the chain.
    #[test]
    fn risk_certificate_roundtrips_and_tamper_breaks_chain() {
        let mut t0 = sample_trace(GENESIS_HASH, 40);
        t0.risk = Some(RiskCertificate {
            source: ThresholdSource::Eprocess,
            threshold: 0.7,
            alpha: Some(0.1),
            delta: Some(0.05),
            e_value: Some(25.0),
            certified_at_round: Some(312),
            calibration_n: None,
            calibration_digest: None,
        });
        let j = serde_json::to_string(&t0).unwrap();
        assert!(!j.contains("calibration_"), "absent when None: {j}");
        assert!(j.contains("\"source\":\"eprocess\""), "{j}");
        let back: Trace = serde_json::from_str(&j).unwrap();
        assert_eq!(back.risk, t0.risk);

        let t1 = sample_trace(&t0.hash().unwrap(), 41);
        let mut chain = [t0, t1];
        assert!(verify_chain(&chain, GENESIS_HASH).is_ok());
        chain[0].risk.as_mut().unwrap().alpha = Some(0.01);
        assert!(
            verify_chain(&chain, GENESIS_HASH).is_err(),
            "an edited certificate must break the chain"
        );
    }

    #[test]
    fn cache_key_is_additive_and_hash_covered() {
        let mut t = sample_trace(GENESIS_HASH, 1);
        let json = crate::hashchain::canonical_json(&t).unwrap();
        assert!(
            !json.contains("cache_key"),
            "absent field must not serialize: {json}"
        );
        // An old receipt (no field) still deserializes, and re-derives the same hash.
        let back: Trace = serde_json::from_str(&json).unwrap();
        assert_eq!(back.request.cache_key, None);
        assert_eq!(
            crate::hashchain::record_hash(&back).unwrap(),
            crate::hashchain::record_hash(&t).unwrap()
        );
        // Once set it is part of the hashed record, so it cannot be edited after the fact.
        let before = crate::hashchain::record_hash(&t).unwrap();
        t.request.cache_key = Some("k".into());
        assert_ne!(crate::hashchain::record_hash(&t).unwrap(), before);
    }

    #[test]
    fn breaker_field_is_additive() {
        let trip = BreakerTrip {
            name: BreakerKind::MaxAgentDepth,
            action: BreakerAction::Warn,
        };
        let mut t = sample_trace(crate::GENESIS_HASH, 1);
        let without = serde_json::to_value(&t).unwrap();
        assert!(without["final"].get("breaker").is_none());
        t.final_.breaker = Some(trip);
        let with = serde_json::to_value(&t).unwrap();
        assert_eq!(
            with["final"]["breaker"],
            serde_json::json!({"name": "max_agent_depth", "action": "warn"})
        );
        assert_eq!(serde_json::from_value::<Trace>(with).unwrap(), t);
        assert_eq!(
            serde_json::from_value::<Trace>(without)
                .unwrap()
                .final_
                .breaker,
            None
        );
    }

    #[test]
    fn latency_fields_are_additive() {
        let mut t = sample_trace(crate::GENESIS_HASH, 1);
        let without = serde_json::to_value(&t).unwrap();
        assert!(without["attempts"][0].get("gate_ms").is_none());
        assert!(without["final"].get("ttfb_ms").is_none());
        // A receipt without them reads back identical, so it re-derives the same hash.
        let back: Trace = serde_json::from_value(without).unwrap();
        assert_eq!(back.hash().unwrap(), t.hash().unwrap());

        let before = t.hash().unwrap();
        t.attempts[0].gate_ms = Some(7);
        t.final_.ttfb_ms = Some(900);
        let with = serde_json::to_value(&t).unwrap();
        assert_eq!(with["attempts"][0]["gate_ms"], 7);
        assert_eq!(with["final"]["ttfb_ms"], 900);
        assert_ne!(t.hash().unwrap(), before, "both are inside the hash chain");
    }

    #[test]
    fn overhead_uses_gate_wall_time_and_ttfb_when_recorded() {
        let mut t = sample_trace(crate::GENESIS_HASH, 1);
        t.attempts.truncate(1);
        t.attempts[0].latency_ms = 400;
        let gate = |ms| GateResult::deterministic("g", Verdict::Pass, ms);
        t.attempts[0].gates = vec![gate(50), gate(60)];
        t.final_.total_latency_ms = 400;
        t.final_.ttfb_ms = Some(465);
        // Concurrent gates: 60 ms of wall time, not 110 ms of summed gate time.
        t.attempts[0].gate_ms = Some(60);
        assert_eq!(t.overhead_ms(), Some(5));
        // A cache replay called no model; its attempt latency is the re-gate itself.
        t.final_.served_from = ServedFrom::Cache;
        t.attempts[0].latency_ms = 60;
        assert_eq!(t.overhead_ms(), Some(405));
    }
}

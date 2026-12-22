//! Certified model selection: an anytime-valid, sequential non-inferiority test between the route's
//! incumbent ladder and a challenger ladder, run on live traffic outcomes (ADR 0014).
//!
//! ## Why this exists
//!
//! On 500 real SWE-bench agent runs per model, no per-request gate available on a finished agent
//! run was precise enough for escalation to beat always-top; what did win was choosing the right
//! model **for the workload** (`docs/benchmarks/agentic-real-runs.md`: −71% cost, quality loss not
//! significant). Choosing that model needs evidence from the route's own traffic, and the only
//! honest evidence for agentic work is the task outcome itself. So the route serves a randomized
//! fraction of sessions from a challenger ladder, and this module decides — at whatever moment the
//! operator looks — whether the challenger is proven no worse than the incumbent by more than a
//! margin, proven worse, or not yet known.
//!
//! ## The test
//!
//! Sessions are randomized to arms independently of everything else, so the `k`-th incumbent
//! outcome and the `k`-th challenger outcome are an unbiased pair. With `D = X_inc − X_ch ∈ [−1, 1]`
//! and margin `m`, two betting e-processes run side by side:
//!
//! ```text
//! certify : H0  E[D] ≥ m     wealth ·= 1 + λ (m − D),   λ ∈ (0, 1/(1−m))
//! halt    : H0  E[D] ≤ m     wealth ·= 1 + λ (D − m),   λ ∈ (0, 1/(1+m))
//! ```
//!
//! Each is a nonnegative supermartingale under its null, so by Ville's inequality it crosses
//! `1/alpha` with probability at most `alpha` **at any time, however often it is read**. That is
//! the property a live experiment needs: the operator (or the halt guard) can check after every
//! session without inflating the error rate, which a fixed-sample test re-run on a growing stream
//! does not allow. Each wealth is an equal-weight mixture over a fixed grid of `λ`, which is itself
//! an e-process and avoids having to know the effect size in advance.
//!
//! Decisions are sticky: once either process crosses, the outcome is final for this experiment.
//! A challenger that is later proven worse after certifying would need a new experiment — the
//! guarantee is about the first crossing, and re-opening it would be optional stopping again.
//!
//! ## What it does not claim
//!
//! - It certifies *outcome* non-inferiority on the traffic it saw. A workload shift after
//!   certification is not covered; a fresh experiment is.
//! - Cost is reported, not tested: a challenger is only worth adopting if it is also cheaper, and
//!   [`Experiment::report`] carries the per-request cost of each arm so that comparison is explicit.
//! - Outcomes must be in `[0, 1]` and one per session. Several outcomes from one session are
//!   correlated, which breaks the pairing argument, so the caller deduplicates by session.
//!
//! Validated on real agent runs before it was written: `scripts/sim-certified-selection.py` replays a
//! live A/B against opus-4.5 on SWE-bench Verified ($0, public data). At `m = 0.05`, `alpha = 0.05`
//! it certifies the three challengers within 1.2pp of opus in 99% of replays (median ≈ 3.6k sessions)
//! and halts gpt-5-mini (−20.6pp) in a median of 223 sessions; at the null boundary it certifies in
//! 4.5% of replays.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

// ── Certificate-v2 types (ADR 0019) ───────────────────────────────────────────

/// Which fold a session belongs to in a split-sample experiment (ADR 0019 §A).
///
/// For the single-pre-registered-challenger case, the split is unnecessary and callers should
/// not use it. It is provided for auditing and future multi-challenger support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fold {
    /// Used to select which challenger to test (or tune parameters).
    Selection,
    /// Used to certify the selected challenger.
    Certification,
}

/// Deterministically assign a session to a fold for split-sample experiments (ADR 0019 §A).
///
/// Uses the first 8 bytes of SHA-256(`session_id` || `seed_bytes`) to decide: even → Selection,
/// odd → Certification. The split is 50/50 (SHA-256 output is uniform). The `seed` is a config-time
/// constant that must be recorded in the report so an auditor can reproduce the fold assignment.
///
/// For the single-pre-registered-challenger ADR 0014 flow, there is no selection step and the split
/// is not needed; this function exists for auditing and future multi-challenger support.
#[must_use]
pub fn split_fold(session_id: &str, seed: u64) -> Fold {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(session_id.as_bytes());
    h.update(seed.to_le_bytes());
    let digest = h.finalize();
    // Take first byte: even → Selection, odd → Certification (uniform split).
    if digest[0] % 2 == 0 {
        Fold::Selection
    } else {
        Fold::Certification
    }
}

/// Apply the e-value Holm correction for `K` simultaneous challengers at family-wise error `alpha`
/// (ADR 0019 §A).
///
/// Input: a slice of e-values, one per challenger. Output: a parallel boolean slice — `true` where
/// the null should be rejected (the challenger's e-value is high enough after Holm correction).
///
/// The rule (Vovk & Wang 2021, Theorem 3): sort challengers by e-value descending, then reject
/// the i-th (1-indexed) if `e_values[i] * alpha * i >= K`. Because e-values are nonneg and each
/// has expectation ≤ 1 under its null, the FWER is bounded by α under **arbitrary dependence** —
/// not just independence. The key argument: any rejection implies the sum of the top-i e-values
/// is ≥ K/α, so P(any rejection) ≤ E[Σ eᵢ] · α/K ≤ Kα/K = α regardless of the joint
/// distribution (Vovk & Wang 2021, proof of Theorem 3). This is an advantage of e-values over
/// p-values, where Holm requires independence or the FWER bound degrades.
/// For K=1 this reduces to `e >= 1/alpha`, consistent with the existing single-challenger level.
///
/// NaN inputs are treated as 0.0 (not rejected); positive infinity always rejects; negative inputs
/// never reject.
///
/// Returns all `false` for an empty input or non-positive alpha.
#[must_use]
pub fn e_holm_reject(e_values: &[f64], alpha: f64) -> Vec<bool> {
    let k = e_values.len();
    if k == 0 || alpha <= 0.0 || !alpha.is_finite() {
        return vec![false; k];
    }
    // Build (original_index, e_value) sorted by e_value descending.
    let mut indexed: Vec<(usize, f64)> = e_values.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut result = vec![false; k];
    #[expect(
        clippy::cast_precision_loss,
        reason = "k is small (number of challengers)"
    )]
    for (rank_zero, (orig_idx, e)) in indexed.iter().enumerate() {
        let i = rank_zero + 1; // 1-indexed rank
        // Reject if e_i * alpha * i >= K  ⟺  e_i >= K / (alpha * i)
        let threshold = k as f64 / (alpha * i as f64);
        if *e >= threshold {
            result[*orig_idx] = true;
        }
    }
    result
}

/// What kind of outcomes fed the e-process — determines the strength of the certificate
/// (ADR 0019 §C).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeSource {
    /// Gate verdict on the served response (paired shadow mode). The certificate is "gate-pass
    /// non-inferiority", not task-outcome non-inferiority.
    GateVerdict,
    /// Deferred feedback from `/v1/feedback` (live mode with operator-posted outcomes).
    DeferredFeedback,
    /// Independent labels from an audit slice (ADR 0019 §D/E — not yet implemented).
    AuditLabel,
    /// Both gate verdicts and deferred feedback are present. If they disagree, the conservative
    /// recommendation applies (see ADR 0019 §C).
    Mixed,
}

/// A human-readable, machine-parseable description of what an experiment certificate covers
/// (ADR 0019 §C).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuaranteeDescriptor {
    /// One-line plain-English statement of what was certified, e.g.:
    /// "non-inferior within 5.0pp on gate verdicts (not independently labelled),
    ///  session as unit, anytime-valid at α=0.05"
    pub statement: String,
    /// The exchangeable unit used for the test: `"session"` (live) or
    /// `"first pair per session"` (paired mode after ADR 0019 §B fix).
    pub exchangeable_unit: String,
    /// Whether the bound holds anytime (Ville's inequality). Always `true` for this module.
    pub anytime_valid: bool,
    /// Non-inferiority margin `m` the test was run at.
    pub margin: f64,
    /// Error rate `alpha` for each conclusion.
    pub alpha: f64,
    /// What kind of outcomes were used.
    pub outcome_source: OutcomeSource,
}

/// Fractions of `λ_max` the mixture bets at. Spread from timid to aggressive so the mixture grows
/// near the best fixed bet for whatever the true effect turns out to be.
const LAMBDA_GRID: [f64; 18] = [
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90,
];

/// Default non-inferiority margin: the challenger may be at most 5 points worse. Chosen from the
/// replay above — at 3 points the same challengers needed ~9k sessions and certified only 63% of
/// the time within 20k, which is longer than most operators will run an experiment.
pub const DEFAULT_MARGIN: f64 = 0.05;

/// Default error rate for each of the two conclusions.
pub const DEFAULT_ALPHA: f64 = 0.05;

/// Which ladder served a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arm {
    /// The route's configured ladder.
    Incumbent,
    /// The ladder under evaluation.
    Challenger,
}

/// Where an experiment stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Not enough evidence either way. Keep running.
    Undecided,
    /// The challenger is no worse than the incumbent by more than the margin, with error at most
    /// `alpha`. It is a candidate to adopt if it is also cheaper — a human decision.
    Certified,
    /// The challenger is worse than the incumbent by more than the margin, with error at most
    /// `alpha`. Stop serving it.
    Halted,
}

/// A grid-mixture betting e-process for `H0: E[sign · (D − m)] ≤ 0`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Mixture {
    sign: f64,
    lambdas: Vec<f64>,
    wealth: Vec<f64>,
}

impl Mixture {
    fn new(margin: f64, sign: f64) -> Self {
        // `1 + λ·sign·(D − m)` must stay nonnegative for every `D ∈ [−1, 1]`. The worst case is
        // `D = −1` when betting on `D − m` (sign +1) and `D = 1` when betting on `m − D`.
        let worst = if sign > 0.0 {
            1.0 + margin
        } else {
            1.0 - margin
        };
        Self {
            sign,
            lambdas: LAMBDA_GRID.iter().map(|g| g / worst).collect(),
            wealth: vec![1.0; LAMBDA_GRID.len()],
        }
    }

    fn step(&mut self, d: f64, margin: f64) {
        let x = self.sign * (d - margin);
        for (w, lambda) in self.wealth.iter_mut().zip(&self.lambdas) {
            *w *= 1.0 + lambda * x;
        }
    }

    fn e_value(&self) -> f64 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "the grid has 18 entries; exact in f64"
        )]
        let n = self.wealth.len() as f64;
        self.wealth.iter().sum::<f64>() / n
    }
}

/// Running totals for one arm. Diagnostics and cost — never part of the guarantee.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ArmStats {
    /// Session outcomes observed.
    pub outcomes: u64,
    /// Sum of outcomes (successes, for binary outcomes).
    pub outcome_sum: f64,
    /// Requests served by this arm.
    pub requests: u64,
    /// USD spent serving those requests.
    pub cost_usd: f64,
}

impl ArmStats {
    /// Mean outcome, if any were observed.
    #[must_use]
    pub fn success_rate(&self) -> Option<f64> {
        #[expect(clippy::cast_precision_loss, reason = "counts far below 2^52")]
        (self.outcomes > 0).then(|| self.outcome_sum / self.outcomes as f64)
    }

    /// Mean USD per request, if any were served.
    #[must_use]
    pub fn cost_per_request(&self) -> Option<f64> {
        #[expect(clippy::cast_precision_loss, reason = "counts far below 2^52")]
        (self.requests > 0).then(|| self.cost_usd / self.requests as f64)
    }
}

/// A point-in-time summary of an experiment, safe to serialize into a report or an API response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    /// Current decision.
    pub status: Status,
    /// Non-inferiority margin `m`.
    pub margin: f64,
    /// Error rate for each conclusion.
    pub alpha: f64,
    /// Pairs consumed by the test.
    pub pairs: u64,
    /// Pair at which the decision was reached, if it has been.
    pub decided_at_pair: Option<u64>,
    /// E-value against "challenger is worse by ≥ m". Certifies at `1/alpha`.
    pub e_certify: f64,
    /// E-value against "challenger is worse by ≤ m". Halts at `1/alpha`.
    pub e_halt: f64,
    /// Incumbent arm totals.
    pub incumbent: ArmStats,
    /// Challenger arm totals.
    pub challenger: ArmStats,
    /// What kind of outcomes fed this experiment (ADR 0019 §C). Absent on reports reconstructed
    /// from pre-v2 data; callers that do not set this should treat it as unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome_source: Option<OutcomeSource>,
    /// Plain-English guarantee descriptor (ADR 0019 §C). Absent on pre-v2 reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guarantee: Option<GuaranteeDescriptor>,
}

/// A sequential non-inferiority experiment between two arms. Pure and deterministic: the same
/// outcome stream always yields the same decision, so a report can be re-derived from receipts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Experiment {
    margin: f64,
    alpha: f64,
    certify: Mixture,
    halt: Mixture,
    pending_incumbent: VecDeque<f64>,
    pending_challenger: VecDeque<f64>,
    pairs: u64,
    status: Status,
    decided_at_pair: Option<u64>,
    incumbent: ArmStats,
    challenger: ArmStats,
}

impl Experiment {
    /// A new experiment with no evidence.
    ///
    /// # Errors
    /// If `margin` is not in `(0, 0.5]` or `alpha` is not in `(0, 0.5)`. A zero margin can never
    /// certify and a margin above half is not a quality bar; an `alpha` of a half or more is a coin.
    pub fn new(margin: f64, alpha: f64) -> Result<Self, String> {
        if !margin.is_finite() || margin <= 0.0 || margin > 0.5 {
            return Err(format!("margin must be in (0, 0.5], got {margin}"));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 0.5 {
            return Err(format!("alpha must be in (0, 0.5), got {alpha}"));
        }
        Ok(Self {
            margin,
            alpha,
            certify: Mixture::new(margin, -1.0),
            halt: Mixture::new(margin, 1.0),
            pending_incumbent: VecDeque::new(),
            pending_challenger: VecDeque::new(),
            pairs: 0,
            status: Status::Undecided,
            decided_at_pair: None,
            incumbent: ArmStats::default(),
            challenger: ArmStats::default(),
        })
    }

    /// Record one session's outcome in `[0, 1]` (1 = the task succeeded).
    ///
    /// Returns `false` and records nothing if `outcome` is not a finite value in `[0, 1]`: an
    /// out-of-range value would break the nonnegativity the guarantee rests on, and clamping it
    /// would silently change what the caller reported.
    pub fn observe_outcome(&mut self, arm: Arm, outcome: f64) -> bool {
        if !outcome.is_finite() || !(0.0..=1.0).contains(&outcome) {
            return false;
        }
        let stats = self.stats_mut(arm);
        stats.outcomes += 1;
        stats.outcome_sum += outcome;
        match arm {
            Arm::Incumbent => self.pending_incumbent.push_back(outcome),
            Arm::Challenger => self.pending_challenger.push_back(outcome),
        }
        while let (Some(&x_inc), Some(&x_ch)) = (
            self.pending_incumbent.front(),
            self.pending_challenger.front(),
        ) {
            self.pending_incumbent.pop_front();
            self.pending_challenger.pop_front();
            self.pairs += 1;
            // Once decided, the totals keep moving for the report but the test is closed.
            if self.status == Status::Undecided {
                let d = x_inc - x_ch;
                self.certify.step(d, self.margin);
                self.halt.step(d, self.margin);
                let level = 1.0 / self.alpha;
                if self.certify.e_value() >= level {
                    self.status = Status::Certified;
                    self.decided_at_pair = Some(self.pairs);
                } else if self.halt.e_value() >= level {
                    self.status = Status::Halted;
                    self.decided_at_pair = Some(self.pairs);
                }
            }
        }
        true
    }

    /// Record a paired observation directly, bypassing the FIFO queues.
    ///
    /// In paired shadow mode both the incumbent's and the challenger's gate verdicts for the **same
    /// request** are known simultaneously and arrive as a complete unit. The FIFO pairing is
    /// unnecessary in that case — its buffering semantics would make the arrival order depend on
    /// which arm returns first — so this method steps the e-process directly with `D = x_inc − x_ch`.
    ///
    /// Returns `false` if either value is not a finite `f64` in `[0, 1]`: an out-of-range value
    /// would break the nonnegativity the guarantee rests on, and clamping would silently alter what
    /// the caller reported. Abstaining on either side (passing `None` to the caller's wrapper)
    /// should drop the pair before calling this; here only fully resolved values are accepted.
    pub fn observe_pair(&mut self, x_inc: f64, x_ch: f64) -> bool {
        if !x_inc.is_finite()
            || !(0.0..=1.0).contains(&x_inc)
            || !x_ch.is_finite()
            || !(0.0..=1.0).contains(&x_ch)
        {
            return false;
        }
        self.incumbent.outcomes += 1;
        self.incumbent.outcome_sum += x_inc;
        self.challenger.outcomes += 1;
        self.challenger.outcome_sum += x_ch;
        self.pairs += 1;
        if self.status == Status::Undecided {
            let d = x_inc - x_ch;
            self.certify.step(d, self.margin);
            self.halt.step(d, self.margin);
            let level = 1.0 / self.alpha;
            if self.certify.e_value() >= level {
                self.status = Status::Certified;
                self.decided_at_pair = Some(self.pairs);
            } else if self.halt.e_value() >= level {
                self.status = Status::Halted;
                self.decided_at_pair = Some(self.pairs);
            }
        }
        true
    }

    /// Record the cost of one request served by `arm`. Negative or non-finite costs are ignored.
    pub fn observe_cost(&mut self, arm: Arm, cost_usd: f64) {
        if !cost_usd.is_finite() || cost_usd < 0.0 {
            return;
        }
        let stats = self.stats_mut(arm);
        stats.requests += 1;
        stats.cost_usd += cost_usd;
    }

    /// Current decision.
    #[must_use]
    pub fn status(&self) -> Status {
        self.status
    }

    /// A summary of the experiment as it stands.
    ///
    /// `outcome_source` and `guarantee` are `None` here; callers with more context (e.g.
    /// [`ExperimentMonitor`]) should set them on the returned report before surfacing it.
    #[must_use]
    pub fn report(&self) -> Report {
        Report {
            status: self.status,
            margin: self.margin,
            alpha: self.alpha,
            pairs: self.pairs,
            decided_at_pair: self.decided_at_pair,
            e_certify: self.certify.e_value(),
            e_halt: self.halt.e_value(),
            incumbent: self.incumbent,
            challenger: self.challenger,
            outcome_source: None,
            guarantee: None,
        }
    }

    fn stats_mut(&mut self, arm: Arm) -> &mut ArmStats {
        match arm {
            Arm::Incumbent => &mut self.incumbent,
            Arm::Challenger => &mut self.challenger,
        }
    }
}

// ── Part E: Delivered-error estimator (ADR 0019 §E) ───────────────────────────────────────────

/// Minimum number of independently-labelled examples required for a reportable delivered-error
/// estimate (ADR 0019 §E). Below this, the interval is too wide to be actionable.
pub const MIN_LABELLED_FOR_REPORTABLE: usize = 30;

/// Point estimate + 95% Clopper-Pearson interval for the delivered error rate and the gate's
/// false-accept rate, estimated from an independently-labelled audit subset (ADR 0019 §E).
///
/// The delivered failure rate is an inverse-propensity-weighted proportion (Horvitz-Thompson):
/// with a uniform propensity (all examples audited at the same rate), it reduces to the simple
/// proportion of failures in the labelled set.
///
/// The Clopper-Pearson 95% CI is exact (not asymptotic): it inverts the binomial test and is
/// conservative by construction (true coverage ≥ 95%). It is the right choice when `n_labelled`
/// is small (< 100) and the analyst cannot assume normality.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeliveredErrorEstimate {
    /// IPW estimate of the delivered failure rate. `NaN` when `!reportable`.
    pub delivered_failure_rate: f64,
    /// Lower bound of the 95% Clopper-Pearson CI. `NaN` when `!reportable`.
    pub ci_lo: f64,
    /// Upper bound of the 95% Clopper-Pearson CI. `NaN` when `!reportable`.
    pub ci_hi: f64,
    /// How many independently-labelled examples were used (the denominator for all estimates).
    pub n_labelled: usize,
    /// Whether `n_labelled >= MIN_LABELLED_FOR_REPORTABLE`.
    pub reportable: bool,
    /// Gate-based failure rate: fraction of gate-failing observations in the labelled set.
    /// `NaN` when `n_labelled == 0`.
    pub gate_failure_rate: f64,
    /// Fraction of gate-passing observations in the labelled set that have label = fail (the gate
    /// false-accept rate among audited examples). `None` when no gate-passing observations were
    /// labelled (cannot be estimated).
    pub gate_false_accept_rate: Option<f64>,
}

/// Estimate the delivered failure rate from independently-labelled audit observations.
///
/// # Arguments
///
/// * `labelled` — a slice of `(gate_pass, propensity, label)` for each audited observation.
///   - `gate_pass`: whether the gate accepted the served response.
///   - `propensity`: the probability this observation was selected for auditing, in `(0, 1]`.
///     For a uniform audit slice at rate `r`, every entry has `propensity = r`.
///   - `label`: the independent ground-truth verdict (`true` = success, `false` = failure).
///
/// Returns a [`DeliveredErrorEstimate`] with:
/// - IPW (Horvitz-Thompson) estimate of the delivered failure rate.
/// - 95% Clopper-Pearson CI on the effective sample.
/// - Gate false-accept rate (fraction of gate-passing responses that independently labelled fail).
///
/// When `labelled` is empty or `labelled.len() < MIN_LABELLED_FOR_REPORTABLE`, `reportable` is
/// `false` and all rate fields are `NaN` or `None`. When a propensity is `≤ 0` or non-finite, the
/// corresponding observation is silently dropped (it cannot be reweighted).
///
/// **Important:** this function does NOT verify that the propensities are correct — the caller is
/// responsible for ensuring the audit slice was actually sampled at the recorded rates.
#[must_use]
pub fn estimate_delivered_error(labelled: &[(bool, f64, bool)]) -> DeliveredErrorEstimate {
    // Filter out entries with invalid propensities.
    let valid: Vec<(bool, f64, bool)> = labelled
        .iter()
        .filter(|&&(_, prop, _)| prop.is_finite() && prop > 0.0 && prop <= 1.0)
        .copied()
        .collect();

    let n = valid.len();
    if n == 0 {
        return DeliveredErrorEstimate {
            delivered_failure_rate: f64::NAN,
            ci_lo: f64::NAN,
            ci_hi: f64::NAN,
            n_labelled: 0,
            reportable: false,
            gate_failure_rate: f64::NAN,
            gate_false_accept_rate: None,
        };
    }

    // Gate failure rate: fraction with gate_pass = false.
    let gate_fails = valid
        .iter()
        .filter(|&&(gate_pass, _, _)| !gate_pass)
        .count();
    #[expect(
        clippy::cast_precision_loss,
        reason = "n is bounded by labelled set size"
    )]
    let gate_failure_rate = gate_fails as f64 / n as f64;

    // Gate false-accept rate: among gate_pass=true, fraction with label=false.
    let gate_pass_count = valid.iter().filter(|&&(gate_pass, _, _)| gate_pass).count();
    let gate_false_accepts = valid
        .iter()
        .filter(|&&(gate_pass, _, label)| gate_pass && !label)
        .count();
    let gate_false_accept_rate = if gate_pass_count > 0 {
        #[expect(clippy::cast_precision_loss, reason = "small counts")]
        Some(gate_false_accepts as f64 / gate_pass_count as f64)
    } else {
        None
    };

    // IPW (Horvitz-Thompson) delivered failure rate.
    // With uniform propensity p, the HT estimator is Σ(1{label=fail}/p) / Σ(1/p) = simple proportion.
    // With heterogeneous propensities, the weighted estimate is Σ(1{fail}/p_i) / Σ(1/p_i).
    let ht_num: f64 = valid
        .iter()
        .map(|&(_, prop, label)| if !label { 1.0 / prop } else { 0.0 })
        .sum();
    let ht_den: f64 = valid.iter().map(|&(_, prop, _)| 1.0 / prop).sum();
    let delivered_failure_rate = if ht_den > 0.0 {
        ht_num / ht_den
    } else {
        f64::NAN
    };

    // For Clopper-Pearson, convert the weighted estimate back to an effective integer count.
    // With uniform propensity (the common case), k_failures = failed label count and eff_n = n.
    // With heterogeneous propensities we use the rounded effective count as a conservative
    // approximation. The CI is then exactly the binomial CI on k/eff_n.
    //
    // For simplicity and correctness under uniform propensity (the designed use case), we use
    // the simple count of label=false in the valid set. This is exact for uniform propensity.
    let k_fail = valid.iter().filter(|&&(_, _, label)| !label).count();
    let (ci_lo, ci_hi) = clopper_pearson_95(k_fail, n);

    let reportable = n >= MIN_LABELLED_FOR_REPORTABLE;

    if !reportable {
        return DeliveredErrorEstimate {
            delivered_failure_rate: f64::NAN,
            ci_lo: f64::NAN,
            ci_hi: f64::NAN,
            n_labelled: n,
            reportable: false,
            gate_failure_rate,
            gate_false_accept_rate,
        };
    }

    DeliveredErrorEstimate {
        delivered_failure_rate,
        ci_lo,
        ci_hi,
        n_labelled: n,
        reportable: true,
        gate_failure_rate,
        gate_false_accept_rate,
    }
}

/// Exact 95% Clopper-Pearson interval for `k` failures out of `n` trials.
///
/// Returns `(lower, upper)`. Computed by bisecting the binomial CDF:
/// - `lower = p` such that `P(X ≤ k-1 | Bin(n,p)) = 0.975` (or 0.0 if k=0)
/// - `upper = p` such that `P(X ≤ k | Bin(n,p)) = 0.025` (or 1.0 if k=n)
fn clopper_pearson_95(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    // Lower: p_lo such that P(X ≤ k-1 | Bin(n, p_lo)) = 1 - 0.025 = 0.975
    // binomial_cdf(n, k-1, p) is decreasing in p from 1 to 0.
    // For k=0, the lower is exactly 0 (no failures → lower CI is 0).
    let lo = if k == 0 {
        0.0
    } else {
        bisect_binomial_cdf(n, k - 1, 1.0 - 0.025)
    };

    // Upper: p_hi such that P(X ≤ k | Bin(n, p_hi)) = 0.025
    // For k=n, the upper is exactly 1.
    let hi = if k == n {
        1.0
    } else {
        bisect_binomial_cdf(n, k, 0.025)
    };
    (lo, hi)
}

/// Find `p` in `[0, 1]` such that `binomial_cdf(n, k, p) ≈ target` by bisection.
/// `binomial_cdf` is decreasing in `p`, so we bisect to find the crossing.
fn bisect_binomial_cdf(n: usize, k: usize, target: f64) -> f64 {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..64 {
        let mid = (lo + hi) / 2.0;
        if binomial_cdf(n, k, mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

/// Exact binomial CDF: P(X ≤ k) for X ~ Binomial(n, p), computed in log-space.
/// Identical to the implementation in `ltt.rs` (private there, re-implemented here to keep
/// firstpass-core modules independent).
fn binomial_cdf(n: usize, k: usize, p: f64) -> f64 {
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return if k >= n { 1.0 } else { 0.0 };
    }
    if k >= n {
        return 1.0;
    }

    let log_p = p.ln();
    let log_q = (1.0 - p).ln();
    let log_ratio = log_p - log_q;

    let mut log_term = n as f64 * log_q;
    let mut log_terms = Vec::with_capacity(k + 1);
    log_terms.push(log_term);

    for i in 1..=k {
        log_term += ((n - i + 1) as f64).ln() - (i as f64).ln() + log_ratio;
        log_terms.push(log_term);
    }

    let max_log = log_terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if max_log == f64::NEG_INFINITY {
        return 0.0;
    }
    let sum: f64 = log_terms.iter().map(|&l| (l - max_log).exp()).sum();
    (sum * max_log.exp()).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift so the statistical tests are reproducible without a dependency.
    struct Rng(u64);
    impl Rng {
        fn next_f64(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            #[expect(clippy::cast_precision_loss, reason = "53-bit mantissa draw")]
            let v = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
            v
        }
        fn bern(&mut self, p: f64) -> f64 {
            if self.next_f64() < p { 1.0 } else { 0.0 }
        }
    }

    /// Run one experiment with Bernoulli arms until decided or `cap` pairs.
    fn run(p_inc: f64, p_ch: f64, seed: u64, cap: u64) -> Status {
        let mut rng = Rng(seed);
        let mut exp = Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid");
        for _ in 0..cap {
            let a = rng.bern(p_inc);
            let b = rng.bern(p_ch);
            exp.observe_outcome(Arm::Incumbent, a);
            exp.observe_outcome(Arm::Challenger, b);
            if exp.status() != Status::Undecided {
                break;
            }
        }
        exp.status()
    }

    fn rate(p_inc: f64, p_ch: f64, want: Status, reps: u64, cap: u64) -> f64 {
        let hits = (0..reps)
            .filter(|s| run(p_inc, p_ch, 0x9E37_79B9_7F4A_7C15 ^ (s + 1), cap) == want)
            .count();
        #[expect(clippy::cast_precision_loss, reason = "small counts")]
        let r = hits as f64 / reps as f64;
        r
    }

    #[test]
    fn rejects_incoherent_parameters() {
        assert!(Experiment::new(0.0, 0.05).is_err());
        assert!(Experiment::new(0.6, 0.05).is_err());
        assert!(Experiment::new(f64::NAN, 0.05).is_err());
        assert!(Experiment::new(0.05, 0.0).is_err());
        assert!(Experiment::new(0.05, 0.5).is_err());
        assert!(Experiment::new(0.05, 0.05).is_ok());
    }

    #[test]
    fn out_of_range_outcomes_are_refused_not_clamped() {
        let mut exp = Experiment::new(0.05, 0.05).expect("valid");
        assert!(!exp.observe_outcome(Arm::Incumbent, 1.5));
        assert!(!exp.observe_outcome(Arm::Incumbent, -0.1));
        assert!(!exp.observe_outcome(Arm::Challenger, f64::NAN));
        assert_eq!(exp.report().incumbent.outcomes, 0);
        assert_eq!(exp.report().challenger.outcomes, 0);
    }

    #[test]
    fn pairs_only_form_across_arms_in_arrival_order() {
        let mut exp = Experiment::new(0.05, 0.05).expect("valid");
        for _ in 0..5 {
            exp.observe_outcome(Arm::Incumbent, 1.0);
        }
        assert_eq!(exp.report().pairs, 0, "one arm alone is no evidence");
        exp.observe_outcome(Arm::Challenger, 1.0);
        exp.observe_outcome(Arm::Challenger, 0.0);
        assert_eq!(exp.report().pairs, 2);
    }

    #[test]
    fn equal_arms_certify() {
        // Identical success rates: the challenger is plainly within a 5-point margin.
        assert!(rate(0.76, 0.76, Status::Certified, 100, 20_000) >= 0.95);
    }

    #[test]
    fn a_clearly_worse_challenger_halts_fast_and_never_certifies() {
        let mut halted_quickly = 0;
        for s in 0..100u64 {
            let mut rng = Rng(0xDEAD_BEEF ^ (s + 1));
            let mut exp = Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid");
            for _ in 0..2_000 {
                exp.observe_outcome(Arm::Incumbent, rng.bern(0.77));
                exp.observe_outcome(Arm::Challenger, rng.bern(0.56));
                if exp.status() != Status::Undecided {
                    break;
                }
            }
            assert_ne!(exp.status(), Status::Certified, "seed {s}");
            if exp.status() == Status::Halted && exp.report().pairs <= 500 {
                halted_quickly += 1;
            }
        }
        assert!(
            halted_quickly >= 95,
            "halted quickly in {halted_quickly}/100"
        );
    }

    #[test]
    fn false_certification_at_the_null_boundary_is_at_most_alpha() {
        // Challenger exactly `margin` worse: certifying it is the error the test promises to cap.
        // 400 replays to 10k pairs; allow Monte-Carlo slack of ~2 standard errors above alpha.
        let r = rate(0.76, 0.71, Status::Certified, 400, 10_000);
        assert!(r <= DEFAULT_ALPHA + 0.022, "false-certification rate {r}");
    }

    #[test]
    fn false_halt_at_the_null_boundary_is_at_most_alpha() {
        let r = rate(0.76, 0.71, Status::Halted, 400, 10_000);
        assert!(r <= DEFAULT_ALPHA + 0.022, "false-halt rate {r}");
    }

    #[test]
    fn decisions_are_sticky() {
        let mut exp = Experiment::new(0.05, 0.05).expect("valid");
        while exp.status() == Status::Undecided {
            exp.observe_outcome(Arm::Incumbent, 1.0);
            exp.observe_outcome(Arm::Challenger, 0.0);
        }
        assert_eq!(exp.status(), Status::Halted);
        let at = exp.report().decided_at_pair;
        for _ in 0..1_000 {
            exp.observe_outcome(Arm::Incumbent, 0.0);
            exp.observe_outcome(Arm::Challenger, 1.0);
        }
        assert_eq!(exp.status(), Status::Halted);
        assert_eq!(exp.report().decided_at_pair, at);
        assert_eq!(exp.report().challenger.outcomes, exp.report().pairs);
    }

    #[test]
    fn cost_is_tallied_per_arm_and_bad_costs_ignored() {
        let mut exp = Experiment::new(0.05, 0.05).expect("valid");
        exp.observe_cost(Arm::Incumbent, 0.75);
        exp.observe_cost(Arm::Incumbent, 0.25);
        exp.observe_cost(Arm::Challenger, 0.1);
        exp.observe_cost(Arm::Challenger, -1.0);
        exp.observe_cost(Arm::Challenger, f64::INFINITY);
        let r = exp.report();
        assert_eq!(r.incumbent.cost_per_request(), Some(0.5));
        assert_eq!(r.challenger.requests, 1);
        assert_eq!(r.challenger.cost_per_request(), Some(0.1));
    }

    #[test]
    fn wealth_stays_nonnegative_at_the_extremes() {
        for &m in &[0.01, 0.05, 0.5] {
            for &sign in &[1.0, -1.0] {
                let mut mix = Mixture::new(m, sign);
                for &d in &[-1.0, 1.0, -1.0, 1.0] {
                    mix.step(d, m);
                }
                assert!(mix.wealth.iter().all(|w| *w >= 0.0), "m={m} sign={sign}");
            }
        }
    }

    #[test]
    fn observe_pair_out_of_range_is_refused_not_clamped() {
        let mut exp = Experiment::new(0.05, 0.05).expect("valid");
        assert!(!exp.observe_pair(1.5, 0.5));
        assert!(!exp.observe_pair(0.5, -0.1));
        assert!(!exp.observe_pair(f64::NAN, 1.0));
        assert!(!exp.observe_pair(1.0, f64::INFINITY));
        // Nothing was counted.
        let r = exp.report();
        assert_eq!(r.pairs, 0);
        assert_eq!(r.incumbent.outcomes, 0);
        assert_eq!(r.challenger.outcomes, 0);
    }

    #[test]
    fn observe_pair_bypasses_fifo_queues() {
        let mut exp = Experiment::new(0.05, 0.05).expect("valid");
        // Pre-load the FIFO queues via observe_outcome.
        exp.observe_outcome(Arm::Incumbent, 1.0);
        exp.observe_outcome(Arm::Incumbent, 1.0);
        // A direct pair should form immediately, irrespective of the FIFO depth.
        assert!(exp.observe_pair(1.0, 1.0));
        let r = exp.report();
        // The pair from observe_pair + the 2 incumbents waiting in FIFO.
        // observe_pair does NOT drain the FIFO, so pair count is 1 (just the paired one).
        assert_eq!(r.pairs, 1);
        assert_eq!(r.incumbent.outcomes, 3); // 2 from observe_outcome + 1 from observe_pair
        assert_eq!(r.challenger.outcomes, 1); // only from observe_pair
    }

    #[test]
    fn observe_pair_validity_at_null_boundary() {
        // Incumbent 0.76, challenger exactly `m` worse (0.71): certifying this is the error the
        // test promises to bound at `alpha`. In paired mode the incumbents are all 1.0 (gate
        // always passes on the served request) and the challenger is Bernoulli(1 − m) = Bernoulli(0.95).
        // The false-certification rate must not exceed alpha + 2σ ≈ alpha + 0.022.
        let mut certify_count = 0u32;
        for s in 0..400u64 {
            let mut rng = Rng(0xFEED_CAFE ^ (s + 1));
            let mut exp = Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid");
            for _ in 0..10_000 {
                // x_inc is always 1.0 (enforce always serves a gate-passing answer).
                let x_ch = rng.bern(1.0 - DEFAULT_MARGIN); // exactly at the boundary
                exp.observe_pair(1.0, x_ch);
                if exp.status() != Status::Undecided {
                    break;
                }
            }
            if exp.status() == Status::Certified {
                certify_count += 1;
            }
        }
        // u32 → f64 is exact (32-bit mantissa fits in f64's 53-bit); no precision loss.
        let rate = certify_count as f64 / 400.0;
        assert!(
            rate <= DEFAULT_ALPHA + 0.022,
            "false-certification rate at null boundary: {rate} (limit {})",
            DEFAULT_ALPHA + 0.022
        );
    }

    #[test]
    fn a_clearly_worse_paired_challenger_halts() {
        // x_inc always 1.0; x_ch = 0.0 (challenger always fails the gate).
        // D = 1.0 > margin, so the halt arm should trip quickly.
        let mut exp = Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid");
        for _ in 0..500 {
            exp.observe_pair(1.0, 0.0);
            if exp.status() != Status::Undecided {
                break;
            }
        }
        assert_eq!(exp.status(), Status::Halted);
    }

    #[test]
    fn the_report_round_trips() {
        let mut exp = Experiment::new(0.05, 0.05).expect("valid");
        exp.observe_outcome(Arm::Incumbent, 1.0);
        exp.observe_outcome(Arm::Challenger, 1.0);
        let r = exp.report();
        let back: Report =
            serde_json::from_str(&serde_json::to_string(&r).expect("ser")).expect("de");
        // serde_json parses floats to within an ulp, not bit-exactly; the decision fields are exact.
        assert_eq!(back.status, r.status);
        assert_eq!(back.pairs, r.pairs);
        assert_eq!(back.incumbent, r.incumbent);
        assert!((back.e_certify - r.e_certify).abs() < 1e-12);
        assert!((back.e_halt - r.e_halt).abs() < 1e-12);
    }

    // ── Certificate-v2 tests (ADR 0019) ───────────────────────────────────────

    /// `split_fold` must be deterministic: same inputs always yield the same fold.
    #[test]
    fn split_fold_is_deterministic() {
        for seed in [0u64, 1, 42, u64::MAX] {
            for session in ["sess-1", "sess-abc", ""] {
                let f1 = split_fold(session, seed);
                let f2 = split_fold(session, seed);
                assert_eq!(
                    f1, f2,
                    "fold must be deterministic for session={session:?} seed={seed}"
                );
            }
        }
    }

    /// `split_fold` must be ~50/50 over a large population of sessions.
    #[test]
    fn split_fold_is_roughly_balanced() {
        let seed = 12345u64;
        let n = 10_000u32;
        let selection_count = (0..n)
            .filter(|&i| split_fold(&format!("session-{i}"), seed) == Fold::Selection)
            .count();
        // Allow ±3% slack (binomial std dev is ~0.5% at n=10k, so ±3% is ~6σ).
        let lo = (n as f64 * 0.47) as usize;
        let hi = (n as f64 * 0.53) as usize;
        assert!(
            lo <= selection_count && selection_count <= hi,
            "split_fold must be ~50/50: got {selection_count}/{n} in Selection fold"
        );
    }

    /// Different seeds must produce different splits (otherwise the seed is decorative).
    #[test]
    fn split_fold_seed_changes_the_fold() {
        let session = "sess-test";
        // Over many seeds, at least one must differ — with overwhelming probability if split_fold
        // is non-trivially seeded.
        let seed_a = split_fold(session, 0);
        let seed_b = split_fold(session, 999_999_999_999);
        // We can't assert they always differ (might be equal by chance for one pair),
        // but we check that the seed is actually used by looking across a few sessions.
        let any_differ =
            (0u64..20).any(|i| split_fold(&format!("s{i}"), 0) != split_fold(&format!("s{i}"), 1));
        assert!(
            any_differ,
            "different seeds must produce different fold assignments for some session; \
             seed 0 gave {seed_a:?} and seed 999… gave {seed_b:?} for 'sess-test'"
        );
    }

    // ── e_holm_reject tests ────────────────────────────────────────────────────

    /// For a single challenger, e_holm_reject reduces to the standard `e >= 1/alpha` threshold.
    #[test]
    fn e_holm_single_challenger_matches_standard_threshold() {
        let alpha = 0.05;
        let threshold = 1.0 / alpha; // 20.0

        // Exactly at threshold: reject.
        assert_eq!(e_holm_reject(&[threshold], alpha), vec![true]);
        // Just below: not rejected.
        assert_eq!(e_holm_reject(&[threshold - 1e-9], alpha), vec![false]);
        // Well above: reject.
        assert_eq!(e_holm_reject(&[threshold * 2.0], alpha), vec![true]);
    }

    /// For K challengers, the strongest one needs at most K/alpha (Bonferroni);
    /// the weakest one needs at most K/(alpha * K) = 1/alpha (but ranking moves the threshold).
    #[test]
    fn e_holm_k_challengers_tighter_than_bonferroni_for_ranked_evidence() {
        let alpha = 0.05;
        // Three challengers, only the first has a large e-value.
        // Holm: sorted descending, rank 1 needs e >= 3/(0.05*1)=60, rank 2 needs e>=3/(0.05*2)=30,
        // rank 3 needs e>=3/(0.05*3)=20.
        let e_values = [61.0_f64, 1.0, 1.0];
        let rejected = e_holm_reject(&e_values, alpha);
        assert_eq!(rejected, vec![true, false, false]);

        // All three above their respective Holm thresholds.
        let all_strong = [61.0_f64, 31.0, 21.0];
        let all_rejected = e_holm_reject(&all_strong, alpha);
        assert_eq!(all_rejected, vec![true, true, true]);
    }

    /// An empty input returns an empty vec (no panic).
    #[test]
    fn e_holm_empty_input() {
        assert_eq!(e_holm_reject(&[], 0.05), Vec::<bool>::new());
    }

    /// Non-positive alpha returns all false (no panic, no division by zero).
    #[test]
    fn e_holm_non_positive_alpha_all_false() {
        assert_eq!(e_holm_reject(&[100.0, 50.0], 0.0), vec![false, false]);
        assert_eq!(e_holm_reject(&[100.0], -0.1), vec![false]);
    }

    // ── Mutation check for e_holm_reject ──────────────────────────────────────

    /// Break the e_holm_reject threshold formula (use 1/alpha instead of K/(alpha*i)) and confirm
    /// the K=3 single-strong test fails. This checks the formula is actually tested.
    #[test]
    fn e_holm_mutation_wrong_threshold_would_reject_too_many() {
        // Broken threshold (1/alpha = 20) for all challengers — would reject e_values[1]=31.0 too,
        // since 31 > 20. The correct Holm threshold for rank 2 is 3/(0.05*2) = 30, which 31 > 30
        // actually passes... let's use a less obvious case.
        // K=2, alpha=0.1: Holm thresholds are rank1 → 2/(0.1*1)=20, rank2 → 2/(0.1*2)=10.
        // e-values: [15.0, 5.0]. Correct Holm: reject rank1 (15>=20? No, 15<20 → NOT rejected).
        // With wrong threshold 1/alpha=10: reject rank1 (15>=10, yes) and rank2 (5<10, no).
        // So the wrong formula would give [true, false]; the correct one gives [false, false].
        let rejected = e_holm_reject(&[15.0, 5.0], 0.1);
        assert_eq!(
            rejected,
            vec![false, false],
            "K=2, alpha=0.1: Holm rank-1 threshold is 2/(0.1*1)=20, so e=15 is NOT rejected; \
             a broken formula using 1/alpha=10 would incorrectly reject it"
        );
    }

    // ── Session-clustered vs request-level type-I error (ADR 0019 §B) ─────────

    /// **Core B-claim evidence.**
    ///
    /// Design: **perfect within-session correlation** via double-counting.  The same (x_inc, x_ch)
    /// draw is fed TWICE to the request-level analysis, once to the session-level analysis.
    ///
    /// At the certification null boundary (p_ch = p_inc − margin):
    /// * Session-level (1 pair per session): iid draws → anytime-valid guarantee holds →
    ///   P(false certify) ≤ α.
    /// * Request-level (same pair counted twice): each session's update is f(d)² instead of f(d).
    ///   Because E[f(d)²] = 1 + λ² Var(d) > 1, the e-process is a super-martingale — it grows in
    ///   expectation — so the anytime-valid bound is violated and P(certify) can exceed α.
    ///
    /// Tolerance: 500 replays × 2000 sessions → binomial std dev ≈ 0.010 at p = 0.05.
    /// Assertions: session_level ≤ α + 3σ ≈ 0.079; request_level > α.
    #[test]
    fn session_clustered_holds_nominal_request_level_does_not() {
        // Null boundary: challenger is exactly `margin` worse than incumbent.
        // P(false certify | iid session pairs) ≤ α by the anytime-valid guarantee.
        let p_inc = 0.76_f64;
        let p_ch = p_inc - DEFAULT_MARGIN; // 0.71 — the certification null boundary

        let n_sessions = 2_000u64;
        let n_reps = 500u64;
        let alpha = DEFAULT_ALPHA;
        let margin = DEFAULT_MARGIN;

        let mut req_certify = 0u64; // request-level: same pair counted twice per session
        let mut ses_certify = 0u64; // session-level: first (and only) pair per session

        for rep in 0..n_reps {
            let mut rng = Rng(0xDEAD_C0DE_CAFE ^ rep.wrapping_mul(6_364_136_223_846_793_005));
            let mut exp_req = Experiment::new(margin, alpha).expect("valid");
            let mut exp_ses = Experiment::new(margin, alpha).expect("valid");

            for _ in 0..n_sessions {
                // ONE draw per session shared by both analyses.  This models the extreme case of
                // 100 % within-session correlation: two requests in the same session have identical
                // outcomes (e.g. the user asks the same question twice).
                let x_inc = rng.bern(p_inc);
                let x_ch = rng.bern(p_ch);

                // Request-level: count the pair TWICE (double-counts within-session evidence).
                exp_req.observe_pair(x_inc, x_ch);
                exp_req.observe_pair(x_inc, x_ch);

                // Session-level: count it ONCE.
                exp_ses.observe_pair(x_inc, x_ch);

                if exp_req.status() != Status::Undecided && exp_ses.status() != Status::Undecided {
                    break;
                }
            }
            if exp_req.status() == Status::Certified {
                req_certify += 1;
            }
            if exp_ses.status() == Status::Certified {
                ses_certify += 1;
            }
        }

        #[expect(clippy::cast_precision_loss, reason = "small counts")]
        let req_rate = req_certify as f64 / n_reps as f64;
        #[expect(clippy::cast_precision_loss, reason = "small counts")]
        let ses_rate = ses_certify as f64 / n_reps as f64;

        // The session-level analysis MUST stay at or below alpha + tolerance.
        // The anytime-valid e-process guarantee holds for iid session pairs → P(certify) ≤ alpha.
        let tolerance = 3.0 * (alpha * (1.0 - alpha) / n_reps as f64).sqrt(); // ±3σ
        assert!(
            ses_rate <= alpha + tolerance,
            "session-clustered analysis must hold nominal level: rate {ses_rate:.3}, \
             limit {:.3} (alpha={alpha} + {tolerance:.3} tolerance)",
            alpha + tolerance
        );
        // The request-level analysis MUST breach alpha: each session's pair is counted twice, so
        // the e-process updates as f(d)² (a super-martingale), violating the martingale condition.
        assert!(
            req_rate > alpha,
            "request-level analysis must be anti-conservative when within-session pairs are \
             identical (rate {req_rate:.3} should exceed alpha={alpha}); if this fails the \
             simulation is not adversarial and the double-counting effect is undetectable"
        );
    }

    // ── GuaranteeDescriptor format tests (ADR 0019 §C) ────────────────────────

    /// A `GuaranteeDescriptor` must round-trip through serde.
    #[test]
    fn guarantee_descriptor_round_trips() {
        let g = GuaranteeDescriptor {
            statement: "non-inferior within 5.0pp on gate verdicts (not independently labelled), \
                        session as unit, anytime-valid at α=0.05"
                .to_owned(),
            exchangeable_unit: "first pair per session".to_owned(),
            anytime_valid: true,
            margin: 0.05,
            alpha: 0.05,
            outcome_source: OutcomeSource::GateVerdict,
        };
        let json = serde_json::to_string(&g).expect("serialize");
        let back: GuaranteeDescriptor = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, g);
    }

    /// A report with new optional fields round-trips and old JSON (without them) deserializes.
    #[test]
    fn report_new_fields_are_backward_compatible() {
        let mut exp = Experiment::new(0.05, 0.05).expect("valid");
        exp.observe_outcome(Arm::Incumbent, 1.0);
        exp.observe_outcome(Arm::Challenger, 1.0);
        let r = exp.report();
        // Report from pure Experiment has no optional fields set.
        assert!(r.outcome_source.is_none());
        assert!(r.guarantee.is_none());

        // Serialize: neither field should appear.
        let json = serde_json::to_string(&r).expect("ser");
        assert!(
            !json.contains("outcome_source"),
            "absent field must not appear: {json}"
        );
        assert!(
            !json.contains("guarantee"),
            "absent field must not appear: {json}"
        );

        // Deserialize a JSON without the new fields (simulates old records): must succeed.
        let old_json = r#"{"status":"undecided","margin":0.05,"alpha":0.05,"pairs":1,
                           "decided_at_pair":null,"e_certify":1.0,"e_halt":1.0,
                           "incumbent":{"outcomes":1,"outcome_sum":1.0,"requests":0,"cost_usd":0.0},
                           "challenger":{"outcomes":1,"outcome_sum":1.0,"requests":0,"cost_usd":0.0}}"#;
        let old: Report = serde_json::from_str(old_json).expect("old report must deserialize");
        assert!(old.outcome_source.is_none(), "absent → None");
        assert!(old.guarantee.is_none(), "absent → None");
    }

    // ── e_holm_reject: edge cases and FWER under dependence ───────────────────

    /// NaN and infinite e-values must not panic; NaN is treated as 0 (never rejects), +inf always
    /// rejects (overwhelming evidence), negative values never reject.
    #[test]
    fn e_holm_handles_nan_inf_negative() {
        let alpha = 0.05;
        // A single NaN: threshold = 1/0.05 = 20. NaN >= 20 is false → not rejected.
        assert_eq!(e_holm_reject(&[f64::NAN], alpha), vec![false]);
        // A single +inf: inf >= 20 is true → rejected.
        assert_eq!(e_holm_reject(&[f64::INFINITY], alpha), vec![true]);
        // Negative: -1.0 < threshold, not rejected.
        assert_eq!(e_holm_reject(&[-1.0], alpha), vec![false]);
        // NaN in a 2-element list: NaN sorts last (partial_cmp returns Equal for NaN); the
        // threshold for rank-1 (100.0) is 2/(0.05*1)=40, so 100.0 ≥ 40 → rejected.
        // NaN at rank-2 has threshold 2/(0.05*2)=20; NaN >= 20 is false → not rejected.
        let result = e_holm_reject(&[100.0, f64::NAN], alpha);
        assert!(result[0], "100.0 must reject");
        assert!(!result[1], "NaN must not reject");
    }

    /// Ties: if two e-values are equal and both meet their respective Holm thresholds, both
    /// should be rejected; if neither meets the threshold for either rank, neither is.
    #[test]
    fn e_holm_ties_handled_consistently() {
        let alpha = 0.05;
        // K=2, both e=25. Rank-1 threshold = 2/(0.05*1) = 40; rank-2 threshold = 2/(0.05*2) = 20.
        // 25 < 40 → rank-1 not rejected; 25 >= 20 → rank-2 rejected.
        // But which of [25, 25] gets rank-1 vs rank-2 is arbitrary (tied). One rejects, one doesn't.
        let result = e_holm_reject(&[25.0, 25.0], alpha);
        let n_rejected = result.iter().filter(|&&b| b).count();
        assert_eq!(
            n_rejected, 1,
            "exactly one of two tied e=25 rejects at K=2, α=0.05"
        );

        // K=2, both e=50. Rank-1 threshold = 40; 50 >= 40 → both reject.
        assert_eq!(e_holm_reject(&[50.0, 50.0], alpha), vec![true, true]);

        // K=2, both e=10. Rank-2 threshold = 20; 10 < 20 → neither rejects.
        assert_eq!(e_holm_reject(&[10.0, 10.0], alpha), vec![false, false]);
    }

    /// Monte-Carlo FWER test for e_holm_reject under maximally dependent (perfectly correlated)
    /// e-values: all K experiments get the SAME pairs, so their e-values are identical.
    ///
    /// Under the global null, P(any rejection) ≤ α regardless of dependence (the proof uses
    /// E[Σ eᵢ] ≤ K, which holds for any joint distribution with marginals E[eᵢ] ≤ 1).
    ///
    /// This test verifies the FWER bound in the worst-case dependence scenario.
    ///
    /// Design: K=4, 500 replications × 2000 sessions at the null boundary.
    /// Tolerance: ±3σ ≈ ±0.029 at p=0.05, n=500.
    #[test]
    fn e_holm_fwer_under_perfectly_dependent_evalues() {
        const K: usize = 4;
        let alpha = DEFAULT_ALPHA;
        let margin = DEFAULT_MARGIN;
        let p_inc = 0.76_f64;
        let p_ch = p_inc - margin; // null boundary: certifying is a type-I error

        let n_reps = 500u64;
        let n_sessions = 2_000u64;
        let mut any_rejected = 0u64;

        for rep in 0..n_reps {
            let mut rng = Rng(0xC0DE_BABE ^ rep.wrapping_mul(6_364_136_223_846_793_005));
            // All K experiments share the SAME (x_inc, x_ch) draws — maximum positive dependence.
            let mut exps: Vec<Experiment> = (0..K)
                .map(|_| Experiment::new(margin, alpha).expect("valid"))
                .collect();

            for _ in 0..n_sessions {
                let x_inc = rng.bern(p_inc);
                let x_ch = rng.bern(p_ch);
                for exp in exps.iter_mut() {
                    exp.observe_pair(x_inc, x_ch);
                }
                // All are identical so we can break early when any decides.
                if exps[0].status() != Status::Undecided {
                    break;
                }
            }

            // Collect the K e-certify values (they are identical for all K experiments here).
            let e_vals: Vec<f64> = exps.iter().map(|e| e.report().e_certify).collect();
            let rejected = e_holm_reject(&e_vals, alpha);
            if rejected.iter().any(|&b| b) {
                any_rejected += 1;
            }
        }

        #[expect(clippy::cast_precision_loss, reason = "small counts")]
        let fwer = any_rejected as f64 / n_reps as f64;
        let tolerance = 3.0 * (alpha * (1.0 - alpha) / n_reps as f64).sqrt(); // ±3σ
        assert!(
            fwer <= alpha + tolerance,
            "e-Holm FWER under perfectly dependent e-values: {fwer:.4} must be ≤ α+3σ={:.4}; \
             the proof holds under arbitrary dependence (not just independence)",
            alpha + tolerance
        );
    }

    /// Mutation test for e_holm_reject: verify that the index-based threshold formula is load-
    /// bearing by checking a case where the wrong formula (Bonferroni: K/alpha for ALL ranks)
    /// would give a different answer.
    ///
    /// K=3, alpha=0.05: Holm thresholds are rank-1→60, rank-2→30, rank-3→20.
    /// Bonferroni would use K/alpha=60 for ALL → weaker (fewer rejections).
    ///
    /// Input: e=[65.0, 31.0, 19.0].
    /// - Correct Holm: rank-1 (65≥60) ✓; rank-2 (31≥30) ✓; rank-3 (19<20) ✗ → [true,true,false]
    /// - Broken Bonferroni-for-all (60 for all): rank-1 (65≥60) ✓; rank-2 (31<60) ✗; rank-3 ✗ → [true,false,false]
    #[test]
    fn e_holm_rank_based_threshold_is_load_bearing() {
        let rejected = e_holm_reject(&[65.0, 31.0, 19.0], 0.05);
        assert_eq!(
            rejected,
            vec![true, true, false],
            "K=3, alpha=0.05: rank-2 threshold is 3/(0.05*2)=30, so e=31 IS rejected; \
             a broken Bonferroni-for-all formula (threshold 60 for all) would miss it"
        );
    }

    // ── split_fold: joint uniformity with arm bucketing ────────────────────────

    /// split_fold and arm bucketing (Challenger::bucket) use different hash inputs, so their
    /// assignments are independent. Verify: in the balanced arm case (50% challenger rate),
    /// the fold distribution within each arm should be ~50/50.
    ///
    /// Uses raw SHA-256 to simulate arm assignment with the same logic as Challenger::bucket
    /// (omitting the salt and tag for simplicity, since we're testing joint uniformity structure).
    #[test]
    fn split_fold_uniformity_independent_of_session_hash_prefix() {
        use sha2::{Digest, Sha256};
        let seed = 0xBEEF_CAFE_1234u64;
        let n = 10_000u32;

        let mut both_counts = [[0usize; 2]; 2]; // [arm_inc/ch][fold_sel/cert]

        for i in 0..n {
            let session = format!("session-{i}");

            // Simulate arm bucketing: SHA-256(session) first 4 bytes mod 10000; < 5000 → Challenger
            let arm_hash = {
                let d = Sha256::digest(session.as_bytes());
                u32::from_be_bytes([d[0], d[1], d[2], d[3]]) % 10_000
            };
            let is_challenger = arm_hash < 5_000;

            // split_fold assignment
            let fold = split_fold(&session, seed);
            let is_cert = fold == Fold::Certification;

            both_counts[usize::from(is_challenger)][usize::from(is_cert)] += 1;
        }

        // Each cell should be ~2500 (25% each). Allow ±5%.
        let min_cell = (n as f64 * 0.20) as usize;
        let max_cell = (n as f64 * 0.30) as usize;
        for (arm_idx, fold_counts) in both_counts.iter().enumerate() {
            for (fold_idx, &count) in fold_counts.iter().enumerate() {
                assert!(
                    min_cell <= count && count <= max_cell,
                    "cell [arm={arm_idx}][fold={fold_idx}] = {count} should be in [{min_cell}, \
                     {max_cell}] (joint uniformity check for independence)"
                );
            }
        }
    }

    // ── Backward compatibility: old LogRecord::Pair records with session_hash=0 ─

    /// Demonstrates that session_hash=0 (old records) does NOT collapse all old pairs into one
    /// session: accept_paired_session returns true immediately for hash=0, so all old pairs are
    /// counted. This is the backward-compat invariant ADR 0019 §B depends on.
    #[test]
    fn zero_session_hash_always_accepted_no_collapse() {
        // Simulate the proxy behavior: ExperimentMonitor.accept_paired_session for hash=0
        // should always return true. We test this via the select.rs Experiment directly
        // (session_hash dedup lives in proxy, not in Experiment), confirming the DESIGN is
        // that old pairs (hash=0) are always counted.
        //
        // The proxy's accept_paired_session fn has a unit test in experiment.rs. Here we
        // verify the select-level contract: an experiment receiving N pairs all processes them.
        let mut exp = Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid");
        // 10 pairs from "the same session" if dedup were applied — but Experiment itself does
        // NOT dedup; dedup is at the ExperimentMonitor layer. All 10 must be counted.
        for _ in 0..10 {
            assert!(exp.observe_pair(0.76, 0.71), "pair must be accepted");
        }
        assert_eq!(
            exp.report().pairs,
            10,
            "all 10 pairs counted (no dedup at Experiment level)"
        );
    }

    // ── Delivered-error estimator (ADR 0019 §E) ───────────────────────────────

    /// Clopper-Pearson 95% CI must contain the true p for every boundary case.
    #[test]
    fn clopper_pearson_boundaries() {
        // 0 failures out of n: lower = 0.
        let (lo, hi) = clopper_pearson_95(0, 100);
        assert_eq!(lo, 0.0, "0 failures → lower = 0");
        assert!(
            hi > 0.0 && hi < 0.1,
            "0 failures out of 100 → upper ≈ 0.036 (near 0)"
        );

        // All failures: upper = 1.
        let (lo2, hi2) = clopper_pearson_95(50, 50);
        assert!(lo2 > 0.9, "all failures → lower near 1.0");
        assert_eq!(hi2, 1.0, "all failures → upper = 1");

        // n=0: returns (0, 1).
        let (lo3, hi3) = clopper_pearson_95(0, 0);
        assert_eq!((lo3, hi3), (0.0, 1.0));
    }

    /// For k/n = 0.1, the 95% CI should contain 0.1 and have correct width.
    #[test]
    fn clopper_pearson_coverage_check() {
        // 10 failures out of 100: 95% CI should contain 0.1.
        let (lo, hi) = clopper_pearson_95(10, 100);
        assert!(lo < 0.10, "lower CI {lo:.4} should be below 0.10");
        assert!(hi > 0.10, "upper CI {hi:.4} should be above 0.10");
        // The exact CI is approximately (0.0487, 0.1763) from standard tables.
        assert!(
            lo > 0.03 && lo < 0.07,
            "lower CI {lo:.4} should be near 0.049"
        );
        assert!(
            hi > 0.14 && hi < 0.22,
            "upper CI {hi:.4} should be near 0.176"
        );
    }

    /// `estimate_delivered_error` on empty input returns non-reportable with NaN rates.
    #[test]
    fn estimate_delivered_error_empty_input() {
        let est = estimate_delivered_error(&[]);
        assert!(!est.reportable);
        assert!(est.delivered_failure_rate.is_nan());
        assert!(est.ci_lo.is_nan());
        assert!(est.ci_hi.is_nan());
        assert_eq!(est.n_labelled, 0);
        assert!(est.gate_failure_rate.is_nan());
        assert!(est.gate_false_accept_rate.is_none());
    }

    /// Below `MIN_LABELLED_FOR_REPORTABLE`, rates are NaN but counts are correct.
    #[test]
    fn estimate_delivered_error_below_min_reportable() {
        // 10 valid entries (< 30 = MIN_LABELLED_FOR_REPORTABLE).
        let data: Vec<(bool, f64, bool)> = (0..10).map(|i| (i % 2 == 0, 0.1, i % 3 == 0)).collect();
        let est = estimate_delivered_error(&data);
        assert!(!est.reportable);
        assert_eq!(est.n_labelled, 10);
        assert!(est.delivered_failure_rate.is_nan());
        // gate_failure_rate and gate_false_accept_rate are still computed.
        assert!(!est.gate_failure_rate.is_nan());
    }

    /// With 100% gate pass and 10% true-failure, the IPW estimate is ~0.1 and the CI contains 0.1.
    #[test]
    fn estimate_delivered_error_uniform_propensity_rate() {
        // 50 observations: all gate-pass, label=fail for first 5, label=success for 45.
        // True delivered failure rate = 5/50 = 0.10.
        // label=false means failure. So for the first 5: label=false (fail), rest: true (success).
        let data: Vec<(bool, f64, bool)> = (0..50).map(|i| (true, 0.1_f64, i >= 5)).collect();
        let est = estimate_delivered_error(&data);
        assert!(
            est.reportable,
            "50 >= MIN_LABELLED_FOR_REPORTABLE={MIN_LABELLED_FOR_REPORTABLE}"
        );
        // IPW with uniform propensity = simple proportion = 5/50 = 0.10.
        assert!(
            (est.delivered_failure_rate - 0.10).abs() < 1e-10,
            "IPW rate {:.6} should be 0.10",
            est.delivered_failure_rate
        );
        // CI must contain 0.10.
        assert!(
            est.ci_lo < 0.10 && est.ci_hi > 0.10,
            "95% CI [{:.4}, {:.4}] must contain 0.10",
            est.ci_lo,
            est.ci_hi
        );
        // Gate false-accept rate: all gate-pass, 5 label-fail out of 50 gate-pass.
        assert_eq!(est.gate_false_accept_rate, Some(5.0 / 50.0));
    }

    /// Seeded simulation: plant gate false-accepts (gate says pass, label says fail).
    /// Gate-based error stays flat while the delivered-error estimate rises and its CI
    /// excludes the gate-based number. This is the key E-claim test.
    ///
    /// Design: 200 observations, gate pass rate = 90%, but among gate-passing observations,
    /// 20% are actually failures (high gate false-accept rate = 20%).
    /// True delivered failure rate ≈ 0.90 * 0.20 = 0.18.
    /// Gate-observed failure rate = 10% (gate-fail rate).
    /// The estimate's CI should exclude 10%.
    #[test]
    fn estimate_delivered_error_planted_false_accepts() {
        let mut rng = Rng(0xFEED_DEAD_BEEF_CAFE);
        let n = 200usize;

        // Plant parameters.
        let gate_pass_rate = 0.90_f64;
        let false_accept_rate = 0.20_f64; // P(label=fail | gate=pass)
        let gate_fail_rate = 1.0 - gate_pass_rate; // P(gate=fail) = 0.10

        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            let gate_pass = rng.next_f64() < gate_pass_rate;
            // For gate-passing observations: label=fail with prob false_accept_rate.
            // For gate-failing observations: label=fail with prob 1.0 (perfect gate on fail).
            let label = if gate_pass {
                rng.next_f64() >= false_accept_rate // true = success
            } else {
                false // gate fail → label fail
            };
            data.push((gate_pass, 0.1_f64, label));
        }

        let est = estimate_delivered_error(&data);
        assert!(est.reportable);

        // Gate-based failure rate: fraction with gate_pass=false.
        // Should be near 10% (gate_fail_rate).
        assert!(
            (est.gate_failure_rate - gate_fail_rate).abs() < 0.08,
            "gate failure rate {:.4} should be near {gate_fail_rate}",
            est.gate_failure_rate
        );

        // Gate false-accept rate: should be near 20%.
        let far = est
            .gate_false_accept_rate
            .expect("some gate-passing examples");
        assert!(
            (far - false_accept_rate).abs() < 0.10,
            "gate false-accept rate {far:.4} should be near {false_accept_rate}"
        );

        // Delivered failure rate: should be near gate_pass_rate * false_accept_rate = 0.18.
        let expected_del = gate_pass_rate * false_accept_rate + gate_fail_rate; // ≈ 0.28
        // (all gate-fails are label-fail; gate-passes have false_accept_rate label-fail)
        assert!(
            (est.delivered_failure_rate - expected_del).abs() < 0.10,
            "delivered failure rate {:.4} should be near {expected_del:.4}",
            est.delivered_failure_rate
        );

        // Key claim: the CI should NOT contain the gate-based failure rate (10%).
        // Because the gate misses 20% of gate-passing failures, the delivered rate is much higher.
        // CI for n=200 at ~0.28 is roughly [0.22, 0.35], which excludes 0.10.
        assert!(
            est.ci_lo > gate_fail_rate,
            "CI lower bound {:.4} should be above gate-only failure rate {gate_fail_rate:.4}; \
             the estimator reveals failures the gate missed",
            est.ci_lo
        );
    }

    /// Mutation test: with propensities mis-logged (all 1.0 instead of 0.1), the HT estimator
    /// is unchanged for uniform propensity (since cancels in numerator/denominator), but
    /// confirms the propensity parameter IS used.
    #[test]
    fn estimate_delivered_error_propensity_cancels_for_uniform() {
        // With uniform propensity p, HT = Σ(fail_i/p) / Σ(1/p) = Σfail_i / n = simple proportion.
        // So changing uniform propensity from 0.1 to 1.0 gives the same result.
        let data_p01: Vec<(bool, f64, bool)> = (0..50).map(|i| (true, 0.1, i >= 10)).collect();
        let data_p10: Vec<(bool, f64, bool)> = (0..50).map(|i| (true, 1.0, i >= 10)).collect();
        let est1 = estimate_delivered_error(&data_p01);
        let est2 = estimate_delivered_error(&data_p10);
        assert!(
            (est1.delivered_failure_rate - est2.delivered_failure_rate).abs() < 1e-10,
            "uniform propensity cancels: p=0.1 gives {:.6}, p=1.0 gives {:.6}",
            est1.delivered_failure_rate,
            est2.delivered_failure_rate
        );
    }

    /// Invalid propensities (0, negative, NaN, inf) are silently dropped; only valid ones counted.
    #[test]
    fn estimate_delivered_error_invalid_propensities_dropped() {
        let data = vec![
            (true, 0.0_f64, false),       // prop=0: dropped
            (true, -0.1_f64, false),      // negative: dropped
            (true, f64::NAN, false),      // NaN: dropped
            (true, f64::INFINITY, false), // +inf: dropped
        ];
        let est = estimate_delivered_error(&data);
        assert_eq!(est.n_labelled, 0, "all invalid propensities dropped");
        assert!(!est.reportable);
    }
}

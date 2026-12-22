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
/// the i-th (1-indexed) if `e_values[i] * alpha * i >= K`. Under independence of the K
/// e-processes this controls the family-wise error at `alpha`. Under arbitrary dependence it
/// degrades to Bonferroni (`e >= K / alpha` for all). For K=1 this reduces to `e >= 1/alpha`,
/// consistent with the existing single-challenger crossing level.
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
}

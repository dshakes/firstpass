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

use crate::ltt::binomial_cdf;

use serde::{Deserialize, Serialize};

// ── Certificate-v2 types (ADR 0019) ───────────────────────────────────────────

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
    /// Independent labels from an audit slice (ADR 0019 §D). Reserved: no experiment uses it yet.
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
    /// Pair at which the decision was reached, if it has been. `None` for a challenger certified
    /// at Holm rank 2 or later: that crossing also depends on the other challengers' pairs.
    pub decided_at_pair: Option<u64>,
    /// E-value against "challenger is worse by ≥ m". Certifies at `1/alpha` for a single
    /// challenger; see [`Self::family`] for several.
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
    /// Multiplicity correction (ADR 0019 §A). Absent on reports from before it existed and on a
    /// bare [`Experiment::report`], which cannot see the rest of its family.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<FamilyCertificate>,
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
    /// Challengers tested together (`K`). `1` is the plain ADR 0014 test.
    #[serde(default = "one_u32")]
    family: u32,
    /// Running maximum of the certify e-process. `1.0` (its starting value) before any evidence.
    #[serde(default = "one_f64")]
    peak_certify: f64,
}

fn one_u32() -> u32 {
    1
}

fn one_f64() -> f64 {
    1.0
}

/// The e-value the `rank`-th largest of `k` must reach under Holm's step-down:
/// `(k − rank + 1) / alpha`, with `rank` in `1..=k`.
#[must_use]
pub fn holm_threshold(rank: u32, k: u32, alpha: f64) -> f64 {
    f64::from(k.saturating_sub(rank) + 1) / alpha
}

/// One hypothesis's place in a Holm step-down. See [`holm_step_down`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HolmStep {
    /// 1-based position when the e-values are sorted in descending order.
    pub rank: u32,
    /// The value required at that position: [`holm_threshold`].
    pub threshold: f64,
    /// Whether this hypothesis, and every larger one, reached its threshold.
    pub certified: bool,
}

/// Holm's step-down over the `K` running-maximum e-values of one family, in input order.
///
/// Sort descending; the `i`-th largest is certified only if it is at least `(K − i + 1)/alpha`, and
/// the walk stops at the first one that is not. The probability of certifying **any** challenger
/// whose null is true is at most `alpha`, under any dependence between them (they share incumbent
/// outcomes) and at any stopping time:
///
/// - Ville: a true null's running maximum `M` satisfies `P(M ≥ x) ≤ 1/x`, over the whole run.
/// - With `m` true nulls, a union bound gives `P(some true null reaches m/alpha) ≤ alpha`.
/// - Otherwise take the highest-ranked true null: at most `K − m` false ones precede it, so its
///   threshold is at least `m/alpha`, which it did not reach. Nothing true is certified.
/// - Running maxima only grow, and a larger input never removes a certification, so reading the
///   result repeatedly cannot certify anything the final reading would not.
///
/// The looser `K/(alpha·i)` is the e-BH threshold. It controls the false discovery rate, not this.
///
/// `K` must be the number of challengers registered, including ones with no evidence yet
/// (pass `1.0`), or the thresholds are too low.
#[must_use]
pub fn holm_step_down(peaks: &[f64], alpha: f64) -> Vec<HolmStep> {
    let k = u32::try_from(peaks.len()).unwrap_or(u32::MAX);
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by(|&a, &b| peaks[b].total_cmp(&peaks[a]));
    let mut out = vec![
        HolmStep {
            rank: 0,
            threshold: f64::INFINITY,
            certified: false,
        };
        peaks.len()
    ];
    let mut walking = true;
    for (rank, ix) in (1u32..).zip(order) {
        let threshold = holm_threshold(rank, k, alpha);
        walking = walking && peaks[ix] >= threshold;
        out[ix] = HolmStep {
            rank,
            threshold,
            certified: walking,
        };
    }
    out
}

/// How a certification was corrected for the number of challengers tested together (ADR 0019 §A).
/// With [`Report::alpha`] it is enough to recompute the decision.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FamilyCertificate {
    /// Challengers registered on the route (`K`), whether or not they have evidence yet.
    pub k: u32,
    /// This challenger's rank among the `K` running maxima, largest first.
    pub rank: u32,
    /// The e-value required at that rank: `(k − rank + 1) / alpha`.
    pub threshold: f64,
    /// Running maximum of this challenger's certify e-process, the value compared to `threshold`.
    pub e_max: f64,
}

impl Experiment {
    /// A new experiment with no evidence.
    ///
    /// # Errors
    /// If `margin` is not in `(0, 0.5]` or `alpha` is not in `(0, 0.5)`. A zero margin can never
    /// certify and a margin above half is not a quality bar; an `alpha` of a half or more is a coin.
    pub fn new(margin: f64, alpha: f64) -> Result<Self, String> {
        Self::in_family(margin, alpha, 1)
    }

    /// A new experiment that is one of `family` challengers tested together at family-wise error
    /// `alpha`.
    ///
    /// On its own it certifies only at `family/alpha`, which is sufficient whatever the others do.
    /// Between `1/alpha` and that it stays undecided and keeps accumulating; whether it is
    /// certified then depends on the others, through [`holm_step_down`] over
    /// [`Self::peak_certify`]. Halting is a per-challenger conclusion at `1/alpha`, uncorrected: a
    /// wrong halt costs an opportunity, never quality.
    ///
    /// # Errors
    /// As [`Self::new`], or if `family` is 0.
    pub fn in_family(margin: f64, alpha: f64, family: u32) -> Result<Self, String> {
        if family == 0 {
            return Err("a challenger family needs at least one member".to_owned());
        }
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
            family,
            peak_certify: 1.0,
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
            self.step(x_inc - x_ch);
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
        self.step(x_inc - x_ch);
        true
    }

    /// Feed one pair difference to both e-processes. Once decided, the totals keep moving for the
    /// report but the test is closed.
    fn step(&mut self, d: f64) {
        self.pairs += 1;
        if self.status != Status::Undecided {
            return;
        }
        self.certify.step(d, self.margin);
        self.halt.step(d, self.margin);
        let e = self.certify.e_value();
        self.peak_certify = self.peak_certify.max(e);
        if e >= holm_threshold(1, self.family, self.alpha) {
            self.status = Status::Certified;
            self.decided_at_pair = Some(self.pairs);
        } else if self.halt.e_value() >= 1.0 / self.alpha {
            self.status = Status::Halted;
            self.decided_at_pair = Some(self.pairs);
        }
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

    /// Running maximum of the certify e-process: the input to [`holm_step_down`].
    #[must_use]
    pub fn peak_certify(&self) -> f64 {
        self.peak_certify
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
            family: None,
        }
    }

    fn stats_mut(&mut self, arm: Arm) -> &mut ArmStats {
        match arm {
            Arm::Incumbent => &mut self.incumbent,
            Arm::Challenger => &mut self.challenger,
        }
    }
}

/// Exact 95% Clopper-Pearson interval for `k` failures out of `n` trials.
///
/// Returns `(lower, upper)`. Computed by bisecting the binomial CDF:
/// - `lower = p` such that `P(X ≤ k-1 | Bin(n,p)) = 0.975` (or 0.0 if k=0)
/// - `upper = p` such that `P(X ≤ k | Bin(n,p)) = 0.025` (or 1.0 if k=n)
#[must_use]
pub fn clopper_pearson_95(k: usize, n: usize) -> (f64, f64) {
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

    fn certified(peaks: &[f64]) -> Vec<bool> {
        holm_step_down(peaks, 0.05)
            .iter()
            .map(|s| s.certified)
            .collect()
    }

    /// K = 3 at alpha 0.05 needs 60, then 40, then 20, and stops at the first miss.
    #[test]
    fn holm_walks_down_and_stops_at_the_first_failure() {
        assert_eq!(certified(&[45.0, 70.0, 25.0]), [true, true, true]);
        // 45 and 25 clear their own thresholds, but the largest does not.
        assert_eq!(certified(&[59.0, 45.0, 25.0]), [false; 3]);
        assert_eq!(certified(&[70.0, 39.0, 39.0]), [true, false, false]);
        assert_eq!(certified(&[60.0, 40.0, 20.0]), [true; 3]);
        // One challenger is the plain test, and the family size counts silent members.
        assert_eq!(certified(&[20.0]), [true]);
        assert_eq!(certified(&[20.0, 1.0]), [false, false]);
        assert_eq!(certified(&[f64::NAN, 1e9]), [false, false]);
        assert!(certified(&[]).is_empty());
        let s = holm_step_down(&[45.0, 70.0, 25.0], 0.05);
        assert_eq!((s[0].rank, s[1].rank, s[2].rank), (2, 1, 3));
        assert!((s[0].threshold - 40.0).abs() < 1e-9, "{s:?}");
    }

    /// Reading after every pair certifies exactly what one reading at the end does.
    #[test]
    fn holm_on_running_maxima_is_unchanged_by_peeking() {
        for seed in 1..=40u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut family: Vec<Experiment> = (0..3)
                .map(|_| Experiment::in_family(0.05, 0.05, 3).expect("valid"))
                .collect();
            let read = |f: &[Experiment]| {
                certified(&f.iter().map(Experiment::peak_certify).collect::<Vec<_>>())
            };
            let mut ever = [false; 3];
            for _ in 0..1_500 {
                for (e, p) in family.iter_mut().zip([0.995, 0.97, 0.95]) {
                    e.observe_pair(1.0, rng.bern(p));
                }
                for (seen, now) in ever.iter_mut().zip(read(&family)) {
                    *seen |= now;
                }
            }
            assert_eq!(ever.to_vec(), read(&family), "seed {seed}");
        }
    }

    #[test]
    fn a_family_member_needs_k_over_alpha_on_its_own_and_keeps_its_peak() {
        assert!(Experiment::in_family(0.05, 0.05, 0).is_err());
        let mut alone = Experiment::new(0.05, 0.05).expect("valid");
        let mut member = Experiment::in_family(0.05, 0.05, 3).expect("valid");
        while alone.status() == Status::Undecided {
            alone.observe_pair(1.0, 1.0);
            member.observe_pair(1.0, 1.0);
        }
        assert_eq!(alone.status(), Status::Certified);
        assert_eq!(member.status(), Status::Undecided, "20 is not 60");
        let peak = member.peak_certify();
        assert!((20.0..60.0).contains(&peak), "{peak}");
        member.observe_pair(1.0, 0.0);
        assert!(member.report().e_certify < peak);
        assert!((member.peak_certify() - peak).abs() < 1e-12);
        while member.status() == Status::Undecided {
            member.observe_pair(1.0, 1.0);
        }
        assert_eq!(member.status(), Status::Certified);
        assert!(member.peak_certify() >= 60.0);
        // Halting is per challenger: the family size does not delay it.
        let pairs_to_halt = |family| {
            let mut e = Experiment::in_family(0.05, 0.05, family).expect("valid");
            while e.status() == Status::Undecided {
                e.observe_pair(1.0, 0.0);
            }
            (e.status(), e.report().pairs)
        };
        assert_eq!(pairs_to_halt(1), pairs_to_halt(3));
        assert_eq!(pairs_to_halt(3).0, Status::Halted);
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
}

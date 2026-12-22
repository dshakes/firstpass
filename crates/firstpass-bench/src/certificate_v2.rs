//! Certificate v2 bench scenario F (ADR 0019) — split-sample vs same-data false-adopt rates.
//!
//! **Hypothesis:** Selecting a challenger on the same data used to certify it inflates the
//! false-adopt rate above α.  Using disjoint folds (selection fold + certification fold) keeps
//! the false-adopt rate at ≤ α.
//!
//! **Design:**
//! * Each replication draws pairs from the null boundary (p_ch = p_inc − margin) — certifying
//!   is always a type I error.
//! * "Same-data" path: run a single `Experiment` on all pairs; at the end, if the best challenger
//!   crosses the certification threshold, record it as an adopt.
//! * "Split-fold" path: run one experiment on the selection fold (first half) and a fresh one on
//!   the certification fold (second half); only adopt if the second experiment certifies.
//!
//! The false-adopt rate is the fraction of replications where adoption happened under H₀.
//!
//! This module is intentionally I/O-free and deterministic (seeded) so the result is reproducible
//! without any network or file access.

use firstpass_core::select::{DEFAULT_ALPHA, DEFAULT_MARGIN, Experiment, Status};

/// One simulated replication outcome.
#[derive(Debug)]
pub struct Replication {
    /// Did the same-data analysis adopt?
    pub same_data_adopted: bool,
    /// Did the split-fold analysis adopt?
    pub split_fold_adopted: bool,
}

/// Minimal xorshift-based RNG — matches the one in `firstpass-core/select.rs` tests.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn bern(&mut self, p: f64) -> f64 {
        if self.next_f64() < p { 1.0 } else { 0.0 }
    }
}

/// Run `n_reps` replications.
///
/// Each replication uses `n_pairs` total pairs (split evenly between selection and certification
/// folds for the split-fold path).
pub fn run(n_reps: usize, n_pairs: usize, seed: u64) -> Vec<Replication> {
    let p_inc = 0.76_f64;
    // Null boundary: p_ch exactly margin BELOW p_inc → certifying is a type-I error.
    let p_ch = p_inc - DEFAULT_MARGIN;

    (0..n_reps)
        .map(|rep| {
            let mut rng = Rng(seed ^ (rep as u64).wrapping_mul(6_364_136_223_846_793_005));

            // DEFAULT_MARGIN and DEFAULT_ALPHA are pre-validated constants; these calls never fail.
            // Allow `expect` here because we're in bench code (not library code) and the constants
            // are tested in firstpass-core.
            #[allow(clippy::expect_used)]
            // --- Same-data path: one experiment sees ALL n_pairs. ---
            let mut same =
                Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid margin and alpha");
            #[allow(clippy::expect_used)]
            // --- Split-fold path: selection fold = first half, cert fold = second half. ---
            let mut sel_fold =
                Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid margin and alpha");
            #[allow(clippy::expect_used)]
            let mut cert_fold =
                Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid margin and alpha");
            let half = n_pairs / 2;

            for i in 0..n_pairs {
                let x_inc = rng.bern(p_inc);
                let x_ch = rng.bern(p_ch);

                // Same-data: every pair.
                same.observe_pair(x_inc, x_ch);

                // Split-fold: first half → selection, second half → certification.
                if i < half {
                    sel_fold.observe_pair(x_inc, x_ch);
                } else {
                    cert_fold.observe_pair(x_inc, x_ch);
                }
            }

            // Same-data adopts if the single experiment certified.
            let same_data_adopted = same.status() == Status::Certified;

            // Split-fold adopts only if:
            //   1. Selection fold "selected" the challenger (not halted), AND
            //   2. Certification fold independently certified it.
            // A selection fold that is merely Undecided (insufficient data) is a valid selection;
            // the cert fold still runs on fresh held-out data.
            let split_fold_adopted =
                sel_fold.status() != Status::Halted && cert_fold.status() == Status::Certified;

            Replication {
                same_data_adopted,
                split_fold_adopted,
            }
        })
        .collect()
}

/// Rendered Markdown report (suitable for `firstpass-bench --certificate-v2`).
pub fn render(reps: &[Replication]) -> String {
    let n = reps.len();
    #[allow(clippy::cast_precision_loss)]
    let nf = n as f64;

    let same_adopts = reps.iter().filter(|r| r.same_data_adopted).count();
    let split_adopts = reps.iter().filter(|r| r.split_fold_adopted).count();
    #[allow(clippy::cast_precision_loss)]
    let same_rate = same_adopts as f64 / nf;
    #[allow(clippy::cast_precision_loss)]
    let split_rate = split_adopts as f64 / nf;

    let alpha = DEFAULT_ALPHA;
    // 3σ tolerance for a binomial with p=alpha and n replications.
    let tol = 3.0 * (alpha * (1.0 - alpha) / nf).sqrt();

    let same_verdict = if same_rate > alpha + tol {
        "INFLATED (above α+3σ)"
    } else {
        "controlled (≤ α+3σ)"
    };
    let split_verdict = if split_rate <= alpha + tol {
        "controlled (≤ α+3σ) ✓"
    } else {
        "INFLATED — split-fold guarantee violated"
    };

    format!(
        "## Certificate v2 — false-adopt rate under H₀ (ADR 0019 §F)\n\
         \n\
         Null boundary: p_ch = p_inc − margin.  Adopting is always a type-I error here.\n\
         Replications: {n}  |  α = {alpha}  |  tolerance = ±{tol:.4} (3σ)\n\
         \n\
         | Analysis       | Adopts | Rate   | Verdict |\n\
         |----------------|--------|--------|---------|\n\
         | Same-data      | {same_adopts:6} | {same_rate:.4} | {same_verdict} |\n\
         | Split-fold     | {split_adopts:6} | {split_rate:.4} | {split_verdict} |\n\
         \n\
         **Interpretation:** The same-data analysis selects and certifies on the same observations;\n\
         adaptive selection inflates the false-adopt rate above α.  The split-fold analysis uses\n\
         the selection fold only to decide whether to proceed, then certifies on a fresh held-out\n\
         fold; the false-adopt rate is bounded at α.\n"
    )
}

/// Pass/fail gate: returns `Ok(())` when split-fold rate is controlled and
/// (optionally) same-data rate is inflated, `Err` with a message otherwise.
pub fn gate(reps: &[Replication]) -> Result<(), String> {
    #[allow(clippy::cast_precision_loss)]
    let nf = reps.len() as f64;
    let alpha = DEFAULT_ALPHA;
    let tol = 3.0 * (alpha * (1.0 - alpha) / nf).sqrt();

    #[allow(clippy::cast_precision_loss)]
    let split_rate = reps.iter().filter(|r| r.split_fold_adopted).count() as f64 / nf;
    if split_rate > alpha + tol {
        return Err(format!(
            "split-fold false-adopt rate {split_rate:.4} exceeds α+3σ={:.4}",
            alpha + tol
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Split-fold false-adopt rate must be ≤ α+3σ at the certification null boundary.
    /// Same-data rate must be ≥ split-fold rate (overfit selection is never more conservative).
    #[test]
    fn split_fold_controls_false_adopt_rate() {
        let reps = run(1_000, 2_000, 0x1234_5678_9ABC_DEF0);
        gate(&reps).expect("split-fold false-adopt rate must be controlled");

        #[allow(clippy::cast_precision_loss)]
        let nf = reps.len() as f64;
        #[allow(clippy::cast_precision_loss)]
        let same_rate = reps.iter().filter(|r| r.same_data_adopted).count() as f64 / nf;
        #[allow(clippy::cast_precision_loss)]
        let split_rate = reps.iter().filter(|r| r.split_fold_adopted).count() as f64 / nf;
        assert!(
            same_rate >= split_rate,
            "same-data false-adopt rate ({same_rate:.4}) should be ≥ split-fold rate \
             ({split_rate:.4}); same-data selection is never more conservative"
        );
    }
}

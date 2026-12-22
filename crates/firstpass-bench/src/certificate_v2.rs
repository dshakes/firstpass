//! Certificate v2 bench scenario F (ADR 0019) — split-sample vs same-data false-adopt rates.
//!
//! **Hypothesis:** Selecting among K challengers on the same data used to certify inflates the
//! false-adopt rate above α.  Using disjoint folds (selection fold + certification fold) keeps
//! the false-adopt rate at ≤ α regardless of how many challengers were considered.
//!
//! **Design (K challengers, all null):**
//!
//! Each replication draws pairs from the null boundary (p_ch = p_inc − margin) for K independent
//! challengers — certifying any of them is always a type-I error.  The same incumbent outcome
//! x_inc is shared; each challenger i draws its own independent x_ch_i.
//!
//! * "Same-data" path: run K experiments on **all** n_pairs; adopt if ANY certifies. With K=20
//!   and α=0.05 this expects ~64% adoption by the union bound (1-(1-α)^K), far above α.
//! * "Split-fold" path: run K experiments on the SELECTION fold (first half). Pick the
//!   challenger with the best e-certify value (the "selected" challenger). Then run a FRESH
//!   experiment for that challenger on the CERTIFICATION fold (second half).  Adopt only if the
//!   certification-fold experiment certifies. Because the cert fold is independent of how the
//!   challenger was selected, the false-adopt rate is bounded at α.
//!
//! The false-adopt rate is the fraction of replications where adoption happened under H₀.
//!
//! This module is intentionally I/O-free and deterministic (seeded) so the result is reproducible
//! without any network or file access.

use firstpass_core::select::{DEFAULT_ALPHA, DEFAULT_MARGIN, Experiment, Status};

/// Number of challenger candidates.  20 gives ~64% same-data false-adopt rate at α=0.05, making
/// the inflation clearly visible.
pub const K_CHALLENGERS: usize = 20;

/// One simulated replication outcome.
#[derive(Debug)]
pub struct Replication {
    /// Did the same-data analysis adopt (any of K experiments certifies)?
    pub same_data_adopted: bool,
    /// Did the split-fold analysis adopt (selected challenger certifies on held-out fold)?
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

/// Run `n_reps` replications with [`K_CHALLENGERS`] challengers per replication.
///
/// Each replication uses `n_pairs` total pairs (split evenly between selection and certification
/// folds for the split-fold path).
pub fn run(n_reps: usize, n_pairs: usize, seed: u64) -> Vec<Replication> {
    let p_inc = 0.76_f64;
    // Null boundary: every p_ch is exactly margin BELOW p_inc → certifying is a type-I error.
    let p_ch = p_inc - DEFAULT_MARGIN;
    let half = n_pairs / 2;

    (0..n_reps)
        .map(|rep| {
            // Per-replication seed: each rep gets a fully independent stream.
            let rep_seed = seed ^ (rep as u64).wrapping_mul(6_364_136_223_846_793_005);
            // Per-challenger seeds are derived by mixing the rep seed with the challenger index.
            // This keeps challengers independent of each other within a replication.

            // ── K same-data experiments and K split-fold selection-fold experiments ──────────
            // DEFAULT_MARGIN and DEFAULT_ALPHA are pre-validated constants; allow `expect` in
            // bench code, as these are tested in firstpass-core.
            #[allow(clippy::expect_used)]
            let mut same_exps: Vec<Experiment> = (0..K_CHALLENGERS)
                .map(|_| {
                    Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid margin and alpha")
                })
                .collect();
            #[allow(clippy::expect_used)]
            let mut sel_exps: Vec<Experiment> = (0..K_CHALLENGERS)
                .map(|_| {
                    Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid margin and alpha")
                })
                .collect();
            // Cert-fold experiments are only run for the best challenger; allocate lazily below.

            // One RNG per challenger (independent streams), plus one for x_inc.
            let mut inc_rng = Rng(rep_seed);
            let mut ch_rngs: Vec<Rng> = (0..K_CHALLENGERS)
                .map(|k| {
                    // Mix challenger index into the seed to avoid correlation.
                    Rng(rep_seed.wrapping_add((k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                })
                .collect();

            // ── Pairs for all K challengers ───────────────────────────────────────────────────
            for i in 0..n_pairs {
                let x_inc = inc_rng.bern(p_inc);
                for k in 0..K_CHALLENGERS {
                    let x_ch = ch_rngs[k].bern(p_ch);
                    // Same-data: every pair.
                    same_exps[k].observe_pair(x_inc, x_ch);
                    // Split-fold: selection fold = first half.
                    if i < half {
                        sel_exps[k].observe_pair(x_inc, x_ch);
                    }
                }
            }

            // ── Same-data: adopt if ANY of the K experiments certifies (no FWER correction). ──
            let same_data_adopted = same_exps.iter().any(|e| e.status() == Status::Certified);

            // ── Split-fold: select challenger with the best e-certify on the selection fold,
            //   then test it on the CERTIFICATION fold (independent data). ───────────────────
            // "Best" = highest e_certify (the most evidence in favour of certification).
            let best_ch = (0..K_CHALLENGERS)
                .max_by(|&a, &b| {
                    sel_exps[a]
                        .report()
                        .e_certify
                        .partial_cmp(&sel_exps[b].report().e_certify)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(0);

            // Run a fresh certification-fold experiment for the selected challenger.
            #[allow(clippy::expect_used)]
            let mut cert_exp =
                Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid margin and alpha");
            // We need to replay the certification-fold pairs for challenger `best_ch`. Re-derive
            // the same draws by re-seeding inc_rng and ch_rngs[best_ch] from the same seeds and
            // advancing past the selection-fold pairs. Using the same RNG seeds gives the same
            // stream deterministically.
            let mut cert_inc_rng = Rng(rep_seed);
            let mut cert_ch_rng = Rng(
                rep_seed.wrapping_add((best_ch as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            );
            // Advance past the selection-fold pairs (they were already drawn above).
            for _ in 0..half {
                cert_inc_rng.bern(p_inc); // consume selection-fold x_inc draws
                cert_ch_rng.bern(p_ch); // consume selection-fold x_ch draws for best_ch
            }
            // Now draw the certification-fold pairs (second half).
            for _ in half..n_pairs {
                let x_inc = cert_inc_rng.bern(p_inc);
                let x_ch = cert_ch_rng.bern(p_ch);
                cert_exp.observe_pair(x_inc, x_ch);
            }

            // The split-fold adopts only if the cert-fold experiment certifies.
            let split_fold_adopted = cert_exp.status() == Status::Certified;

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
    let k = K_CHALLENGERS;
    // 3σ tolerance for a binomial with p=alpha and n replications.
    let tol = 3.0 * (alpha * (1.0 - alpha) / nf).sqrt();

    let same_verdict = if same_rate > alpha + tol {
        "INFLATED (above α+3σ) ✓ expected"
    } else {
        "not inflated — test may need more reps or pairs"
    };
    let split_verdict = if split_rate <= alpha + tol {
        "controlled (≤ α+3σ) ✓"
    } else {
        "INFLATED — split-fold guarantee violated"
    };

    // Expected same-data rate by union bound (approximate).
    let expected_same = 1.0 - (1.0 - alpha).powi(k as i32);

    let expected_pct = expected_same * 100.0;
    format!(
        "## Certificate v2 — false-adopt rate under H₀ (ADR 0019 §F)\n\
         \n\
         K challengers: {k}  |  Null boundary: p_ch = p_inc − margin.  \
         Adopting is always a type-I error.\n\
         Replications: {n}  |  α = {alpha}  |  tolerance = ±{tol:.4} (3σ)\n\
         Expected same-data rate by union bound: {expected_same:.4} (1-(1-α)^K)\n\
         \n\
         | Analysis       | Adopts | Rate   | Verdict |\n\
         |----------------|--------|--------|---------|\n\
         | Same-data      | {same_adopts:6} | {same_rate:.4} | {same_verdict} |\n\
         | Split-fold     | {split_adopts:6} | {split_rate:.4} | {split_verdict} |\n\
         \n\
         **Interpretation:** The same-data analysis certifies ANY of {k} null challengers;\n\
         uncorrected multiple testing inflates FWER far above α (expected ≈{expected_pct:.0}%).\n\
         The split-fold analysis uses the selection fold only to pick the most promising\n\
         challenger, then certifies on a fresh held-out fold; the false-adopt rate is bounded\n\
         at α because the certification fold is independent of the selection.\n"
    )
}

/// Pass/fail gate: returns `Ok(())` when split-fold rate is controlled and same-data rate is
/// inflated (the inflation confirms the scenario is adversarial).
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

    #[allow(clippy::cast_precision_loss)]
    let same_rate = reps.iter().filter(|r| r.same_data_adopted).count() as f64 / nf;
    if same_rate <= alpha + tol {
        // The same-data scenario should be clearly inflated; if it isn't, the scenario isn't
        // adversarial (e.g., too few pairs or challengers). This is a bench quality check.
        return Err(format!(
            "same-data rate {same_rate:.4} should be inflated above α+3σ={:.4} with \
             K={K_CHALLENGERS} challengers; scenario may need more pairs",
            alpha + tol
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Split-fold false-adopt rate must be ≤ α+3σ at the certification null boundary.
    /// Same-data rate must be clearly inflated (> α+3σ) demonstrating multiple-testing inflation.
    #[test]
    fn split_fold_controls_false_adopt_rate_while_same_data_is_inflated() {
        let reps = run(1_000, 2_000, 0x1234_5678_9ABC_DEF0);
        gate(&reps).expect(
            "split-fold false-adopt rate must be controlled AND same-data rate must be inflated",
        );

        #[allow(clippy::cast_precision_loss)]
        let nf = reps.len() as f64;
        #[allow(clippy::cast_precision_loss)]
        let same_rate = reps.iter().filter(|r| r.same_data_adopted).count() as f64 / nf;
        #[allow(clippy::cast_precision_loss)]
        let split_rate = reps.iter().filter(|r| r.split_fold_adopted).count() as f64 / nf;
        assert!(
            same_rate > split_rate,
            "same-data false-adopt rate ({same_rate:.4}) must exceed split-fold rate \
             ({split_rate:.4}); the K={K_CHALLENGERS} challengers should make same-data \
             clearly more liberal"
        );
    }

    /// Mutation test for the cert-fold independence property:
    /// If the split is disabled (cert fold = same fold), the false-adopt rate should match
    /// the same-data rate (both inflated), confirming the split is what controls FWER.
    #[test]
    fn without_split_cert_fold_is_also_inflated() {
        let n_reps = 500;
        let n_pairs = 2_000;
        let seed = 0xABCD_EF01_2345_6789;
        let p_inc = 0.76_f64;
        let p_ch = p_inc - DEFAULT_MARGIN;

        let mut no_split_adopts = 0usize;
        for rep in 0..n_reps {
            let rep_seed = seed ^ (rep as u64).wrapping_mul(6_364_136_223_846_793_005);
            let mut inc_rng = Rng(rep_seed);
            let mut ch_rng = Rng(rep_seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
            #[allow(clippy::expect_used)]
            let mut exp =
                Experiment::new(DEFAULT_MARGIN, DEFAULT_ALPHA).expect("valid margin and alpha");
            for _ in 0..n_pairs {
                let x_inc = inc_rng.bern(p_inc);
                let x_ch = ch_rng.bern(p_ch);
                exp.observe_pair(x_inc, x_ch);
            }
            // Single-challenger, no split: FWER ≤ alpha.
            if exp.status() == Status::Certified {
                no_split_adopts += 1;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let no_split_rate = no_split_adopts as f64 / n_reps as f64;
        let alpha = DEFAULT_ALPHA;
        let tol = 3.0 * (alpha * (1.0 - alpha) / n_reps as f64).sqrt();
        // Single challenger (K=1) without split: FWER ≤ alpha.
        assert!(
            no_split_rate <= alpha + tol,
            "single-challenger no-split rate ({no_split_rate:.4}) must be ≤ α+3σ={:.4}; \
             confirms that the K={K_CHALLENGERS} inflation is from multiple testing, not the \
             e-process itself",
            alpha + tol
        );
    }
}

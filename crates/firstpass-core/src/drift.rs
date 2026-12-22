//! Gate pass-rate drift detection, from verdicts already on the receipts (no model calls).
//!
//! Freeze the first [`DRIFT_REFERENCE`] pass/fail outcomes as the reference, then compare each
//! following non-overlapping window of [`DRIFT_WINDOW`] outcomes against it with a two-sided
//! Fisher exact test. Window `k = 1, 2, …` is tested at level `alpha / (k (k + 1))`.
//!
//! **Guarantee.** If a key's outcomes are independent Bernoulli draws with one unchanging pass
//! probability (whatever it is), the probability that the alarm *ever* fires, over unlimited
//! observations, is at most `alpha`. Each test is valid at its level in finite samples (no normal
//! approximation), and the levels sum to `alpha`, so the union bound covers every window even
//! though all of them share the reference. Correlated outcomes (retries, one long session) are
//! outside the guarantee.
//!
//! **What it cannot tell you.** A rejection says the pass rate changed, not why: a provider
//! changing a model and a change in the workload mix look the same here.
//!
//! The cost of looking forever is power: the per-window level shrinks as `1/k²`, so a shift that
//! appears late needs to be somewhat larger (the threshold grows with `ln k`). The alarm latches.

/// Outcomes frozen as the reference. Nothing can fire before this plus one window.
pub const DRIFT_REFERENCE: u32 = 200;
/// Outcomes per compared window.
pub const DRIFT_WINDOW: u32 = 100;
/// Lifetime false-alarm probability per key.
pub const DRIFT_ALPHA: f64 = 0.01;

/// The state for one key: five counters, whatever the traffic.
#[derive(Debug, Clone)]
pub struct DriftDetector {
    reference_size: u32,
    window_size: u32,
    alpha: f64,
    reference_seen: u32,
    reference_pass: u32,
    window_seen: u32,
    window_pass: u32,
    windows: u32,
    alarmed: bool,
}

/// What a completed window showed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftWindow {
    /// Pass rate of the frozen reference.
    pub reference_rate: f64,
    /// Pass rate of the window just completed.
    pub recent_rate: f64,
    /// `true` only on the window where the alarm first fires.
    pub started: bool,
}

impl Default for DriftDetector {
    fn default() -> Self {
        Self::new(DRIFT_REFERENCE, DRIFT_WINDOW, DRIFT_ALPHA)
    }
}

impl DriftDetector {
    /// A detector with explicit sizes (each at least 1) and lifetime level `alpha`.
    #[must_use]
    pub fn new(reference_size: u32, window_size: u32, alpha: f64) -> Self {
        Self {
            reference_size: reference_size.max(1),
            window_size: window_size.max(1),
            alpha,
            reference_seen: 0,
            reference_pass: 0,
            window_seen: 0,
            window_pass: 0,
            windows: 0,
            alarmed: false,
        }
    }

    /// Whether the alarm has fired (latched).
    #[must_use]
    pub const fn alarmed(&self) -> bool {
        self.alarmed
    }

    /// Feed one outcome. `Some` when it completes a window.
    pub fn observe(&mut self, passed: bool) -> Option<DriftWindow> {
        if self.reference_seen < self.reference_size {
            self.reference_seen += 1;
            self.reference_pass += u32::from(passed);
            return None;
        }
        self.window_seen += 1;
        self.window_pass += u32::from(passed);
        if self.window_seen < self.window_size {
            return None;
        }
        self.windows = self.windows.saturating_add(1);
        let k = f64::from(self.windows);
        let p = fisher_two_sided(
            self.reference_pass,
            self.reference_size,
            self.window_pass,
            self.window_size,
        );
        let started = !self.alarmed && p <= self.alpha / (k * (k + 1.0));
        self.alarmed |= started;
        let window = DriftWindow {
            reference_rate: f64::from(self.reference_pass) / f64::from(self.reference_size),
            recent_rate: f64::from(self.window_pass) / f64::from(self.window_size),
            started,
        };
        self.window_seen = 0;
        self.window_pass = 0;
        Some(window)
    }
}

/// `ln C(n, k)`, `k <= n`.
fn ln_choose(n: u32, k: u32) -> f64 {
    (1..=k.min(n - k))
        .map(|i| (f64::from(n - i + 1) / f64::from(i)).ln())
        .sum()
}

/// Two-sided Fisher exact p-value (twice the smaller tail, capped at 1) for `a` successes of `m`
/// against `b` of `w`. Conditional on the total, `b` is hypergeometric when both share one rate.
fn fisher_two_sided(a: u32, m: u32, b: u32, w: u32) -> f64 {
    let (total, n) = (a + b, m + w);
    let (lo, hi) = (total.saturating_sub(m), total.min(w));
    // ln P(X = lo), then the ratio of successive terms.
    let mut ln_p = ln_choose(total, lo) + ln_choose(n - total, w - lo) - ln_choose(n, w);
    let (mut lower, mut upper) = (0.0, 0.0);
    for x in lo..=hi {
        let p = ln_p.exp();
        if x <= b {
            lower += p;
        }
        if x >= b {
            upper += p;
        }
        if x < hi {
            let up = f64::from(total - x) * f64::from(w - x);
            let down = f64::from(x + 1) * f64::from(m + x + 1 - total);
            ln_p += (up / down).ln();
        }
    }
    (2.0 * f64::min(lower, upper)).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Seeded 64-bit LCG, so the simulation is reproducible anywhere.
    struct Lcg(u64);
    impl Lcg {
        fn bernoulli(&mut self, p: f64) -> bool {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64 / (1_u64 << 53) as f64) < p
        }
    }

    #[test]
    fn fisher_matches_hand_computed_values() {
        // 2x2 table [[3,1],[1,3]] (the tea-tasting table): upper tail 17/70.
        assert!((fisher_two_sided(1, 4, 3, 4) - 34.0 / 70.0).abs() < 1e-12);
        assert!((fisher_two_sided(4, 4, 4, 4) - 1.0).abs() < 1e-12);
        assert!((fisher_two_sided(0, 4, 4, 4) - 2.0 / 70.0).abs() < 1e-12);
    }

    #[test]
    fn stationary_streams_rarely_alarm_across_many_looks() {
        const SEEDS: u32 = 1000;
        const ALPHA: f64 = 0.05;
        let mut alarms = 0;
        for seed in 0..SEEDS {
            let mut rng = Lcg(u64::from(seed) * 7919 + 1);
            let mut d = DriftDetector::new(200, 100, ALPHA);
            let p = [0.5, 0.8, 0.95][seed as usize % 3];
            for _ in 0..200 + 50 * 100 {
                d.observe(rng.bernoulli(p));
            }
            alarms += u32::from(d.alarmed());
        }
        let rate = f64::from(alarms) / f64::from(SEEDS);
        let limit = ALPHA + 3.0 * (ALPHA * (1.0 - ALPHA) / f64::from(SEEDS)).sqrt();
        println!("false alarms: {alarms}/{SEEDS} = {rate} (limit {limit:.4})");
        assert!(rate <= limit, "{rate} > {limit}");
    }

    #[test]
    fn a_planted_drop_is_detected_within_300_observations() {
        const SEEDS: u32 = 500;
        let (mut early, mut found, mut delays) = (0, 0, 0_u32);
        for seed in 0..SEEDS {
            let mut rng = Lcg(u64::from(seed) * 104_729 + 3);
            let mut d = DriftDetector::default();
            for _ in 0..1000 {
                d.observe(rng.bernoulli(0.90));
            }
            early += u32::from(d.alarmed());
            if let Some(i) = (1..=300).find(|_| {
                d.observe(rng.bernoulli(0.65));
                d.alarmed()
            }) {
                found += 1;
                delays += i;
            }
        }
        println!(
            "drop 0.90->0.65: detected {found}/{SEEDS}, mean delay {}, early alarms {early}",
            delays / found.max(1)
        );
        assert!(found * 100 >= SEEDS * 95, "{found}/{SEEDS}");
    }

    #[test]
    fn nothing_fires_below_the_minimum_sample_and_it_latches() {
        let mut d = DriftDetector::default();
        for i in 0..DRIFT_REFERENCE + DRIFT_WINDOW - 1 {
            assert!(d.observe(i < DRIFT_REFERENCE).is_none());
            assert!(!d.alarmed());
        }
        let w = d.observe(false).expect("first window completes");
        assert!(w.started && d.alarmed());
        assert_eq!((w.reference_rate, w.recent_rate), (1.0, 0.0));
        let again = (0..DRIFT_WINDOW).find_map(|_| d.observe(true)).unwrap();
        assert!(!again.started && d.alarmed(), "reported once, stays on");
    }
}

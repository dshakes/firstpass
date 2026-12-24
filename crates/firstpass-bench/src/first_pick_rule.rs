//! First-pick: which rung a request should start on, learned from what earlier requests of the same
//! traffic class cost.
//!
//! The pick only decides where the ladder starts. The gate still judges every answer, so a wrong pick
//! costs money or time and nothing else. A class with too little history starts at rung 0.
//!
//! The estimate is the mean **total** cost of a request that starts at rung `s`, gates included, and
//! not `price × P(pass)`: requests that climb are longer and dearer than the rest, so multiplying
//! averages understates what climbing costs.
//!
//! **Not used by the proxy.** It missed its pre-registered criterion
//! (`docs/benchmarks/first-pick-replay.md`, ADR 0023), so it lives with the study that tests it.

use std::collections::HashMap;
use std::hash::Hash;

/// Requests a class needs before anything but rung 0 is considered.
pub const MIN_REQUESTS: f64 = 50.0;
/// Requests started at a rung before their own mean replaces the estimate made from climbs.
pub const MIN_DIRECT: f64 = 20.0;
/// Recent rung-0 starts, and climbs past it, an estimate needs.
pub const MIN_CLIMBS: f64 = 10.0;
/// How much cheaper than rung 0 a higher start must look.
pub const MARGIN: f64 = 0.05;
/// Share of requests that start at rung 0 although the pick is higher.
pub const EXPLORE: f64 = 0.05;
/// Fade per request: about the last `1 / (1 - FADE)` requests count.
pub const FADE: f64 = 0.998;

/// Why a request starts where it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// Not enough history for this class: rung 0.
    Cold,
    /// History says rung 0 is the cheapest start, or not clearly dearer than another.
    Cheapest,
    /// History says a higher start costs less.
    Learned,
    /// A higher start looks cheaper, but this request keeps the rung-0 estimate current.
    Explore,
}

/// Where to start, and the estimates behind it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pick {
    /// Ladder index to start at.
    pub rung: usize,
    /// Why.
    pub reason: Reason,
    /// Expected cost of starting at rung 0 and at the best start found, in USD. `None` when cold.
    pub expected_usd: Option<(f64, f64)>,
    /// Probability that this rule starts this request at `rung`.
    pub propensity: f64,
}

/// Costs of the rung-0 starts that climbed to one rung.
#[derive(Debug, Default, Clone, Copy)]
struct Climbs {
    n: f64,
    /// What those requests paid at rung 0.
    rung0: f64,
    /// What they paid from this rung up.
    tail: f64,
}

#[derive(Debug, Default, Clone)]
struct Class {
    /// Per start rung: requests and their total cost.
    starts: Vec<(f64, f64)>,
    /// Rung-0 cost of every rung-0 start.
    rung0: f64,
    /// Per rung reached from a rung-0 start.
    climbs: Vec<Climbs>,
}

impl Class {
    fn fade(&mut self) {
        self.rung0 *= FADE;
        for (n, usd) in &mut self.starts {
            *n *= FADE;
            *usd *= FADE;
        }
        for c in &mut self.climbs {
            c.n *= FADE;
            c.rung0 *= FADE;
            c.tail *= FADE;
        }
    }

    fn direct(&self, start: usize, min: f64) -> Option<f64> {
        self.starts
            .get(start)
            .filter(|(n, _)| *n >= min)
            .map(|(n, usd)| usd / n)
    }

    /// Mean total cost of a request started at `start > 0`: its own history once there is enough,
    /// else what the climbs from rung 0 paid, scaled back to an average request.
    fn expected(&self, start: usize) -> Option<f64> {
        self.direct(start, MIN_DIRECT).or_else(|| {
            let c = self.climbs.get(start).filter(|c| c.n >= MIN_CLIMBS)?;
            let (n0, _) = self.starts.first()?;
            let scale = if c.rung0 > 0.0 {
                (self.rung0 / n0) / (c.rung0 / c.n)
            } else {
                1.0
            };
            Some(c.tail / c.n * scale)
        })
    }
}

/// Online first-pick over traffic classes `K`. In memory; rebuild it by replaying receipts.
#[derive(Debug, Clone)]
pub struct FirstPick<K> {
    classes: HashMap<K, Class>,
}

impl<K> Default for FirstPick<K> {
    fn default() -> Self {
        Self {
            classes: HashMap::new(),
        }
    }
}

impl<K: Eq + Hash> FirstPick<K> {
    /// Choose a start for a request of `class` on a ladder of `rungs`. `draw` is a uniform in
    /// `[0, 1)`; the same history and draw always give the same pick.
    #[must_use]
    pub fn pick(&self, class: &K, rungs: usize, draw: f64) -> Pick {
        let stay = |reason, expected_usd| Pick {
            rung: 0,
            reason,
            expected_usd,
            propensity: 1.0,
        };
        let cold = stay(Reason::Cold, None);
        let Some(c) = self.classes.get(class) else {
            return cold;
        };
        if c.starts.iter().map(|(n, _)| n).sum::<f64>() < MIN_REQUESTS {
            return cold;
        }
        let Some(rung0) = c.direct(0, MIN_CLIMBS) else {
            return cold;
        };
        let best = (1..rungs)
            .filter_map(|s| Some((s, c.expected(s)?)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        match best {
            Some((s, usd)) if usd < rung0 * (1.0 - MARGIN) => {
                let explore = draw < EXPLORE;
                Pick {
                    rung: if explore { 0 } else { s },
                    reason: if explore {
                        Reason::Explore
                    } else {
                        Reason::Learned
                    },
                    expected_usd: Some((rung0, usd)),
                    propensity: if explore { EXPLORE } else { 1.0 - EXPLORE },
                }
            }
            _ => stay(Reason::Cheapest, Some((rung0, rung0))),
        }
    }

    /// Learn from a finished request: where it started and what each attempt cost, gates included.
    /// Costs that are not finite and non-negative are ignored with the whole request.
    pub fn observe(&mut self, class: K, start: usize, attempts: &[(usize, f64)]) {
        if attempts.is_empty() || attempts.iter().any(|(_, c)| !c.is_finite() || *c < 0.0) {
            return;
        }
        let c = self.classes.entry(class).or_default();
        c.fade();
        let from = |r: usize| -> f64 {
            attempts
                .iter()
                .filter(|(a, _)| *a >= r)
                .map(|(_, usd)| usd)
                .sum()
        };
        if c.starts.len() <= start {
            c.starts.resize(start + 1, (0.0, 0.0));
        }
        c.starts[start].0 += 1.0;
        c.starts[start].1 += from(0);
        if start != 0 {
            return;
        }
        let at0 = from(0) - from(1);
        c.rung0 += at0;
        for &(r, _) in attempts.iter().filter(|(r, _)| *r > 0) {
            if c.climbs.len() <= r {
                c.climbs.resize(r + 1, Climbs::default());
            }
            c.climbs[r].n += 1.0;
            c.climbs[r].rung0 += at0;
            c.climbs[r].tail += from(r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` requests that start at rung 0 (1.0) and climb to rung 1 (`top`) when `i % 10 < fails`.
    fn feed(p: &mut FirstPick<u8>, n: usize, fails: usize, top: f64) {
        for i in 0..n {
            if i % 10 < fails {
                p.observe(0, 0, &[(0, 1.0), (1, top)]);
            } else {
                p.observe(0, 0, &[(0, 1.0)]);
            }
        }
    }

    #[test]
    fn a_cold_class_starts_at_rung_0() {
        let mut p = FirstPick::default();
        assert_eq!(p.pick(&0, 2, 0.5).reason, Reason::Cold);
        feed(&mut p, 45, 10, 1.0);
        let got = p.pick(&0, 2, 0.5);
        assert_eq!((got.rung, got.reason), (0, Reason::Cold));
        // Another class's history does not warm this one.
        feed(&mut p, 100, 10, 1.0);
        assert_eq!(p.pick(&0, 2, 0.5).rung, 1);
        assert_eq!(p.pick(&1, 2, 0.5).reason, Reason::Cold);
    }

    #[test]
    fn more_failures_can_only_move_the_start_up() {
        let start = |fails| {
            let mut p = FirstPick::default();
            feed(&mut p, 200, fails, 3.0);
            p.pick(&0, 2, 0.5).rung
        };
        let starts: Vec<usize> = (0..=10).map(start).collect();
        assert!(starts.is_sorted(), "{starts:?}");
        // Break-even is 1 + f·3 = 3, so f = 2/3.
        assert_eq!((starts[5], starts[8]), (0, 1));
    }

    #[test]
    fn climbs_that_are_dearer_than_average_do_not_inflate_the_estimate() {
        // Every third request is three times the size and climbs. Starting at rung 1 would cost
        // 1.2 per unit of size: 2.0 on average, against 1.67 + 1.2 for starting at rung 0.
        let mut p = FirstPick::default();
        for i in 0..300 {
            if i % 3 == 0 {
                p.observe(0, 0, &[(0, 3.0), (1, 3.6)]);
            } else {
                p.observe(0, 0, &[(0, 1.0)]);
            }
        }
        let got = p.pick(&0, 2, 0.5);
        assert_eq!(got.rung, 1);
        let (e0, e1) = got.expected_usd.unwrap();
        assert!(
            (e0 - 2.867).abs() < 0.05 && (e1 - 2.0).abs() < 0.05,
            "{e0} {e1}"
        );
    }

    #[test]
    fn exploration_is_bounded_and_the_pick_is_deterministic() {
        let mut p = FirstPick::default();
        feed(&mut p, 200, 9, 1.0);
        let picks: Vec<Pick> = (0..1000)
            .map(|i| p.pick(&0, 2, f64::from(i) / 1000.0))
            .collect();
        assert_eq!(picks.iter().filter(|p| p.rung == 0).count(), 50);
        assert_eq!(p.pick(&0, 2, 0.01), p.pick(&0, 2, 0.01));
        assert_eq!(p.pick(&0, 2, 0.01).reason, Reason::Explore);
        assert!((picks[0].propensity + picks[999].propensity - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_pick_is_undone_when_the_cheap_rung_gets_better() {
        let mut p = FirstPick::default();
        feed(&mut p, 300, 10, 3.0);
        assert_eq!(p.pick(&0, 2, 0.5).rung, 1);
        // Rung 0 now always passes. Only explored requests can show it.
        for i in 0..3000 {
            let got = p.pick(&0, 2, f64::from(i % 100) / 100.0);
            let cost: &[(usize, f64)] = if got.rung == 0 {
                &[(0, 1.0)]
            } else {
                &[(1, 3.0)]
            };
            p.observe(0, got.rung, cost);
        }
        assert_eq!(p.pick(&0, 2, 0.5).rung, 0);
    }

    #[test]
    fn a_free_cheap_rung_is_never_skipped_and_bad_costs_are_ignored() {
        let mut p = FirstPick::default();
        for _ in 0..200 {
            p.observe(0, 0, &[(0, 0.0), (1, 1.0)]);
            p.observe(0, 0, &[(0, f64::NAN)]);
        }
        // Always failing and free: starting at rung 1 saves nothing.
        assert_eq!(p.pick(&0, 2, 0.5).rung, 0);
    }
}

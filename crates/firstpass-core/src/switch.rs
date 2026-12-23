//! When does moving a warm session from model A to a cold model B pay for itself?
//!
//! Prompt caches are exact-prefix and per model, so B must **write** the context A was **reading**.
//! With `L` cached tokens, `d` new input tokens and `o` output tokens per future call, and per-token
//! prices input `p`, cache write `w`, cache read `r`, output `q`:
//!
//! - steady-state cost per call on a warm model M: `L·r_M + d·w_M + o·q_M`;
//! - one-off cost of switching: the first call on B writes `L` instead of reading it,
//!   `L·(w_B − r_B)`;
//! - break-even calls on B: `n* = L·(w_B − r_B) / (cost per call on A − cost per call on B)`.
//!
//! ponytail: `L` is held constant. A real session's prefix grows by `d` (and part of `o`) each call,
//! which raises both the read bill and the gap; model the growth if decisions near `n*` matter.

use crate::cost::ModelPrice;
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// The token shape of a session's future calls. Fractional counts are fine (they are averages).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SwitchTraffic {
    /// `L`: tokens currently cached on the model being left. 0 when it is cold too.
    pub cached_tokens: f64,
    /// Tokens of that prefix already cached on the target (0 for a cold target).
    pub target_cached_tokens: f64,
    /// `d`: new uncached input tokens per future call.
    pub new_tokens_per_call: f64,
    /// `o`: output tokens per future call.
    pub output_tokens_per_call: f64,
}

/// How many calls on the target it takes to repay the switch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakEven {
    /// Nothing to repay, and every call on the target is cheaper.
    Immediate,
    /// Ahead once more than this many calls have been made on the target.
    After(f64),
    /// A call on the target is no cheaper, so the switch never pays.
    Never,
}

/// The arithmetic of one candidate switch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SwitchCost {
    /// One-off USD of writing the prefix on the target instead of reading it there.
    pub penalty_usd: f64,
    /// USD saved per call once warm on the target; negative when the target is dearer.
    pub per_call_saving_usd: f64,
    /// Calls needed to repay the penalty.
    pub break_even_calls: BreakEven,
}

/// A switch / stay verdict with every number it used, so it can go on a receipt.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SwitchDecision {
    /// Whether to switch.
    pub switch: bool,
    /// The caller's estimate of calls still to come.
    pub expected_remaining_calls: f64,
    /// Fraction by which that estimate must clear `n*`.
    pub safety_margin: f64,
    /// Expected USD saved by switching over those calls (negative: a loss).
    pub expected_net_saving_usd: f64,
    /// The arithmetic behind it.
    pub cost: SwitchCost,
}

fn check(v: f64, what: &'static str) -> Result<f64> {
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(Error::InvalidSwitchInput(what))
    }
}

/// Per-token `(write, read, output)` prices in USD.
fn rates(p: &ModelPrice) -> Result<(f64, f64, f64)> {
    let input = check(p.input_per_mtok, "input price")? / 1e6;
    Ok((
        input * check(p.cache_write_multiplier, "cache write multiplier")?,
        input * check(p.cache_read_multiplier, "cache read multiplier")?,
        check(p.output_per_mtok, "output price")? / 1e6,
    ))
}

/// The cost of moving from warm model `from` to model `to`.
///
/// # Errors
/// [`Error::InvalidSwitchInput`] for a negative or non-finite price or token count, or a result
/// that overflows.
pub fn switch_cost(from: &ModelPrice, to: &ModelPrice, t: &SwitchTraffic) -> Result<SwitchCost> {
    let l = check(t.cached_tokens, "cached tokens")?;
    let warm_b = check(t.target_cached_tokens, "target cached tokens")?.min(l);
    let d = check(t.new_tokens_per_call, "new tokens per call")?;
    let o = check(t.output_tokens_per_call, "output tokens per call")?;
    let (w_a, r_a, q_a) = rates(from)?;
    let (w_b, r_b, q_b) = rates(to)?;
    let penalty = (l - warm_b) * (w_b - r_b);
    let saving = (l * r_a + d * w_a + o * q_a) - (l * r_b + d * w_b + o * q_b);
    if !penalty.is_finite() || !saving.is_finite() {
        return Err(Error::InvalidSwitchInput("the resulting cost"));
    }
    let break_even_calls = if saving <= 0.0 {
        BreakEven::Never
    } else if penalty <= 0.0 {
        BreakEven::Immediate
    } else {
        BreakEven::After(penalty / saving)
    };
    Ok(SwitchCost {
        penalty_usd: penalty,
        per_call_saving_usd: saving,
        break_even_calls,
    })
}

impl SwitchCost {
    /// Switch only if `expected_remaining_calls` clears `n*` by `safety_margin` (0.5 means 50%
    /// more calls than break-even).
    ///
    /// # Errors
    /// [`Error::InvalidSwitchInput`] if either argument is negative or not finite.
    pub fn worth_switching(
        &self,
        expected_remaining_calls: f64,
        safety_margin: f64,
    ) -> Result<SwitchDecision> {
        let calls = check(expected_remaining_calls, "expected remaining calls")?;
        let margin = check(safety_margin, "safety margin")?;
        let switch = match self.break_even_calls {
            BreakEven::Never => false,
            BreakEven::Immediate => calls > 0.0,
            BreakEven::After(n) => calls > n * (1.0 + margin),
        };
        Ok(SwitchDecision {
            switch,
            expected_remaining_calls: calls,
            safety_margin: margin,
            expected_net_saving_usd: calls * self.per_call_saving_usd - self.penalty_usd,
            cost: *self,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn price(input: f64, output: f64) -> ModelPrice {
        ModelPrice {
            input_per_mtok: input,
            output_per_mtok: output,
            cache_read_multiplier: 0.1,
            cache_write_multiplier: 1.25,
            cache_write_1h_multiplier: 2.0,
            long_context_threshold: None,
            long_context_input_per_mtok: None,
            long_context_output_per_mtok: None,
        }
    }

    fn traffic(l: f64, d: f64, o: f64) -> SwitchTraffic {
        SwitchTraffic {
            cached_tokens: l,
            new_tokens_per_call: d,
            output_tokens_per_call: o,
            ..SwitchTraffic::default()
        }
    }

    fn after(c: SwitchCost) -> f64 {
        match c.break_even_calls {
            BreakEven::After(n) => n,
            other => panic!("expected After, got {other:?}"),
        }
    }

    #[test]
    fn hand_computed_cases() {
        let (big, small) = (price(15.0, 75.0), price(1.0, 5.0));
        // L=100k, d=1k, o=500.
        // A per call: 100k*1.5e-6 + 1k*18.75e-6 + 500*75e-6 = 0.15 + 0.01875 + 0.0375 = 0.20625
        // B per call: 100k*0.1e-6 + 1k*1.25e-6  + 500*5e-6  = 0.01 + 0.00125 + 0.0025 = 0.01375
        // saving 0.1925; penalty 100k*(1.25-0.1)e-6 = 0.115; n* = 0.115/0.1925
        let c = switch_cost(&big, &small, &traffic(100_000.0, 1_000.0, 500.0)).unwrap();
        assert!((c.penalty_usd - 0.115).abs() < 1e-12);
        assert!((c.per_call_saving_usd - 0.1925).abs() < 1e-12);
        assert!((after(c) - 0.115 / 0.1925).abs() < 1e-12);
        // L=1k: penalty 0.00115; saving 0.0014 + 0.0175 + 0.035 = 0.0539; n* = 0.02134
        let c = switch_cost(&big, &small, &traffic(1_000.0, 1_000.0, 500.0)).unwrap();
        assert!((after(c) - 0.00115 / 0.0539).abs() < 1e-12);
        // Input only: (w_B - r_B)/(r_A - r_B) = (1.25 - 0.1)/(1.5 - 0.1), whatever L is.
        for l in [1_000.0, 500_000.0] {
            let c = switch_cost(&big, &small, &traffic(l, 0.0, 0.0)).unwrap();
            assert!((after(c) - 1.15 / 1.4).abs() < 1e-12);
        }
    }

    #[test]
    fn never_immediate_and_growth() {
        let (big, small) = (price(15.0, 75.0), price(1.0, 5.0));
        let t = traffic(100_000.0, 1_000.0, 500.0);
        let same = switch_cost(&big, &big, &t).unwrap();
        assert_eq!(same.break_even_calls, BreakEven::Never);
        let up = switch_cost(&small, &big, &t).unwrap();
        assert_eq!(up.break_even_calls, BreakEven::Never);
        let cold = traffic(0.0, 1_000.0, 500.0);
        let down = switch_cost(&big, &small, &cold).unwrap();
        assert_eq!(down.penalty_usd, 0.0);
        assert_eq!(down.break_even_calls, BreakEven::Immediate);
        assert_eq!(
            switch_cost(&small, &big, &cold).unwrap().break_even_calls,
            BreakEven::Never
        );
        let warm = SwitchTraffic {
            target_cached_tokens: 1e9,
            ..t
        };
        assert_eq!(
            switch_cost(&big, &small, &warm).unwrap().break_even_calls,
            BreakEven::Immediate
        );
        let mut last = 0.0;
        for l in [1e3, 1e4, 1e5, 1e6] {
            let n = after(switch_cost(&big, &small, &traffic(l, 1_000.0, 500.0)).unwrap());
            assert!(n > last, "n* must grow with L: {n} after {last}");
            last = n;
        }
    }

    /// Checked against [`ModelPrice::cost_with_cache`], not against the formula under test.
    #[test]
    fn break_even_separates_cheaper_from_dearer_over_a_grid() {
        let models = [
            price(15.0, 75.0),
            price(3.0, 15.0),
            price(1.0, 5.0),
            price(0.4, 1.6),
            ModelPrice {
                cache_read_multiplier: 0.25,
                cache_write_multiplier: 1.0,
                ..price(1.25, 10.0)
            },
        ];
        let (mut after_cases, mut never_cases) = (0, 0);
        for a in &models {
            for b in &models {
                for l in [1_000u64, 20_000, 400_000] {
                    for d in [0u64, 500, 50_000] {
                        for o in [0u64, 200, 8_000] {
                            let c =
                                switch_cost(a, b, &traffic(l as f64, d as f64, o as f64)).unwrap();
                            let stay = a.cost_with_cache(crate::cost::TokenUse {
                                cache_write: d,
                                cache_read: l,
                                output: o,
                                ..Default::default()
                            });
                            let first = b.cost_with_cache(crate::cost::TokenUse {
                                cache_write: l + d,
                                output: o,
                                ..Default::default()
                            });
                            let steady = b.cost_with_cache(crate::cost::TokenUse {
                                cache_write: d,
                                cache_read: l,
                                output: o,
                                ..Default::default()
                            });
                            // Cumulative on B minus cumulative on A after n calls.
                            let diff = |n: f64| first + (n - 1.0) * steady - n * stay;
                            match c.break_even_calls {
                                BreakEven::After(n) => {
                                    after_cases += 1;
                                    assert!(diff(n * 1.01) < 0.0, "{a:?} {b:?} {l} {d} {o}");
                                    assert!(diff(n * 0.99) > 0.0, "{a:?} {b:?} {l} {d} {o}");
                                }
                                BreakEven::Never => {
                                    never_cases += 1;
                                    assert!(diff(1e9) > 0.0, "{a:?} {b:?} {l} {d} {o}");
                                }
                                BreakEven::Immediate => panic!("L > 0 always has a penalty"),
                            }
                        }
                    }
                }
            }
        }
        assert!(after_cases > 100 && never_cases > 100);
    }

    #[test]
    fn decision_applies_the_margin() {
        let c = SwitchCost {
            penalty_usd: 1.0,
            per_call_saving_usd: 0.25,
            break_even_calls: BreakEven::After(4.0),
        };
        assert!(!c.worth_switching(6.0, 0.5).unwrap().switch, "not past 6");
        let d = c.worth_switching(7.0, 0.5).unwrap();
        assert!(d.switch);
        assert!((d.expected_net_saving_usd - 0.75).abs() < 1e-12);
        let never = SwitchCost {
            break_even_calls: BreakEven::Never,
            ..c
        };
        assert!(!never.worth_switching(1e9, 0.0).unwrap().switch);
        let now = SwitchCost {
            break_even_calls: BreakEven::Immediate,
            ..c
        };
        assert!(now.worth_switching(1.0, 0.5).unwrap().switch);
        assert!(!now.worth_switching(0.0, 0.5).unwrap().switch);
    }

    #[test]
    fn invalid_inputs_error() {
        let p = price(3.0, 15.0);
        let ok = traffic(1.0, 1.0, 1.0);
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            for t in [
                traffic(bad, 1.0, 1.0),
                traffic(1.0, bad, 1.0),
                traffic(1.0, 1.0, bad),
                SwitchTraffic {
                    target_cached_tokens: bad,
                    ..ok
                },
            ] {
                assert!(switch_cost(&p, &p, &t).is_err(), "{t:?}");
            }
            for q in [
                price(bad, 1.0),
                price(1.0, bad),
                ModelPrice {
                    cache_read_multiplier: bad,
                    ..p
                },
                ModelPrice {
                    cache_write_multiplier: bad,
                    ..p
                },
            ] {
                assert!(switch_cost(&q, &p, &ok).is_err(), "{q:?}");
                assert!(switch_cost(&p, &q, &ok).is_err(), "{q:?}");
            }
            let c = switch_cost(&p, &p, &ok).unwrap();
            assert!(c.worth_switching(bad, 0.0).is_err());
            assert!(c.worth_switching(1.0, bad).is_err());
        }
        assert!(switch_cost(&price(1e308, 1.0), &p, &traffic(1e308, 0.0, 0.0)).is_err());
    }
}

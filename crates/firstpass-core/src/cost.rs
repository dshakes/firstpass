//! Cost model: per-model token pricing and the counterfactual baseline (SPEC §9.1).
//!
//! The whole product claim is "cheapest model that passes," so cost math is load-bearing.
//! Two numbers matter per trace: what the escalation ladder actually spent, and the
//! **counterfactual baseline** — what always calling the top rung would have cost. Their
//! difference is the savings Firstpass proves.

use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Published price of a model, in USD per 1,000,000 tokens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModelPrice {
    /// USD per 1M input (prompt) tokens.
    pub input_per_mtok: f64,
    /// USD per 1M output (completion) tokens.
    pub output_per_mtok: f64,
    /// Fraction of the input rate billed for prompt-cache reads. Provider-specific (Anthropic
    /// 0.1, Gemini 2.5 0.25); defaults to [`CACHE_READ_MULTIPLIER`].
    #[serde(default = "default_cache_read_multiplier")]
    pub cache_read_multiplier: f64,
    /// Fraction of the input rate billed for prompt-cache writes. Provider-specific (Anthropic
    /// 5-minute TTL 1.25; some providers charge no premium, 1.0); defaults to
    /// [`CACHE_WRITE_MULTIPLIER`].
    #[serde(default = "default_cache_write_multiplier")]
    pub cache_write_multiplier: f64,
    /// Fraction of the input rate billed for prompt-cache writes with a one-hour lifetime;
    /// defaults to [`CACHE_WRITE_1H_MULTIPLIER`].
    #[serde(default = "default_cache_write_1h_multiplier")]
    pub cache_write_1h_multiplier: f64,
}

/// Token counts of one model call, split the way providers bill them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenUse {
    /// Uncached input tokens.
    pub input: u64,
    /// Every prompt token written to the cache, whatever its lifetime.
    pub cache_write: u64,
    /// The part of `cache_write` written with a one-hour lifetime.
    pub cache_write_1h: u64,
    /// Prompt tokens read from the cache.
    pub cache_read: u64,
    /// Output tokens.
    pub output: u64,
}

fn default_cache_write_1h_multiplier() -> f64 {
    CACHE_WRITE_1H_MULTIPLIER
}

fn default_cache_read_multiplier() -> f64 {
    CACHE_READ_MULTIPLIER
}

fn default_cache_write_multiplier() -> f64 {
    CACHE_WRITE_MULTIPLIER
}

impl ModelPrice {
    /// Cost in USD of `input`/`output` tokens at this price.
    #[must_use]
    pub fn cost(&self, input: u64, output: u64) -> f64 {
        (input as f64 / 1e6) * self.input_per_mtok + (output as f64 / 1e6) * self.output_per_mtok
    }

    /// Cost in USD including prompt-cache traffic, which bills at different rates than plain input.
    ///
    /// Cached prompt tokens are **not** free and **not** priced like ordinary input:
    /// - writing to the cache costs a premium ([`ModelPrice::cache_write_multiplier`], or
    ///   [`ModelPrice::cache_write_1h_multiplier`] for the longer lifetime), because the provider
    ///   stores the prefix;
    /// - reading from it is heavily discounted ([`ModelPrice::cache_read_multiplier`]).
    ///
    /// Ignoring both — which is what counting `input_tokens` alone does — understates a cached
    /// request by orders of magnitude. A 190k-token cached prefix reports an `input_tokens` of
    /// about 20, so the receipt reads a fraction of a cent for a call that cost most of a dollar,
    /// and `[budget]` caps fed by that total never trip.
    #[must_use]
    pub fn cost_with_cache(&self, t: TokenUse) -> f64 {
        let hourly = t.cache_write_1h.min(t.cache_write);
        let mtok = |n: u64| n as f64 / 1e6;
        self.cost(t.input, t.output)
            + mtok(t.cache_write - hourly) * self.input_per_mtok * self.cache_write_multiplier
            + mtok(hourly) * self.input_per_mtok * self.cache_write_1h_multiplier
            + mtok(t.cache_read) * self.input_per_mtok * self.cache_read_multiplier
    }
}

/// Default premium on input rate for tokens written to the provider's prompt cache (Anthropic's
/// published 5-minute-TTL rate). Override per model via [`ModelPrice::cache_write_multiplier`].
pub const CACHE_WRITE_MULTIPLIER: f64 = 1.25;

/// Default premium on input rate for cache writes with a one-hour lifetime (Anthropic's published
/// 1-hour-TTL rate, 2x). Override per model via [`ModelPrice::cache_write_1h_multiplier`].
pub const CACHE_WRITE_1H_MULTIPLIER: f64 = 2.0;

/// Default discount on input rate for tokens served from the provider's prompt cache (Anthropic:
/// 0.1×). Override per model via [`ModelPrice::cache_read_multiplier`].
pub const CACHE_READ_MULTIPLIER: f64 = 0.1;

/// Discount on both rates for the provider Batch API tier (Anthropic and OpenAI: 50% off). Stacks with
/// the cache multipliers, because those scale the already-discounted input rate.
pub const BATCH_MULTIPLIER: f64 = 0.5;

/// Split a ladder rung `provider/model[@low|@medium|@high][@batch]` into its base model, effort,
/// and whether it runs on the batch tier.
///
/// Only those exact suffixes are recognised, so a model id that itself contains `@` (Vertex's
/// `claude-…@20250514`) passes through as a plain model.
#[must_use]
pub fn split_rung(rung: &str) -> (&str, Option<&'static str>, bool) {
    let (rest, batch) = rung
        .strip_suffix("@batch")
        .map_or((rung, false), |r| (r, true));
    for effort in ["low", "medium", "high"] {
        if let Some(base) = rest.strip_suffix(effort).and_then(|r| r.strip_suffix('@')) {
            return (base, Some(effort), batch);
        }
    }
    (rest, None, batch)
}

/// A lookup from `provider/model` to [`ModelPrice`].
///
/// ponytail: the embedded [`PriceTable::defaults`] are a calibration knob, not gospel —
/// list prices drift and enterprise contracts differ. In prod, load overrides from config
/// via [`PriceTable::with_override`]; the defaults just make the common case work out of the box.
#[derive(Debug, Clone, Default)]
pub struct PriceTable {
    prices: HashMap<String, ModelPrice>,
    /// Context window (input plus output tokens) per model, from `[[price]] context_window`.
    /// No built-in entries: an absent model means "unknown", which is never acted on.
    windows: HashMap<String, u64>,
}

impl PriceTable {
    /// An empty table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Built-in prices for the common frontier models (USD / 1M tokens, approximate list
    /// prices — a starting point to be overridden per deployment).
    #[must_use]
    pub fn defaults() -> Self {
        let mut prices = HashMap::new();
        let mut put = |k: &str, i: f64, o: f64| {
            prices.insert(
                k.to_owned(),
                ModelPrice {
                    input_per_mtok: i,
                    output_per_mtok: o,
                    cache_read_multiplier: CACHE_READ_MULTIPLIER,
                    cache_write_multiplier: CACHE_WRITE_MULTIPLIER,
                    cache_write_1h_multiplier: CACHE_WRITE_1H_MULTIPLIER,
                },
            );
        };
        // Anthropic
        put("anthropic/claude-haiku-4-5", 1.0, 5.0);
        put("anthropic/claude-sonnet-5", 3.0, 15.0);
        put("anthropic/claude-opus-4-8", 15.0, 75.0);
        // OpenAI
        put("openai/gpt-4.1-mini", 0.4, 1.6);
        put("openai/gpt-5.5", 5.0, 15.0);
        // Google. `gemini-3.1-flash`/`-pro` were priced here but never existed on the API —
        // `generateContent` 404s them — so the shipped Google ladder failed on its first call.
        // These two are GA per Google's model + pricing docs.
        // ponytail: Google prices Pro in tiers (>200k-token prompts cost more) and this table
        // is flat; these are the ≤200k rates. Pin your own with `[[price]]` if you run long
        // prompts on Pro.
        put("google/gemini-3.5-flash-lite", 0.3, 2.5);
        put("google/gemini-3.6-flash", 1.5, 7.5);
        put("google/gemini-2.5-pro", 1.25, 10.0);
        // Gemini 2.5 family bills cached input at 25% of input (not Anthropic's 10%).
        // UNVERIFIED against Google's live pricing page.
        if let Some(p) = prices.get_mut("google/gemini-2.5-pro") {
            p.cache_read_multiplier = 0.25;
        }
        Self {
            prices,
            windows: HashMap::new(),
        }
    }

    /// Record `model`'s context window; `None` leaves it as it was.
    #[must_use]
    pub fn with_context_window(mut self, model: &str, tokens: Option<u64>) -> Self {
        if let Some(t) = tokens {
            self.windows.insert(model.to_owned(), t);
        }
        self
    }

    /// The context window for a model or ladder rung (an exact entry wins over the base model's),
    /// or `None` when unknown.
    #[must_use]
    pub fn context_window(&self, model: &str) -> Option<u64> {
        self.windows
            .get(model)
            .or_else(|| self.windows.get(split_rung(model).0))
            .copied()
    }

    /// Insert or replace a model's price, returning `self` for chaining.
    #[must_use]
    pub fn with_override(mut self, model: impl Into<String>, price: ModelPrice) -> Self {
        self.prices.insert(model.into(), price);
        self
    }

    /// Override a model's rates; `cache_read_multiplier: None` keeps the existing entry's
    /// multiplier (so re-pricing `google/gemini-2.5-pro` stays 0.25x), else the default.
    #[must_use]
    pub fn with_rates(
        self,
        model: &str,
        input_per_mtok: f64,
        output_per_mtok: f64,
        cache_read_multiplier: Option<f64>,
    ) -> Self {
        let cache_read_multiplier = cache_read_multiplier
            .or_else(|| self.get(model).map(|p| p.cache_read_multiplier))
            .unwrap_or(CACHE_READ_MULTIPLIER);
        let (cache_write_multiplier, cache_write_1h_multiplier) = self
            .get(model)
            .map_or((CACHE_WRITE_MULTIPLIER, CACHE_WRITE_1H_MULTIPLIER), |p| {
                (p.cache_write_multiplier, p.cache_write_1h_multiplier)
            });
        self.with_override(
            model,
            ModelPrice {
                input_per_mtok,
                output_per_mtok,
                cache_read_multiplier,
                cache_write_multiplier,
                cache_write_1h_multiplier,
            },
        )
    }

    /// Pin a model's cache-write multipliers (5-minute, 1-hour); a `None`, or an unpriced model,
    /// changes nothing.
    #[must_use]
    pub fn with_cache_write_multipliers(
        mut self,
        model: &str,
        write: Option<f64>,
        write_1h: Option<f64>,
    ) -> Self {
        if let Some(mut p) = self.get(model).filter(|_| write.or(write_1h).is_some()) {
            p.cache_write_multiplier = write.unwrap_or(p.cache_write_multiplier);
            p.cache_write_1h_multiplier = write_1h.unwrap_or(p.cache_write_1h_multiplier);
            self.prices.insert(model.to_owned(), p);
        }
        self
    }

    /// Look up a model's price by its `provider/model` key, or by a ladder rung
    /// `provider/model[@effort][@batch]` (see [`split_rung`]). An exact entry always wins; otherwise a
    /// rung prices as its base model — effort bills through output tokens, not the rate — scaled by
    /// [`BATCH_MULTIPLIER`] on the batch tier.
    #[must_use]
    pub fn get(&self, model: &str) -> Option<ModelPrice> {
        if let Some(p) = self.prices.get(model) {
            return Some(*p);
        }
        let (base, effort, batch) = split_rung(model);
        if effort.is_none() && !batch {
            return None;
        }
        let p = self.prices.get(base)?;
        let m = if batch { BATCH_MULTIPLIER } else { 1.0 };
        Some(ModelPrice {
            input_per_mtok: p.input_per_mtok * m,
            output_per_mtok: p.output_per_mtok * m,
            cache_read_multiplier: p.cache_read_multiplier,
            cache_write_multiplier: p.cache_write_multiplier,
            cache_write_1h_multiplier: p.cache_write_1h_multiplier,
        })
    }

    /// Cost in USD of a call to `model` with the given token counts.
    ///
    /// **Only correct for a response with no prompt-cache traffic.** Any path pricing a real
    /// provider response should call [`PriceTable::cost_usd_with_cache`] instead and pass the
    /// cache counters — this one silently prices a cached call at a small fraction of what it
    /// cost, which is how a ~$0.72 request once banked a $0.0001 receipt. Reserved for
    /// counterfactuals and synthetic token counts, where there is no cache traffic by
    /// construction.
    ///
    /// # Errors
    /// Returns [`Error::UnknownModel`] if the model has no price entry.
    pub fn cost_usd(&self, model: &str, input: u64, output: u64) -> Result<f64> {
        self.cost_usd_with_cache(
            model,
            TokenUse {
                input,
                output,
                ..TokenUse::default()
            },
        )
    }

    /// As [`PriceTable::cost_usd`], including prompt-cache traffic at its own rates.
    ///
    /// # Errors
    /// Returns [`Error::UnknownModel`] if the model has no price entry.
    pub fn cost_usd_with_cache(&self, model: &str, tokens: TokenUse) -> Result<f64> {
        self.get(model)
            .map(|p| p.cost_with_cache(tokens))
            .ok_or_else(|| Error::UnknownModel(model.to_owned()))
    }

    /// The counterfactual baseline: what the request would have cost had it gone straight to
    /// `top_model` (the ladder's top rung) with the served token counts.
    ///
    /// Two assumptions, both about a call that never happened:
    /// - the top model would have emitted the same number of tokens;
    /// - its prompt cache would have been exactly as warm: tokens the served call read or wrote
    ///   from cache are priced as reads or writes at the top model's own cache rates. When
    ///   Firstpass itself moved the session to another model, always-top would have read some of
    ///   what was written, so the baseline (and the saving) can read high on that request.
    ///
    /// # Errors
    /// Returns [`Error::UnknownModel`] if `top_model` has no price entry.
    pub fn baseline_usd(&self, top_model: &str, served: TokenUse) -> Result<f64> {
        self.cost_usd_with_cache(top_model, served)
    }
}

#[cfg(test)]
mod tests {
    /// A cached request must not be billed as if the cached prompt were free.
    ///
    /// This is the regression that mattered: usage was read as `input_tokens` alone, and a caller
    /// using prompt caching reports the bulk of its prompt in the cache counters. A 190k-token
    /// cached prefix arrives as an `input_tokens` of ~20, so the receipt recorded a fraction of a
    /// cent for a call that cost most of a dollar — in a product whose claim is a tamper-evident
    /// cost record, and with `[budget]` caps fed by that same total.
    #[test]
    fn a_cached_prompt_is_billed_not_ignored() {
        // sonnet-5: $3/1M input, $15/1M output.
        let p = super::ModelPrice {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_multiplier: 0.1,
            cache_write_multiplier: 1.25,
            cache_write_1h_multiplier: 2.0,
        };

        // What a real cached Claude Code turn looks like: tiny uncached remainder, huge cache write.
        let naive = p.cost(20, 400);
        let real = p.cost_with_cache(super::TokenUse {
            input: 20,
            cache_write: 190_000,
            output: 400,
            ..Default::default()
        });

        assert!(
            real > naive * 50.0,
            "cache-aware cost {real} must dwarf the naive {naive}; that gap is the bug"
        );
        // 20 in + 400 out + 190k written at 1.25x: 0.00006 + 0.006 + 0.7125
        assert!((real - 0.71856).abs() < 1e-5, "got {real}");
    }

    /// Effort/tier rungs price as their base model; the batch tier is half price; an unknown base
    /// or an unrecognised `@` suffix stays unpriced (so config parse still rejects it).
    #[test]
    fn effort_and_batch_rungs_resolve_to_a_price() {
        use super::split_rung;
        assert_eq!(
            split_rung("anthropic/claude-sonnet-5@low@batch"),
            ("anthropic/claude-sonnet-5", Some("low"), true)
        );
        assert_eq!(
            split_rung("vertex/claude-sonnet-4@20250514"),
            ("vertex/claude-sonnet-4@20250514", None, false)
        );

        let t = super::PriceTable::defaults();
        let base = t.get("anthropic/claude-sonnet-5").unwrap();
        assert_eq!(t.get("anthropic/claude-sonnet-5@high"), Some(base));
        let batch = t.get("anthropic/claude-opus-4-8@high@batch").unwrap();
        assert!((batch.input_per_mtok - 7.5).abs() < 1e-9);
        assert!((batch.output_per_mtok - 37.5).abs() < 1e-9);
        // Baseline math reads the same table, so a batch top rung's counterfactual is discounted.
        let b = t
            .baseline_usd(
                "anthropic/claude-opus-4-8@high@batch",
                super::TokenUse {
                    input: 1_000_000,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!((b - 7.5).abs() < 1e-9, "got {b}");
        assert!(t.get("anthropic/no-such-model@low").is_none());
        assert!(t.get("anthropic/claude-sonnet-5@turbo").is_none());
    }

    #[test]
    fn a_cache_read_is_cheap_but_never_free() {
        let p = super::ModelPrice {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_multiplier: 0.1,
            cache_write_multiplier: 1.25,
            cache_write_1h_multiplier: 2.0,
        };
        // 190k read from cache at 0.1x = $0.057, versus $0.57 had it been uncached input.
        let read = p.cost_with_cache(super::TokenUse {
            cache_read: 190_000,
            ..Default::default()
        });
        assert!((read - 0.057).abs() < 1e-6, "got {read}");
        assert!(read > 0.0, "a cache read is discounted, not free");
        let uncached = p.cost(190_000, 0);
        assert!(read < uncached, "{read} should undercut {uncached}");
    }

    #[test]
    fn zero_cache_traffic_bills_exactly_as_before() {
        // Every existing receipt and test must be unaffected: no cache traffic, no change.
        let p = super::ModelPrice {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_multiplier: 0.1,
            cache_write_multiplier: 1.25,
            cache_write_1h_multiplier: 2.0,
        };
        assert!(
            (p.cost_with_cache(super::TokenUse {
                input: 1000,
                output: 500,
                ..Default::default()
            }) - p.cost(1000, 500))
            .abs()
                < f64::EPSILON
        );
    }

    use super::*;

    #[test]
    fn cost_math_is_correct() {
        let p = ModelPrice {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_multiplier: 0.1,
            cache_write_multiplier: 1.25,
            cache_write_1h_multiplier: 2.0,
        };
        // 1000 in * $3/M + 500 out * $15/M = 0.003 + 0.0075 = 0.0105
        assert!((p.cost(1000, 500) - 0.0105).abs() < 1e-12);
        assert_eq!(p.cost(0, 0), 0.0);
    }

    #[test]
    fn table_lookup_and_unknown_model() {
        let t = PriceTable::defaults();
        assert!(t.cost_usd("anthropic/claude-haiku-4-5", 1000, 1000).is_ok());
        match t.cost_usd("acme/nope", 1, 1) {
            Err(Error::UnknownModel(m)) => assert_eq!(m, "acme/nope"),
            other => panic!("expected UnknownModel, got {other:?}"),
        }
    }

    #[test]
    fn baseline_exceeds_cheap_rung_for_same_tokens() {
        // The core value prop, as a math invariant: top rung costs more than the cheap rung.
        let t = PriceTable::defaults();
        let (i, o) = (2000, 800);
        let cheap = t.cost_usd("anthropic/claude-haiku-4-5", i, o).unwrap();
        let baseline = t
            .baseline_usd(
                "anthropic/claude-opus-4-8",
                super::TokenUse {
                    input: i,
                    output: o,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(baseline > cheap);
        assert!(baseline - cheap > 0.0); // there are savings to prove
    }

    #[test]
    fn overrides_win() {
        let t = PriceTable::new().with_override(
            "x/y",
            ModelPrice {
                input_per_mtok: 2.0,
                output_per_mtok: 2.0,
                cache_read_multiplier: 0.1,
                cache_write_multiplier: 1.25,
                cache_write_1h_multiplier: 2.0,
            },
        );
        assert_eq!(t.cost_usd("x/y", 1_000_000, 0).unwrap(), 2.0);
    }

    #[test]
    fn one_hour_cache_writes_bill_at_their_own_rate() {
        let use_ = super::TokenUse {
            cache_write: 1_000_000,
            cache_write_1h: 400_000,
            ..Default::default()
        };
        let t = super::PriceTable::defaults();
        // sonnet-5 at $3/M: 600k x 1.25 + 400k x 2.
        let c = t
            .cost_usd_with_cache("anthropic/claude-sonnet-5", use_)
            .unwrap();
        assert!(
            (c - (0.6 * 3.0 * 1.25 + 0.4 * 3.0 * 2.0)).abs() < 1e-9,
            "{c}"
        );
        let t = t.with_cache_write_multipliers("anthropic/claude-sonnet-5", None, Some(1.5));
        let c = t
            .cost_usd_with_cache("anthropic/claude-sonnet-5", use_)
            .unwrap();
        assert!(
            (c - (0.6 * 3.0 * 1.25 + 0.4 * 3.0 * 1.5)).abs() < 1e-9,
            "{c}"
        );
        // A price written before the field existed gets the documented default.
        let old: ModelPrice =
            serde_json::from_str(r#"{"input_per_mtok":3.0,"output_per_mtok":15.0}"#).unwrap();
        assert!((old.cache_write_1h_multiplier - 2.0).abs() < 1e-12);
    }

    #[test]
    fn cache_read_multiplier_is_per_model() {
        let t = super::PriceTable::defaults();
        // 1M cached tokens: Gemini 2.5 Pro at 0.25 x $1.25, Sonnet at 0.1 x $3.
        let g = t.cost_usd_with_cache(
            "google/gemini-2.5-pro",
            super::TokenUse {
                cache_read: 1_000_000,
                ..Default::default()
            },
        );
        assert!((g.unwrap() - 0.3125).abs() < 1e-9);
        let a = t.cost_usd_with_cache(
            "anthropic/claude-sonnet-5",
            super::TokenUse {
                cache_read: 1_000_000,
                ..Default::default()
            },
        );
        assert!((a.unwrap() - 0.3).abs() < 1e-9);
    }

    #[test]
    fn with_rates_keeps_or_overrides_multiplier() {
        let t = super::PriceTable::defaults();
        // Re-pricing without the field keeps the built-in 0.25; unknown model gets 0.1.
        let kept = t
            .clone()
            .with_rates("google/gemini-2.5-pro", 2.0, 10.0, None);
        assert!(
            (kept
                .get("google/gemini-2.5-pro")
                .unwrap()
                .cache_read_multiplier
                - 0.25)
                .abs()
                < 1e-12
        );
        let new = t.clone().with_rates("x/y", 1.0, 1.0, None);
        assert!((new.get("x/y").unwrap().cache_read_multiplier - 0.1).abs() < 1e-12);
        let set = t.with_rates("x/y", 1.0, 1.0, Some(0.5));
        assert!((set.get("x/y").unwrap().cache_read_multiplier - 0.5).abs() < 1e-12);
    }

    #[test]
    fn cache_write_multiplier_is_per_model_and_defaults_for_old_data() {
        let old: ModelPrice =
            serde_json::from_str(r#"{"input_per_mtok":3.0,"output_per_mtok":15.0}"#).unwrap();
        assert!((old.cache_write_multiplier - 1.25).abs() < 1e-12);
        let t = PriceTable::new()
            .with_rates("x/y", 2.0, 8.0, None)
            .with_cache_write_multipliers("x/y", Some(1.0), None)
            // Re-pricing keeps it.
            .with_rates("x/y", 4.0, 8.0, None)
            .with_cache_write_multipliers("x/none", Some(1.0), None);
        let c = t.cost_usd_with_cache(
            "x/y@batch",
            super::TokenUse {
                cache_write: 1_000_000,
                ..Default::default()
            },
        );
        assert!((c.unwrap() - 2.0).abs() < 1e-12);
        assert!(t.get("x/none").is_none());
    }
}

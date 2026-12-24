//! Cost model: per-model token pricing and the counterfactual baseline (SPEC §9.1).
//!
//! The whole product claim is "cheapest model that passes," so cost math is load-bearing.
//! Two numbers matter per trace: what the escalation ladder actually spent, and the
//! **counterfactual baseline** — what always calling the top rung would have cost. Their
//! difference is the savings Firstpass proves.

use crate::catalog::{self, CatalogEntry};
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Published price of a model, in USD per 1,000,000 tokens.
///
/// Optional long-context tiering: when `long_context_threshold` is set and the total input token
/// count (input + cache_write + cache_read) exceeds it, the whole request is priced at
/// `long_context_input_per_mtok` / `long_context_output_per_mtok` instead of the base rates.
/// This is a step function (the entire request flips), which matches how Google bills Gemini Pro
/// above 200 k tokens. Set only the fields that differ from the base rates in your `[[price]]`
/// block; unset `long_context_*` fields default to the base rates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModelPrice {
    /// USD per 1M input (prompt) tokens, for requests at or below the long-context threshold.
    pub input_per_mtok: f64,
    /// USD per 1M output (completion) tokens, for requests at or below the long-context threshold.
    pub output_per_mtok: f64,
    /// Fraction of the input rate billed for prompt-cache reads. Provider-specific (Anthropic
    /// 0.025 to 0.1, `gpt-4.1-mini` 0.25); defaults to [`CACHE_READ_MULTIPLIER`].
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
    /// Token count at which long-context pricing kicks in. The threshold is total input tokens
    /// (prompt + cache_write + cache_read). `None` means flat pricing (the common case).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context_threshold: Option<u64>,
    /// USD per 1M input tokens above the threshold. Defaults to `input_per_mtok` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context_input_per_mtok: Option<f64>,
    /// USD per 1M output tokens above the threshold. Defaults to `output_per_mtok` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context_output_per_mtok: Option<f64>,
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
    ///
    /// When [`ModelPrice::long_context_threshold`] is set and total input tokens exceed it, the
    /// rates from `long_context_input_per_mtok` / `long_context_output_per_mtok` replace the base
    /// rates (step function; the entire request flips to the higher tier).
    #[must_use]
    pub fn cost_with_cache(&self, t: TokenUse) -> f64 {
        // Long-context tier: total input (uncached + writes + reads) decides the rate tier.
        // The step function flips the entire request — including 5-min and 1-hour cache writes —
        // to the tiered input rate when total input exceeds the threshold.
        let total_input = t
            .input
            .saturating_add(t.cache_write)
            .saturating_add(t.cache_read);
        let (in_rate, out_rate) = if let Some(threshold) = self.long_context_threshold {
            if total_input > threshold {
                (
                    self.long_context_input_per_mtok
                        .unwrap_or(self.input_per_mtok),
                    self.long_context_output_per_mtok
                        .unwrap_or(self.output_per_mtok),
                )
            } else {
                (self.input_per_mtok, self.output_per_mtok)
            }
        } else {
            (self.input_per_mtok, self.output_per_mtok)
        };
        // 1-hour vs 5-minute cache writes bill at their own multipliers against the tiered rate.
        let hourly = t.cache_write_1h.min(t.cache_write);
        let mtok = |n: u64| n as f64 / 1e6;
        mtok(t.input) * in_rate
            + mtok(t.output) * out_rate
            + mtok(t.cache_write - hourly) * in_rate * self.cache_write_multiplier
            + mtok(hourly) * in_rate * self.cache_write_1h_multiplier
            + mtok(t.cache_read) * in_rate * self.cache_read_multiplier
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

/// Where a model's price came from. Its `Display` is what a receipt records
/// ([`crate::Trace::price_sources`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PriceSource {
    /// An operator's `[[price]]` block, or any other explicit override.
    Operator,
    /// The bundled catalog.
    Catalog(&'static CatalogEntry),
}

impl std::fmt::Display for PriceSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Operator => f.write_str("operator"),
            Self::Catalog(e) => write!(f, "catalog:{}", e.as_of),
        }
    }
}

/// A lookup from `provider/model` to [`ModelPrice`]: overrides first, then (for
/// [`PriceTable::defaults`]) the bundled [`catalog`], then nothing. A caller must treat "nothing"
/// as unknown, never as free.
#[derive(Debug, Clone, Default)]
pub struct PriceTable {
    prices: HashMap<String, ModelPrice>,
    /// Context window (input plus output tokens) per model, from `[[price]] context_window`.
    windows: HashMap<String, u64>,
    /// Whether models without an override are looked up in the bundled catalog.
    catalog: bool,
}

impl PriceTable {
    /// An empty table: overrides only, no catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The bundled catalog, with no overrides yet.
    #[must_use]
    pub fn defaults() -> Self {
        Self {
            catalog: true,
            ..Self::default()
        }
    }

    fn catalog_entry(&self, model: &str) -> Option<&'static CatalogEntry> {
        self.catalog.then(|| catalog::get(model)).flatten()
    }

    /// The price of exactly `model`, no rung suffix understood.
    fn exact(&self, model: &str) -> Option<(ModelPrice, PriceSource)> {
        if let Some(p) = self.prices.get(model) {
            return Some((*p, PriceSource::Operator));
        }
        let e = self.catalog_entry(model)?;
        Some((e.price(), PriceSource::Catalog(e)))
    }

    /// Where [`PriceTable::get`] takes this model's price from, or `None` when it has none.
    #[must_use]
    pub fn source(&self, model: &str) -> Option<PriceSource> {
        self.exact(model)
            .or_else(|| self.exact(split_rung(model).0))
            .map(|(_, source)| source)
    }

    /// The source of each of these models' prices, as a receipt records it. A model with no price
    /// is left out.
    #[must_use]
    pub fn sources<'a>(
        &self,
        models: impl IntoIterator<Item = &'a str>,
    ) -> BTreeMap<String, String> {
        models
            .into_iter()
            .filter_map(|m| Some((m.to_owned(), self.source(m)?.to_string())))
            .collect()
    }

    /// Models with an override, in no particular order.
    pub fn overridden(&self) -> impl Iterator<Item = &str> {
        self.prices.keys().map(String::as_str)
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
        let base = split_rung(model).0;
        self.windows
            .get(model)
            .or_else(|| self.windows.get(base))
            .copied()
            .or_else(|| self.catalog_entry(base)?.context_window)
    }

    /// Insert or replace a model's price, returning `self` for chaining.
    #[must_use]
    pub fn with_override(mut self, model: impl Into<String>, price: ModelPrice) -> Self {
        self.prices.insert(model.into(), price);
        self
    }

    /// Override a model's rates; `cache_read_multiplier: None` keeps the existing entry's
    /// multiplier (so re-pricing `openai/gpt-4.1-mini` stays 0.25x), else the default.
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
        // Preserve any existing long-context tiering; `with_rates` only updates the base rates.
        let existing = self.get(model);
        self.with_override(
            model,
            ModelPrice {
                input_per_mtok,
                output_per_mtok,
                cache_read_multiplier,
                cache_write_multiplier,
                cache_write_1h_multiplier,
                long_context_threshold: existing.and_then(|p| p.long_context_threshold),
                long_context_input_per_mtok: existing.and_then(|p| p.long_context_input_per_mtok),
                long_context_output_per_mtok: existing.and_then(|p| p.long_context_output_per_mtok),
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

    /// Set long-context tiering for a model. All three `Option` arguments are independent: a
    /// `None` threshold removes tiering; `None` rates fall back to the model's base rates.
    /// No-op when the model has no price entry.
    #[must_use]
    pub fn with_long_context_tier(
        mut self,
        model: &str,
        threshold: Option<u64>,
        input_per_mtok: Option<f64>,
        output_per_mtok: Option<f64>,
    ) -> Self {
        if let Some((mut p, _)) = self.exact(model) {
            p.long_context_threshold = threshold;
            p.long_context_input_per_mtok = input_per_mtok;
            p.long_context_output_per_mtok = output_per_mtok;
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
        if let Some((p, _)) = self.exact(model) {
            return Some(p);
        }
        let (base, effort, batch) = split_rung(model);
        if effort.is_none() && !batch {
            return None;
        }
        let (p, _) = self.exact(base)?;
        let m = if batch { BATCH_MULTIPLIER } else { 1.0 };
        // Batch multiplier scales base rates; long-context rates (if any) also scale with it.
        Some(ModelPrice {
            input_per_mtok: p.input_per_mtok * m,
            output_per_mtok: p.output_per_mtok * m,
            cache_read_multiplier: p.cache_read_multiplier,
            cache_write_multiplier: p.cache_write_multiplier,
            cache_write_1h_multiplier: p.cache_write_1h_multiplier,
            long_context_threshold: p.long_context_threshold,
            long_context_input_per_mtok: p.long_context_input_per_mtok.map(|r| r * m),
            long_context_output_per_mtok: p.long_context_output_per_mtok.map(|r| r * m),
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
        // A model at $3/1M input, $15/1M output.
        let p = super::ModelPrice {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_multiplier: 0.1,
            cache_write_multiplier: 1.25,
            cache_write_1h_multiplier: 2.0,
            long_context_threshold: None,
            long_context_input_per_mtok: None,
            long_context_output_per_mtok: None,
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
        assert!((batch.input_per_mtok - 2.5).abs() < 1e-9);
        assert!((batch.output_per_mtok - 12.5).abs() < 1e-9);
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
        assert!((b - 2.5).abs() < 1e-9, "got {b}");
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
            long_context_threshold: None,
            long_context_input_per_mtok: None,
            long_context_output_per_mtok: None,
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
            long_context_threshold: None,
            long_context_input_per_mtok: None,
            long_context_output_per_mtok: None,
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
            long_context_threshold: None,
            long_context_input_per_mtok: None,
            long_context_output_per_mtok: None,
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
                long_context_threshold: None,
                long_context_input_per_mtok: None,
                long_context_output_per_mtok: None,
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
        // sonnet-5 at $2/M: 600k x 1.25 + 400k x 2.
        let c = t
            .cost_usd_with_cache("anthropic/claude-sonnet-5", use_)
            .unwrap();
        assert!(
            (c - (0.6 * 2.0 * 1.25 + 0.4 * 2.0 * 2.0)).abs() < 1e-9,
            "{c}"
        );
        let t = t.with_cache_write_multipliers("anthropic/claude-sonnet-5", None, Some(1.5));
        let c = t
            .cost_usd_with_cache("anthropic/claude-sonnet-5", use_)
            .unwrap();
        assert!(
            (c - (0.6 * 2.0 * 1.25 + 0.4 * 2.0 * 1.5)).abs() < 1e-9,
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
        // 1M cached tokens: GPT-4.1 mini at 0.25 x $0.40, Sonnet at 0.1 x $2.
        let g = t.cost_usd_with_cache(
            "openai/gpt-4.1-mini",
            super::TokenUse {
                cache_read: 1_000_000,
                ..Default::default()
            },
        );
        assert!((g.unwrap() - 0.10).abs() < 1e-9);
        let a = t.cost_usd_with_cache(
            "anthropic/claude-sonnet-5",
            super::TokenUse {
                cache_read: 1_000_000,
                ..Default::default()
            },
        );
        assert!((a.unwrap() - 0.2).abs() < 1e-9);
    }

    /// ADR 0023: an operator's price wins over the catalog's, for the bare model and for its
    /// suffixed rungs, and the source says which one it was.
    #[test]
    fn an_operator_price_wins_over_the_catalog_and_the_source_says_so() {
        const M: &str = "openai/gpt-4.1-mini";
        let plain = super::PriceTable::defaults();
        assert_eq!(plain.get(M).unwrap().input_per_mtok, 0.4);
        assert!(
            plain
                .source(M)
                .unwrap()
                .to_string()
                .starts_with("catalog:20")
        );
        let own = plain.with_rates(M, 9.0, 11.0, None);
        for rung in [M, "openai/gpt-4.1-mini@low"] {
            assert_eq!(own.get(rung).unwrap().input_per_mtok, 9.0, "{rung}");
            assert_eq!(
                own.source(rung),
                Some(super::PriceSource::Operator),
                "{rung}"
            );
        }
        assert_eq!(own.context_window(M), Some(1_047_576), "the window is kept");
        assert!(own.get("openai/no-such-model").is_none());
        assert!(own.source("openai/no-such-model").is_none());
        // A table built empty stays empty: no catalog behind it.
        assert!(super::PriceTable::new().get(M).is_none());
    }

    #[test]
    fn with_rates_keeps_or_overrides_multiplier() {
        let t = super::PriceTable::defaults();
        // Re-pricing without the field keeps the catalog's 0.25; unknown model gets 0.1.
        let kept = t.clone().with_rates("openai/gpt-4.1-mini", 2.0, 10.0, None);
        assert!(
            (kept
                .get("openai/gpt-4.1-mini")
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

    /// Long-context tiering: requests above the threshold flip to the higher rate; at or below
    /// stay at the base rate; the threshold is the token count of total input (not just prompt).
    #[test]
    fn long_context_tiering_step_function() {
        // Gemini-Pro style: ≤200k at $1.25/M input, >200k at $2.50/M input, $10/M output both.
        let t = PriceTable::new().with_override(
            "g/pro",
            ModelPrice {
                input_per_mtok: 1.25,
                output_per_mtok: 10.0,
                cache_read_multiplier: CACHE_READ_MULTIPLIER,
                cache_write_multiplier: CACHE_WRITE_MULTIPLIER,
                cache_write_1h_multiplier: CACHE_WRITE_1H_MULTIPLIER,
                long_context_threshold: Some(200_000),
                long_context_input_per_mtok: Some(2.50),
                long_context_output_per_mtok: Some(10.0),
            },
        );

        // 100k tokens: below threshold → base rate ($1.25/M)
        let below = t
            .cost_usd_with_cache(
                "g/pro",
                TokenUse {
                    input: 100_000,
                    ..TokenUse::default()
                },
            )
            .unwrap();
        assert!((below - 0.125).abs() < 1e-9, "below threshold: {below}");

        // 200k tokens: AT threshold (not exceeding) → still base rate
        let at = t
            .cost_usd_with_cache(
                "g/pro",
                TokenUse {
                    input: 200_000,
                    ..TokenUse::default()
                },
            )
            .unwrap();
        assert!((at - 0.25).abs() < 1e-9, "at threshold: {at}");

        // 200_001 tokens: just above threshold → long-context rate (2.50/M)
        let above = t
            .cost_usd_with_cache(
                "g/pro",
                TokenUse {
                    input: 200_001,
                    ..TokenUse::default()
                },
            )
            .unwrap();
        let expected_above = 200_001.0 / 1e6 * 2.50;
        assert!(
            (above - expected_above).abs() < 1e-6,
            "above threshold: {above} expected {expected_above}"
        );

        // The step function means just-above costs MORE than just-below (there is a jump).
        assert!(
            above > at,
            "tiered cost must exceed base cost at the boundary"
        );

        // Mutation-check: disabling the threshold makes all tokens bill at the base rate.
        let flat = PriceTable::new()
            .with_override(
                "g/pro",
                ModelPrice {
                    input_per_mtok: 1.25,
                    output_per_mtok: 10.0,
                    cache_read_multiplier: CACHE_READ_MULTIPLIER,
                    cache_write_multiplier: CACHE_WRITE_MULTIPLIER,
                    cache_write_1h_multiplier: CACHE_WRITE_1H_MULTIPLIER,
                    long_context_threshold: None, // disabled — this is the mutation
                    long_context_input_per_mtok: Some(2.50),
                    long_context_output_per_mtok: Some(10.0),
                },
            )
            .cost_usd_with_cache(
                "g/pro",
                TokenUse {
                    input: 200_001,
                    ..TokenUse::default()
                },
            )
            .unwrap();
        assert!(
            flat < above,
            "flat rate {flat} must be below tiered {above}"
        );
    }

    /// Long-context tiering applies to the sum (input + cache_write + cache_read), not just input.
    #[test]
    fn long_context_threshold_counts_all_input_tokens() {
        let t = PriceTable::new().with_override(
            "g/pro",
            ModelPrice {
                input_per_mtok: 1.25,
                output_per_mtok: 10.0,
                cache_read_multiplier: CACHE_READ_MULTIPLIER,
                cache_write_multiplier: CACHE_WRITE_MULTIPLIER,
                cache_write_1h_multiplier: CACHE_WRITE_1H_MULTIPLIER,
                long_context_threshold: Some(200_000),
                long_context_input_per_mtok: Some(2.50),
                long_context_output_per_mtok: None, // falls back to 10.0
            },
        );
        // 10k uncached + 200k cache-read = 210k total → long-context tier
        let tiered = t
            .cost_usd_with_cache(
                "g/pro",
                TokenUse {
                    input: 10_000,
                    cache_read: 200_000,
                    ..TokenUse::default()
                },
            )
            .unwrap();
        // All tokens priced at tiered rate (2.50/M input):
        // 10k input * 2.50 + 200k cache_read * 2.50 * 0.1 = 0.025 + 0.05 = 0.075
        assert!((tiered - 0.075).abs() < 1e-9, "got {tiered}");
    }

    /// One call that exercises every billing dimension simultaneously:
    /// cache reads, 5-minute cache writes, 1-hour cache writes, and a long-context tier.
    ///
    /// Hand-computed expected value:
    ///   model: $2/M input, $8/M output, cache_read×0.1, cache_write×1.25, cache_write_1h×2.0
    ///   long-context threshold: 200_000 tokens; long-context rates: $4/M input, $10/M output
    ///
    ///   tokens: input=50_000, cache_read=160_000, cache_write=30_000 (of which 10_000 are 1-hour)
    ///           output=20_000
    ///
    ///   total_input = 50_000 + 30_000 + 160_000 = 240_000  → exceeds threshold → tiered rates
    ///
    ///   cost = 50_000/1M * $4           [input at tiered rate]
    ///        + 20_000/1M * $10          [output at tiered rate]
    ///        + 20_000/1M * $4 * 1.25    [5-min cache writes at tiered rate]
    ///        + 10_000/1M * $4 * 2.0     [1-hour cache writes at tiered rate]
    ///        + 160_000/1M * $4 * 0.1   [cache reads at tiered rate]
    ///       = 0.200 + 0.200 + 0.100 + 0.080 + 0.064
    ///       = 0.644
    #[test]
    fn combined_cache_and_long_context_tier() {
        let t = PriceTable::new().with_override(
            "m/x",
            ModelPrice {
                input_per_mtok: 2.0,
                output_per_mtok: 8.0,
                cache_read_multiplier: 0.1,
                cache_write_multiplier: 1.25,
                cache_write_1h_multiplier: 2.0,
                long_context_threshold: Some(200_000),
                long_context_input_per_mtok: Some(4.0),
                long_context_output_per_mtok: Some(10.0),
            },
        );
        let tokens = TokenUse {
            input: 50_000,
            cache_write: 30_000,
            cache_write_1h: 10_000,
            cache_read: 160_000,
            output: 20_000,
        };
        let cost = t.cost_usd_with_cache("m/x", tokens).unwrap();
        // See hand-computed breakdown in the doc comment above.
        assert!((cost - 0.644).abs() < 1e-9, "got {cost}");

        // Mutation-check: disabling the threshold puts us at base rates.
        // cost_base = 50k/M*2 + 20k/M*8 + 20k/M*2*1.25 + 10k/M*2*2 + 160k/M*2*0.1
        //           = 0.1 + 0.16 + 0.05 + 0.04 + 0.032 = 0.382
        let flat = PriceTable::new()
            .with_override(
                "m/x",
                ModelPrice {
                    input_per_mtok: 2.0,
                    output_per_mtok: 8.0,
                    cache_read_multiplier: 0.1,
                    cache_write_multiplier: 1.25,
                    cache_write_1h_multiplier: 2.0,
                    long_context_threshold: None, // mutation: disable tier
                    long_context_input_per_mtok: Some(4.0),
                    long_context_output_per_mtok: Some(10.0),
                },
            )
            .cost_usd_with_cache("m/x", tokens)
            .unwrap();
        assert!((flat - 0.382).abs() < 1e-9, "flat got {flat}");
        assert!(cost > flat, "tiered cost {cost} must exceed flat {flat}");
    }
}

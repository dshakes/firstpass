//! The bundled model catalog (ADR 0024): vendors' published prices and limits, as a dated snapshot.
//!
//! The data is `data/model-catalog.json`, compiled in. Every entry names the page it was read from
//! and the date it was read. An operator's `[[price]]` block always wins over it, and a model in
//! neither is still refused at parse.

use crate::cost::ModelPrice;
use jiff::civil::Date;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

/// One model's published price and limits, in USD per 1,000,000 tokens.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogEntry {
    /// `provider/model`, as a ladder names it.
    pub model: String,
    /// Input tokens.
    pub input_per_mtok: f64,
    /// Output tokens.
    pub output_per_mtok: f64,
    /// Prompt tokens served from cache. Absent when the vendor publishes no discount, and they are
    /// then billed as plain input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_per_mtok: Option<f64>,
    /// Prompt tokens written to cache. Absent when the vendor publishes no premium, and they are
    /// then billed as plain input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_per_mtok: Option<f64>,
    /// The same at the vendor's longer lifetime (Anthropic one hour, OpenAI twelve).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_1h_per_mtok: Option<f64>,
    /// The largest prompt billed at the rates above. A longer one is billed wholly at the two
    /// below, with the cache rates scaled along with the input rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context_threshold: Option<u64>,
    /// Input tokens above the threshold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context_input_per_mtok: Option<f64>,
    /// Output tokens above the threshold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context_output_per_mtok: Option<f64>,
    /// Context window in tokens, input plus output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    /// Most output tokens the vendor allows by default. Shown, not enforced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output: Option<u64>,
    /// The page the price was read from.
    pub source: String,
    /// The day it was read.
    pub as_of: Date,
    /// Something a user of this price has to know: a known disagreement with the vendor's page, a
    /// scheduled change, an endpoint the model needs. `firstpass doctor` warns with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl CatalogEntry {
    /// The entry as the price the cost model bills with.
    #[must_use]
    pub fn price(&self) -> ModelPrice {
        let of_input = |rate: Option<f64>| match rate {
            Some(r) if self.input_per_mtok > 0.0 => r / self.input_per_mtok,
            _ => 1.0,
        };
        let write = of_input(self.cache_write_per_mtok);
        ModelPrice {
            input_per_mtok: self.input_per_mtok,
            output_per_mtok: self.output_per_mtok,
            cache_read_multiplier: of_input(self.cache_read_per_mtok),
            cache_write_multiplier: write,
            cache_write_1h_multiplier: self
                .cache_write_1h_per_mtok
                .map_or(write, |r| of_input(Some(r))),
            long_context_threshold: self.long_context_threshold,
            long_context_input_per_mtok: self.long_context_input_per_mtok,
            long_context_output_per_mtok: self.long_context_output_per_mtok,
        }
    }
}

/// Fails closed: were the file unreadable the catalog would be empty and every ladder naming it
/// refused at parse. The tests below keep that from being shipped.
static CATALOG: LazyLock<Vec<CatalogEntry>> = LazyLock::new(|| {
    let mut entries: Vec<CatalogEntry> =
        serde_json::from_str(include_str!("../data/model-catalog.json")).unwrap_or_default();
    entries.sort_by(|a, b| a.model.cmp(&b.model));
    entries
});

/// Every entry, sorted by model.
#[must_use]
pub fn entries() -> &'static [CatalogEntry] {
    &CATALOG
}

/// The entry for exactly this `provider/model`.
#[must_use]
pub fn get(model: &str) -> Option<&'static CatalogEntry> {
    let ix = CATALOG
        .binary_search_by(|e| e.model.as_str().cmp(model))
        .ok()?;
    CATALOG.get(ix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_file_parses_and_every_entry_is_priced_sourced_and_dated() {
        // Read directly: `entries()` would hide a parse error behind an empty list.
        let raw: Vec<CatalogEntry> =
            serde_json::from_str(include_str!("../data/model-catalog.json")).unwrap();
        assert_eq!(raw.len(), entries().len());
        assert!(!raw.is_empty());
        assert!(raw.is_sorted_by(|a, b| a.model < b.model), "sorted, unique");
        let mut seen = HashSet::new();
        for e in &raw {
            let m = &e.model;
            assert!(seen.insert(m), "duplicate {m}");
            assert!(crate::ModelRef::parse(m).is_ok(), "{m}");
            // A ladder strips `@high` and friends, so such an id could never be looked up.
            assert_eq!(crate::cost::split_rung(m), (m.as_str(), None, false));
            // Free output does occur (`scaledown/extract`); free input with paid output would be
            // a mistake.
            assert!(
                e.input_per_mtok > 0.0 || (e.input_per_mtok == 0.0 && e.output_per_mtok == 0.0),
                "{m}: input price"
            );
            assert!(e.output_per_mtok >= 0.0, "{m}: output price");
            // A long prompt never costs less, and both of its rates are stated.
            match (
                e.long_context_threshold,
                e.long_context_input_per_mtok,
                e.long_context_output_per_mtok,
            ) {
                (None, None, None) => {}
                (Some(t), Some(i), Some(o)) => {
                    assert!(
                        t > 0 && i >= e.input_per_mtok && o >= e.output_per_mtok,
                        "{m}"
                    );
                }
                _ => panic!("{m}: incomplete long-context tier"),
            }
            let p = e.price();
            for r in [p.cache_read_multiplier, p.cache_write_multiplier] {
                assert!(r.is_finite() && r >= 0.0, "{m}");
            }
            assert!(
                p.cache_read_multiplier <= 1.0,
                "{m}: a cache read is no dearer than input"
            );
            assert!(
                e.context_window != Some(0) && e.max_output != Some(0),
                "{m}"
            );
            assert!(e.source.starts_with("https://"), "{m}: no source page");
            assert!(e.as_of.year() >= 2026, "{m}");
        }
    }

    #[test]
    fn a_rate_the_vendor_does_not_publish_bills_as_plain_input() {
        let e = CatalogEntry {
            model: "a/b".to_owned(),
            input_per_mtok: 2.0,
            output_per_mtok: 4.0,
            cache_read_per_mtok: None,
            cache_write_per_mtok: None,
            cache_write_1h_per_mtok: None,
            long_context_threshold: None,
            long_context_input_per_mtok: None,
            long_context_output_per_mtok: None,
            context_window: None,
            max_output: None,
            source: String::new(),
            as_of: Date::constant(2026, 1, 1),
            note: None,
        };
        let cost = e.price().cost_with_cache(crate::TokenUse {
            cache_read: 1_000_000,
            cache_write: 1_000_000,
            cache_write_1h: 500_000,
            ..Default::default()
        });
        assert!((cost - 4.0).abs() < 1e-9, "{cost}");
    }
}

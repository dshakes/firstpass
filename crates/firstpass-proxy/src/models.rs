//! `firstpass models`, and the startup and `doctor` warnings about catalog prices (ADR 0024).
//!
//! `firstpass-core` has no clock, so "how old" is decided here.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use firstpass_core::config::Config;
use firstpass_core::cost::split_rung;
use firstpass_core::{PriceSource, PriceTable, catalog};
use jiff::civil::Date;
use serde_json::{Value, json};

use crate::provider_cli::Output;

/// A catalog price read longer ago than this is worth a warning. Vendors change list prices a few
/// times a year, so a quarter is about when one is likelier than not to need another look.
pub const STALE_DAYS: i64 = 90;

/// `firstpass models --help`.
pub const USAGE: &str = "\
firstpass models [--provider NAME] [--json]
    Every model with a known price: rates per 1M tokens, context window, where the
    price came from and the date it was read. [[price]] blocks of the loaded config
    replace the bundled catalog's entries.
firstpass models check <provider/model> [--json]
    One model or ladder rung. Exit 0 it has a price, 1 it does not, 2 usage.

Nothing is fetched: the catalog is a dated snapshot compiled into this binary.
";

/// Whole days from `as_of` to `today`.
fn age_days(as_of: Date, today: Date) -> i64 {
    as_of
        .until(today)
        .map_or(0, |span| i64::from(span.get_days()))
}

/// Every configured model whose catalog price is stale or carries a note, with what to say about
/// it. Models priced by `[[price]]` never appear: that number is the operator's.
#[must_use]
pub fn concerns(config: &Config, today: Date) -> BTreeMap<String, String> {
    let prices = config.price_table();
    let mut out = BTreeMap::new();
    for rung in config.configured_models() {
        let Some(PriceSource::Catalog(e)) = prices.source(rung) else {
            continue;
        };
        let age = age_days(e.as_of, today);
        let stale = (age > STALE_DAYS).then(|| {
            format!(
                "price read {age} days ago ({}); compare it with {} and set [[price]] if it changed",
                e.as_of, e.source
            )
        });
        let said: Vec<String> = stale.into_iter().chain(e.note.clone()).collect();
        if !said.is_empty() {
            out.insert(split_rung(rung).0.to_owned(), said.join(". "));
        }
    }
    out
}

/// Log [`concerns`] at startup and after a reload.
pub(crate) fn announce(config: &Config) {
    for (model, why) in concerns(config, crate::sunset::today()) {
        tracing::warn!(%model, "catalog price: {why}");
    }
}

/// Run `firstpass models <args>` against the prices in force.
#[must_use]
pub fn run(args: &[String], prices: &PriceTable, today: Date) -> Output {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let json = args.contains(&"--json");
    let rest: Vec<&str> = args.into_iter().filter(|a| *a != "--json").collect();
    let (stdout, code) = match rest[..] {
        [] => (list(prices, None, json, today), 0),
        ["--provider", p] if !p.starts_with('-') => (list(prices, Some(p), json, today), 0),
        ["check", model] if !model.starts_with('-') => check(prices, model, json, today),
        ["--help" | "-h"] => (USAGE.to_owned(), 0),
        _ => {
            return Output {
                stdout: String::new(),
                stderr: USAGE.to_owned(),
                code: 2,
            };
        }
    };
    Output {
        stdout,
        stderr: String::new(),
        code,
    }
}

fn describe(prices: &PriceTable, model: &str, today: Date) -> Option<Value> {
    let (p, source) = (prices.get(model)?, prices.source(model)?);
    let mut v = json!({
        "model": model,
        "price": p,
        "context_window": prices.context_window(model),
        "price_source": source.to_string(),
    });
    if let PriceSource::Catalog(e) = source {
        v["max_output"] = json!(e.max_output);
        v["source"] = json!(e.source);
        v["as_of"] = json!(e.as_of);
        v["age_days"] = json!(age_days(e.as_of, today));
        v["note"] = json!(e.note);
    }
    Some(v)
}

fn list(prices: &PriceTable, provider: Option<&str>, json: bool, today: Date) -> String {
    let mut models: Vec<&str> = catalog::entries()
        .iter()
        .map(|e| e.model.as_str())
        .chain(prices.overridden())
        .filter(|m| provider.is_none_or(|p| m.split_once('/').is_some_and(|(have, _)| have == p)))
        .collect();
    models.sort_unstable();
    models.dedup();
    if json {
        let all: Vec<Value> = models
            .iter()
            .filter_map(|m| describe(prices, m, today))
            .collect();
        return format!("{}\n", json!({ "models": all }));
    }
    let width = models.iter().map(|m| m.len()).max().unwrap_or(0);
    let mut out = format!(
        "{:<width$} {:>9} {:>9} {:>9}  PRICE FROM\n",
        "MODEL", "IN $/M", "OUT $/M", "CONTEXT"
    );
    for m in &models {
        let (Some(p), Some(source)) = (prices.get(m), prices.source(m)) else {
            continue;
        };
        let context = prices
            .context_window(m)
            .map_or_else(|| "-".to_owned(), |c| c.to_string());
        let _ = writeln!(
            out,
            "{m:<width$} {:>9} {:>9} {context:>9}  {source}",
            p.input_per_mtok, p.output_per_mtok
        );
    }
    let _ = writeln!(
        out,
        "\n{} models. Catalog prices are vendors' list prices on the date shown; a [[price]] block \
         overrides one. `firstpass models check <model>` shows the page it was read from.",
        models.len()
    );
    out
}

fn check(prices: &PriceTable, model: &str, json: bool, today: Date) -> (String, i32) {
    let found = describe(prices, model, today);
    let code = i32::from(found.is_none());
    if json {
        let v = found.unwrap_or_else(|| json!({ "model": model, "price": null }));
        return (format!("{v}\n"), code);
    }
    let (Some(p), Some(source)) = (prices.get(model), prices.source(model)) else {
        return (
            format!(
                "{model}: no price. A ladder that names it is refused until the config has:\n\n\
                 [[price]]\nmodel = {model:?}\ninput_per_mtok =    # USD per 1M tokens; 0.0 only \
                 for a model you host\noutput_per_mtok =\n"
            ),
            code,
        );
    };
    let mut out = format!(
        "{model}\n  input        ${}/M\n  output       ${}/M\n  cache read   {:.3}x input\n  \
         cache write  {:.3}x input\n",
        p.input_per_mtok, p.output_per_mtok, p.cache_read_multiplier, p.cache_write_multiplier
    );
    if let Some(t) = p.long_context_threshold {
        let _ = writeln!(
            out,
            "  prompts over {t} tokens: ${}/M in, ${}/M out",
            p.long_context_input_per_mtok.unwrap_or(p.input_per_mtok),
            p.long_context_output_per_mtok.unwrap_or(p.output_per_mtok)
        );
    }
    let context = prices
        .context_window(model)
        .map_or_else(|| "unknown".to_owned(), |c| format!("{c} tokens"));
    let _ = writeln!(out, "  context      {context}");
    match source {
        PriceSource::Operator => out.push_str("  price from   your [[price]] block\n"),
        PriceSource::Catalog(e) => {
            let age = age_days(e.as_of, today);
            let _ = writeln!(out, "  price from   {}", e.source);
            let _ = writeln!(out, "  read on      {} ({age} days ago)", e.as_of);
            if age > STALE_DAYS {
                let _ = writeln!(
                    out,
                    "  stale        older than {STALE_DAYS} days; check the page"
                );
            }
            if let Some(note) = &e.note {
                let _ = writeln!(out, "  note         {note}");
            }
        }
    }
    (out, code)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: Date = Date::constant(2026, 12, 24);

    fn models(args: &[&str], prices: &PriceTable) -> Output {
        let args: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
        run(&args, prices, DAY)
    }

    fn config(price: &str) -> Config {
        Config::parse(&format!(
            "[[route]]\nmatch = {{}}\nmode = \"enforce\"\n\
             ladder = [\"openai/gpt-6-luna@low\", \"openai/gpt-6.2-sol\"]\n\
             gates = [\"non-empty\"]\n{price}"
        ))
        .unwrap()
    }

    #[test]
    fn a_catalog_price_goes_stale_and_an_operator_price_does_not() {
        let as_of = catalog::get("openai/gpt-6-luna").unwrap().as_of;
        let after = |days: i64| as_of.checked_add(jiff::Span::new().days(days)).unwrap();
        let plain = config("");
        assert!(concerns(&plain, after(STALE_DAYS)).is_empty());
        let stale = concerns(&plain, after(STALE_DAYS + 1));
        assert_eq!(
            stale.keys().collect::<Vec<_>>(),
            ["openai/gpt-6-luna", "openai/gpt-6.2-sol"],
            "by base model"
        );
        assert!(stale["openai/gpt-6-luna"].contains("91 days ago"));

        let priced = config(
            "[[price]]\nmodel = \"openai/gpt-6-luna\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n",
        );
        let stale = concerns(&priced, after(STALE_DAYS + 1));
        assert_eq!(stale.keys().collect::<Vec<_>>(), ["openai/gpt-6.2-sol"]);
    }

    #[test]
    fn list_filters_by_provider_and_shows_operator_prices() {
        let prices = PriceTable::defaults().with_rates("ollama/mine", 0.0, 0.0, None);
        let all = models(&["--json"], &prices);
        let v: Value = serde_json::from_str(&all.stdout).unwrap();
        assert_eq!(
            v["models"].as_array().unwrap().len(),
            catalog::entries().len() + 1
        );
        let v: Value =
            serde_json::from_str(&models(&["--provider", "ollama", "--json"], &prices).stdout)
                .unwrap();
        assert_eq!(v["models"][0]["model"], "ollama/mine");
        assert_eq!(v["models"][0]["price_source"], "operator");
        assert_eq!(v["models"].as_array().unwrap().len(), 1);
        let text = models(&["--provider", "openai"], &prices).stdout;
        assert!(text.contains("openai/gpt-6-luna") && !text.contains("anthropic/"));
    }

    #[test]
    fn check_answers_for_rungs_and_refuses_the_unknown() {
        let prices = PriceTable::defaults();
        let known = models(&["check", "anthropic/claude-haiku-4-5@high"], &prices);
        assert_eq!(known.code, 0);
        for part in ["$1/M", "$5/M", "200000 tokens", "https://", "read on"] {
            assert!(known.stdout.contains(part), "{part}: {}", known.stdout);
        }
        let unknown = models(&["check", "openai/no-such-model"], &prices);
        assert_eq!(unknown.code, 1);
        assert!(unknown.stdout.contains("[[price]]"));
        for bad in [
            &["check"][..],
            &["--provider"],
            &["nope"],
            &["check", "--x"],
        ] {
            assert_eq!(models(bad, &prices).code, 2, "{bad:?}");
        }
    }

    /// The counts in the README and the providers guide are the file's.
    #[test]
    fn the_counts_in_the_docs_are_the_catalogs() {
        let mut per_provider = BTreeMap::<&str, usize>::new();
        for e in catalog::entries() {
            *per_provider
                .entry(e.model.split_once('/').unwrap().0)
                .or_default() += 1;
        }
        let total = catalog::entries().len();
        let routed = per_provider["openrouter"];
        let (direct, vendors) = (total - routed, per_provider.len() - 1);
        let readme = include_str!("../../../README.md");
        let said =
            format!("{total} models ({direct} at {vendors} vendors, {routed} through OpenRouter)");
        assert!(readme.contains(&said), "README.md should say: {said}");
        let guide = include_str!("../../../docs/guide/providers.html").replace("\r\n", "\n");
        assert!(guide.contains(&format!("for {total} models")), "{total}");
        for (provider, n) in &per_provider {
            let row = format!("<tr><td><code>{provider}/*</code></td><td>{n}</td></tr>");
            assert!(guide.contains(&row), "providers.html should have {row}");
        }
    }
}

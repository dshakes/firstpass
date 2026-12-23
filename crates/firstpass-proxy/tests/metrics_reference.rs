//! `docs/observability/metrics.md` is the list of metrics this crate emits, and the shipped
//! dashboard and alert rules only query metrics on it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// `name → (type, labels)`.
type Metrics = BTreeMap<String, (String, BTreeSet<String>)>;

fn repo(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn read(path: &str) -> String {
    std::fs::read_to_string(repo(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The macro arguments: everything up to the parenthesis that closes `args`.
fn arguments(args: &str) -> &str {
    let mut depth = 1;
    let end = args.find(|c| {
        depth += match c {
            '(' => 1,
            ')' => -1,
            _ => 0,
        };
        depth == 0
    });
    &args[..end.expect("unbalanced macro call")]
}

fn quoted(s: &str) -> Option<&str> {
    s.trim().strip_prefix('"')?.strip_suffix('"')
}

/// Metrics emitted by one source file.
fn emitted(source: &str, out: &mut Metrics) {
    for kind in ["counter", "gauge", "histogram"] {
        for (at, open) in source.match_indices(&format!("{kind}!(")) {
            let args = arguments(&source[at + open.len()..]);
            let mut parts = args.split(',');
            let name = quoted(parts.next().unwrap())
                .unwrap_or_else(|| panic!("a metric name must be a literal: {args}"));
            let mut labels: BTreeSet<String> = parts
                .filter_map(|p| quoted(p.split_once("=>")?.0))
                .map(str::to_owned)
                .collect();
            if args.contains("&labels") {
                // The one call that passes a slice: read the keys from `let labels = [...]`.
                let list = source[..at].rsplit_once("let labels = [").unwrap().1;
                let list = &list[..list.find("];").unwrap()];
                labels.extend(
                    list.split('(')
                        .filter_map(|p| quoted(p.split_once(',')?.0))
                        .map(str::to_owned),
                );
            }
            let seen = out
                .entry(name.to_owned())
                .or_insert_with(|| (kind.to_owned(), BTreeSet::new()));
            assert_eq!(seen.0, kind, "{name} is emitted as two types");
            seen.1.extend(labels);
        }
    }
}

fn in_code() -> Metrics {
    let mut files = Vec::new();
    sources(&repo("crates/firstpass-proxy/src"), &mut files);
    let mut out = Metrics::new();
    for f in files {
        // This module's tests record a metric to check the export format, not to emit it.
        let text = std::fs::read_to_string(&f).unwrap();
        let live = if f.ends_with("src/metrics.rs") {
            text.split("#[cfg(test)]").next().unwrap()
        } else {
            &text
        };
        emitted(live, &mut out);
    }
    out
}

fn in_reference() -> Metrics {
    let mut out = Metrics::new();
    for line in read("docs/observability/metrics.md").lines() {
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        let Some(name) = cells
            .get(1)
            .and_then(|c| c.strip_prefix('`')?.strip_suffix('`'))
        else {
            continue;
        };
        let labels = cells[3]
            .split(',')
            .map(|l| l.trim().trim_matches('`').to_owned())
            .filter(|l| !l.is_empty())
            .collect();
        assert!(!cells[4].is_empty(), "{name} has no description");
        let old = out.insert(name.to_owned(), (cells[2].to_owned(), labels));
        assert!(old.is_none(), "{name} is listed twice");
    }
    out
}

#[test]
fn the_reference_lists_exactly_what_the_code_emits() {
    let (code, page) = (in_code(), in_reference());
    assert!(code.len() > 50, "the scan found only {}", code.len());
    let gaps: Vec<String> = code
        .keys()
        .chain(page.keys())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .filter(|n| code.get(*n) != page.get(*n))
        .map(|n| format!("{n}: code {:?}, page {:?}", code.get(n), page.get(n)))
        .collect();
    assert!(
        gaps.is_empty(),
        "docs/observability/metrics.md is out of date:\n{}",
        gaps.join("\n")
    );
}

#[test]
fn the_dashboard_and_alerts_query_only_real_metrics() {
    let known = in_reference();
    for file in [
        "deploy/observability/grafana-firstpass.json",
        "deploy/observability/firstpass-alerts.yml",
    ] {
        let mut used = 0;
        for line in read(file).lines().filter(|l| !l.trim().starts_with('#')) {
            for word in line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                if !word.starts_with("firstpass_") {
                    continue;
                }
                let base = ["_count", "_sum"]
                    .iter()
                    .find_map(|s| word.strip_suffix(s))
                    .filter(|b| known.get(*b).is_some_and(|m| m.0 == "histogram"))
                    .unwrap_or(word);
                assert!(
                    known.contains_key(base),
                    "{file} queries {word}, never emitted"
                );
                used += 1;
            }
        }
        assert!(used > 10, "{file}: the scan found only {used}");
    }
}

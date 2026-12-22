//! Tamper-evident audit hash chain (SPEC §9).
//!
//! Every trace record carries the hash of the previous record (`prev_hash`), forming an
//! append-only chain: altering any past record changes its hash and breaks every link after
//! it. The chain is **re-derivable by an external auditor** from the stored records alone —
//! so hashing must not depend on struct field order or on which serde features are compiled
//! in. We achieve that by canonicalizing to sorted-key, whitespace-free JSON before hashing.
//!
//! A record hashes over its *entire* content **including** its own `prev_hash`, but **not**
//! any field holding its own hash (that would be circular) — hence trace records store
//! `prev_hash` only, and their own hash is derived on demand via [`record_hash`].

use crate::error::{Error, Result};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// The `prev_hash` of the first record in a chain: 64 hex zeros (SHA-256 width).
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Hex-encoded SHA-256 of arbitrary bytes.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Canonical JSON encoding of a value: object keys sorted lexicographically at every depth,
/// no insignificant whitespace.
///
/// Determinism notes: numbers are emitted by `serde_json` (shortest round-trip via `ryu`),
/// which is stable for a given `f64`. Inputs in this crate are finite and non-negative, so
/// signed-zero / non-finite edge cases do not arise.
///
/// # Errors
/// Returns [`Error::Json`] if the value cannot be represented as JSON.
pub fn canonical_json<T: Serialize>(value: &T) -> Result<String> {
    let v = serde_json::to_value(value)?;
    Ok(serde_json::to_string(&canonicalize(v))?)
}

/// Recursively rebuild a JSON value with object keys in sorted order. This is explicit
/// (rather than relying on `serde_json`'s default `BTreeMap`-backed map) so canonicalization
/// holds even if the `preserve_order` feature is enabled anywhere in the build graph.
fn canonicalize(v: Value) -> Value {
    match v {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .into_iter()
                .map(|(k, val)| (k, canonicalize(val)))
                .collect();
            let mut out = serde_json::Map::new();
            for (k, val) in sorted {
                out.insert(k, val);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(canonicalize).collect()),
        other => other,
    }
}

/// The hash of a record: `SHA-256` over its canonical JSON, hex-encoded.
///
/// # Errors
/// Returns [`Error::Json`] if the record cannot be serialized.
pub fn record_hash<T: Serialize>(record: &T) -> Result<String> {
    Ok(sha256_hex(canonical_json(record)?.as_bytes()))
}

/// A record that participates in the hash chain by exposing the previous record's hash.
pub trait Chained {
    /// The hash of the preceding record (or [`GENESIS_HASH`] for the first).
    fn prev_hash(&self) -> &str;
}

/// Verify that `records` form an unbroken chain starting from `genesis`.
///
/// For each record, its `prev_hash` must equal the hash of the record before it (or
/// `genesis` for the first). Any mismatch — a tampered payload or a re-linked record —
/// surfaces as [`Error::ChainBroken`] pointing at the first bad index.
///
/// # Errors
/// Returns [`Error::ChainBroken`] on the first broken link, or [`Error::Json`] if a record
/// cannot be serialized for hashing.
pub fn verify_chain<T: Serialize + Chained>(records: &[T], genesis: &str) -> Result<()> {
    let mut expected_prev = genesis.to_owned();
    for (i, rec) in records.iter().enumerate() {
        if rec.prev_hash() != expected_prev {
            return Err(Error::ChainBroken {
                index: i,
                detail: format!(
                    "prev_hash link mismatch: expected {expected_prev}, found {}",
                    rec.prev_hash()
                ),
            });
        }
        expected_prev = record_hash(rec)?;
    }
    Ok(())
}

/// Chain identifier of the decision-trace chain (one per database, spanning all tenants).
pub const TRACE_CHAIN: &str = "traces";
/// Chain identifier of the MCP tool-receipt chain.
pub const TOOL_RECEIPT_CHAIN: &str = "tool-receipts";
const CHECKPOINT_PREFIX: &str = "firstpass-checkpoint v1";

/// A published chain head: "record number `records` of `chain` hashed to `head_hash`".
///
/// [`verify_chain`] proves only that a chain is internally consistent, which whoever holds the
/// records can manufacture after rewriting or truncating them. A checkpoint kept somewhere that
/// holder does not control pins every record up to `records`.
///
/// Text form (its `Display`): `firstpass-checkpoint v1 <chain> <records> <head_hash>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkpoint {
    /// [`TRACE_CHAIN`] or [`TOOL_RECEIPT_CHAIN`].
    pub chain: String,
    /// 1-based position of the head record, i.e. the record count when it was taken.
    pub records: usize,
    /// [`record_hash`] of that record.
    pub head_hash: String,
}

/// How a chain compares with an earlier [`Checkpoint`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointStatus {
    /// The checkpointed record is unchanged (the chain may have grown since).
    Holds,
    /// The chain now has fewer records than the checkpoint saw.
    Truncated {
        /// Records present now.
        have: usize,
    },
    /// The record at the checkpointed position is not the one that was checkpointed.
    Rewritten {
        /// Hash of the record now at that position.
        found: String,
    },
}

impl Checkpoint {
    /// Checkpoint the head of `records`; `None` for an empty chain.
    ///
    /// # Errors
    /// [`Error::Json`] if the head record cannot be serialized.
    pub fn of<T: Serialize>(chain: &str, records: &[T]) -> Result<Option<Self>> {
        records
            .last()
            .map(|head| {
                Ok(Self {
                    chain: chain.to_owned(),
                    records: records.len(),
                    head_hash: record_hash(head)?,
                })
            })
            .transpose()
    }

    /// Parse the text form. Strict: a line that cannot be checked must not pass as checked.
    ///
    /// # Errors
    /// [`Error::BadCheckpoint`] for anything but a well-formed v1 line naming a known chain.
    pub fn parse(line: &str) -> Result<Self> {
        let bad = || Error::BadCheckpoint(line.to_owned());
        let rest = line
            .trim()
            .strip_prefix(CHECKPOINT_PREFIX)
            .filter(|r| r.starts_with(char::is_whitespace))
            .ok_or_else(bad)?;
        let [chain, records, head_hash] = rest.split_whitespace().collect::<Vec<_>>()[..] else {
            return Err(bad());
        };
        let records: usize = records.parse().map_err(|_| bad())?;
        let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
        if ![TRACE_CHAIN, TOOL_RECEIPT_CHAIN].contains(&chain)
            || records == 0
            || head_hash.len() != GENESIS_HASH.len()
            || !head_hash.bytes().all(hex)
        {
            return Err(bad());
        }
        Ok(Self {
            chain: chain.to_owned(),
            records,
            head_hash: head_hash.to_owned(),
        })
    }

    /// Compare against the chain as it is now. This checks only the checkpointed position; run
    /// [`verify_chain`] too, which is what ties the earlier records to it.
    ///
    /// # Errors
    /// [`Error::Json`] if the record cannot be serialized.
    pub fn check<T: Serialize>(&self, records: &[T]) -> Result<CheckpointStatus> {
        let Some(at) = self.records.checked_sub(1).and_then(|i| records.get(i)) else {
            return Ok(CheckpointStatus::Truncated {
                have: records.len(),
            });
        };
        let found = record_hash(at)?;
        Ok(if found == self.head_hash {
            CheckpointStatus::Holds
        } else {
            CheckpointStatus::Rewritten { found }
        })
    }
}

impl std::fmt::Display for Checkpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{CHECKPOINT_PREFIX} {} {} {}",
            self.chain, self.records, self.head_hash
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An auditor re-derives each hash from the STORED json text. serde_json's default float
    /// parser can land one ulp off the writer's f64 (real receipts carry costs like
    /// 0.00023999999999999998), so the re-derived hash differed and `firstpass verify` flagged an
    /// untouched chain. The `float_roundtrip` feature on the workspace dependency fixes it.
    #[test]
    fn float_text_round_trip_is_exact() {
        for n in 1..20_000_u32 {
            let x = f64::from(n) * 20.0 / 1e6 * 3.0 + f64::from(n) / 1e6 * 5.0;
            let text = serde_json::to_string(&x).unwrap();
            let back: f64 = serde_json::from_str(&text).unwrap();
            assert_eq!(x.to_bits(), back.to_bits(), "{text}");
        }
    }
    use serde::Serialize;
    use serde_json::json;

    #[test]
    fn canonical_json_sorts_keys_at_every_depth() {
        let v = json!({ "b": 1, "a": { "d": 4, "c": 3 }, "arr": [ { "y": 2, "x": 1 } ] });
        assert_eq!(
            canonical_json(&v).unwrap(),
            r#"{"a":{"c":3,"d":4},"arr":[{"x":1,"y":2}],"b":1}"#
        );
    }

    #[test]
    fn canonical_json_is_field_order_independent() {
        // Same logical content, different insertion order -> identical canonical form -> identical hash.
        let a = json!({ "x": 1, "y": 2 });
        let b = json!({ "y": 2, "x": 1 });
        assert_eq!(record_hash(&a).unwrap(), record_hash(&b).unwrap());
    }

    #[test]
    fn record_hash_is_deterministic_and_sensitive() {
        let a = json!({ "n": 1 });
        assert_eq!(record_hash(&a).unwrap(), record_hash(&a).unwrap());
        assert_ne!(
            record_hash(&a).unwrap(),
            record_hash(&json!({ "n": 2 })).unwrap()
        );
    }

    #[derive(Serialize)]
    struct Rec {
        prev_hash: String,
        n: u64,
    }
    impl Chained for Rec {
        fn prev_hash(&self) -> &str {
            &self.prev_hash
        }
    }

    fn build_chain(payloads: &[u64]) -> Vec<Rec> {
        let mut prev = GENESIS_HASH.to_owned();
        let mut out = Vec::new();
        for &n in payloads {
            let rec = Rec {
                prev_hash: prev.clone(),
                n,
            };
            prev = record_hash(&rec).unwrap();
            out.push(rec);
        }
        out
    }

    #[test]
    fn valid_chain_verifies() {
        let chain = build_chain(&[10, 20, 30]);
        assert!(verify_chain(&chain, GENESIS_HASH).is_ok());
    }

    #[test]
    fn tampering_payload_breaks_the_next_link() {
        let mut chain = build_chain(&[10, 20, 30]);
        chain[1].n = 999; // alter middle record's content
        match verify_chain(&chain, GENESIS_HASH) {
            Err(Error::ChainBroken { index, .. }) => assert_eq!(index, 2),
            other => panic!("expected ChainBroken at 2, got {other:?}"),
        }
    }

    #[test]
    fn relinking_a_prev_hash_is_detected() {
        let mut chain = build_chain(&[10, 20, 30]);
        chain[1].prev_hash = GENESIS_HASH.to_owned(); // forge the link itself
        match verify_chain(&chain, GENESIS_HASH) {
            Err(Error::ChainBroken { index, .. }) => assert_eq!(index, 1),
            other => panic!("expected ChainBroken at 1, got {other:?}"),
        }
    }

    #[test]
    fn checkpoint_survives_growth_and_catches_truncation_and_rewrite() {
        let cp = Checkpoint::of(TRACE_CHAIN, &build_chain(&[10, 20, 30]))
            .unwrap()
            .unwrap();
        assert_eq!(Checkpoint::parse(&cp.to_string()).unwrap(), cp);
        let grown = build_chain(&[10, 20, 30, 40]);
        assert_eq!(cp.check(&grown).unwrap(), CheckpointStatus::Holds);
        assert_eq!(
            cp.check(&build_chain(&[10, 20])).unwrap(),
            CheckpointStatus::Truncated { have: 2 }
        );
        // Rewrite an early record and re-link everything after it: plain verification passes.
        let forged = build_chain(&[10, 99, 30, 40]);
        assert!(verify_chain(&forged, GENESIS_HASH).is_ok());
        assert!(matches!(
            cp.check(&forged).unwrap(),
            CheckpointStatus::Rewritten { .. }
        ));
        assert!(Checkpoint::of::<Rec>(TRACE_CHAIN, &[]).unwrap().is_none());
    }

    #[test]
    fn malformed_checkpoint_lines_are_rejected() {
        let h = "a".repeat(64);
        assert!(Checkpoint::parse(&format!("  firstpass-checkpoint v1 traces 1 {h}\n")).is_ok());
        for line in [
            String::new(),
            format!("firstpass-checkpoint v2 traces 1 {h}"),
            format!("firstpass-checkpoint v1traces 1 {h}"),
            format!("firstpass-checkpoint v1 other 1 {h}"),
            format!("firstpass-checkpoint v1 traces 0 {h}"),
            format!("firstpass-checkpoint v1 traces -1 {h}"),
            format!("firstpass-checkpoint v1 traces 1 {h} extra"),
            format!("firstpass-checkpoint v1 traces 1 {}", &h[1..]),
            format!("firstpass-checkpoint v1 traces 1 {}", "A".repeat(64)),
            "firstpass-checkpoint v1 traces 1".to_owned(),
        ] {
            assert!(
                matches!(Checkpoint::parse(&line), Err(Error::BadCheckpoint(_))),
                "{line:?}"
            );
        }
    }
}

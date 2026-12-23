//! BYOK metering for observe passthrough (#284).
//!
//! A caller that brings its own provider key is attributed by a salted hash of the credential that
//! path actually forwards upstream — the raw key is never stored or logged. Each metered response
//! emits a receipt hash-chained to the previous receipt for the same key on the same UTC day.
//! With `[budget] per_day_usd` set, a [`crate::budget::Hold`] reserves against this meter before
//! each call.

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};

use axum::http::HeaderMap;
use firstpass_core::Trace;
use firstpass_core::hashchain::{Chained, GENESIS_HASH, record_hash};
use serde::Serialize;
use tokio::task::JoinHandle;

use crate::store::{DaySpend, StoreError, day_spend, drop_unsalted_days, save_day_spend};

/// Credential headers per passthrough path, first present wins. Only headers that path forwards
/// upstream count, so a stray header cannot move the request onto another key's budget.
/// Anthropic authenticates with `x-api-key`, falling back to `Authorization: Bearer` (OAuth).
pub const ANTHROPIC_CREDS: &[&str] = &["x-api-key", "authorization"];
/// OpenAI(-compatible) authenticates with `Authorization: Bearer` only.
pub const OPENAI_CREDS: &[&str] = &["authorization"];
/// Gemini: only `x-goog-api-key` is forwarded (a `?key=` is moved there before forwarding).
pub const GEMINI_CREDS: &[&str] = &["x-goog-api-key"];

/// Distinct keys metered per UTC day. A new key beyond this is refused when a cap is configured
/// (fail closed: evicting would hand the evicted key a fresh budget) and left unmetered otherwise.
pub const MAX_KEYS_PER_DAY: usize = 10_000;

/// Attribution id for the credential in the first present header of `creds`, or `None`
/// when there is none. An RFC 6750 `Bearer` scheme is matched case-insensitively and surrounding
/// whitespace is trimmed, so `bearer  tok` and `Bearer tok` are the same key. `salt` is
/// `FIRSTPASS_PROMPT_SALT`: without it, nobody who reads the id can check a guess at the key.
#[must_use]
pub fn key_hash(salt: &str, headers: &HeaderMap, creds: &[&str]) -> Option<String> {
    let v = creds.iter().find_map(|h| headers.get(*h))?;
    let v = String::from_utf8_lossy(v.as_bytes());
    let v = v.trim();
    let v = match v.split_once(char::is_whitespace) {
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case("bearer") => rest.trim(),
        _ if v.eq_ignore_ascii_case("bearer") => "",
        _ => v,
    };
    // The label keeps it apart from the hash of a prompt that is just this key.
    (!v.is_empty()).then(|| {
        let id = crate::proxy::prompt_hash(salt, format!("caller key\0{v}").as_bytes());
        format!("key:{id}")
    })
}

/// One metered passthrough response for a key. Hash = `record_hash` over the canonical JSON of
/// these fields (including `prev_hash`), so the chain re-derives exactly like the trace chain.
/// The chain is per `(key_hash, day)`: each key's first receipt of a UTC day links to genesis.
#[derive(Debug, Clone, Serialize)]
pub struct Receipt {
    /// [`key_hash`] of the caller's key.
    pub key_hash: String,
    /// The audit trace this receipt meters.
    pub trace_id: String,
    /// UTC day number (`unix_seconds / 86400`) the spend counts against.
    pub day: i64,
    /// Model reported for the call (empty when unknown).
    pub model: String,
    /// Billable input tokens (uncached + cache read + cache write), from the upstream usage block.
    pub in_tokens: u64,
    /// Output tokens.
    pub out_tokens: u64,
    /// USD cost of this response.
    pub cost_usd: f64,
    /// This key's running spend for `day`, including this response.
    pub day_spent_usd: f64,
    /// Hash of this key's previous receipt today, or [`GENESIS_HASH`].
    pub prev_hash: String,
}

impl Chained for Receipt {
    fn prev_hash(&self) -> &str {
        &self.prev_hash
    }
}

/// The key a request is metered against and what is reserved for it, which [`ByokMeter::record`]
/// releases and replaces with the actual cost.
#[derive(Debug, Clone)]
pub struct Admit {
    key: String,
    tenant: String,
    reserved_usd: f64,
}

impl Admit {
    /// An admission holding nothing yet, grown by [`ByokMeter::hold`].
    pub(crate) fn new(tenant: &str, key: String) -> Self {
        Self {
            key,
            tenant: tenant.to_owned(),
            reserved_usd: 0.0,
        }
    }
}

/// One principal's spend for the current UTC day. The admit/settle arithmetic is shared with the
/// virtual-key meter (ADR 0017 D4) so the two budgets cannot drift apart.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct Tally {
    /// Settled spend today.
    pub(crate) spent: f64,
    /// Estimates held for admitted, unsettled requests.
    pub(crate) reserved: f64,
    /// Cost of the last settled request with a positive cost.
    pub(crate) last_cost: f64,
}

impl Tally {
    /// Release a `reserved` estimate and debit the actual `cost` (already [`billable`]).
    pub(crate) fn settle(&mut self, reserved: f64, cost: f64) {
        self.reserved = (self.reserved - reserved).max(0.0);
        self.spent += cost;
        if cost > 0.0 {
            self.last_cost = cost;
        }
    }
}

/// A trace's cost as a debit: finite and positive, else 0.
pub(crate) fn billable(cost: f64) -> f64 {
    if cost.is_finite() && cost > 0.0 {
        cost
    } else {
        0.0
    }
}

#[derive(Debug)]
struct Entry {
    t: Tally,
    head: String,
}

#[derive(Debug, Default)]
struct Ledger {
    day: i64,
    keys: HashMap<String, Entry>,
    /// Distinct keys first seen from each tenant today, so one tenant cannot fill the table.
    per_tenant: HashMap<String, usize>,
    log: Option<DayLog>,
}

/// Totals on their way to the store, latest per principal: a slow disk makes them late, never lost
/// or piled up.
type Pending = Arc<Mutex<HashMap<String, DaySpend>>>;

/// The ledger's end of [`store_days`].
#[derive(Debug)]
struct DayLog {
    pending: Pending,
    wake: SyncSender<()>,
}

/// Store totals as they change, until the meter is dropped. Runs on a blocking thread.
fn store_days(mut conn: rusqlite::Connection, pending: &Pending, changed: &Receiver<()>) {
    let mut open = true;
    while open {
        // After the last sender is gone, once more for what it left.
        open = changed.recv().is_ok();
        let lock = || pending.lock().unwrap_or_else(PoisonError::into_inner);
        let rows = std::mem::take(&mut *lock());
        if let Err(err) = save_day_spend(&mut conn, rows.values()) {
            tracing::error!(%err, "day spend not stored; trying again with the next request");
            let mut now = lock();
            for (key, row) in rows {
                now.entry(key).or_insert(row);
            }
        }
    }
}

impl Ledger {
    /// A new UTC day drops every key with nothing in flight: spend resets and the map cannot grow
    /// across days. A call still in flight will be debited to the new day, so that day holds its
    /// reservation. Monotonic: a late trace from an earlier day is debited to the current day
    /// rather than rolling the ledger back and wiping it.
    fn roll(&mut self, today: i64) {
        if today > self.day {
            self.day = today;
            self.keys.retain(|_, e| {
                let t = Tally {
                    reserved: e.t.reserved,
                    ..Tally::default()
                };
                *e = Entry {
                    t,
                    head: GENESIS_HASH.to_owned(),
                };
                t.reserved > 0.0
            });
            self.per_tenant.clear();
        }
    }

    /// Whether `tenant` may be metered on `key`: a known key, or room for one more of its own.
    fn admits(&mut self, tenant: &str, key: &str) -> bool {
        if self.keys.contains_key(key) {
            return true;
        }
        let n = self.per_tenant.entry(tenant.to_owned()).or_default();
        if *n >= MAX_KEYS_PER_DAY {
            return false;
        }
        *n += 1;
        true
    }

    fn entry(&mut self, key: &str) -> &mut Entry {
        self.keys.entry(key.to_owned()).or_insert_with(|| Entry {
            t: Tally::default(),
            head: GENESIS_HASH.to_owned(),
        })
    }

    /// Hand `admit`'s new total to the store. Call after every change to `spent`.
    fn log_spend(&self, admit: &Admit) {
        let (Some(log), Some(e)) = (&self.log, self.keys.get(&admit.key)) else {
            return;
        };
        if e.t.spent <= 0.0 {
            return;
        }
        let row = DaySpend {
            day: self.day,
            principal: admit.key.clone(),
            tenant: admit.tenant.clone(),
            spent: e.t.spent,
        };
        let mut pending = log.pending.lock().unwrap_or_else(PoisonError::into_inner);
        pending.insert(admit.key.clone(), row);
        drop(pending);
        // Full: a wake-up is already waiting, and it will see this row.
        let _ = log.wake.try_send(());
    }
}

/// Per-key daily spend, in-flight reservations, and receipt-chain heads.
/// [`ByokMeter::stored`] keeps today's spend across restarts; `default()` is in memory only.
// ponytail: receipts are log events, not stored rows, so a restart starts each key's chain at
// genesis. Store them if that chain is ever audited.
#[derive(Debug, Default)]
pub struct ByokMeter {
    inner: Mutex<Ledger>,
}

impl ByokMeter {
    /// A meter that starts from what `conn`'s store says was spent today and writes every change
    /// back to it. The task ends, with everything stored, once the meter is dropped.
    ///
    /// # Errors
    /// [`StoreError`] when today's spend cannot be read: starting from zero would lift the cap.
    pub fn stored(
        conn: rusqlite::Connection,
        now: jiff::Timestamp,
    ) -> Result<(Self, JoinHandle<()>), StoreError> {
        // In WAL mode this skips the fsync per write. A killed process loses nothing by it; a power
        // cut can lose the last moments.
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        drop_unsalted_days(&conn)?;
        let meter = Self::default();
        for r in day_spend(&conn, crate::shadow::day_of(now))? {
            meter.seed(&r.principal, &r.tenant, r.spent, now);
        }
        let (wake, changed) = sync_channel(1);
        let pending = Pending::default();
        meter
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .log = Some(DayLog {
            pending: pending.clone(),
            wake,
        });
        let task = tokio::task::spawn_blocking(move || store_days(conn, &pending, &changed));
        Ok((meter, task))
    }

    /// Meter a request on `key` with no cap: `None` when `tenant` already has
    /// [`MAX_KEYS_PER_DAY`] keys today, and the request goes unmetered.
    pub fn admit(&self, tenant: &str, key: String, now: jiff::Timestamp) -> Option<Admit> {
        let mut g = self.inner.lock().ok()?;
        g.roll(crate::shadow::day_of(now));
        g.admits(tenant, &key).then(|| Admit::new(tenant, key))
    }

    /// Set `admit`'s reservation to `to` if that fits under `cap` beside everyone else's spend
    /// and reservations. Refuses on a poisoned lock or past [`MAX_KEYS_PER_DAY`].
    pub(crate) fn hold(&self, admit: &mut Admit, to: f64, cap: f64, now: jiff::Timestamp) -> bool {
        let Ok(mut g) = self.inner.lock() else {
            return false;
        };
        g.roll(crate::shadow::day_of(now));
        if !g.admits(&admit.tenant, &admit.key) {
            tracing::warn!(tenant = %admit.tenant, "too many distinct keys metered today: refused");
            return false;
        }
        let mine = admit.reserved_usd;
        let e = g.entry(&admit.key);
        let others = (e.t.spent + e.t.reserved - mine).max(0.0);
        if others >= cap || others + to > cap {
            return false;
        }
        e.t.reserved = (e.t.reserved - mine).max(0.0) + to;
        admit.reserved_usd = to;
        true
    }

    /// Release `admit`'s reservation and debit `usd`, with no receipt.
    pub(crate) fn settle(&self, admit: &Admit, usd: f64) {
        if let Ok(mut g) = self.inner.lock() {
            g.entry(&admit.key).t.settle(admit.reserved_usd, usd);
            g.log_spend(admit);
        }
    }

    /// Debit `usd` to `admit`'s key with no receipt: spend the proxy cannot measure.
    pub(crate) fn charge(&self, admit: &Admit, usd: f64) {
        if usd > 0.0
            && let Ok(mut g) = self.inner.lock()
        {
            g.entry(&admit.key).t.spent += usd;
            g.log_spend(admit);
        }
    }

    /// Boot re-seed: add `usd` already spent today on `key` for `tenant` without issuing a receipt.
    ///
    /// Only positive amounts are accepted; zero or negative are ignored.
    /// The key is registered even if it is new, so the cap can fire on the first post-restart
    /// request. No receipt chain entry is written — the chain resets from genesis after a restart.
    pub fn seed(&self, key: &str, tenant: &str, usd: f64, now: jiff::Timestamp) {
        if usd <= 0.0 {
            return;
        }
        let Ok(mut g) = self.inner.lock() else {
            return;
        };
        g.roll(crate::shadow::day_of(now));
        if g.admits(tenant, key) {
            g.entry(key).t.spent += usd;
        }
    }

    /// Release `admit`'s reservation, debit `trace`'s actual cost, extend the key's receipt chain,
    /// and return the receipt.
    pub fn record(&self, admit: &Admit, trace: &Trace) -> Option<Receipt> {
        let mut g = self.inner.lock().ok()?;
        g.roll(crate::shadow::day_of(trace.ts));
        let day = g.day;
        let cost = billable(trace.final_.total_cost_usd);
        let e = g.entry(&admit.key);
        e.t.settle(admit.reserved_usd, cost);
        let a = trace.attempts.last();
        let receipt = Receipt {
            key_hash: admit.key.clone(),
            trace_id: trace.trace_id.to_string(),
            day,
            model: a.map(|a| a.model.clone()).unwrap_or_default(),
            in_tokens: trace
                .attempts
                .iter()
                .map(firstpass_core::Attempt::billable_input)
                .sum(),
            out_tokens: trace.attempts.iter().map(|a| a.out_tokens).sum(),
            cost_usd: cost,
            day_spent_usd: e.t.spent,
            prev_hash: e.head.clone(),
        };
        let head = record_hash(&receipt).ok();
        if let Some(head) = &head {
            e.head.clone_from(head);
        }
        g.log_spend(admit);
        head.map(|_| receipt)
    }
}

/// Meter a passthrough trace and emit its receipt as a structured event. Error traces (no
/// upstream usage) still get a receipt, so the chain has no gaps and the reservation is released.
pub(crate) fn meter(meter: &ByokMeter, admit: &Admit, trace: &Trace) {
    if let Some(r) = meter.record(admit, trace) {
        let receipt = serde_json::to_string(&r).unwrap_or_default();
        tracing::info!(target: "firstpass::byok", %receipt, "byok receipt");
    }
}

#[cfg(test)]
impl ByokMeter {
    /// Settled spend today, over every key.
    pub(crate) fn spent(&self) -> f64 {
        let g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        g.keys.values().map(|e| e.t.spent).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hdr(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(*k, v.parse().unwrap());
        }
        h
    }

    #[test]
    fn key_hash_normalizes_bearer_case_and_whitespace_and_never_echoes_the_key() {
        let of =
            |key: &str| key_hash("salt", &hdr(&[("x-api-key", key)]), ANTHROPIC_CREDS).unwrap();
        let want = of("sk-test-123");
        let other = key_hash(
            "other",
            &hdr(&[("x-api-key", "sk-test-123")]),
            ANTHROPIC_CREDS,
        );
        assert_ne!(other.as_ref(), Some(&want), "not salted");
        assert_ne!(of("sk-test-124"), want);
        for v in [
            "Bearer sk-test-123",
            "bearer sk-test-123",
            "BEARER sk-test-123",
            "Bearer   sk-test-123  ",
            "  bearer\tsk-test-123",
        ] {
            assert_eq!(
                key_hash("salt", &hdr(&[("authorization", v)]), OPENAI_CREDS).as_deref(),
                Some(want.as_str()),
                "{v:?}"
            );
        }
        let h = key_hash(
            "salt",
            &hdr(&[("x-api-key", "sk-test-123")]),
            ANTHROPIC_CREDS,
        )
        .unwrap();
        assert_eq!(h, want);
        assert!(!h.contains("sk-test"));
        assert!(key_hash("salt", &HeaderMap::new(), ANTHROPIC_CREDS).is_none());
        assert!(key_hash("salt", &hdr(&[("authorization", "Bearer  ")]), OPENAI_CREDS).is_none());
    }

    #[test]
    fn a_stray_header_does_not_change_the_metered_key() {
        let real = key_hash("salt", &hdr(&[("x-api-key", "real")]), ANTHROPIC_CREDS).unwrap();
        // Gemini forwards only x-goog-api-key; OpenAI only Authorization.
        let h = hdr(&[("x-goog-api-key", "real"), ("x-api-key", "stray")]);
        assert_eq!(key_hash("salt", &h, GEMINI_CREDS), Some(real.clone()));
        let h = hdr(&[("authorization", "Bearer real"), ("x-api-key", "stray")]);
        assert_eq!(key_hash("salt", &h, OPENAI_CREDS), Some(real.clone()));
        // A stray credential the path does not forward is not a key at all.
        assert!(key_hash("salt", &hdr(&[("x-api-key", "stray")]), OPENAI_CREDS).is_none());
        assert!(key_hash("salt", &hdr(&[("authorization", "Bearer s")]), GEMINI_CREDS).is_none());
    }

    /// Each bucket comes back with what was charged to it, however it was charged. Yesterday's rows
    /// do not count today, and are dropped.
    #[tokio::test]
    async fn todays_spend_survives_a_restart_per_bucket() {
        let db = std::env::temp_dir().join(format!("fp_days_{}.db", uuid::Uuid::now_v7()));
        let now = jiff::Timestamp::now();
        let today = crate::shadow::day_of(now);
        let open = |now| ByokMeter::stored(crate::store::open_migrated(&db).unwrap(), now).unwrap();
        let day = |hours| now + jiff::SignedDuration::from_hours(hours);

        let (meter, task) = open(day(-24));
        meter.admit("t", "key:k".into(), day(-24)).unwrap();
        meter.charge(&Admit::new("t", "key:k".into()), 9.0);
        drop(meter);
        task.await.unwrap();

        let (meter, task) = open(now);
        for (key, usd) in [("key:k", 0.6), ("anon:t", 0.2)] {
            let mut a = Admit::new("t", key.to_owned());
            assert!(meter.hold(&mut a, usd, 1.0, now), "yesterday counted");
            meter.settle(&a, usd);
            meter.charge(&a, 0.1);
        }
        // A reservation nobody settled is not spend.
        assert!(meter.hold(&mut Admit::new("t", "key:k".into()), 0.2, 1.0, now));
        drop(meter);
        task.await.unwrap();

        let (meter, _task) = open(now);
        let fits = |key: &str, usd| meter.hold(&mut Admit::new("t", key.into()), usd, 1.0, now);
        assert!(!fits("key:k", 0.31));
        assert!(fits("key:k", 0.29));
        assert!(!fits("anon:t", 0.71));
        assert!(fits("anon:t", 0.69));
        let conn = crate::store::open_migrated(&db).unwrap();
        assert!(day_spend(&conn, today - 1).unwrap().is_empty());
        let _ = std::fs::remove_file(&db);
    }

    /// A write that failed is made again when the proxy stops, with no further request.
    #[tokio::test]
    async fn spend_that_could_not_be_stored_is_kept_and_stored_later() {
        let db = std::env::temp_dir().join(format!("fp_retry_{}.db", uuid::Uuid::now_v7()));
        let now = jiff::Timestamp::now();
        let conn = crate::store::open_migrated(&db).unwrap();
        let (meter, task) =
            ByokMeter::stored(crate::store::open_migrated(&db).unwrap(), now).unwrap();
        conn.execute_batch("DROP TABLE budget_day").unwrap();
        let a = meter.admit("t", "key:k".into(), now).unwrap();
        meter.charge(&a, 0.5);
        // Long enough for the write to be tried, and to fail.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        drop(crate::store::open_migrated(&db).unwrap());
        drop(meter);
        task.await.unwrap();
        let rows = day_spend(&conn, crate::shadow::day_of(now)).unwrap();
        assert_eq!(rows.iter().map(|r| r.spent).collect::<Vec<_>>(), [0.5]);
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn distinct_keys_are_capped_per_day_and_reset_on_rollover() {
        let meter = ByokMeter::default();
        let now = jiff::Timestamp::now();
        let hold = |tenant: &str, key: &str, now| {
            let mut call = Admit::new(tenant, key.to_owned());
            let fits = meter.hold(&mut call, 0.1, 1.0, now);
            if fits {
                meter.settle(&call, 0.1);
            }
            fits
        };
        for i in 0..MAX_KEYS_PER_DAY {
            assert!(hold("t", &format!("k{i}"), now));
        }
        assert!(!hold("t", "new", now), "fail closed when full and capped");
        assert!(hold("t", "k0", now), "known key still admitted");
        assert!(
            hold("other", "theirs", now),
            "one tenant filling its share does not lock out another"
        );
        assert!(
            meter.admit("t", "new".into(), now).is_none(),
            "no cap: served unmetered rather than blocked"
        );
        let tomorrow = now + jiff::SignedDuration::from_hours(24);
        assert!(hold("t", "new", tomorrow));
        assert_eq!(
            meter.inner.lock().unwrap().keys.len(),
            1,
            "rollover drops old keys"
        );
    }

    /// A call still in flight at midnight is billed to the new day, so that day holds it too; ending,
    /// it releases its own reservation and nobody else's.
    #[test]
    fn a_call_in_flight_at_midnight_is_held_in_the_new_day() {
        let meter = ByokMeter::default();
        let now = jiff::Timestamp::now();
        let tomorrow = now + jiff::SignedDuration::from_hours(24);
        let [mut old, mut new, mut third] = [(); 3].map(|()| Admit::new("t", "k".to_owned()));
        let mut gone = Admit::new("t", "other".to_owned());
        assert!(meter.hold(&mut old, 0.8, 1.0, now));
        assert!(meter.hold(&mut gone, 0.8, 1.0, now));
        meter.settle(&gone, 0.8);
        assert!(
            !meter.hold(&mut new, 0.8, 1.0, tomorrow),
            "0.8 is in flight"
        );
        assert_eq!(
            meter.inner.lock().unwrap().keys.len(),
            1,
            "the rest is dropped"
        );
        assert!(meter.hold(&mut new, 0.2, 1.0, tomorrow));
        meter.settle(&old, 0.0);
        assert!(meter.hold(&mut new, 0.8, 1.0, tomorrow));
        assert!(!meter.hold(&mut third, 0.8, 1.0, tomorrow));
        meter.settle(&new, 0.0);
        assert!(meter.hold(&mut third, 0.8, 1.0, tomorrow));
    }
}

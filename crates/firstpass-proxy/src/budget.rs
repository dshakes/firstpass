//! `[budget] per_session_usd` and `per_day_usd`, on every path that calls a model.
//!
//! A request takes one [`Hold`]. Before each upstream call the hold reserves what the request has
//! already spent plus that call's worst case ([`crate::vk::floors`]) under each cap's lock, so
//! concurrent requests cannot all pass a check none has paid for. Once the receipt is built,
//! [`Hold::settle`] swaps the reservation for the recorded cost.
//!
//! **Overshoot bound.** Model spend cannot pass a cap unless a provider bills more than the worst
//! case. Gate spend (judge, consistency) is not in the estimate, so a cap can be passed by the gate
//! cost of the last attempt of each in-flight request. A rung with no price estimates to 0.
//! A call that may have been billed without its usage being read (a prefetch cancelled because an
//! earlier rung passed, a connection lost after the request was sent, a stream its client left) is
//! debited to the caps at its worst case. So capped spend can exceed the sum of receipts.
//!
//! ## State across restarts (Row 4)
//!
//! | State                             | Survives restart? | Notes                                              |
//! |-----------------------------------|-------------------|----------------------------------------------------|
//! | Session per-USD spend             | Yes (re-seeded)   | Re-seeded from today's trace receipts at boot      |
//! | Per-day spend, every bucket       | Yes (stored)      | `budget_day` table: salted caller key hash, or `anon:`/`nokey:` tenant |
//! | In-flight reservations            | No                | A call cut off by a crash is not counted           |
//! | Per-request and per-agent counts  | No                | In-flight counters; always zero at startup         |
//! | Cache warmth / breaker pins       | No                | In-memory only; re-warm on new traffic             |
//! | N replicas                        | —                 | Each enforces cap/N (ADR 0022)                     |

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use firstpass_core::config::{Breaker, Budget, MAX_TRACKED_AGENTS};
use firstpass_core::cost::PriceTable;
use firstpass_core::{BreakerAction, BreakerKind, BudgetCap, Trace};

use crate::byok::{Admit, ByokMeter, Tally, billable};
use crate::cache_ledger::{CacheIdentity, SessionCache, Touch, WarmState};

/// A session idle this long is forgotten, and starts again from zero spend.
pub const SESSION_IDLE_TTL: Duration = Duration::from_secs(24 * 60 * 60);

/// Sessions tracked at once per tenant. When all of a tenant's are live, its next new session is
/// refused (fail closed: evicting a live one would hand it a fresh budget). The ceiling is per
/// tenant so one tenant filling its table cannot refuse another's sessions.
pub const MAX_SESSIONS: usize = 50_000;

/// Cache-aware session pin state for one agent (ADR 0020).
///
/// One entry per `agent_id` (None = main conversation). Bounded by the session table TTL.
#[derive(Debug, Clone, Default)]
pub(crate) struct PinEntry {
    /// The agent this entry tracks. `None` = main conversation.
    pub(crate) agent_id: Option<String>,
    /// Currently pinned rung string, e.g. `"anthropic/claude-haiku-4-5"`. `None` when cold.
    pub(crate) pinned_rung: Option<String>,
    /// Hash of the ladder in effect when this pin was set. Reset on mismatch (config reload).
    pub(crate) ladder_fp: u64,
    /// Running sum of uncached input tokens (the `d` in break-even arithmetic).
    pub(crate) sum_new_tokens: f64,
    /// Running sum of output tokens (the `o` in break-even arithmetic).
    pub(crate) sum_output_tokens: f64,
    /// Total calls recorded in this pin slot.
    pub(crate) call_count: u64,
    /// Calls in the current turn (since last detected turn boundary).
    pub(crate) calls_this_turn: u64,
    /// Sum of calls-per-turn for completed turns (for expected-remaining-calls estimate).
    pub(crate) sum_calls_per_turn: f64,
    /// Number of completed turns observed.
    pub(crate) completed_turns: u64,
    /// A cheaper rung failed its gate in this session, so cost alone must not send it back down.
    pub(crate) escalated: bool,
}

#[derive(Debug)]
struct Session {
    t: Tally,
    seen: Instant,
    /// Requests admitted past the `[breaker]` checks.
    requests: u32,
    /// Hashed agent id to nesting depth, at most [`MAX_TRACKED_AGENTS`] entries.
    agents: HashMap<u64, u32>,
    /// What each provider cache last reported for this session.
    cache: SessionCache,
    /// Cache-aware session pin state per agent (ADR 0020).
    pins: Vec<PinEntry>,
}

impl Session {
    fn new(seen: Instant) -> Self {
        Self {
            t: Tally::default(),
            seen,
            requests: 0,
            agents: HashMap::new(),
            cache: SessionCache::default(),
            pins: Vec::new(),
        }
    }

    /// Get or create the pin entry for `agent` (None = main conversation).
    fn pin_entry(&mut self, agent: Option<&str>) -> &mut PinEntry {
        if let Some(pos) = self
            .pins
            .iter()
            .position(|p| p.agent_id.as_deref() == agent)
        {
            return &mut self.pins[pos];
        }
        self.pins.push(PinEntry {
            agent_id: agent.map(str::to_owned),
            ..Default::default()
        });
        let last = self.pins.len() - 1;
        &mut self.pins[last]
    }

    fn idle(&self, now: Instant) -> bool {
        self.t.reserved <= 0.0 && now.saturating_duration_since(self.seen) >= SESSION_IDLE_TTL
    }
}

/// Per-session spend, in-flight reservations and prompt-cache warmth.
#[derive(Debug, Default)]
pub struct SessionMeter {
    /// Tenant -> session key -> spend. Keys are `tenant\x1fsession`.
    inner: Mutex<HashMap<String, HashMap<String, Session>>>,
}

impl SessionMeter {
    /// Boot re-seed: add `usd` already spent today on `(tenant, session)` without issuing a cap
    /// gate or recording an event. Call before the trace writer starts so a restarted proxy starts
    /// with the right session-spend total and the per-session cap still fires.
    ///
    /// Only positive amounts are accepted; zero or negative are ignored.
    /// Sessions seeded here behave as "ledger-only" (no agent/request counters) until the first
    /// live request arrives; they participate in TTL-eviction normally.
    ///
    /// **What does not survive restart**: agent/request counters, cache warmth, breaker pins, and
    /// per-caller-key day-cap spend (see [`crate::budget`] module docs for the full state table).
    pub fn seed(&self, tenant: &str, session: &str, usd: f64, now: Instant) {
        if usd <= 0.0 {
            return;
        }
        let Ok(mut all) = self.inner.lock() else {
            return;
        };
        let key = session_key(tenant, session);
        let g = all.entry(tenant.to_owned()).or_default();
        let s = g.entry(key).or_insert_with(|| Session::new(now));
        s.t.spent += usd;
    }

    /// Move one request's reservation on `key` from `from` to `to`, if the cap allows it. A
    /// poisoned lock refuses.
    fn hold(&self, key: &str, from: f64, to: f64, cap: f64, now: Instant) -> bool {
        let Ok(mut all) = self.inner.lock() else {
            return false;
        };
        let g = all.entry(tenant_of(key).to_owned()).or_default();
        if g.get(key).is_some_and(|s| s.idle(now)) {
            g.remove(key);
        }
        if !make_room(g, key, now) {
            return false;
        }
        let t = g.get(key).map(|s| s.t).unwrap_or_default();
        let others = (t.spent + t.reserved - from).max(0.0);
        let fits = others < cap && others + to <= cap;
        if fits {
            let s = g.entry(key.to_owned()).or_insert_with(|| Session::new(now));
            s.t.reserved = (s.t.reserved - from).max(0.0) + to;
            s.seen = now;
        } else if let Some(s) = g.get_mut(key) {
            s.seen = now;
        }
        fits
    }

    /// The session half of `[breaker]`, checked and recorded under one lock so concurrent
    /// requests cannot all pass. `tripped` is what the per-request breakers found. A request
    /// that is refused is not counted and its agent is not recorded. A poisoned lock or a full
    /// table trips `session_table_full`.
    pub(crate) fn admit(
        &self,
        key: &str,
        breaker: &Breaker,
        agent: Option<AgentRef>,
        tripped: &mut Vec<BreakerKind>,
        now: Instant,
    ) {
        let Ok(mut all) = self.inner.lock() else {
            tripped.push(BreakerKind::SessionTableFull);
            return;
        };
        let g = all.entry(tenant_of(key).to_owned()).or_default();
        if g.get(key).is_some_and(|s| s.idle(now)) {
            g.remove(key);
        }
        if !make_room(g, key, now) {
            tripped.push(BreakerKind::SessionTableFull);
            return;
        }
        let s = g.entry(key.to_owned()).or_insert_with(|| Session::new(now));
        s.seen = now;
        if breaker
            .max_requests_per_session
            .is_some_and(|n| s.requests >= n)
        {
            tripped.push(BreakerKind::MaxRequestsPerSession);
        }
        let mut new_agent = None;
        if let Some(a) = agent {
            let known = s.agents.get(&a.id).copied();
            let depth = known.unwrap_or_else(|| {
                new_agent = Some(a.id);
                a.parent
                    .and_then(|p| s.agents.get(&p))
                    .map_or(1, |d| d.saturating_add(1))
            });
            if new_agent.is_some()
                && breaker
                    .max_agents_per_session
                    .is_some_and(|n| s.agents.len() >= n as usize)
            {
                tripped.push(BreakerKind::MaxAgentsPerSession);
            }
            if breaker.max_agent_depth.is_some_and(|n| depth > n) {
                tripped.push(BreakerKind::MaxAgentDepth);
            }
            new_agent = new_agent.filter(|_| s.agents.len() < MAX_TRACKED_AGENTS as usize);
            if (tripped.is_empty() || breaker.on_trip == BreakerAction::Warn)
                && let Some(id) = new_agent
            {
                s.agents.insert(id, depth);
            }
        }
        if tripped.is_empty() || breaker.on_trip == BreakerAction::Warn {
            s.requests = s.requests.saturating_add(1);
        }
    }

    /// Note what one served request left in the provider caches. A full table skips it: cache
    /// state is advisory, and a ledger-only session is swept before any new one is refused.
    pub(crate) fn record_cache(&self, key: &str, touches: Vec<Touch>, now: Instant) {
        let Ok(mut all) = self.inner.lock() else {
            return;
        };
        let g = all.entry(tenant_of(key).to_owned()).or_default();
        if g.get(key).is_some_and(|s| s.idle(now)) {
            g.remove(key);
        }
        if !make_room(g, key, now) {
            return;
        }
        let s = g.entry(key.to_owned()).or_insert_with(|| Session::new(now));
        s.seen = now;
        for t in touches {
            s.cache.record(t, now);
        }
    }

    /// Whether `session` is warm in the cache `id`, as of `now`. `None` when cold or expired.
    #[must_use]
    pub fn warm(
        &self,
        tenant: &str,
        session: &str,
        id: &CacheIdentity,
        now: Instant,
    ) -> Option<WarmState> {
        let all = self.inner.lock().ok()?;
        let s = all.get(tenant)?.get(&session_key(tenant, session))?;
        s.cache.warm(id, now)
    }

    /// The cache holding the most of `agent`'s conversation (`None`: the main one) in `session`.
    #[must_use]
    pub fn warmest(
        &self,
        tenant: &str,
        session: &str,
        agent: Option<&str>,
        now: Instant,
    ) -> Option<(CacheIdentity, WarmState)> {
        let all = self.inner.lock().ok()?;
        let s = all.get(tenant)?.get(&session_key(tenant, session))?;
        s.cache.warmest(agent, now)
    }

    /// Read a copy of the pin entry for `(tenant, session, agent)`.
    ///
    /// Returns `None` when the session does not exist yet. The caller may treat `None` the same
    /// as a default (cold) entry — it just means the session table has no row yet.
    #[must_use]
    pub(crate) fn read_pin(
        &self,
        tenant: &str,
        session: &str,
        agent: Option<&str>,
    ) -> Option<PinEntry> {
        let all = self.inner.lock().ok()?;
        let key = session_key(tenant, session);
        let s = all.get(tenant)?.get(&key)?;
        Some(
            s.pins
                .iter()
                .find(|p| p.agent_id.as_deref() == agent)
                .cloned()
                .unwrap_or_else(|| PinEntry {
                    agent_id: agent.map(str::to_owned),
                    ..Default::default()
                }),
        )
    }

    /// Write back a pin entry for the session identified by `key` (`tenant\x1fsession`),
    /// creating the session row if needed.
    ///
    /// When the per-session pin table is full (more than `MAX_TRACKED_AGENTS` distinct agents),
    /// the write is **silently dropped** for new agents: their next request starts cold, which is
    /// the conservative safe behavior.
    pub(crate) fn write_pin(&self, key: &str, agent: Option<&str>, entry: PinEntry, now: Instant) {
        let Ok(mut all) = self.inner.lock() else {
            return;
        };
        let g = all.entry(tenant_of(key).to_owned()).or_default();
        if !make_room(g, key, now) {
            return;
        }
        let s = g.entry(key.to_owned()).or_insert_with(|| Session::new(now));
        s.seen = now;
        // ponytail: cap pins per session; a new agent over the limit is treated as cold next call.
        let is_new = !s.pins.iter().any(|p| p.agent_id.as_deref() == agent);
        if is_new && s.pins.len() >= MAX_TRACKED_AGENTS as usize {
            return;
        }
        let slot = s.pin_entry(agent);
        let mut entry = entry;
        // `entry` was read before the upstream call. A request that finished meanwhile may have
        // escalated the session; this older snapshot must not undo that.
        // ponytail: token counters stay last-write-wins, they only feed an estimate.
        if slot.escalated && !entry.escalated && slot.ladder_fp == entry.ladder_fp {
            entry.escalated = true;
            entry.pinned_rung.clone_from(&slot.pinned_rung);
        }
        *slot = entry;
    }

    fn settle(&self, key: &str, reserved: f64, cost: f64, now: Instant) {
        if let Ok(mut all) = self.inner.lock()
            && let Some(s) = all.get_mut(tenant_of(key)).and_then(|g| g.get_mut(key))
        {
            s.t.settle(reserved, cost);
            s.seen = now;
        }
    }
}

/// The tenant half of a `tenant\x1fsession` key.
fn tenant_of(key: &str) -> &str {
    key.split_once('\x1f').map_or("", |(tenant, _)| tenant)
}

/// Make sure `key` can be inserted, sweeping idle and empty sessions when the table is full.
fn make_room(g: &mut HashMap<String, Session>, key: &str, now: Instant) -> bool {
    if g.contains_key(key) || g.len() < MAX_SESSIONS {
        return true;
    }
    // ponytail: O(n) sweep when full; an expiry queue if that ever shows up in a profile.
    g.retain(|_, s| !s.idle(now) && (s.t.spent > 0.0 || s.t.reserved > 0.0 || s.requests > 0));
    g.len() < MAX_SESSIONS
}

/// The key of `session` within `tenant` in the session table.
pub(crate) fn session_key(tenant: &str, session: &str) -> String {
    format!("{tenant}\u{1f}{session}")
}

/// The agent a request says it comes from, ids hashed so a long one costs nothing to keep.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AgentRef {
    pub(crate) id: u64,
    pub(crate) parent: Option<u64>,
}

#[derive(Debug)]
struct SessionCap {
    meter: Arc<SessionMeter>,
    /// `None` when the caller sent no session: the request is then a session of its own.
    key: Option<String>,
    cap: f64,
}

#[derive(Debug)]
struct DayCap {
    meter: Arc<ByokMeter>,
    cap: f64,
}

#[derive(Debug, Default)]
struct Held {
    /// What this request has reserved under each cap.
    reserved: f64,
    day: Option<Admit>,
    settled: bool,
    /// A call was sent under this hold.
    sent: bool,
    /// Spend that is not on the receipt (see [`Hold::charge`] and [`Hold::lost`]).
    extra: f64,
    /// The part of `extra` that no reservation covers: charged since the last one, for something
    /// that was never reserved.
    outside: f64,
    /// The call's usage was not read to its end: debit at least what was reserved.
    unproven: bool,
}

/// One request's claim on the session and day caps. Dropped unsettled, its reservation is kept as
/// spend if a call was [`sent`](Hold::sent) for it, and released if not.
#[derive(Debug)]
pub struct Hold {
    estimates: HashMap<String, f64>,
    session: Option<SessionCap>,
    day: Option<DayCap>,
    held: Mutex<Held>,
}

/// What [`Hold::new`] needs to know about a request.
pub(crate) struct HoldRequest<'a> {
    pub(crate) tenant: &'a str,
    pub(crate) session: Option<&'a str>,
    /// Whose `per_day_usd` pays; `None` when that cap does not apply (a virtual key).
    pub(crate) day_key: Option<String>,
    pub(crate) models: &'a [String],
    pub(crate) body: &'a [u8],
}

impl Hold {
    /// The hold for one request, or `None` when no cap applies to it (nothing is allocated).
    pub(crate) fn new(
        budget: &Budget,
        sessions: &Arc<SessionMeter>,
        days: &Arc<ByokMeter>,
        prices: &PriceTable,
        req: HoldRequest<'_>,
    ) -> Option<Self> {
        let session = budget.per_session_usd.map(|cap| SessionCap {
            meter: sessions.clone(),
            key: req.session.map(|s| session_key(req.tenant, s)),
            cap,
        });
        let day = budget.per_day_usd.zip(req.day_key.as_ref());
        if session.is_none() && day.is_none() {
            return None;
        }
        let models = req.models.iter().map(String::as_str);
        // A body whose output cap cannot be read has no worst case: refuse it.
        let estimates = crate::vk::floors(prices, models, req.body, 0).unwrap_or_else(|_| {
            req.models
                .iter()
                .map(|m| (m.clone(), f64::INFINITY))
                .collect()
        });
        let held = Held {
            day: day
                .as_ref()
                .map(|(_, key)| Admit::new(req.tenant, (*key).clone())),
            ..Held::default()
        };
        Some(Self {
            estimates,
            session,
            day: day.map(|(cap, _)| DayCap {
                meter: days.clone(),
                cap,
            }),
            held: Mutex::new(held),
        })
    }

    /// Worst-case cost of one call to `model` for this request.
    pub(crate) fn estimate(&self, model: &str) -> f64 {
        self.estimates.get(model).copied().unwrap_or(0.0)
    }

    /// Reserve a call to `model` on top of `committed` (this request's spend so far, plus calls
    /// still in flight).
    ///
    /// # Errors
    /// The cap the call does not fit under; earlier reservations are unchanged.
    pub(crate) fn reserve(&self, model: &str, committed: f64) -> Result<(), BudgetCap> {
        let now = Instant::now();
        let Ok(mut h) = self.held.lock() else {
            return Err(BudgetCap::PerSessionUsd);
        };
        let committed = committed + h.extra;
        let to = committed + self.estimate(model);
        if let Some(s) = &self.session {
            let fits = match &s.key {
                Some(key) => s.meter.hold(key, h.reserved, to, s.cap, now),
                None => committed < s.cap && to <= s.cap,
            };
            if !fits {
                return Err(BudgetCap::PerSessionUsd);
            }
        }
        if let (Some(d), Some(admit)) = (&self.day, h.day.as_mut())
            && !d.meter.hold(admit, to, d.cap, jiff::Timestamp::now())
        {
            // Put the session reservation back where it was.
            if let Some(SessionCap {
                meter,
                key: Some(key),
                ..
            }) = &self.session
            {
                meter.settle(key, to - h.reserved, 0.0, now);
            }
            return Err(BudgetCap::PerDayUsd);
        }
        h.reserved = to;
        h.outside = 0.0;
        Ok(())
    }

    /// A call is about to be sent under this hold: from here on, dropping it charges it.
    pub(crate) fn sent(&self) {
        if let Ok(mut h) = self.held.lock() {
            h.sent = true;
        }
    }

    /// A call to `model` was sent and its usage never read (cancelled in flight, or the connection
    /// was lost). What the provider bills for it is unknown, so the caps are debited its worst
    /// case; the receipt records only known cost.
    pub(crate) fn cancelled(&self, model: &str) {
        self.lost(self.estimate(model));
    }

    /// [`Hold::cancelled`] for a call reserved at `usd`.
    pub(crate) fn lost(&self, usd: f64) {
        if let Ok(mut h) = self.held.lock() {
            h.extra += billable(usd);
        }
    }

    /// Debit `usd` to the caps on top of what the receipt records, for spend that was never
    /// reserved (a gate's own model call).
    pub(crate) fn charge(&self, usd: f64) {
        if let Ok(mut h) = self.held.lock() {
            h.extra += billable(usd);
            h.outside += billable(usd);
        }
    }

    /// The call this hold is for ended without its final usage, whatever its receipt says: debit
    /// the caps at least its worst case.
    pub(crate) fn unproven(&self) {
        if let Ok(mut h) = self.held.lock() {
            h.unproven = true;
        }
    }

    /// Release the reservations and debit what the receipt records. Only the first call counts.
    pub(crate) fn settle(&self, trace: &Trace) {
        self.close(trace.final_.total_cost_usd, Some(trace));
    }

    /// [`Hold::settle`] at `usd`, for a call that has no receipt.
    pub(crate) fn settle_usd(&self, usd: f64) {
        self.close(usd, None);
    }

    fn close(&self, usd: f64, receipt: Option<&Trace>) {
        let Ok(mut h) = self.held.lock() else {
            return;
        };
        if std::mem::replace(&mut h.settled, true) {
            return;
        }
        let recorded = billable(usd);
        let mut debit = recorded + h.extra;
        if h.unproven {
            debit = debit.max(h.reserved);
        }
        if debit > recorded + 1e-9 {
            tracing::info!(
                recorded,
                charged = debit,
                "caps charged more than the receipt says: a call whose usage is not known, or \
                 gates run on a cached answer"
            );
        }
        if let Some(SessionCap {
            meter,
            key: Some(key),
            ..
        }) = &self.session
        {
            meter.settle(key, h.reserved, debit, Instant::now());
        }
        if let (Some(d), Some(admit)) = (&self.day, &h.day) {
            match receipt {
                Some(trace) => {
                    crate::byok::meter(&d.meter, admit, trace);
                    d.meter.charge(admit, debit - recorded);
                }
                None => d.meter.settle(admit, debit),
            }
        }
    }
}

impl Drop for Hold {
    /// Never settled: whatever was sent for it may have been billed.
    fn drop(&mut self) {
        // `extra` is charged either way. `reserved` already holds all of it but `outside`.
        let usd = self.held.get_mut().map_or(0.0, |h| {
            if h.sent {
                h.reserved - h.extra + h.outside
            } else {
                0.0
            }
        });
        self.settle_usd(usd);
    }
}

/// Count a request whose escalation a cap stopped, or that a cap refused.
pub(crate) fn count_stop(cap: BudgetCap) {
    metrics::counter!("firstpass_budget_stops_total", "budget" => cap.as_str()).increment(1);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    #[test]
    fn idle_sessions_are_forgotten_and_live_ones_are_not() {
        let m = SessionMeter::default();
        let t0 = Instant::now();
        assert!(m.hold("a", 0.0, 1.0, 1.0, t0));
        m.settle("a", 1.0, 1.0, t0);
        assert!(!m.hold("a", 0.0, 0.0, 1.0, t0 + secs(1)), "cap is spent");
        // The refused touch above keeps it alive for another full TTL.
        assert!(!m.hold("a", 0.0, 0.0, 1.0, t0 + SESSION_IDLE_TTL));
        assert!(m.hold("a", 0.0, 0.5, 1.0, t0 + SESSION_IDLE_TTL * 3));
    }

    #[test]
    fn a_full_map_evicts_idle_sessions_and_otherwise_refuses_new_ones() {
        let m = SessionMeter::default();
        let t0 = Instant::now();
        for i in 0..MAX_SESSIONS {
            let k = i.to_string();
            assert!(m.hold(&k, 0.0, 1.0, 9.0, t0));
            m.settle(&k, 1.0, 1.0, t0);
        }
        assert!(!m.hold("new", 0.0, 1.0, 9.0, t0), "all live: fail closed");
        assert!(m.hold("0", 0.0, 1.0, 9.0, t0), "tracked sessions still run");
        let breaker = Breaker {
            max_requests_per_session: Some(9),
            ..Breaker::default()
        };
        let mut tripped = Vec::new();
        m.admit("unseen", &breaker, None, &mut tripped, t0);
        assert_eq!(tripped, [BreakerKind::SessionTableFull]);
        m.settle("0", 1.0, 0.0, t0);
        assert!(m.hold("new", 0.0, 1.0, 9.0, t0 + SESSION_IDLE_TTL));
        assert_eq!(m.inner.lock().map(|g| g[""].len()).ok(), Some(1));
    }

    #[test]
    fn one_tenant_filling_its_table_does_not_refuse_another_tenants_sessions() {
        let m = SessionMeter::default();
        let t0 = Instant::now();
        for i in 0..MAX_SESSIONS {
            let k = format!("a\u{1f}{i}");
            assert!(m.hold(&k, 0.0, 1.0, 9.0, t0));
            m.settle(&k, 1.0, 1.0, t0);
        }
        assert!(!m.hold("a\u{1f}new", 0.0, 1.0, 9.0, t0), "tenant a is full");
        assert!(m.hold("b\u{1f}new", 0.0, 1.0, 9.0, t0), "tenant b is not");
    }

    /// A day cap that refuses a call gives back what the session cap had just reserved for it, and
    /// a hold no call was sent under gives everything back.
    #[test]
    fn a_refused_or_unsent_call_holds_nothing() {
        let (sessions, days) = (Arc::<SessionMeter>::default(), Arc::<ByokMeter>::default());
        let prices = PriceTable::new().with_rates("a/x", 0.0, 1000.0, None);
        let models = ["a/x".to_owned()];
        // Each call is $1.
        let hold = |session: f64, day: f64, key: &str| {
            let budget = Budget {
                per_session_usd: Some(session),
                per_day_usd: Some(day),
                ..Budget::default()
            };
            let request = HoldRequest {
                tenant: "t",
                session: Some("s"),
                day_key: Some(key.to_owned()),
                models: &models,
                body: br#"{"max_tokens":1000}"#,
            };
            Hold::new(&budget, &sessions, &days, &prices, request).unwrap()
        };
        let refused = hold(1.5, 0.5, "k");
        assert_eq!(refused.reserve("a/x", 0.0), Err(BudgetCap::PerDayUsd));
        let unsent = hold(1.5, 1.5, "k");
        assert_eq!(unsent.reserve("a/x", 0.0), Ok(()), "the session is full");
        drop(unsent);
        let sent = hold(1.5, 1.5, "k");
        assert_eq!(
            sent.reserve("a/x", 0.0),
            Ok(()),
            "an unsent call was charged"
        );
        sent.sent();
        drop(sent);
        let next = hold(9.0, 1.5, "k");
        assert_eq!(next.reserve("a/x", 0.0), Err(BudgetCap::PerDayUsd));

        // Dropped unsettled after its gates were paid for: the call's worst case and the gates.
        let gated = hold(9.0, 9.0, "gated");
        assert_eq!(gated.reserve("a/x", 0.0), Ok(()));
        gated.sent();
        gated.charge(0.5);
        drop(gated);
        let fits = |day: f64, key: &str| hold(99.0, day, key).reserve("a/x", 0.0);
        assert_eq!(fits(2.25, "gated"), Err(BudgetCap::PerDayUsd), "gates");
        assert_eq!(fits(2.5, "gated"), Ok(()));
        // A lost call is the one that was reserved, so it is not charged twice.
        let lost = hold(99.0, 9.0, "lost");
        assert_eq!(lost.reserve("a/x", 0.0), Ok(()));
        lost.sent();
        lost.cancelled("a/x");
        drop(lost);
        assert_eq!(fits(2.0, "lost"), Ok(()), "a lost call was charged twice");
        assert_eq!(fits(1.75, "lost"), Err(BudgetCap::PerDayUsd));
    }

    /// ADR 0025's huge `max_tokens`, and a cap that cannot be read: refused by the session cap and by
    /// the day cap, and neither forgets what was spent.
    #[test]
    fn a_worst_case_beyond_counting_is_refused_and_changes_nothing() {
        let (sessions, days) = (Arc::<SessionMeter>::default(), Arc::<ByokMeter>::default());
        let prices = PriceTable::new().with_rates("a/x", 0.0, 1000.0, None);
        let models = ["a/x".to_owned()];
        let hold = |session: Option<f64>, day: Option<f64>, body: &str| {
            let budget = Budget {
                per_session_usd: session,
                per_day_usd: day,
                ..Budget::default()
            };
            let request = HoldRequest {
                tenant: "t",
                session: Some("s"),
                day_key: Some("k".to_owned()),
                models: &models,
                body: body.as_bytes(),
            };
            Hold::new(&budget, &sessions, &days, &prices, request).unwrap()
        };
        let one = r#"{"max_tokens":1000}"#;
        let spent = hold(Some(1.5), Some(1.5), one);
        assert_eq!(spent.reserve("a/x", 0.0), Ok(()));
        spent.settle_usd(1.0);
        let most = format!(r#"{{"max_tokens":{},"n":9}}"#, u64::MAX);
        for huge in [&*most, r#"{"max_tokens":-1}"#] {
            for (session, day, cap) in [
                (Some(1.5), None, BudgetCap::PerSessionUsd),
                (None, Some(1.5), BudgetCap::PerDayUsd),
            ] {
                for body in [huge, one] {
                    let h = hold(session, day, body);
                    assert_eq!(h.reserve("a/x", 0.0), Err(cap), "{body}");
                }
                let half = hold(session, day, r#"{"max_tokens":500}"#);
                assert_eq!(half.reserve("a/x", 0.0), Ok(()), "{huge}");
            }
        }
    }

    #[test]
    fn reservations_bind_concurrent_requests_and_a_dropped_hold_stays_spent() {
        let sessions = Arc::new(SessionMeter::default());
        let prices = PriceTable::new().with_rates("a/x", 0.0, 1000.0, None);
        let budget = Budget {
            per_session_usd: Some(1.5),
            ..Budget::default()
        };
        let models = ["a/x".to_owned()];
        let hold = || {
            Hold::new(
                &budget,
                &sessions,
                &Arc::new(ByokMeter::default()),
                &prices,
                HoldRequest {
                    tenant: "t",
                    session: Some("s"),
                    day_key: None,
                    models: &models,
                    body: br#"{"max_tokens":1000}"#,
                },
            )
        };
        let (Some(first), Some(second)) = (hold(), hold()) else {
            panic!("a session cap makes a hold");
        };
        assert_eq!(first.reserve("a/x", 0.0), Ok(()));
        first.sent();
        assert_eq!(second.reserve("a/x", 0.0), Err(BudgetCap::PerSessionUsd));
        drop(first);
        assert_eq!(second.reserve("a/x", 0.0), Err(BudgetCap::PerSessionUsd));
    }
}

//! What is warm where: the prompt-cache size each provider last reported, per session.
//!
//! A cache identity is `(provider, model, pinned effort, agent)`. A subagent has its own
//! conversation and so its own cache, even though it shares the session id. The entries live in the
//! session table of [`SessionMeter`] and share its bounds, eviction and tenant isolation.
//!
//! This only records. Nothing on the serving path reads it yet; the session pinning policy
//! (cache-aware routing follow-up) is the intended reader.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use firstpass_core::cost::{ModelPrice, split_rung};
use firstpass_core::{SwitchCost, SwitchTraffic, Trace, switch_cost};

use crate::budget::{SessionMeter, session_key};
use crate::spend::reports_zero_cache;

/// Assumed cache lifetime after a response, unless `[cache_ttl_secs]` says otherwise.
pub const DEFAULT_CACHE_TTL: Duration = Duration::from_secs(5 * 60);

/// Assumed lifetime when an Anthropic-dialect request asked for `"ttl": "1h"`.
const LONG_CACHE_TTL: Duration = Duration::from_secs(60 * 60);

/// Cache identities kept per session.
pub const MAX_CACHE_IDENTITIES: usize = 32;

/// One provider cache a session can be warm in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheIdentity {
    /// Ladder prefix, e.g. `anthropic`.
    pub provider: String,
    /// Model without provider prefix, effort/batch suffix or date-snapshot suffix.
    pub model: String,
    /// Effort the rung pins (`@low|@medium|@high`), if any.
    pub effort: Option<&'static str>,
    /// `x-claude-code-agent-id` of the conversation; `None` for the main one.
    pub agent: Option<String>,
}

impl CacheIdentity {
    /// The identity of `rung` (`provider/model[@effort][@batch]`, or a bare model name).
    #[must_use]
    pub fn new(provider: &str, rung: &str, agent: Option<&str>) -> Self {
        let (base, effort, _batch) = split_rung(rung);
        let base = base
            .strip_prefix(provider)
            .and_then(|m| m.strip_prefix('/'))
            .unwrap_or(base);
        Self {
            provider: provider.to_owned(),
            model: undated(base).to_owned(),
            effort,
            agent: agent.map(str::to_owned),
        }
    }
}

/// `claude-haiku-4-5-20251001` and `gpt-4.1-2025-04-14` share a cache with their alias's rung, and
/// observe mode sees the dated name the provider reports.
fn undated(model: &str) -> &str {
    let b = model.as_bytes();
    for len in [8, 10] {
        if b.len() > len + 1
            && b[b.len() - len - 1] == b'-'
            && crate::proxy::is_date_version_suffix(&model[b.len() - len..])
        {
            return &model[..model.len() - len - 1];
        }
    }
    model
}

/// What a session has cached under one identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmState {
    /// Cached prefix the provider reported (read + written); `None` when it reports no number.
    pub cached_tokens: Option<u64>,
    /// Time since the last response touched it.
    pub age: Duration,
    /// Assumed lifetime left.
    pub expires_in: Duration,
    /// The client asked for Anthropic's one-hour lifetime, whose writes bill at a higher rate.
    pub hourly: bool,
}

#[derive(Debug, Clone, Copy)]
struct Entry {
    cached: Option<u64>,
    touched: Instant,
    ttl: Duration,
    hourly: bool,
}

impl Entry {
    fn state(&self, now: Instant) -> Option<WarmState> {
        let age = now.saturating_duration_since(self.touched);
        let expires_in = self.ttl.checked_sub(age).filter(|d| !d.is_zero())?;
        Some(WarmState {
            cached_tokens: self.cached,
            age,
            expires_in,
            hourly: self.hourly,
        })
    }
}

/// One response's effect on a cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Touch {
    pub(crate) id: CacheIdentity,
    pub(crate) cached: Option<u64>,
    pub(crate) ttl: Duration,
    pub(crate) hourly: bool,
}

/// The cache half of one session's state.
#[derive(Debug, Default)]
pub(crate) struct SessionCache(Vec<(CacheIdentity, Entry)>);

impl SessionCache {
    pub(crate) fn record(&mut self, t: Touch, now: Instant) {
        let entry = Entry {
            cached: t.cached,
            touched: now,
            ttl: t.ttl,
            hourly: t.hourly,
        };
        if let Some((_, e)) = self.0.iter_mut().find(|(id, _)| *id == t.id) {
            // A call that neither read nor wrote left the cache alone: it must not erase (or
            // refresh) a prefix that is still warm from an earlier call.
            if t.cached == Some(0) && e.state(now).is_some() && e.cached != Some(0) {
                return;
            }
            *e = entry;
            return;
        }
        if self.0.len() >= MAX_CACHE_IDENTITIES {
            self.0.retain(|(_, e)| e.state(now).is_some());
        }
        if self.0.len() >= MAX_CACHE_IDENTITIES
            && let Some(oldest) = (0..self.0.len()).min_by_key(|&i| self.0[i].1.touched)
        {
            self.0.swap_remove(oldest);
        }
        self.0.push((t.id, entry));
    }

    pub(crate) fn warm(&self, id: &CacheIdentity, now: Instant) -> Option<WarmState> {
        self.0.iter().find(|(i, _)| i == id)?.1.state(now)
    }

    /// The largest live prefix of `agent`'s conversation (known sizes beat unknown ones, then the
    /// most recently touched).
    pub(crate) fn warmest(
        &self,
        agent: Option<&str>,
        now: Instant,
    ) -> Option<(CacheIdentity, WarmState)> {
        self.0
            .iter()
            .filter(|(id, _)| id.agent.as_deref() == agent)
            .filter_map(|(id, e)| Some((id, e.state(now)?)))
            .filter(|(_, s)| s.cached_tokens != Some(0))
            .min_by_key(|(_, s)| (std::cmp::Reverse(s.cached_tokens), s.age))
            .map(|(id, s)| (id.clone(), s))
    }
}

/// Whether the request asks for Anthropic's one-hour cache (`"cache_control": {"ttl": "1h"}`).
/// A byte scan, not a parse: quotes inside message text are escaped, so they cannot match.
fn asks_for_1h(body: &[u8]) -> bool {
    std::str::from_utf8(body).is_ok_and(|s| {
        s.match_indices("\"ttl\"").any(|(i, key)| {
            s[i + key.len()..]
                .trim_start()
                .strip_prefix(':')
                .is_some_and(|v| v.trim_start().starts_with("\"1h\""))
        })
    })
}

/// Record every attempt of a served receipt that carries usage. A failed rung warmed its cache
/// too. `body` is the inbound request and `ttls` is `[cache_ttl_secs]`.
///
/// Only call this for a request that has a session: a one-off id can never be looked up again.
pub(crate) fn record_trace(
    sessions: &SessionMeter,
    trace: &Trace,
    body: &[u8],
    ttls: Option<&HashMap<String, u64>>,
    now: Instant,
) {
    let agent = trace.request.features.agent_id.as_deref();
    let mut long = None;
    let touches: Vec<Touch> = trace
        .attempts
        .iter()
        // No usage at all: a failed call, or a re-gate of a cached answer with no model call.
        .filter(|a| a.billable_input() > 0 || a.out_tokens > 0)
        .map(|a| {
            let anthropic = reports_zero_cache(&a.provider);
            let size = a.cache_read_tokens.saturating_add(a.cache_write_tokens);
            let hourly = anthropic && size > 0 && *long.get_or_insert_with(|| asks_for_1h(body));
            let ttl = if hourly {
                LONG_CACHE_TTL
            } else {
                ttls.and_then(|t| t.get(&a.provider))
                    .map_or(DEFAULT_CACHE_TTL, |s| Duration::from_secs(*s))
            };
            Touch {
                id: CacheIdentity::new(&a.provider, &a.model, agent),
                // The receipt cannot tell "0" from "not reported", except by provider.
                cached: (size > 0 || anthropic).then_some(size),
                ttl,
                hourly,
            }
        })
        .collect();
    if !touches.is_empty() {
        sessions.record_cache(
            &session_key(&trace.tenant_id, &trace.session_id),
            touches,
            now,
        );
    }
}

/// The cost of moving a session from `from` to `to`, with the prefix sizes taken from the ledger.
///
/// `None` when the warm size on `from` is unknown (there is nothing honest to compute). A cold
/// `from` means `L = 0`; an unknown or cold `to` is charged the full write.
///
/// Unused by the serving path until the session pinning policy (cache-aware routing follow-up).
///
/// # Errors
/// As [`switch_cost`].
#[allow(clippy::too_many_arguments)]
pub fn session_switch_cost(
    sessions: &SessionMeter,
    tenant: &str,
    session: &str,
    (from, from_price): (&CacheIdentity, &ModelPrice),
    (to, to_price): (&CacheIdentity, &ModelPrice),
    new_tokens_per_call: f64,
    output_tokens_per_call: f64,
    now: Instant,
) -> firstpass_core::Result<Option<SwitchCost>> {
    let cached = match sessions.warm(tenant, session, from, now) {
        Some(w) => match w.cached_tokens {
            Some(n) => n,
            None => return Ok(None),
        },
        None => 0,
    };
    let target = sessions
        .warm(tenant, session, to, now)
        .and_then(|w| w.cached_tokens)
        .unwrap_or(0);
    switch_cost(
        from_price,
        to_price,
        &SwitchTraffic {
            cached_tokens: cached as f64,
            target_cached_tokens: target as f64,
            new_tokens_per_call,
            output_tokens_per_call,
        },
    )
    .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use firstpass_core::BreakEven;
    use firstpass_core::cost::PriceTable;

    const MIN: Duration = Duration::from_secs(60);

    fn id(model: &str) -> CacheIdentity {
        CacheIdentity::new("anthropic", model, None)
    }

    fn touch(model: &str, cached: Option<u64>) -> Touch {
        Touch {
            id: id(model),
            cached,
            ttl: DEFAULT_CACHE_TTL,
            hourly: false,
        }
    }

    #[test]
    fn identity_normalizes_prefix_suffixes_and_snapshots() {
        let a = id("anthropic/claude-haiku-4-5@batch");
        assert_eq!(a, id("claude-haiku-4-5-20251001"));
        assert_eq!(a.model, "claude-haiku-4-5");
        assert_eq!(id("gpt-4.1-2025-04-14").model, "gpt-4.1");
        // Only the provider's own prefix goes, so a vendor inside the name stays part of it.
        let or = |m: &str| CacheIdentity::new("openrouter", m, None).model;
        assert_eq!(or("openrouter/openai/gpt-5@low"), "openai/gpt-5");
        assert_eq!(id("claude-sonnet-5@low").effort, Some("low"));
        assert_ne!(id("claude-sonnet-5@low"), id("claude-sonnet-5@high"));
        assert_ne!(
            id("claude-sonnet-5"),
            CacheIdentity::new("anthropic", "claude-sonnet-5", Some("a1"))
        );
    }

    #[test]
    fn expiry_unknown_zero_and_warmest() {
        let m = SessionMeter::default();
        let key = session_key("t", "s");
        let t0 = Instant::now();
        m.record_cache(
            &key,
            vec![touch("big", Some(9_000)), touch("unknown", None)],
            t0,
        );
        m.record_cache(&key, vec![touch("small", Some(10))], t0 + MIN);
        let w = m.warm("t", "s", &id("big"), t0 + MIN).unwrap();
        assert_eq!(w.cached_tokens, Some(9_000));
        assert_eq!((w.age, w.expires_in), (MIN, 4 * MIN));
        let unknown = m.warm("t", "s", &id("unknown"), t0).unwrap();
        assert_eq!(unknown.cached_tokens, None);
        assert!(m.warm("t", "s", &id("cold"), t0).is_none());
        assert!(m.warm("other", "s", &id("big"), t0).is_none());
        assert!(m.warm("t", "s", &id("big"), t0 + 5 * MIN).is_none());
        let best = |now| m.warmest("t", "s", None, now).map(|(i, _)| i.model);
        assert_eq!(best(t0 + MIN).as_deref(), Some("big"));
        assert_eq!(best(t0 + 5 * MIN).as_deref(), Some("small"));
        assert_eq!(best(t0 + 6 * MIN), None);
        assert!(m.warmest("t", "s", Some("a1"), t0).is_none());
        // A call that touched nothing leaves the warm prefix and its clock alone.
        m.record_cache(&key, vec![touch("big", Some(0))], t0 + MIN);
        let w = m.warm("t", "s", &id("big"), t0 + MIN).unwrap();
        assert_eq!((w.cached_tokens, w.age), (Some(9_000), MIN));
        m.record_cache(&key, vec![touch("zero", Some(0))], t0);
        let zero = m.warm("t", "s", &id("zero"), t0).unwrap();
        assert_eq!(zero.cached_tokens, Some(0));
    }

    #[test]
    fn identities_are_bounded_and_the_oldest_goes_first() {
        let mut c = SessionCache::default();
        let t0 = Instant::now();
        for i in 0..MAX_CACHE_IDENTITIES + 1 {
            let at = t0 + Duration::from_millis(i as u64);
            c.record(touch(&format!("m{i}"), Some(1)), at);
        }
        assert_eq!(c.0.len(), MAX_CACHE_IDENTITIES);
        assert!(c.warm(&id("m0"), t0 + MIN).is_none());
        assert!(c.warm(&id("m1"), t0 + MIN).is_some());
    }

    #[test]
    fn one_hour_ttl_is_read_from_the_request_only() {
        assert!(asks_for_1h(
            br#"{"cache_control":{"type":"ephemeral","ttl":"1h"}}"#
        ));
        assert!(asks_for_1h(br#"{"ttl" : "1h"}"#));
        assert!(!asks_for_1h(br#"{"ttl":"5m"}"#));
        assert!(!asks_for_1h(br#"{"content":"set \"ttl\":\"1h\""}"#));
    }

    #[test]
    fn a_zero_counter_is_unknown_unless_the_provider_reports_zeros() {
        let attempts = [("openai", 7), ("anthropic", 7), ("groq", 0)].map(|(p, n)| {
            serde_json::json!({ "rung": 0, "model": "m", "provider": p, "in_tokens": n,
                "out_tokens": 0, "cost_usd": 0.0, "latency_ms": 1, "gates": [],
                "verdict": "pass" })
        });
        let trace: Trace = serde_json::from_value(serde_json::json!({
            "trace_id": "0193f000-0000-7000-8000-000000000000",
            "prev_hash": firstpass_core::GENESIS_HASH, "tenant_id": "t", "session_id": "s",
            "ts": "2026-12-01T00:00:00Z", "mode": "observe", "policy": { "id": "p" },
            "request": { "api": "a", "prompt_hash": "h", "features": { "version": 4,
                "task_kind": "other", "prompt_token_bucket": 1, "tool_count": 0,
                "has_images": false, "session_failure_count": 0, "hour_bucket": 0 } },
            "attempts": attempts,
            "final": { "served_rung": 0, "served_from": "attempt", "total_cost_usd": 0.0,
                "gate_cost_usd": 0.0, "total_latency_ms": 1, "escalations": 0,
                "counterfactual_baseline_usd": 0.0, "savings_usd": 0.0 }
        }))
        .unwrap();
        let m = SessionMeter::default();
        let t0 = Instant::now();
        record_trace(&m, &trace, b"{}", None, t0);
        let cached = |p| {
            let id = CacheIdentity::new(p, "m", None);
            m.warm("t", "s", &id, t0).map(|w| w.cached_tokens)
        };
        assert_eq!(cached("openai"), Some(None));
        assert_eq!(cached("anthropic"), Some(Some(0)));
        assert_eq!(cached("groq"), None, "no usage at all records nothing");
    }

    #[test]
    fn switch_cost_reads_the_ledger() {
        let m = SessionMeter::default();
        let t0 = Instant::now();
        let prices = PriceTable::defaults();
        let price = |n: &str| prices.get(&format!("anthropic/{n}")).unwrap();
        let (opus, haiku) = (price("claude-opus-4-8"), price("claude-haiku-4-5"));
        let (a, b) = (id("claude-opus-4-8"), id("claude-haiku-4-5"));
        let cost = |now| {
            session_switch_cost(&m, "t", "s", (&a, &opus), (&b, &haiku), 1_000.0, 500.0, now)
                .unwrap()
        };
        // Cold on both: no penalty.
        assert_eq!(cost(t0).unwrap().break_even_calls, BreakEven::Immediate);
        let key = session_key("t", "s");
        m.record_cache(&key, vec![touch("claude-opus-4-8", Some(100_000))], t0);
        assert!((cost(t0).unwrap().penalty_usd - 0.115).abs() < 1e-12);
        // Already warm on the target: nothing left to write.
        m.record_cache(&key, vec![touch("claude-haiku-4-5", Some(100_000))], t0);
        assert_eq!(cost(t0).unwrap().penalty_usd, 0.0);
        m.record_cache(&key, vec![touch("claude-opus-4-8", None)], t0);
        assert!(cost(t0).is_none(), "unknown L");
    }
}

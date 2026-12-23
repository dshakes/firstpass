//! Cache-aware session pinning policy (ADR 0020).
//!
//! Five rules decide the start rung for a session-pinned route:
//!
//! 1. **Cold** — no prior pin; set the pin to whatever rung served this request.
//! 2. **Tool loop** — `turn_boundary = false` (mid-turn); stay on the pinned rung.
//! 3. **Turn boundary downgrade** — `turn_boundary = true` and cache arithmetic authorises
//!    switching to a cheaper rung.
//! 4. **Upgrade on gate fail** — the gate failed on the pinned rung; re-pin to the rung that
//!    passed (determined post-serve in [`update_after_serve`]).
//! 5. **Stay** — none of the above triggered a switch.
//!
//! All mutable state lives in the [`crate::budget::SessionMeter`] session table (bounded,
//! per-tenant). The decision logic is deterministic given the inputs.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use firstpass_core::Features;
use firstpass_core::config::{DowngradePolicy, SessionConfig, UpgradeSignal};
use firstpass_core::cost::{PriceTable, TokenUse};
use firstpass_core::switch::{SwitchTraffic, switch_cost};
use firstpass_core::trace::{PinRule, SessionPinDecision, SwitchArithmetic};

use crate::budget::{PinEntry, SessionMeter, session_key};
use crate::cache_ledger::CacheIdentity;

/// Context returned from [`decide`]; consumed by [`update_after_serve`].
///
/// Carries a snapshot of the pre-serve pin state plus enough configuration to do the
/// post-serve update without re-reading locked state.
pub(crate) struct PinCtx {
    /// Start rung the caller should pass to `EnforceCtx`.
    pub(crate) start_rung: u32,
    /// Rule that determined `start_rung`.
    rule: PinRule,
    /// Rung the session was pinned to before this request.
    pinned_before: Option<String>,
    /// Mutable snapshot of the pin entry (token stats etc.) for the post-serve update.
    entry: PinEntry,
    /// Pre-computed session key for the write-back.
    sk: String,
    /// Agent id the entry belongs to.
    agent_id: Option<String>,
    /// Switch arithmetic when a switch was considered (for the receipt).
    switch_arith: Option<SwitchArithmetic>,
    /// Ladder fingerprint at decision time (for the write-back).
    ladder_fp: u64,
    /// Which events authorise raising the pin.
    upgrade_on: Vec<UpgradeSignal>,
}

/// Hash the ladder to detect config-reload shape changes (not cryptographic).
pub(crate) fn ladder_fingerprint(ladder: &[String]) -> u64 {
    let mut h = DefaultHasher::new();
    ladder.hash(&mut h);
    h.finish()
}

/// Decide the start rung for a session-pinned route and return the context for post-serve update.
///
/// The caller should shadow `start_rung` with the returned value and pass the [`PinCtx`] to
/// [`update_after_serve`] after `route_enforce` returns.
///
/// **Does not write state** — all mutations are in [`update_after_serve`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn decide(
    sessions: &SessionMeter,
    cfg: &SessionConfig,
    tenant: &str,
    session: &str,
    agent_id: Option<&str>,
    features: &Features,
    ladder: &[String],
    prices: &PriceTable,
    bandit_start: u32,
    now: Instant,
) -> (u32, PinCtx) {
    let ladder_fp = ladder_fingerprint(ladder);
    let sk = session_key(tenant, session);

    // Read the current pin entry (or default if session not yet in table).
    let mut entry = sessions
        .read_pin(tenant, session, agent_id)
        .unwrap_or_else(|| PinEntry {
            agent_id: agent_id.map(str::to_owned),
            ..Default::default()
        });

    // Reset if ladder changed shape (config reload).
    if entry.pinned_rung.is_some() && entry.ladder_fp != ladder_fp {
        entry = PinEntry {
            agent_id: agent_id.map(str::to_owned),
            ..Default::default()
        };
    }

    let pinned_before = entry.pinned_rung.clone();

    // ── Rule 1: Cold — no pin yet. ────────────────────────────────────────────────────────────
    let Some(pinned) = entry.pinned_rung.clone() else {
        return (
            bandit_start,
            PinCtx {
                start_rung: bandit_start,
                rule: PinRule::Cold,
                pinned_before: None,
                entry,
                sk,
                agent_id: agent_id.map(str::to_owned),
                switch_arith: None,
                ladder_fp,
                upgrade_on: cfg.upgrade_on.clone(),
            },
        );
    };

    // Map the pinned rung string to its index in the current ladder.
    let pinned_idx = match ladder.iter().position(|r| r == pinned.as_str()) {
        Some(idx) => idx as u32,
        // Pinned rung no longer in ladder (should not happen with fp check, but be safe).
        None => {
            entry.pinned_rung = None;
            return (
                bandit_start,
                PinCtx {
                    start_rung: bandit_start,
                    rule: PinRule::Cold,
                    pinned_before,
                    entry,
                    sk,
                    agent_id: agent_id.map(str::to_owned),
                    switch_arith: None,
                    ladder_fp,
                    upgrade_on: cfg.upgrade_on.clone(),
                },
            );
        }
    };

    // ── Rule 2: Tool loop — mid-turn, stay on pinned rung. ────────────────────────────────────
    if features.turn_boundary == Some(false) {
        return (
            pinned_idx,
            PinCtx {
                start_rung: pinned_idx,
                rule: PinRule::PinnedToolLoop,
                pinned_before,
                entry,
                sk,
                agent_id: agent_id.map(str::to_owned),
                switch_arith: None,
                ladder_fp,
                upgrade_on: cfg.upgrade_on.clone(),
            },
        );
    }

    // ── Rule 3: Turn boundary — consider downgrade. ───────────────────────────────────────────
    // Not after an escalation: the cheaper rung already failed this session's gate, and going
    // back for the saving would fail again and pay the cache penalty both ways.
    if cfg.downgrade == DowngradePolicy::AtTurnBoundary
        && features.turn_boundary == Some(true)
        && pinned_idx > 0
        && !entry.escalated
    {
        // Target: cheapest rung at or below bandit suggestion (but always below current pin).
        let target_idx = bandit_start.min(pinned_idx - 1) as usize;
        if let Some(target) = ladder.get(target_idx).cloned()
            && let Some(switch) = evaluate_switch(
                sessions, tenant, session, agent_id, &pinned, &target, &entry, cfg, prices, now,
            )
        {
            if switch.decided_switch {
                return (
                    target_idx as u32,
                    PinCtx {
                        start_rung: target_idx as u32,
                        rule: PinRule::Downgrade,
                        pinned_before,
                        entry,
                        sk,
                        agent_id: agent_id.map(str::to_owned),
                        switch_arith: Some(switch),
                        ladder_fp,
                        upgrade_on: cfg.upgrade_on.clone(),
                    },
                );
            }
            // Arithmetic said no: stay on pin, but put the numbers on the receipt.
            return (
                pinned_idx,
                PinCtx {
                    start_rung: pinned_idx,
                    rule: PinRule::Stay,
                    pinned_before,
                    entry,
                    sk,
                    agent_id: agent_id.map(str::to_owned),
                    switch_arith: Some(switch),
                    ladder_fp,
                    upgrade_on: cfg.upgrade_on.clone(),
                },
            );
        }
    }

    // ── Default: stay on pinned rung. ────────────────────────────────────────────────────────
    (
        pinned_idx,
        PinCtx {
            start_rung: pinned_idx,
            rule: PinRule::Stay,
            pinned_before,
            entry,
            sk,
            agent_id: agent_id.map(str::to_owned),
            switch_arith: None,
            ladder_fp,
            upgrade_on: cfg.upgrade_on.clone(),
        },
    )
}

/// Compute the switch arithmetic for moving the session from `from` to `to`.
///
/// Returns `None` when:
/// - Either rung has no price entry (unpriced rung).
/// - The cached size on `from` is unknown (`None` cached_tokens) — not enough to compute honestly.
#[allow(clippy::too_many_arguments)]
fn evaluate_switch(
    sessions: &SessionMeter,
    tenant: &str,
    session: &str,
    agent: Option<&str>,
    from: &str,
    to: &str,
    entry: &PinEntry,
    cfg: &SessionConfig,
    prices: &PriceTable,
    now: Instant,
) -> Option<SwitchArithmetic> {
    let mut from_price = prices.get(from)?;
    let mut to_price = prices.get(to)?;

    let (from_provider, _) = from.split_once('/')?;
    let (to_provider, _) = to.split_once('/')?;

    let from_id = CacheIdentity::new(from_provider, from, agent);
    let to_id = CacheIdentity::new(to_provider, to, agent);

    let cached_tokens = match sessions.warm(tenant, session, &from_id, now) {
        None => 0.0, // Cold from: no penalty, switch is free.
        Some(w) => match w.cached_tokens {
            None => return None, // Unknown size: cannot compute honestly.
            Some(n) => {
                // A client writing one-hour cache entries pays that rate for every new one.
                if w.hourly {
                    from_price.cache_write_multiplier = from_price.cache_write_1h_multiplier;
                    if crate::spend::reports_zero_cache(to_provider) {
                        to_price.cache_write_multiplier = to_price.cache_write_1h_multiplier;
                    }
                }
                n as f64
            }
        },
    };
    let target_cached = sessions
        .warm(tenant, session, &to_id, now)
        .and_then(|w| w.cached_tokens)
        .unwrap_or(0) as f64;

    // Per-call averages from running stats.
    let (new_tokens_per_call, output_tokens_per_call) = if entry.call_count > 0 {
        (
            entry.sum_new_tokens / entry.call_count as f64,
            entry.sum_output_tokens / entry.call_count as f64,
        )
    } else {
        // No data yet: conservative defaults (1k uncached input, 500 output).
        (1_000.0, 500.0)
    };

    // Expected remaining calls.
    let (expected_remaining, basis) = if let Some(override_) = cfg.expected_remaining_calls {
        (override_, "config_override")
    } else if entry.completed_turns > 0 {
        // Estimate from mean calls per turn, assuming 3 more turns.
        let mean_per_turn = entry.sum_calls_per_turn / entry.completed_turns as f64;
        ((mean_per_turn * 3.0).max(10.0), "session_mean")
    } else {
        // No turn data: be conservative (20 calls → hard to authorise a switch).
        (20.0, "default")
    };

    let traffic = SwitchTraffic {
        cached_tokens,
        target_cached_tokens: target_cached,
        new_tokens_per_call,
        output_tokens_per_call,
    };

    let sc = switch_cost(&from_price, &to_price, &traffic).ok()?;
    let decision = sc
        .worth_switching(expected_remaining, cfg.safety_margin)
        .ok()?;

    Some(SwitchArithmetic {
        cached_tokens,
        new_tokens_per_call,
        output_tokens_per_call,
        from_input_per_mtok: from_price.input_per_mtok,
        to_input_per_mtok: to_price.input_per_mtok,
        penalty_usd: sc.penalty_usd,
        per_call_saving_usd: sc.per_call_saving_usd,
        break_even_calls: sc.break_even_calls,
        expected_remaining_calls: expected_remaining,
        expected_remaining_calls_basis: basis.to_owned(),
        safety_margin: cfg.safety_margin,
        decided_switch: decision.switch,
        penalty_billed_usd: None,
        penalty_delta_usd: None,
    })
}

/// Update pin state and build the receipt after `route_enforce` returns.
///
/// Must be called once per request where [`decide`] was called. Writes the updated pin state
/// back to the session table and returns the [`SessionPinDecision`] to stamp on the trace.
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_after_serve(
    sessions: &SessionMeter,
    ctx: PinCtx,
    served_rung: Option<u32>,
    served_name: Option<&str>,
    // A rung below the served one failed its gate. A failover past a provider error, a rate
    // limit or a context skip is not a quality signal and must not move the pin's floor.
    gate_failed: bool,
    // The served attempt's cache writes only.
    written: TokenUse,
    in_tokens: u64,
    out_tokens: u64,
    turn_boundary: Option<bool>,
    prices: &PriceTable,
    now: Instant,
) -> SessionPinDecision {
    let PinCtx {
        start_rung,
        rule,
        pinned_before,
        mut entry,
        sk,
        agent_id,
        switch_arith,
        ladder_fp,
        upgrade_on,
    } = ctx;

    // Update running per-call token stats (used for future switch-arithmetic estimates).
    entry.sum_new_tokens += in_tokens as f64;
    entry.sum_output_tokens += out_tokens as f64;
    entry.call_count = entry.call_count.saturating_add(1);
    entry.calls_this_turn = entry.calls_this_turn.saturating_add(1);

    // Turn boundary: close the turn counter and start a new one.
    if turn_boundary == Some(true) && entry.calls_this_turn > 0 {
        entry.sum_calls_per_turn += entry.calls_this_turn as f64;
        entry.completed_turns = entry.completed_turns.saturating_add(1);
        entry.calls_this_turn = 0;
    }

    // ── Determine the actual rule and new pin. ────────────────────────────────────────────────
    let (final_rule, new_pin) = match (rule, served_rung, served_name) {
        // Cold: set pin to whatever served.
        (PinRule::Cold, _, Some(name)) => (PinRule::Cold, name.to_owned()),
        // Upgrade: served rung > start rung → gate failed on pinned rung.
        (_, Some(si), Some(name))
            if gate_failed && si > start_rung && upgrade_on.contains(&UpgradeSignal::GateFail) =>
        {
            (PinRule::UpgradeGateFail, name.to_owned())
        }
        // Downgrade: switch was authorised.
        (PinRule::Downgrade, _, Some(name)) => (PinRule::Downgrade, name.to_owned()),
        // Any other rule: keep the pinned rung (or fallback to served if pin is empty).
        (r, _, _) => (
            r,
            entry
                .pinned_rung
                .clone()
                .or_else(|| served_name.map(str::to_owned))
                .unwrap_or_default(),
        ),
    };

    if gate_failed && served_rung.is_some_and(|si| si > start_rung) {
        entry.escalated = true;
    }

    // Update the pin.
    entry.pinned_rung = Some(new_pin.clone());
    entry.ladder_fp = ladder_fp;

    // Reconcile the estimated switch penalty with what the provider actually billed.
    let switch_arith = reconcile_switch(switch_arith, &pinned_before, &new_pin, written, prices);

    // Emit metrics for switch penalties.
    if let Some(ref sw) = switch_arith
        && sw.decided_switch
    {
        metrics::gauge!("firstpass_switch_penalty_estimated_usd_total").increment(sw.penalty_usd);
        if let Some(billed) = sw.penalty_billed_usd {
            metrics::gauge!("firstpass_switch_penalty_billed_usd_total").increment(billed);
        }
    }

    // Write updated state back to the session table.
    sessions.write_pin(&sk, agent_id.as_deref(), entry, now);

    SessionPinDecision {
        rule: final_rule,
        pinned_before,
        pinned_after: new_pin,
        switch: switch_arith,
    }
}

/// Fill in the reconciliation fields on `switch_arith` once we know the actual billed tokens.
///
/// Only fills when a model switch actually occurred (before ≠ after) and the provider reported
/// cache write tokens.
fn reconcile_switch(
    arith: Option<SwitchArithmetic>,
    pinned_before: &Option<String>,
    pinned_after: &str,
    written: TokenUse,
    prices: &PriceTable,
) -> Option<SwitchArithmetic> {
    let mut arith = arith?;
    // Only reconcile when a model switch occurred and the provider billed cache writes.
    let Some(before) = pinned_before else {
        return Some(arith);
    };
    if before == pinned_after || written.cache_write == 0 {
        return Some(arith);
    }
    // Billed penalty ≈ what the new rung's cache writes cost, at the rate of their lifetime.
    if let Some(price) = prices.get(pinned_after) {
        let billed = price.cost_with_cache(written);
        arith.penalty_billed_usd = Some(billed);
        arith.penalty_delta_usd = Some(billed - arith.penalty_usd);
    }
    Some(arith)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::session_key;
    use crate::cache_ledger::{CacheIdentity, DEFAULT_CACHE_TTL, Touch};
    use firstpass_core::Features;
    use firstpass_core::config::{DowngradePolicy, SessionConfig, SessionPolicy, UpgradeSignal};
    use firstpass_core::cost::{PriceTable, TokenUse};
    use firstpass_core::features::TaskKind;
    use firstpass_core::trace::PinRule;

    fn test_cfg() -> SessionConfig {
        SessionConfig {
            policy: SessionPolicy::Pin,
            safety_margin: 0.5,
            expected_remaining_calls: None,
            upgrade_on: vec![UpgradeSignal::GateFail],
            downgrade: DowngradePolicy::AtTurnBoundary,
        }
    }

    fn features_with_boundary(turn_boundary: Option<bool>) -> Features {
        Features {
            turn_boundary,
            ..Features::new(TaskKind::Other)
        }
    }

    fn ladder() -> Vec<String> {
        vec![
            "anthropic/claude-haiku-4-5".to_owned(),
            "anthropic/claude-sonnet-5".to_owned(),
        ]
    }

    /// Pin to `rung_name` at `rung_idx` in `ladder` and return updated session state.
    #[allow(clippy::too_many_arguments)]
    fn pin_to(
        sessions: &SessionMeter,
        cfg: &SessionConfig,
        tenant: &str,
        session: &str,
        agent: Option<&str>,
        rung_name: &str,
        rung_idx: u32,
        ladder: &[String],
        prices: &PriceTable,
        now: Instant,
    ) {
        let feats = features_with_boundary(None);
        let (_, ctx) = decide(
            sessions, cfg, tenant, session, agent, &feats, ladder, prices, rung_idx, now,
        );
        let _ = update_after_serve(
            sessions,
            ctx,
            Some(rung_idx),
            Some(rung_name),
            false,
            TokenUse::default(),
            1000,
            500,
            None,
            prices,
            now,
        );
    }

    /// Inject warm-cache data for `rung` on `session` with `cached_tokens`.
    fn inject_warm(
        sessions: &SessionMeter,
        tenant: &str,
        session: &str,
        agent: Option<&str>,
        rung: &str,
        cached_tokens: u64,
        now: Instant,
    ) {
        let (provider, _) = rung.split_once('/').unwrap();
        let id = CacheIdentity::new(provider, rung, agent);
        let key = session_key(tenant, session);
        sessions.record_cache(
            &key,
            vec![Touch {
                id,
                cached: Some(cached_tokens),
                ttl: DEFAULT_CACHE_TTL,
                hourly: false,
            }],
            now,
        );
    }

    // ── Cold start ────────────────────────────────────────────────────────────────────────────

    #[test]
    fn cold_start_uses_bandit_rung() {
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder = ladder();
        let feats = features_with_boundary(None);
        let prices = PriceTable::defaults();

        let (rung, ctx) = decide(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            &feats,
            &ladder,
            &prices,
            0,
            Instant::now(),
        );
        assert_eq!(rung, 0);
        assert_eq!(ctx.rule, PinRule::Cold);
        assert!(ctx.pinned_before.is_none());
    }

    #[test]
    fn cold_start_pins_to_served_rung() {
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder = ladder();
        let feats = features_with_boundary(None);
        let prices = PriceTable::defaults();
        let now = Instant::now();

        let (_, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );
        let dec = update_after_serve(
            &sessions,
            ctx,
            Some(0),
            Some("anthropic/claude-haiku-4-5"),
            false,
            TokenUse::default(),
            500,
            200,
            None,
            &prices,
            now,
        );
        assert_eq!(dec.rule, PinRule::Cold);
        assert_eq!(dec.pinned_after, "anthropic/claude-haiku-4-5");

        // Next request: should use pinned rung.
        let feats2 = features_with_boundary(None);
        let (rung2, ctx2) = decide(
            &sessions, &cfg, "t", "s", None, &feats2, &ladder, &prices, 0, now,
        );
        assert_eq!(rung2, 0); // haiku is at index 0
        assert_eq!(ctx2.rule, PinRule::Stay);
        assert_eq!(
            ctx2.pinned_before.as_deref(),
            Some("anthropic/claude-haiku-4-5")
        );
    }

    // ── Tool loop ─────────────────────────────────────────────────────────────────────────────

    #[test]
    fn tool_loop_stays_on_pinned_rung() {
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        // First, pin to rung 1 (sonnet).
        let feats = features_with_boundary(None);
        let (_, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 1, now,
        );
        let _ = update_after_serve(
            &sessions,
            ctx,
            Some(1),
            Some("anthropic/claude-sonnet-5"),
            true,
            TokenUse::default(),
            500,
            200,
            None,
            &prices,
            now,
        );

        // Mid-turn tool loop: should stay on rung 1 (sonnet).
        let feats_loop = features_with_boundary(Some(false));
        let (rung, ctx2) = decide(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            &feats_loop,
            &ladder,
            &prices,
            0,
            now,
        );
        assert_eq!(rung, 1);
        assert_eq!(ctx2.rule, PinRule::PinnedToolLoop);
    }

    // ── Upgrade on gate fail ──────────────────────────────────────────────────────────────────

    #[test]
    fn upgrade_on_gate_fail_repins_to_served_rung() {
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        // Pin to rung 0 (haiku).
        let feats = features_with_boundary(None);
        let (_, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );
        let _ = update_after_serve(
            &sessions,
            ctx,
            Some(0),
            Some("anthropic/claude-haiku-4-5"),
            false,
            TokenUse::default(),
            500,
            200,
            None,
            &prices,
            now,
        );

        // Next request: pinned to rung 0, but gate fails → served at rung 1.
        let feats2 = features_with_boundary(None);
        let (rung2, ctx2) = decide(
            &sessions, &cfg, "t", "s", None, &feats2, &ladder, &prices, 0, now,
        );
        assert_eq!(rung2, 0); // starts at pinned rung
        let dec = update_after_serve(
            &sessions,
            ctx2,
            Some(1),
            Some("anthropic/claude-sonnet-5"),
            true, // served at rung 1
            TokenUse::default(),
            500,
            200,
            None,
            &prices,
            now,
        );
        assert_eq!(dec.rule, PinRule::UpgradeGateFail);
        assert_eq!(dec.pinned_after, "anthropic/claude-sonnet-5");

        // Now pinned to sonnet.
        let feats3 = features_with_boundary(None);
        let (rung3, _) = decide(
            &sessions, &cfg, "t", "s", None, &feats3, &ladder, &prices, 0, now,
        );
        assert_eq!(rung3, 1); // sonnet is at index 1
    }

    // ── Ladder fingerprint / reload ───────────────────────────────────────────────────────────

    #[test]
    fn pin_clears_when_ladder_changes() {
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder_v1 = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        // Pin to rung 0.
        let (_, ctx) = decide(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            &features_with_boundary(None),
            &ladder_v1,
            &prices,
            0,
            now,
        );
        let _ = update_after_serve(
            &sessions,
            ctx,
            Some(0),
            Some("anthropic/claude-haiku-4-5"),
            false,
            TokenUse::default(),
            500,
            200,
            None,
            &prices,
            now,
        );

        // Ladder gains a new rung (simulating a config reload that adds a rung).
        let ladder_v2 = vec![
            "openai/gpt-4.1-mini".to_owned(),
            "anthropic/claude-haiku-4-5".to_owned(),
            "anthropic/claude-sonnet-5".to_owned(),
        ];
        let (rung_v2, ctx_v2) = decide(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            &features_with_boundary(None),
            &ladder_v2,
            &prices,
            0,
            now,
        );
        // Pin cleared → cold start → bandit rung (0).
        assert_eq!(rung_v2, 0);
        assert_eq!(ctx_v2.rule, PinRule::Cold);
    }

    // ── Agent isolation ───────────────────────────────────────────────────────────────────────

    #[test]
    fn subagent_pin_is_independent_of_main_pin() {
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        // Pin main to rung 1 (sonnet).
        let (_, ctx) = decide(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            &features_with_boundary(None),
            &ladder,
            &prices,
            1,
            now,
        );
        let _ = update_after_serve(
            &sessions,
            ctx,
            Some(1),
            Some("anthropic/claude-sonnet-5"),
            true,
            TokenUse::default(),
            500,
            200,
            None,
            &prices,
            now,
        );

        // Subagent "a1" is cold.
        let (rung_sub, ctx_sub) = decide(
            &sessions,
            &cfg,
            "t",
            "s",
            Some("a1"),
            &features_with_boundary(None),
            &ladder,
            &prices,
            0,
            now,
        );
        assert_eq!(rung_sub, 0); // cold → bandit (0)
        assert_eq!(ctx_sub.rule, PinRule::Cold);
    }

    // ── Downgrade / Stay arithmetic ───────────────────────────────────────────────────────────

    /// With a warm cache on sonnet and expected_remaining_calls high enough to clear break-even,
    /// a turn-boundary request should produce a Downgrade decision.
    #[test]
    fn downgrade_fires_at_turn_boundary_when_arithmetic_says_yes() {
        let sessions = SessionMeter::default();
        // expected_remaining_calls = 10 override → arithmetic should decide yes
        let cfg = SessionConfig {
            expected_remaining_calls: Some(10.0),
            ..test_cfg()
        };
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        // Pin to rung 1 (sonnet).
        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            1,
            &ladder,
            &prices,
            now,
        );

        // Inject a warm cache on sonnet with 50k tokens.
        inject_warm(
            &sessions,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            50_000,
            now,
        );

        // Turn boundary → should consider downgrade to haiku (rung 0).
        let feats = features_with_boundary(Some(true));
        let (rung, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );

        // The switch arithmetic must have been computed and authorized.
        assert!(
            ctx.switch_arith.is_some(),
            "switch arithmetic must be computed"
        );
        let sw = ctx.switch_arith.as_ref().unwrap();
        assert!(sw.decided_switch, "switch must be authorized");
        assert_eq!(rung, 0, "should switch to haiku (rung 0)");
        assert_eq!(ctx.rule, PinRule::Downgrade);
    }

    /// With too few expected calls to clear break-even × (1 + margin), must stay on pin.
    #[test]
    fn downgrade_blocked_when_break_even_not_cleared() {
        let sessions = SessionMeter::default();
        // expected_remaining_calls = 2 → not enough to clear break-even after safety margin
        let cfg = SessionConfig {
            expected_remaining_calls: Some(2.0),
            ..test_cfg()
        };
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            1,
            &ladder,
            &prices,
            now,
        );
        inject_warm(
            &sessions,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            50_000,
            now,
        );

        let feats = features_with_boundary(Some(true));
        let (rung, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );

        assert_eq!(rung, 1, "must stay on sonnet when arithmetic says no");
        assert_eq!(ctx.rule, PinRule::Stay);
        // Arithmetic must be present on the receipt even when staying.
        let sw = ctx
            .switch_arith
            .as_ref()
            .expect("arithmetic on receipt even when staying");
        assert!(!sw.decided_switch, "switch must NOT be authorized");
    }

    /// `DowngradePolicy::Never` must keep the pin even at a turn boundary with a warm cache.
    #[test]
    fn downgrade_never_policy_always_stays() {
        let sessions = SessionMeter::default();
        let cfg = SessionConfig {
            downgrade: DowngradePolicy::Never,
            expected_remaining_calls: Some(100.0),
            ..test_cfg()
        };
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            1,
            &ladder,
            &prices,
            now,
        );
        inject_warm(
            &sessions,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            100_000,
            now,
        );

        let feats = features_with_boundary(Some(true));
        let (rung, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );

        assert_eq!(rung, 1, "DowngradePolicy::Never must stay on sonnet");
        // switch_arith is None because the downgrade block was never entered.
        assert!(
            ctx.switch_arith.is_none(),
            "arithmetic not computed for Never policy"
        );
    }

    /// An unknown (None) cached-token size must prevent the downgrade from firing.
    #[test]
    fn unknown_ledger_size_prevents_downgrade() {
        let sessions = SessionMeter::default();
        let cfg = SessionConfig {
            expected_remaining_calls: Some(100.0),
            ..test_cfg()
        };
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            1,
            &ladder,
            &prices,
            now,
        );

        // Inject warm cache with cached = None (unknown size — provider didn't report).
        let key = session_key("t", "s");
        let id = CacheIdentity::new("anthropic", "anthropic/claude-sonnet-5", None);
        sessions.record_cache(
            &key,
            vec![Touch {
                id,
                cached: None,
                ttl: DEFAULT_CACHE_TTL,
                hourly: false,
            }],
            now,
        );

        let feats = features_with_boundary(Some(true));
        let (rung, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );

        assert_eq!(rung, 1, "unknown ledger size must prevent downgrade");
        // switch_arith is None: evaluate_switch returned None.
        assert!(
            ctx.switch_arith.is_none(),
            "arithmetic must be absent when size is unknown"
        );
        assert_eq!(ctx.rule, PinRule::Stay);
    }

    /// A client that writes one-hour cache entries pays the one-hour rate to rebuild the prefix.
    #[test]
    fn hourly_cache_raises_the_switch_penalty() {
        let prices = PriceTable::defaults();
        let now = Instant::now();
        let penalty = |hourly| {
            let sessions = SessionMeter::default();
            let touch = Touch {
                id: CacheIdentity::new("anthropic", "anthropic/claude-sonnet-5", None),
                cached: Some(100_000),
                ttl: DEFAULT_CACHE_TTL,
                hourly,
            };
            sessions.record_cache(&session_key("t", "s"), vec![touch], now);
            let (from, to) = ("anthropic/claude-sonnet-5", "anthropic/claude-haiku-4-5");
            let entry = PinEntry::default();
            evaluate_switch(
                &sessions,
                "t",
                "s",
                None,
                from,
                to,
                &entry,
                &test_cfg(),
                &prices,
                now,
            )
            .unwrap()
            .penalty_usd
        };
        // haiku at $1/M input: 100k x (write - 0.1 read).
        assert!((penalty(false) - 0.115).abs() < 1e-9);
        assert!((penalty(true) - 0.19).abs() < 1e-9);
    }

    /// A downgrade must NOT fire in a tool loop (turn_boundary = false), even with warm cache.
    #[test]
    fn downgrade_does_not_fire_inside_tool_loop() {
        let sessions = SessionMeter::default();
        let cfg = SessionConfig {
            expected_remaining_calls: Some(100.0),
            ..test_cfg()
        };
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            1,
            &ladder,
            &prices,
            now,
        );
        inject_warm(
            &sessions,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            100_000,
            now,
        );

        // Mid-turn (turn_boundary = false) — must stay on pin regardless.
        let feats = features_with_boundary(Some(false));
        let (rung, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );

        assert_eq!(rung, 1, "tool loop must stay on pinned rung");
        assert_eq!(ctx.rule, PinRule::PinnedToolLoop);
        assert!(ctx.switch_arith.is_none(), "no arithmetic in tool loop");
    }

    /// `update_after_serve` with served_rung > start_rung and UpgradeSignal::GateFail fires
    /// UpgradeGateFail; the receipt's `pinned_after` advances to the served rung.
    #[test]
    fn no_downgrade_after_a_gate_failure_escalated_the_session() {
        let sessions = SessionMeter::default();
        let cfg = SessionConfig {
            expected_remaining_calls: Some(10.0),
            ..test_cfg()
        };
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();
        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-haiku-4-5",
            0,
            &ladder,
            &prices,
            now,
        );
        // Haiku fails its gate; sonnet serves.
        let (_, ctx) = decide(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            &features_with_boundary(None),
            &ladder,
            &prices,
            0,
            now,
        );
        update_after_serve(
            &sessions,
            ctx,
            Some(1),
            Some("anthropic/claude-sonnet-5"),
            true,
            TokenUse::default(),
            1000,
            500,
            None,
            &prices,
            now,
        );
        // Same warm cache and turn boundary that authorise a downgrade in
        // `downgrade_fires_at_turn_boundary_when_arithmetic_says_yes`.
        inject_warm(
            &sessions,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            50_000,
            now,
        );
        let (rung, ctx) = decide(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            &features_with_boundary(Some(true)),
            &ladder,
            &prices,
            0,
            now,
        );
        assert_eq!(rung, 1, "haiku already failed this session");
        assert_eq!(ctx.rule, PinRule::Stay);
    }

    /// Two requests of one session overlap. The one that read the pin first finishes last and
    /// must not write back its pre-escalation snapshot.
    #[test]
    fn a_slower_overlapping_request_does_not_undo_an_escalation() {
        let sessions = SessionMeter::default();
        let cfg = SessionConfig {
            expected_remaining_calls: Some(10.0),
            ..test_cfg()
        };
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();
        let haiku = "anthropic/claude-haiku-4-5";
        pin_to(
            &sessions, &cfg, "t", "s", None, haiku, 0, &ladder, &prices, now,
        );
        let read = || {
            decide(
                &sessions,
                &cfg,
                "t",
                "s",
                None,
                &features_with_boundary(None),
                &ladder,
                &prices,
                0,
                now,
            )
            .1
        };
        let (slow, fast) = (read(), read());
        // Fast: haiku fails its gate, sonnet serves.
        update_after_serve(
            &sessions,
            fast,
            Some(1),
            Some("anthropic/claude-sonnet-5"),
            true,
            TokenUse::default(),
            1000,
            500,
            None,
            &prices,
            now,
        );
        // Slow: haiku passed, and it lands afterwards.
        update_after_serve(
            &sessions,
            slow,
            Some(0),
            Some(haiku),
            false,
            TokenUse::default(),
            1000,
            500,
            None,
            &prices,
            now,
        );
        let ctx = read();
        assert!(ctx.entry.escalated);
        assert_eq!(
            ctx.entry.pinned_rung.as_deref(),
            Some("anthropic/claude-sonnet-5")
        );
    }

    /// A failover past a provider error or rate limit is not a verdict on the pinned model.
    #[test]
    fn failover_without_a_gate_failure_leaves_the_pin() {
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();
        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-haiku-4-5",
            0,
            &ladder,
            &prices,
            now,
        );
        let feats = features_with_boundary(None);
        let (_, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );
        let dec = update_after_serve(
            &sessions,
            ctx,
            Some(1),
            Some("anthropic/claude-sonnet-5"),
            false,
            TokenUse::default(),
            1000,
            500,
            None,
            &prices,
            now,
        );
        assert_ne!(dec.rule, PinRule::UpgradeGateFail);
        assert_eq!(dec.pinned_after, "anthropic/claude-haiku-4-5");
        let pin = sessions.read_pin("t", "s", None).expect("pin");
        assert!(!pin.escalated);
    }

    #[test]
    fn update_records_upgrade_and_repins_to_served_rung() {
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        // Cold start → pin to haiku (rung 0).
        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-haiku-4-5",
            0,
            &ladder,
            &prices,
            now,
        );

        // Next call: starts at rung 0 (haiku) but gate fails → served at rung 1 (sonnet).
        let feats = features_with_boundary(None);
        let (start, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );
        assert_eq!(start, 0);

        let dec = update_after_serve(
            &sessions,
            ctx,
            Some(1),
            Some("anthropic/claude-sonnet-5"),
            true,
            TokenUse::default(),
            1000,
            500,
            None,
            &prices,
            now,
        );
        assert_eq!(dec.rule, PinRule::UpgradeGateFail);
        assert_eq!(dec.pinned_after, "anthropic/claude-sonnet-5");

        // Verify the pin was written — next call starts at sonnet.
        let feats2 = features_with_boundary(None);
        let (rung2, _) = decide(
            &sessions, &cfg, "t", "s", None, &feats2, &ladder, &prices, 0, now,
        );
        assert_eq!(rung2, 1);
    }

    /// When served_rung is None (all rungs failed), the pin must not advance.
    #[test]
    fn pin_unchanged_when_served_rung_is_none() {
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-haiku-4-5",
            0,
            &ladder,
            &prices,
            now,
        );

        let feats = features_with_boundary(None);
        let (_, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );
        // served_rung = None (all rungs errored).
        let dec = update_after_serve(
            &sessions,
            ctx,
            None,
            None,
            false,
            TokenUse::default(),
            0,
            0,
            None,
            &prices,
            now,
        );

        // Pin must stay on haiku.
        assert_eq!(dec.pinned_after, "anthropic/claude-haiku-4-5");

        let feats2 = features_with_boundary(None);
        let (rung2, _) = decide(
            &sessions, &cfg, "t", "s", None, &feats2, &ladder, &prices, 0, now,
        );
        assert_eq!(rung2, 0);
    }

    /// A second subagent does not affect the main conversation's pin and vice versa.
    #[test]
    fn subagent_and_main_pins_are_mutually_isolated() {
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        // Pin main to sonnet (rung 1).
        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            1,
            &ladder,
            &prices,
            now,
        );
        // Pin subagent "a1" to haiku (rung 0).
        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            Some("a1"),
            "anthropic/claude-haiku-4-5",
            0,
            &ladder,
            &prices,
            now,
        );

        // Main stays on sonnet (rung 1).
        let (rung_main, _) = decide(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            &features_with_boundary(None),
            &ladder,
            &prices,
            0,
            now,
        );
        assert_eq!(rung_main, 1, "main pin must still be sonnet");

        // Subagent stays on haiku (rung 0).
        let (rung_sub, _) = decide(
            &sessions,
            &cfg,
            "t",
            "s",
            Some("a1"),
            &features_with_boundary(None),
            &ladder,
            &prices,
            1,
            now,
        );
        assert_eq!(rung_sub, 0, "subagent pin must still be haiku");
    }

    /// When the session's pin-entry count is at the cap, writing for a new agent is a no-op:
    /// the new agent's next call is cold.
    #[test]
    fn pins_capped_at_max_tracked_agents_per_session() {
        use firstpass_core::config::MAX_TRACKED_AGENTS;
        let sessions = SessionMeter::default();
        let cfg = test_cfg();
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        // Fill the pin table with MAX_TRACKED_AGENTS distinct agents.
        for i in 0..MAX_TRACKED_AGENTS {
            let agent = format!("a{i}");
            pin_to(
                &sessions,
                &cfg,
                "t",
                "s",
                Some(&agent),
                "anthropic/claude-sonnet-5",
                1,
                &ladder,
                &prices,
                now,
            );
        }

        // One more new agent: write should be silently dropped.
        let new_agent = "overflow";
        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            Some(new_agent),
            "anthropic/claude-sonnet-5",
            1,
            &ladder,
            &prices,
            now,
        );

        // The new agent's read returns None (cold).
        let stored = sessions.read_pin("t", "s", Some(new_agent));
        // read_pin returns a default (cold) PinEntry, not a stored one.
        let stored = stored.expect("read_pin always returns Some");
        assert!(
            stored.pinned_rung.is_none(),
            "dropped agent must have no pinned rung (cold)"
        );
    }

    /// Receipt fields must be re-derivable from the recorded numbers alone:
    /// break_even_calls * (1 + safety_margin) ≤ expected_remaining_calls iff decided_switch.
    #[test]
    fn receipt_arithmetic_is_self_consistent() {
        use firstpass_core::switch::BreakEven;
        let sessions = SessionMeter::default();
        let cfg = SessionConfig {
            expected_remaining_calls: Some(10.0),
            safety_margin: 0.5,
            ..test_cfg()
        };
        let ladder = ladder();
        let prices = PriceTable::defaults();
        let now = Instant::now();

        pin_to(
            &sessions,
            &cfg,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            1,
            &ladder,
            &prices,
            now,
        );
        inject_warm(
            &sessions,
            "t",
            "s",
            None,
            "anthropic/claude-sonnet-5",
            50_000,
            now,
        );

        let feats = features_with_boundary(Some(true));
        let (_, ctx) = decide(
            &sessions, &cfg, "t", "s", None, &feats, &ladder, &prices, 0, now,
        );
        let sw = ctx
            .switch_arith
            .as_ref()
            .expect("arithmetic must be present");

        // Re-derive the break-even from recorded fields.
        match sw.break_even_calls {
            BreakEven::After(n) => {
                let would_switch = sw.expected_remaining_calls > n * (1.0 + sw.safety_margin);
                assert_eq!(
                    would_switch, sw.decided_switch,
                    "re-derived switch decision must match"
                );
            }
            BreakEven::Immediate => assert!(sw.decided_switch, "Immediate always switches"),
            BreakEven::Never => assert!(!sw.decided_switch, "Never never switches"),
        }
    }
}

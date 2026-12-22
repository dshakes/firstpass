//! Server bootstrap shared by the `firstpass` and `firstpass-proxy` binaries: build state from
//! config, open the trace store, and serve until Ctrl-C. Keeping this in the lib means both the
//! unified CLI (`firstpass up`) and the bare proxy binary start the server the exact same way.

use std::sync::Arc;

use crate::bandit::{ContextBucket, StartRungBandit};
use crate::gate::GateHealthRegistry;
use crate::provider::ProviderRegistry;
use crate::{AppState, ProxyConfig, app, store};

/// Initialize the global tracing subscriber from `RUST_LOG` (default `info`). Called by the
/// binaries, not the library internals.
pub fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
}

/// Register a default error budget for every gate named across enforce routes: auto-disable a gate
/// whose abstain rate exceeds 25% over its last 50 runs (SPEC §7.2).
#[must_use]
pub fn build_gate_health(config: &ProxyConfig) -> GateHealthRegistry {
    let mut gate_health = GateHealthRegistry::new();
    if let Some(routing) = config.routing.as_ref() {
        let mut seen = std::collections::HashSet::new();
        for route in &routing.routes {
            for gate in route.gates.iter().chain(&route.deferred_gates) {
                if seen.insert(gate.clone()) {
                    gate_health = gate_health.with_budget(gate.clone(), 50, 0.25);
                }
            }
        }
    }
    gate_health
}

/// Open the trace store, build [`AppState`], and serve the HTTP proxy until Ctrl-C.
///
/// # Errors
/// Returns any error from opening the store, building the HTTP client, binding the listener, or
/// serving.
pub async fn serve(config: ProxyConfig) -> Result<(), Box<dyn std::error::Error>> {
    // Virtual keys (ADR 0017): validate the startup rules before touching the store or binding a
    // port, then re-seed today's spend. This runs BEFORE the trace writer starts draining the
    // spill file, so a spilled receipt is counted exactly once. `None` with the flag unset.
    let vk = match crate::vk::build(&config, |k| std::env::var(k).ok(), jiff::Timestamp::now()) {
        Ok(vk) => vk,
        Err(err) => {
            // `main` prints the Debug form of the returned error, which drops the message.
            tracing::error!("{err}");
            return Err(err as Box<dyn std::error::Error>);
        }
    };
    if vk.is_some() {
        tracing::warn!(
            "virtual keys are ON (experimental): budgets are per process; N replicas allow N x \
             each cap"
        );
    }
    // MCP gateway (ADR 0018), default-off. First, so its startup refusals (open relay, bad
    // `auth_header`, missing credential, forbidden upstream address) fire before anything binds.
    let mcp_gateway = crate::mcp_gateway::from_env(&config)?;
    let (traces, spill, writer) = store::open_with_receipts(&config.db_path, config.receipts_mode)?;
    let bind = config.bind.clone();
    // Build the provider registry from any `[[provider]]` entries in the routing config (Groq,
    // Together, Ollama, …), on top of the built-in anthropic/openai defaults. No config => defaults.
    let provider_defs = config
        .routing
        .as_ref()
        .map(|r| r.providers.as_slice())
        .unwrap_or_default();
    let providers = ProviderRegistry::from_config(
        provider_defs,
        &config.upstream_anthropic,
        &config.upstream_openai,
    );
    let gate_health = build_gate_health(&config);
    if let Some(routing) = config.routing.as_ref() {
        for (route, inbound) in crate::proxy::never_gated_tool_routes(routing, &providers) {
            tracing::warn!(
                route,
                inbound,
                "enforce route mixes provider dialects: tool traffic from these inbound APIs will \
                 never be gated (served as observe passthrough)"
            );
        }
    }
    // Online adaptive conformal (opt-in): seed the live threshold from the fixed one (or 0.5) and
    // let /v1/feedback track it. Absent config => None => fixed-threshold behavior, byte-identical.
    let adaptive = config
        .routing
        .as_ref()
        .and_then(|r| r.escalation.adaptive.as_ref())
        .map(|a| {
            let init = config
                .routing
                .as_ref()
                .and_then(|r| r.escalation.serve_threshold)
                .unwrap_or(0.5);
            Arc::new(std::sync::Mutex::new(
                firstpass_core::conformal::AdaptiveConformal::new(a.alpha, a.gamma, init),
            ))
        });
    let tenant_rate_limiter = crate::proxy::build_tenant_rate_limiter(&config);

    // Anytime-valid risk control (opt-in, ADR 0011). Absent => None => existing behaviour,
    // byte-identical. Present, it still contributes nothing until it certifies something, so
    // enabling it cannot change serving until the evidence exists.
    let eprocess = config
        .routing
        .as_ref()
        .and_then(|r| r.escalation.eprocess.as_ref())
        .map(|e| {
            Arc::new(std::sync::Mutex::new(
                firstpass_core::eprocess::EProcessRiskControl::new(
                    e.alpha, e.delta, e.bet, &e.grid,
                ),
            ))
        });

    // Session promotion (opt-in): in-memory and per-process by design. A promotion is a statement
    // about a live conversation, so it should not outlive the process that observed it — and a
    // stale pin restored from disk would start a fresh session on an expensive rung for reasons
    // nobody can see. Built via the shared helper so tests cannot wire it differently.
    let promoter = crate::proxy::build_promoter_async(&config).await?;

    // Verified-response cache (opt-in): in-memory and per-process, like the promoter. A cached
    // answer is a claim that a gate passed, and that claim should not outlive the process that
    // witnessed it — restoring one from disk would replay a proof nobody in this run observed.
    // Fails fast on an unreachable Redis rather than degrading to a per-replica cache: a cache
    // that quietly stays local is indistinguishable from one that is working.
    let verified_cache = crate::proxy::build_verified_cache(&config).await?;

    // UCB1 start-rung bandit (opt-in): warm-start from stored traces so learning survives
    // restarts. Forgiving: an unreadable or absent store simply yields an empty bandit.
    // ponytail: operator-wide load (load_all_traces) is correct here — the bandit is also
    // operator-wide, keyed by context bucket, not by tenant.
    let bandit = config
        .routing
        .as_ref()
        .and_then(|r| r.escalation.bandit.as_ref())
        .map(|bc| {
            let algorithm = match bc.algorithm {
                firstpass_core::BanditAlgorithm::Ucb1 => crate::bandit::Algorithm::Ucb1,
                firstpass_core::BanditAlgorithm::Thompson => crate::bandit::Algorithm::Thompson,
            };
            // Seed from a fresh UUID: per-process randomness, no new deps (tests seed explicitly).
            let seed = uuid::Uuid::now_v7().as_u128() as u64;
            let mut b = StartRungBandit::with_algorithm(
                bc.min_observations,
                bc.exploration,
                algorithm,
                bc.discount,
                seed,
            );
            if let Ok(traces_history) = store::load_all_traces(&config.db_path) {
                for trace in &traces_history {
                    // A challenger trace's rungs index a different ladder; feeding them would
                    // teach the incumbent ladder's bandit about models it never ran.
                    if trace
                        .experiment
                        .as_ref()
                        .is_some_and(|e| e.arm == firstpass_core::Arm::Challenger)
                    {
                        continue;
                    }
                    let ctx = ContextBucket::from_features(&trace.request.features);
                    b.feed_trace_attempts(&ctx, &trace.attempts);
                }
                tracing::info!(
                    n = traces_history.len(),
                    "bandit warm-started from trace store"
                );
            }
            Arc::new(std::sync::Mutex::new(b))
        });

    // Per-query gate-pass predictor (ADR 0008 Phase 2, opt-in): warm-start from stored traces so
    // the model survives restarts — every attempt with a clear Pass/Fail verdict is a training
    // example. Forgiving: an unreadable or absent store simply yields a zero-init predictor.
    let predictor = config
        .routing
        .as_ref()
        .and_then(|r| r.escalation.predictor.as_ref())
        .map(|pc| {
            let mut p = firstpass_core::PassPredictor::new(pc.lr, pc.l2);
            if let Ok(traces_history) = store::load_all_traces(&config.db_path) {
                let mut n = 0usize;
                for trace in &traces_history {
                    if trace
                        .experiment
                        .as_ref()
                        .is_some_and(|e| e.arm == firstpass_core::Arm::Challenger)
                    {
                        continue; // rung-indexed state belongs to the incumbent ladder
                    }
                    for attempt in &trace.attempts {
                        match attempt.verdict {
                            firstpass_core::Verdict::Pass => {
                                p.update(&trace.request.features, attempt.rung, true);
                                n += 1;
                            }
                            firstpass_core::Verdict::Fail => {
                                p.update(&trace.request.features, attempt.rung, false);
                                n += 1;
                            }
                            firstpass_core::Verdict::Abstain => {}
                        }
                    }
                }
                tracing::info!(examples = n, "predictor warm-started from trace store");
            }
            Arc::new(std::sync::Mutex::new(p))
        });

    // Verified predictive routing (opt-in, ADR): a pre-generation decision-model prior on the
    // start rung. Fails open — a missing API key just disables the prior, it never blocks startup
    // or serving, and the gate still verifies every output regardless.
    let prior = config
        .routing
        .as_ref()
        .and_then(|r| r.escalation.prior.as_ref())
        .and_then(|pc| match std::env::var(&pc.api_key_env) {
            Ok(api_key) => {
                let http = reqwest::Client::builder()
                    .timeout(std::time::Duration::from_millis(pc.timeout_ms))
                    .build()
                    .ok()?;
                Some(Arc::new(crate::prior::PriorClient::new(
                    http,
                    pc.clone(),
                    api_key,
                )))
            }
            Err(_) => {
                tracing::warn!(
                    env_var = %pc.api_key_env,
                    "escalation.prior configured but API key env var is unset — disabling prior (fail open)"
                );
                None
            }
        });

    // Certified-selection experiments: rebuilt from receipts, so a restart cannot re-serve a
    // challenger that was already proven worse. A no-op unless some route has a challenger.
    //
    // Optional shared log (redis-cache feature): if any challenger route sets `redis_url`, all
    // replicas sync through the same Redis list so halt/certify is a cluster-wide decision.
    // `build_experiment_log` fails fast on a missing or unreachable Redis rather than silently
    // falling back to per-replica state — the same policy as `verified_cache` and `promoter`.
    let experiment_log = crate::proxy::build_experiment_log(&config).await?;
    let shared_log = experiment_log.is_some();
    // Today's paired-challenger spend survives a restart, so the daily cap is a daily cap.
    // With a shared log, seeding from local SQLite would double-debit this replica's own today's
    // pairs (the log also carries them); the first log sync handles seeding instead.
    let paired_ledger = Arc::new(crate::proxy::build_paired_ledger(&config, shared_log));
    let experiments = Arc::new({
        let monitor = config
            .routing
            .as_ref()
            .map_or_else(Default::default, |routing| {
                crate::experiment::build_monitor_with(&config.db_path, routing, shared_log)
            });
        if let Some(log) = experiment_log {
            // Attach both the shared log (for cross-replica halt/certify) and the paired ledger
            // (so apply_log_record can seed cluster-wide spend on every sync).
            monitor
                .with_log(log)
                .with_paired_ledger(Arc::clone(&paired_ledger))
        } else {
            monitor
        }
    });
    // Background sync keeps all replicas ≤ 5 s stale. No-op when no log backend is configured.
    experiments.start_sync_task(std::time::Duration::from_secs(5));

    let state = AppState {
        config: Arc::new(config),
        // Observe passthrough may stream SSE, so only bound the CONNECT phase here — a total or
        // read timeout would sever a long-lived stream. (The enforce providers, which never stream
        // through the adapter, carry a full request timeout — see `ProviderRegistry::new`.)
        http: crate::upstream::client_builder().build()?,
        providers,
        gate_health: Arc::new(gate_health),
        shadow_ledger: Arc::new(crate::shadow::ShadowLedger::new()),
        byok: Default::default(),
        sessions: Default::default(),
        mcp_gateway,
        paired_ledger,
        experiments,
        guardrails: Arc::new(crate::guard::GuardrailRegistry::new()),
        traces,
        adaptive,
        eprocess,
        verified_cache,
        promoter,
        bandit,
        predictor,
        prior,
        tenant_rate_limiter,
        spill,
        vk,
    };

    let listener = tokio::net::TcpListener::bind(&bind).await?;
    tracing::info!(%bind, "firstpass listening");
    tracing::info!("offboard: unset ANTHROPIC_BASE_URL");

    axum::serve(listener, app(state)?)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    // Dropping `traces` (via `state`, already out of scope) closes the channel; wait for the
    // writer to flush and exit before the process ends.
    drop(writer);
    Ok(())
}

async fn shutdown_signal() {
    if let Err(err) = tokio::signal::ctrl_c().await {
        tracing::warn!(%err, "failed to install Ctrl-C handler; shutting down anyway");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// T16 end to end: with `FIRSTPASS_VIRTUAL_KEYS` set and a startup rule violated (here: auth
    /// off), the server refuses to start before it opens the store or binds a port.
    #[tokio::test]
    async fn serve_refuses_when_virtual_keys_flag_is_set() {
        let db =
            std::env::temp_dir().join(format!("firstpass-vk-refuse-{}.db", uuid::Uuid::now_v7()));
        let db_s = db.to_string_lossy().into_owned();
        let cfg = ProxyConfig::from_lookup(|k| match k {
            "FIRSTPASS_VIRTUAL_KEYS" => Some("1".to_owned()),
            "FIRSTPASS_DB" => Some(db_s.clone()),
            "FIRSTPASS_BIND" => Some("127.0.0.1:0".to_owned()),
            _ => None,
        })
        .unwrap();
        let err = tokio::time::timeout(std::time::Duration::from_secs(5), serve(cfg))
            .await
            .expect("serve must refuse, not start")
            .unwrap_err()
            .to_string();
        assert!(err.contains("FIRSTPASS_REQUIRE_AUTH"), "{err}");
        assert!(!db.exists(), "must refuse before opening the store");
    }
}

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

// Builders shared by startup and config reload, so both wire a config the same way.

pub(crate) fn build_adaptive(
    config: &ProxyConfig,
) -> Option<Arc<std::sync::Mutex<firstpass_core::conformal::AdaptiveConformal>>> {
    // Online adaptive conformal (opt-in): seed the live threshold from the fixed one (or 0.5) and
    // let /v1/feedback track it. Absent config => None => fixed-threshold behavior, byte-identical.
    let routing = config.routing.as_ref()?;
    let a = routing.escalation.adaptive.as_ref()?;
    let init = routing.escalation.serve_threshold.unwrap_or(0.5);
    Some(Arc::new(std::sync::Mutex::new(
        firstpass_core::conformal::AdaptiveConformal::new(a.alpha, a.gamma, init),
    )))
}

pub(crate) fn build_eprocess(
    config: &ProxyConfig,
) -> Option<Arc<std::sync::Mutex<firstpass_core::eprocess::EProcessRiskControl>>> {
    // Anytime-valid risk control (opt-in, ADR 0011). Absent => None => existing behaviour,
    // byte-identical. Present, it still contributes nothing until it certifies something, so
    // enabling it cannot change serving until the evidence exists.
    let e = config.routing.as_ref()?.escalation.eprocess.as_ref()?;
    Some(Arc::new(std::sync::Mutex::new(
        firstpass_core::eprocess::EProcessRiskControl::new(e.alpha, e.delta, e.bet, &e.grid),
    )))
}

/// An empty start-rung bandit, when configured.
pub(crate) fn new_bandit(config: &ProxyConfig) -> Option<StartRungBandit> {
    let bc = config.routing.as_ref()?.escalation.bandit.as_ref()?;
    let algorithm = match bc.algorithm {
        firstpass_core::BanditAlgorithm::Ucb1 => crate::bandit::Algorithm::Ucb1,
        firstpass_core::BanditAlgorithm::Thompson => crate::bandit::Algorithm::Thompson,
    };
    // Seed from a fresh UUID: per-process randomness, no new deps (tests seed explicitly).
    let seed = uuid::Uuid::now_v7().as_u128() as u64;
    Some(StartRungBandit::with_algorithm(
        bc.min_observations,
        bc.exploration,
        algorithm,
        bc.discount,
        seed,
    ))
}

/// A zero-init gate-pass predictor, when configured.
pub(crate) fn new_predictor(config: &ProxyConfig) -> Option<firstpass_core::PassPredictor> {
    let pc = config.routing.as_ref()?.escalation.predictor.as_ref()?;
    Some(firstpass_core::PassPredictor::new(pc.lr, pc.l2))
}

/// Verified predictive routing (opt-in, ADR): a pre-generation decision-model prior on the
/// start rung. Fails open — a missing API key just disables the prior, it never blocks startup
/// or serving, and the gate still verifies every output regardless.
pub(crate) fn build_prior(config: &ProxyConfig) -> Option<Arc<crate::prior::PriorClient>> {
    let pc = config.routing.as_ref()?.escalation.prior.as_ref()?;
    match std::env::var(&pc.api_key_env) {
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
    }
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
    let vk =
        match crate::vk::build_shared(&config, |k| std::env::var(k).ok(), jiff::Timestamp::now())
            .await
        {
            Ok(vk) => vk,
            Err(err) => {
                // `main` prints the Debug form of the returned error, which drops the message.
                tracing::error!("{err}");
                return Err(err as Box<dyn std::error::Error>);
            }
        };
    match &vk {
        Some(vk) if vk.shared().is_some() => tracing::warn!(
            "virtual keys are ON (experimental): keys, budgets and rate limits are shared through \
             redis. Every key is refused while redis does not answer"
        ),
        Some(_) => tracing::warn!(
            "virtual keys are ON (experimental): budgets are per process; N replicas allow N x \
             each cap"
        ),
        None => {}
    }
    // MCP gateway (ADR 0018), default-off. First, so its startup refusals (open relay, bad
    // `auth_header`, missing credential, forbidden upstream address) fire before anything binds.
    let mcp_gateway = crate::mcp_gateway::from_env(&config).await?;
    let (traces, spill, writer) = store::open_as(
        &config.db_path,
        config.receipts_mode,
        config.replica.clone(),
    )
    // `main` prints the Debug form, which drops the message.
    .inspect_err(|err| tracing::error!("{err}"))?;

    // Row 4: re-seed session spend from today's receipts. This runs AFTER the writer opens (so
    // migrate() has set user_version) but BEFORE state is built, so the first live request sees
    // the correct per-session totals.
    //
    // Day spend has its own table: a receipt does not say which bucket (the caller's key,
    // `anon:{tenant}` or `nokey:{tenant}`) its cost was charged to.
    let now = jiff::Timestamp::now();
    let today = crate::vk::utc_day(now); // "YYYY-MM-DD" for SQLite ts >= prefix comparison
    let (byok, day_writer) =
        crate::byok::ByokMeter::stored(store::open_migrated(&config.db_path)?, now)?;
    let sessions: Arc<crate::budget::SessionMeter> = Default::default();
    if let Ok(conn) = store::open_migrated(&config.db_path) {
        // Session spend only — session_id is unambiguous, no BYOK vs anon ambiguity.
        match store::session_spend_since(&conn, &today) {
            Ok(rows) => {
                let n = rows.len();
                for (session, tenant, usd) in rows {
                    let now_i = std::time::Instant::now();
                    sessions.seed(&tenant, &session, usd, now_i);
                }
                tracing::debug!(n, "boot: re-seeded session spend");
            }
            Err(e) => tracing::warn!(err = %e, "boot: could not re-seed session spend"),
        }
    }

    warn_weaker_per_replica(&config);

    let bind = config.bind.clone();
    let db_path = config.db_path.clone();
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
        crate::sunset::announce(None, routing);
        crate::models::announce(routing);
    }
    let adaptive = build_adaptive(&config);
    let tenant_rate_limiter = crate::proxy::build_tenant_rate_limiter(&config);

    let eprocess = build_eprocess(&config);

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
    let bandit = new_bandit(&config).map(|mut b| {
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
    let predictor = new_predictor(&config).map(|mut p| {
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

    let prior = build_prior(&config);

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
        byok: Arc::new(byok),
        sessions,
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

    let shared = state.vk.as_ref().and_then(|vk| vk.shared().cloned());
    let otel_config = crate::otel::OtelConfig::from_lookup(|k| std::env::var(k).ok());
    let prompt_salt = state.config.prompt_salt.clone();

    // Config reload (SIGHUP) is wired only when the routing config came from a file; otherwise
    // there is nothing to re-read and SIGHUP keeps its default action.
    let config_path = state
        .config
        .config_hash
        .as_ref()
        .and_then(|_| std::env::var_os("FIRSTPASS_CONFIG"));
    let mut sighup: Option<tokio::task::JoinHandle<()>> = None;
    let router = match config_path {
        Some(path) => {
            let reloader = crate::reload::Reloader::new(state, path.into())?;
            #[cfg(unix)]
            {
                sighup = Some(reloader.listen_sighup()?);
            }
            reloader.router()
        }
        None => app(state)?,
    };
    // Opt-in OTLP trace export. Off (no `OTEL_EXPORTER_OTLP*_ENDPOINT`): nothing is built.
    let (router, otel) = match otel_config {
        Some(c) => {
            let (exporter, worker) = crate::otel::start(c, &prompt_salt)?;
            tracing::info!("OTLP trace export on");
            (router.layer(axum::Extension(exporter)), Some(worker))
        }
        None => (router, None),
    };

    let listener = tokio::net::TcpListener::bind(&bind).await?;
    tracing::info!(%bind, "firstpass listening");
    tracing::info!("offboard: unset ANTHROPIC_BASE_URL");

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    if let Some(shared) = shared {
        shared.drain(std::time::Duration::from_secs(2)).await;
    }
    if let Some(worker) = otel {
        worker.shutdown(std::time::Duration::from_secs(3)).await;
    }

    // Both writers exit when the last sender is dropped. The server's went with the router; the
    // SIGHUP listener holds another, and detached work (receipts being built, shadow and paired
    // calls) may hold more for a moment, hence the bounded wait.
    if let Some(task) = sighup.take() {
        task.abort();
    }
    tokio::join!(
        store::drain_writer(writer, WRITER_DRAIN),
        store::drain_writer(day_writer, WRITER_DRAIN),
    );
    // Release the writer lock so the next process can start immediately without a stale PID.
    store::release_writer_lock(std::path::Path::new(&db_path));
    Ok(())
}

/// What several replicas do correctly but less strictly than one (ADR 0022), said once at startup.
fn warn_weaker_per_replica(config: &ProxyConfig) {
    let Some((n, r)) = config.shares().zip(config.replica.as_ref()) else {
        return;
    };
    tracing::info!(
        replica = %r.id,
        of = n,
        "one of several replicas: spend caps and the live risk controller's delta are divided by \
         the number of replicas"
    );
    let routing = config.routing.as_ref();
    for (set, what) in [
        (
            routing.is_some_and(|c| c.breaker.session_scoped()),
            "session [breaker] limits are counted per replica, so a session spread over several can \
             pass them up to that many times over",
        ),
        (
            config.tenant_rate_per_sec.is_some(),
            "FIRSTPASS_TENANT_RATE_PER_SEC is enforced per replica: tenants can reach that many \
             times the rate",
        ),
        (
            routing.is_some_and(|c| c.guardrail.is_some()),
            "[guardrail] demotes on one replica's outcomes: the others keep enforcing until they \
             see enough of their own",
        ),
        (
            routing.is_some_and(|c| c.routes.iter().any(|r| !r.gates.is_empty())),
            "a gate that keeps abstaining is switched off per replica; each receipt shows which \
             gates ran",
        ),
    ] {
        if set {
            tracing::warn!(replicas = n, "{what}");
        }
    }
}

/// How long shutdown waits for queued receipts to reach the store. Under the 10 s `docker stop`
/// allows before it kills the process.
const WRITER_DRAIN: std::time::Duration = std::time::Duration::from_secs(5);

/// Resolves on Ctrl-C or, on unix, SIGTERM: what `docker stop` and a Kubernetes pod termination
/// send. Without it the process ignores the request and is killed when the grace period ends.
async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            tracing::warn!(%err, "failed to install Ctrl-C handler; shutting down anyway");
        }
    };
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => tokio::select! {
                () = ctrl_c => {}
                _ = term.recv() => {}
            },
            Err(err) => {
                tracing::warn!(%err, "failed to install SIGTERM handler; Ctrl-C still works");
                ctrl_c.await;
            }
        }
    }
    #[cfg(not(unix))]
    ctrl_c.await;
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

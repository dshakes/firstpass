//! Config reload without a restart (SIGHUP).
//!
//! The server's router is rebuilt from a new [`AppState`] and swapped behind an `RwLock`. Each
//! request clones the router that is current when it arrives, so it finishes on the config,
//! providers and learned state it started with; later requests see the new ones.
//!
//! A reload is all-or-nothing. A file that fails validation, or that changes something only a
//! restart can apply, leaves the old config serving.

use std::path::PathBuf;
use std::sync::{Arc, PoisonError, RwLock};

use axum::Router;
use axum::extract::Request;
use firstpass_core::config::Config;

use crate::config::ConfigError;
use crate::error::ProxyError;
use crate::provider::ProviderRegistry;
use crate::proxy::app_with_slots;
use crate::{AppState, ProxyConfig, run};

/// Why a reload was refused. The previous config keeps serving in every case.
#[derive(Debug, thiserror::Error)]
pub enum ReloadError {
    /// The config file could not be read.
    #[error("reading {path}: {source}")]
    Read {
        /// The file that was read.
        path: PathBuf,
        /// The I/O failure.
        source: std::io::Error,
    },
    /// The same validation that runs at startup rejected the file.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The file changes something that only a restart can apply.
    #[error("restart required: {0}")]
    RestartRequired(&'static str),
    /// A component built from the config could not be built.
    #[error("{0}")]
    Build(String),
}

/// What is currently serving.
struct Live {
    state: AppState,
    router: Router,
}

struct Shared {
    live: RwLock<Live>,
    path: PathBuf,
    slots: Arc<crate::slots::Slots>,
}

/// Owns the live config and swaps it on [`reload`](Reloader::reload). Cheap to clone.
#[derive(Clone)]
pub struct Reloader(Arc<Shared>);

impl std::fmt::Debug for Reloader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reloader")
            .field("path", &self.0.path)
            .finish_non_exhaustive()
    }
}

impl Reloader {
    /// Serve `state`, re-reading `path` on each reload.
    ///
    /// # Errors
    /// Whatever [`crate::app`] returns for `state`.
    pub fn new(state: AppState, path: PathBuf) -> Result<Self, ProxyError> {
        let slots =
            crate::slots::Slots::new(state.config.max_concurrency, state.config.disconnect_grace);
        let router = app_with_slots(state.clone(), slots.clone())?.with_state(());
        for result in ["ok", "error"] {
            metrics::counter!("firstpass_config_reloads_total", "result" => result).increment(0);
        }
        publish_hash(None, state.config.config_hash.as_deref());
        Ok(Self(Arc::new(Shared {
            live: RwLock::new(Live { state, router }),
            path,
            slots,
        })))
    }

    /// The router to serve: it forwards every request to whichever config is current.
    pub fn router(&self) -> Router {
        let this = self.clone();
        Router::new().fallback_service(tower::service_fn(move |req: Request| {
            // A poisoned lock still holds a whole `Live` (it is only ever assigned), so serve it.
            let mut router = this
                .0
                .live
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .router
                .clone();
            tower::Service::call(&mut router, req)
        }))
    }

    /// The state new requests are served with.
    #[must_use]
    pub fn state(&self) -> AppState {
        let live = self.0.live.read().unwrap_or_else(PoisonError::into_inner);
        live.state.clone()
    }

    /// Reload on every SIGHUP for the life of the runtime.
    ///
    /// # Errors
    /// If the signal handler cannot be installed.
    #[cfg(unix)]
    pub fn listen_sighup(&self) -> std::io::Result<tokio::task::JoinHandle<()>> {
        use tokio::signal::unix::{SignalKind, signal};
        let mut hup = signal(SignalKind::hangup())?;
        let this = self.clone();
        Ok(tokio::spawn(async move {
            while hup.recv().await.is_some() {
                // Logged and counted inside; a refused reload keeps the old config.
                let _ = this.reload().await;
            }
        }))
    }

    /// Re-read the config file and swap it in. Logs and counts the outcome.
    ///
    /// ponytail: callers are serialised by the single signal task; add a lock here if a second
    /// trigger ever appears.
    ///
    /// # Errors
    /// [`ReloadError`]; the previous config is still serving.
    pub async fn reload(&self) -> Result<(), ReloadError> {
        let old_hash = self.state().config.config_hash.clone();
        let result = self.try_reload().await;
        match &result {
            Ok(reset) => {
                let state = self.state();
                let new_hash = state.config.config_hash.as_deref();
                publish_hash(old_hash.as_deref(), new_hash);
                metrics::counter!("firstpass_config_reloads_total", "result" => "ok").increment(1);
                metrics::gauge!("firstpass_config_last_reload_timestamp_seconds")
                    .set(jiff::Timestamp::now().as_second() as f64);
                tracing::info!(
                    old_sha256 = old_hash.as_deref().unwrap_or("none"),
                    new_sha256 = new_hash.unwrap_or("none"),
                    routes = state.config.routing.as_ref().map_or(0, |r| r.routes.len()),
                    reset = ?reset,
                    "config reloaded; environment-only settings (listen address, FIRSTPASS_MODE, \
                     feature flags) do not reload"
                );
            }
            Err(e) => {
                metrics::counter!("firstpass_config_reloads_total", "result" => "error")
                    .increment(1);
                tracing::error!(
                    error = %e,
                    active_sha256 = old_hash.as_deref().unwrap_or("none"),
                    "config reload refused; still serving the previous config"
                );
            }
        }
        result.map(|_| ())
    }

    /// Returns the names of the learned state that had to start over.
    async fn try_reload(&self) -> Result<Vec<&'static str>, ReloadError> {
        let path = self.0.path.clone();
        let read = tokio::task::spawn_blocking(move || std::fs::read_to_string(path))
            .await
            .map_err(|e| ReloadError::Build(e.to_string()))?;
        let toml = read.map_err(|source| ReloadError::Read {
            path: self.0.path.clone(),
            source,
        })?;

        let old = self.state();
        let config = old.config.with_routing_toml(&toml)?;
        if config.virtual_keys {
            crate::vk::validate_config(&config, |k| std::env::var(k).ok())?;
        }
        let previous = old.config.clone();
        let (state, reset) = rebuild(old, config).await?;
        let applied = state.config.clone();
        let router = app_with_slots(state.clone(), self.0.slots.clone())
            .map_err(|e| ReloadError::Build(e.to_string()))?
            .with_state(());
        *self.0.live.write().unwrap_or_else(PoisonError::into_inner) = Live { state, router };
        // After the swap: a refused reload must not announce the config it rejected.
        if let Some(routing) = applied.routing.as_ref() {
            crate::sunset::announce(previous.routing.as_ref(), routing);
            crate::models::announce(routing);
        }
        Ok(reset)
    }
}

/// An info gauge: 1 on the active hash, 0 on the one it replaced.
fn publish_hash(old: Option<&str>, new: Option<&str>) {
    for (hash, value) in [(old, 0.0), (new, 1.0)] {
        if let Some(hash) = hash {
            metrics::gauge!("firstpass_config_info", "sha256" => hash.to_owned()).set(value);
        }
    }
}

/// Refuse changes whose running state cannot be rebuilt or carried over consistently.
fn check_reloadable(old: &Config, new: &Config) -> Result<(), ReloadError> {
    // An empty file parses. Swapping it in would turn off every route, gate, budget and breaker
    // and log a successful reload, which is what a truncated write looks like.
    if !old.routes.is_empty() && new.routes.is_empty() {
        return Err(ReloadError::RestartRequired(
            "the new config has no routes (an empty or truncated file?); removing every route \
             needs a restart",
        ));
    }
    // Experiment evidence, its sync task and paired spend are keyed by route position and ladder.
    let experiments = |c: &Config| {
        let routes: Vec<_> = c
            .routes
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.challenger.is_empty())
            .collect();
        if routes.is_empty() {
            String::new()
        } else {
            format!("{routes:?}{:?}", c.gate_defs)
        }
    };
    if experiments(old) != experiments(new) {
        return Err(ReloadError::RestartRequired(
            "a route with [route.challenger] changed (its ladder, gates, position or the \
             experiment itself)",
        ));
    }
    if format!("{:?}", old.mcp_servers) != format!("{:?}", new.mcp_servers) {
        return Err(ReloadError::RestartRequired("[[mcp_server]] changed"));
    }
    // Guardrail demotions and shadow spend are keyed by route position.
    let positional =
        |c: &Config| c.guardrail.is_some() || c.routes.iter().any(|r| r.shadow.is_some());
    let moved = old.routes.iter().enumerate().any(|(i, r)| {
        new.routes
            .get(i)
            .is_none_or(|n| format!("{:?}", n.match_) != format!("{:?}", r.match_))
    });
    if (positional(old) || positional(new)) && moved {
        return Err(ReloadError::RestartRequired(
            "routes were removed, reordered or re-matched while [guardrail] or [route.shadow] \
             holds per-route state (appending routes is fine)",
        ));
    }
    Ok(())
}

/// The new [`AppState`]: everything derived from the config is rebuilt, everything accumulated is
/// carried over, except learned state that the change would invalidate.
async fn rebuild(
    old: AppState,
    config: ProxyConfig,
) -> Result<(AppState, Vec<&'static str>), ReloadError> {
    let (Some(was), Some(now)) = (old.config.routing.as_ref(), config.routing.as_ref()) else {
        return Err(ReloadError::Build("no routing config to reload".to_owned()));
    };
    check_reloadable(was, now)?;

    // What a rung index, a "passed" or a "served" means. If it changes, state learned under it is
    // void: `stream = "window"` serves text the gates have not seen.
    let meaning = |c: &Config| {
        let routes: Vec<_> = c
            .routes
            .iter()
            .map(|r| (&r.ladder, &r.gates, r.window_chars()))
            .collect();
        format!(
            "{routes:?}{:?}{:?}{:?}",
            c.gate_defs, c.providers, c.escalation.serve_threshold
        )
    };
    let void = meaning(was) != meaning(now);
    let (a, b) = (&was.escalation, &now.escalation);
    macro_rules! stale {
        ($section:ident) => {
            void || format!("{:?}", a.$section) != format!("{:?}", b.$section)
        };
    }
    let mut reset = Vec::new();

    let mut state = old.clone();
    if format!("{:?}", was.providers) != format!("{:?}", now.providers) {
        state.providers = ProviderRegistry::from_config(
            &now.providers,
            &config.upstream_anthropic,
            &config.upstream_openai,
        );
    }
    if stale!(bandit) {
        state.bandit = run::new_bandit(&config).map(|b| Arc::new(std::sync::Mutex::new(b)));
        if old.bandit.is_some() {
            reset.push("bandit");
        }
    }
    if stale!(predictor) {
        state.predictor = run::new_predictor(&config).map(|p| Arc::new(std::sync::Mutex::new(p)));
        if old.predictor.is_some() {
            reset.push("predictor");
        }
    }
    if stale!(adaptive) {
        state.adaptive = run::build_adaptive(&config);
        if old.adaptive.is_some() {
            reset.push("adaptive");
        }
    }
    if stale!(eprocess) {
        state.eprocess = run::build_eprocess(&config);
        if old.eprocess.is_some() {
            reset.push("eprocess");
        }
    }
    if stale!(session_promotion) {
        state.promoter = crate::proxy::build_promoter_async(&config)
            .await
            .map_err(ReloadError::Build)?;
        if old.promoter.is_some() {
            reset.push("session_promotion");
        }
    }
    if stale!(verified_cache) {
        state.verified_cache = crate::proxy::build_verified_cache(&config)
            .await
            .map_err(ReloadError::Build)?;
        if old.verified_cache.is_some() {
            reset.push("verified_cache");
        }
        if b.verified_cache
            .as_ref()
            .is_some_and(|c| c.redis_url.is_some())
        {
            tracing::warn!(
                "verified cache is in redis and was not flushed: entries proven under the previous \
                 gates can be served until their TTL"
            );
        }
    }
    // Stateless, and its `rungs` were validated against the new ladders.
    state.prior = run::build_prior(&config);

    // Last, after every fallible step: this registry is shared with the old config. Auto-disabled
    // gates stay disabled.
    for route in &now.routes {
        for gate in route.gates.iter().chain(&route.deferred_gates) {
            state.gate_health.ensure_budget(gate.clone(), 50, 0.25);
        }
    }
    if void {
        crate::drift::reset();
    }
    state.config = Arc::new(config);
    Ok((state, reset))
}

#[cfg(test)]
mod tests {
    use axum::Json;
    use axum::body::Body;
    use axum::routing::post;
    use serde_json::{Value, json};
    use tokio::sync::Notify;
    use tower::ServiceExt as _;

    use super::*;

    #[derive(Default)]
    struct Gates {
        entered: Notify,
        release: Notify,
    }

    /// An Anthropic-shaped upstream that answers with the model's own name. `escalate` prompts get
    /// an empty answer (failing `non-empty`) from every model but `m-c` and `m-b` when slow.
    async fn upstream(gates: Arc<Gates>) -> String {
        let app = Router::new().route(
            "/v1/messages",
            post(move |Json(body): Json<Value>| {
                let gates = Arc::clone(&gates);
                async move {
                    let model = body["model"].as_str().unwrap_or_default().to_owned();
                    let prompt = body["messages"].to_string();
                    if prompt.contains("slow") && model == "m-a" {
                        gates.entered.notify_one();
                        gates.release.notified().await;
                    }
                    let fails = (prompt.contains("slow") && model == "m-a")
                        || (prompt.contains("escalate") && model != "m-c");
                    let text = if fails { String::new() } else { model.clone() };
                    Json(json!({
                        "id": "msg", "type": "message", "role": "assistant", "model": model,
                        "content": [{ "type": "text", "text": text }],
                        "stop_reason": "end_turn",
                        "usage": { "input_tokens": 1, "output_tokens": 1 },
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{addr}")
    }

    /// A routing document: one enforce route over `rungs`, plus `extra` sections.
    fn toml(rungs: &[&str], extra: &str) -> String {
        let prices: String = ["m-a", "m-b", "m-c"]
            .iter()
            .map(|m| {
                format!(
                    "[[price]]\nmodel = \"anthropic/{m}\"\ninput_per_mtok = 1.0\n\
                     output_per_mtok = 5.0\n"
                )
            })
            .collect();
        let ladder: Vec<String> = rungs.iter().map(|m| format!("\"anthropic/{m}\"")).collect();
        format!(
            "{extra}\n{prices}\n[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [{}]\n\
             gates = [\"non-empty\"]\n",
            ladder.join(", ")
        )
    }

    struct Harness {
        reloader: Reloader,
        path: PathBuf,
        gates: Arc<Gates>,
    }

    async fn harness(first: &str) -> Harness {
        let gates = Arc::new(Gates::default());
        let base = upstream(Arc::clone(&gates)).await;
        let id = uuid::Uuid::now_v7();
        let path = std::env::temp_dir().join(format!("firstpass-reload-{id}.toml"));
        std::fs::write(&path, first).unwrap();
        let db = std::env::temp_dir().join(format!("firstpass-reload-{id}.db"));
        let (traces, _writer) = crate::store::open(&db).unwrap();
        let config = ProxyConfig::from_lookup(|k| match k {
            "FIRSTPASS_CONFIG_TOML" => Some(first.to_owned()),
            "FIRSTPASS_UPSTREAM_ANTHROPIC" => Some(base.clone()),
            "FIRSTPASS_DB" => Some(db.to_string_lossy().into_owned()),
            "FIRSTPASS_MODE" => Some("enforce".to_owned()),
            _ => None,
        })
        .unwrap();
        let state = AppState {
            providers: ProviderRegistry::from_config(&[], &base, &base),
            promoter: crate::proxy::build_promoter_async(&config).await.unwrap(),
            bandit: run::new_bandit(&config).map(|b| Arc::new(std::sync::Mutex::new(b))),
            predictor: run::new_predictor(&config).map(|p| Arc::new(std::sync::Mutex::new(p))),
            prior: run::build_prior(&config),
            gate_health: Arc::new(run::build_gate_health(&config)),
            config: Arc::new(config),
            http: reqwest::Client::new(),
            shadow_ledger: Arc::default(),
            paired_ledger: Arc::default(),
            experiments: Arc::default(),
            guardrails: Arc::default(),
            byok: Default::default(),
            sessions: Default::default(),
            mcp_gateway: None,
            traces,
            adaptive: None,
            eprocess: None,
            verified_cache: None,
            tenant_rate_limiter: None,
            spill: None,
            vk: None,
        };
        Harness {
            reloader: Reloader::new(state, path.clone()).unwrap(),
            path,
            gates,
        }
    }

    /// Send one request and return the served text.
    async fn ask(router: Router, prompt: &str) -> String {
        let req = Request::post("/v1/messages")
            .header("content-type", "application/json")
            .header("x-api-key", "k")
            .header("x-firstpass-session", "s")
            .body(Body::from(
                json!({ "model": "x", "max_tokens": 8,
                        "messages": [{ "role": "user", "content": prompt }] })
                .to_string(),
            ))
            .unwrap();
        let resp = router.oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(status.is_success(), "{status}: {bytes:?}");
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        body["content"][0]["text"].as_str().unwrap().to_owned()
    }

    async fn scrape(router: Router) -> String {
        let req = Request::get("/metrics").body(Body::empty()).unwrap();
        let resp = router.oneshot(req).await.unwrap();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    fn metric(scrape: &str, series: &str) -> f64 {
        scrape
            .lines()
            .find_map(|l| l.strip_prefix(series))
            .map_or(0.0, |v| v.trim().parse().unwrap())
    }

    #[tokio::test]
    async fn retargeting_an_alias_switches_the_served_model_and_its_sunset_header() {
        // `m-a` has a sunset; retargeting the alias to `m-b` moves traffic off it.
        let aliased = |target: &str| {
            format!(
                "[[model_alias]]\nalias = \"fast\"\ntarget = \"anthropic/{target}\"\n\
                 [[price]]\nmodel = \"anthropic/m-a\"\ninput_per_mtok = 1.0\n\
                 output_per_mtok = 5.0\nsunset = \"2020-01-02\"\n\
                 [[price]]\nmodel = \"anthropic/m-b\"\ninput_per_mtok = 1.0\n\
                 output_per_mtok = 5.0\n\
                 [[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"fast\"]\n\
                 gates = [\"non-empty\"]\n"
            )
        };
        let served = |router: Router| async move {
            let req = Request::post("/v1/messages")
                .header("content-type", "application/json")
                .header("x-api-key", "k")
                .body(Body::from(
                    json!({ "model": "x", "max_tokens": 8,
                            "messages": [{ "role": "user", "content": "hi" }] })
                    .to_string(),
                ))
                .unwrap();
            let resp = router.oneshot(req).await.unwrap();
            let h = |n: &str| {
                resp.headers()
                    .get(n)
                    .map(|v| v.to_str().unwrap().to_owned())
            };
            (h("x-firstpass-served-model"), h("x-firstpass-model-sunset"))
        };
        let h = harness(&aliased("m-a")).await;
        let (model, sunset) = served(h.reloader.router()).await;
        assert_eq!(model.as_deref(), Some("anthropic/m-a"));
        assert_eq!(sunset.as_deref(), Some("2020-01-02"));
        let gauge = "firstpass_model_sunset_days{model=\"anthropic/m-a\"}";
        assert!(metric(&scrape(h.reloader.router()).await, gauge) < 0.0);

        std::fs::write(&h.path, aliased("m-b")).unwrap();
        h.reloader.reload().await.unwrap();
        let (model, sunset) = served(h.reloader.router()).await;
        assert_eq!(model.as_deref(), Some("anthropic/m-b"));
        assert_eq!(sunset, None, "no date configured for the new target");
    }

    #[tokio::test]
    async fn reload_changes_new_requests_and_leaves_in_flight_ones_alone() {
        let h = harness(&toml(&["m-a", "m-b"], "# swap test")).await;
        // One router for the whole test, as the server holds one.
        let router = h.reloader.router();
        let old_hash = h.reloader.state().config.config_hash.clone().unwrap();

        let in_flight = tokio::spawn(ask(router.clone(), "slow"));
        h.gates.entered.notified().await;

        std::fs::write(&h.path, toml(&["m-c"], "# swap test")).unwrap();
        h.reloader.reload().await.unwrap();
        assert_eq!(ask(router.clone(), "hi").await, "m-c");

        h.gates.release.notify_one();
        assert_eq!(in_flight.await.unwrap(), "m-b", "old ladder's next rung");

        let new_hash = h.reloader.state().config.config_hash.clone().unwrap();
        assert_ne!(old_hash, new_hash);
        let s = scrape(router).await;
        let info = |h: &str| metric(&s, &format!("firstpass_config_info{{sha256=\"{h}\"}}"));
        assert_eq!((info(&old_hash), info(&new_hash)), (0.0, 1.0), "{s}");
    }

    /// A certificate says how often answers served *this way* are wrong. `window` serves another.
    #[tokio::test]
    async fn s2_changing_the_stream_mode_voids_the_certificate() {
        let route = |stream: &str| {
            let all = toml(
                &["m-a"],
                "[escalation.eprocess]\nalpha = 0.1\ndelta = 0.05\n",
            );
            all.replacen("[[route]]\n", &format!("[[route]]\n{stream}"), 1)
        };
        let window = "stream = \"window\"\n";
        let longer = "stream = \"window\"\nstream_window_chars = 9\n";
        for (was, now, kept) in [
            ("", window, false),
            (window, "", false),
            (window, longer, false),
            (
                window,
                "stream = \"window\"\nstream_window_chars = 400\n",
                true,
            ),
        ] {
            let h = harness(&route(was)).await;
            // As the boot path builds it.
            std::fs::write(&h.path, route(was) + "\n# same\n").unwrap();
            let mut state = h.reloader.state();
            state.eprocess = run::build_eprocess(&state.config);
            let e = state.eprocess.clone().expect("configured");
            for _ in 0..500 {
                e.lock().unwrap().observe_served(1.0, true);
            }
            assert!(e.lock().unwrap().certified_threshold().is_some());
            let config = ProxyConfig::from_lookup(|k| match k {
                "FIRSTPASS_CONFIG_TOML" => Some(route(now)),
                "FIRSTPASS_DB" => Some(state.config.db_path.clone()),
                _ => None,
            })
            .unwrap();
            let (new, reset) = rebuild(state, config).await.unwrap();
            let certified = new
                .eprocess
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .certified_threshold()
                .is_some();
            assert_eq!(certified, kept, "{was:?} -> {now:?}");
            assert_eq!(reset.contains(&"eprocess"), !kept);
        }
    }

    #[tokio::test]
    async fn refused_reload_keeps_serving_the_old_config_and_counts_it() {
        let h = harness(&toml(&["m-a"], "# refusal test")).await;
        let router = h.reloader.router();
        let hash = h.reloader.state().config.config_hash.clone();
        const ERRORS: &str = "firstpass_config_reloads_total{result=\"error\"}";

        let challenger = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/m-c\"]\n\
                          gates = [\"non-empty\"]\n[route.challenger]\npercent = 10.0\n\
                          ladder = [\"anthropic/m-b\"]\n";
        for (bad, why) in [
            ("this is not = = toml".to_owned(), "routing config error"),
            // Parses as TOML, fails the semantic validation startup runs.
            (
                toml(&["m-c"], "").replace("non-empty", "no-such-gate"),
                "no-such-gate",
            ),
            // Valid, but only a restart can apply it.
            (
                toml(&["m-c"], "").replace("[[route]]", &format!("{challenger}[[route]]")),
                "restart required",
            ),
        ] {
            let before = metric(&scrape(router.clone()).await, ERRORS);
            std::fs::write(&h.path, &bad).unwrap();
            let err = h.reloader.reload().await.unwrap_err().to_string();
            assert!(err.contains(why), "{err}");
            assert_eq!(ask(router.clone(), "hi").await, "m-a", "{bad}");
            assert_eq!(h.reloader.state().config.config_hash, hash);
            assert!(metric(&scrape(router.clone()).await, ERRORS) > before);
        }
        std::fs::remove_file(&h.path).unwrap();
        assert!(matches!(
            h.reloader.reload().await,
            Err(ReloadError::Read { .. })
        ));
        assert_eq!(ask(router, "hi").await, "m-a");
    }

    #[tokio::test]
    async fn changing_ladder_length_restarts_rung_indexed_state() {
        let sections = |rungs: usize| {
            format!(
                "[escalation]\nmax_rungs_per_request = 3\n\
                 [escalation.session_promotion]\nafter_failures = 1\nwindow = \"1h\"\n\
                 [escalation.bandit]\n[escalation.predictor]\n\
                 [escalation.prior]\nprovider = \"typesafe\"\napi_key_env = \"PATH\"\n\
                 base_url = \"http://127.0.0.1:1\"\nrungs = [{}]\n",
                vec!["\"r\""; rungs].join(", ")
            )
        };
        let h = harness(&toml(&["m-a", "m-b", "m-c"], &sections(3))).await;
        let router = h.reloader.router();
        // Climbs to rung 2, which promotes the session there.
        assert_eq!(ask(router.clone(), "escalate").await, "m-c");
        assert_eq!(ask(router.clone(), "hi").await, "m-c", "promoted");
        let before = h.reloader.state();

        // A budget-only edit keeps everything learned.
        let budget = format!("[budget]\nper_request_usd = 1.0\n{}", sections(3));
        std::fs::write(&h.path, toml(&["m-a", "m-b", "m-c"], &budget)).unwrap();
        h.reloader.reload().await.unwrap();
        let kept = h.reloader.state();
        assert!(Arc::ptr_eq(
            before.bandit.as_ref().unwrap(),
            kept.bandit.as_ref().unwrap()
        ));
        assert_eq!(ask(router.clone(), "hi").await, "m-c", "still promoted");

        // A prior sized for the old ladder is refused, not indexed into the new one.
        std::fs::write(&h.path, toml(&["m-a", "m-b"], &sections(3))).unwrap();
        h.reloader.reload().await.unwrap_err();

        std::fs::write(&h.path, toml(&["m-a", "m-b"], &sections(2))).unwrap();
        h.reloader.reload().await.unwrap();
        // A surviving rung-2 pin would clamp to the new top rung and serve m-b.
        assert_eq!(ask(router, "hi").await, "m-a");
        let after = h.reloader.state();
        assert!(!Arc::ptr_eq(
            kept.bandit.as_ref().unwrap(),
            after.bandit.as_ref().unwrap()
        ));
        assert!(!Arc::ptr_eq(
            kept.predictor.as_ref().unwrap(),
            after.predictor.as_ref().unwrap()
        ));
    }

    #[test]
    fn route_position_matters_only_when_something_is_keyed_on_it() {
        let parse = |s: &str| Config::parse(s).unwrap();
        let route = |agent: &str, extra: &str| {
            format!(
                "[[route]]\nmatch = {{ agent = \"{agent}\" }}\nmode = \"observe\"\n\
                 ladder = [\"anthropic/claude-sonnet-5\"]\ngates = []\n{extra}"
            )
        };
        let (a, b) = (route("a", ""), route("b", ""));
        let swapped = parse(&format!("{b}{a}"));
        check_reloadable(&parse(&format!("{a}{b}")), &swapped).unwrap();

        let guard = "[guardrail]\nalpha = 0.1\ndelta = 0.05\nwindow = 400\nmin_n = 200\n";
        let old = parse(&format!("{guard}{a}{b}"));
        check_reloadable(&old, &parse(&format!("{guard}{a}{b}{}", route("c", "")))).unwrap();
        check_reloadable(&old, &swapped).unwrap_err();

        let mcp =
            "[[mcp_server]]\nid = \"x\"\nurl = \"https://example.com/mcp\"\ntenants = [\"t\"]\n";
        check_reloadable(&parse(&a), &parse(&format!("{a}{mcp}"))).unwrap_err();
    }

    #[test]
    fn a_file_with_no_routes_is_refused_when_routes_were_serving() {
        let parse = |s: &str| Config::parse(s).unwrap();
        let routes = parse(
            "[[route]]\nmatch = {}\nmode = \"enforce\"\n\
             ladder = [\"anthropic/claude-sonnet-5\"]\ngates = []\n",
        );
        check_reloadable(&routes, &parse("")).unwrap_err();
        check_reloadable(&routes, &parse("[budget]\nper_day_usd = 1.0\n")).unwrap_err();
        check_reloadable(&parse(""), &routes).unwrap();
        check_reloadable(&parse(""), &parse("")).unwrap();
    }

    #[tokio::test]
    async fn breaker_counts_survive_a_reload() {
        let first = toml(&["m-a"], "[breaker]\nmax_requests_per_session = 1\n");
        let h = harness(&first).await;
        ask(h.reloader.router(), "hi").await;
        std::fs::write(
            &h.path,
            toml(&["m-b"], "[breaker]\nmax_requests_per_session = 1\n"),
        )
        .unwrap();
        h.reloader.reload().await.unwrap();
        let req = Request::post("/v1/messages")
            .header("content-type", "application/json")
            .header("x-api-key", "k")
            .header("x-firstpass-session", "s")
            .body(Body::from(
                json!({ "model": "x", "max_tokens": 8,
                        "messages": [{ "role": "user", "content": "hi" }] })
                .to_string(),
            ))
            .unwrap();
        let resp = h.reloader.router().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 402);
    }

    #[tokio::test]
    async fn cache_warmth_survives_a_reload() {
        let h = harness(&toml(&["m-a"], "# ledger test")).await;
        ask(h.reloader.router(), "hi").await;
        std::fs::write(&h.path, toml(&["m-b"], "# ledger test")).unwrap();
        h.reloader.reload().await.unwrap();
        let id = crate::cache_ledger::CacheIdentity::new("anthropic", "anthropic/m-a", None);
        let state = h.reloader.state();
        let warm = state
            .sessions
            .warm("default", "s", &id, std::time::Instant::now());
        // No cache traffic reported by an Anthropic-dialect provider: a real zero, not unknown.
        assert_eq!(warm.and_then(|w| w.cached_tokens), Some(0));
    }
}

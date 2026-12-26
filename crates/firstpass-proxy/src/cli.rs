//! CLI surfaces for the `firstpass` binary (SPEC §7.3/§7.4): `doctor` validates a setup before
//! you route real traffic through it, and `trace` reads recent audit records from the store. Both
//! are kept here (not in the binary) so the judgment is unit-tested.

use crate::config::ProxyConfig;
use firstpass_core::{AgentType, Mode, RequestClass, TaskKind, Trace};

/// A single doctor check outcome.
#[derive(Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckStatus {
    /// Healthy.
    Ok,
    /// Works, but worth knowing (e.g. no key in env — observe still runs).
    Warn,
    /// Broken; `firstpass doctor` exits non-zero.
    Fail,
}

/// One line of the doctor report.
#[derive(Debug, serde::Serialize)]
pub struct Check {
    /// Short check name.
    pub name: String,
    /// Outcome.
    pub status: CheckStatus,
    /// Human-readable detail.
    pub detail: String,
    /// The exact command to run to resolve this check, when it failed or warned. An agent can
    /// execute this directly; a human can paste it. `None` for informational checks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix_cmd: Option<String>,
}

impl Check {
    fn new(name: impl Into<String>, status: CheckStatus, detail: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            status,
            detail: detail.into(),
            fix_cmd: None,
        }
    }

    fn with_fix(mut self, cmd: impl Into<String>) -> Self {
        self.fix_cmd = Some(cmd.into());
        self
    }
}

/// The result of `firstpass doctor`.
#[derive(Debug, serde::Serialize)]
pub struct DoctorReport {
    /// One entry per check, in report order.
    pub checks: Vec<Check>,
    /// True iff no check failed (warnings do not affect this).
    pub healthy: bool,
}

impl DoctorReport {
    fn new(checks: Vec<Check>) -> Self {
        let healthy = checks.iter().all(|c| c.status != CheckStatus::Fail);
        Self { checks, healthy }
    }

    /// Healthy iff no check failed (warnings are fine).
    #[must_use]
    pub fn healthy(&self) -> bool {
        self.healthy
    }

    /// Render the report as human-readable lines. Failed checks print their `fix_cmd` indented.
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        for c in &self.checks {
            let mark = match c.status {
                CheckStatus::Ok => "✓",
                CheckStatus::Warn => "!",
                CheckStatus::Fail => "✗",
            };
            out.push_str(&format!("{mark} {}: {}\n", c.name, c.detail));
            if let Some(fix) = &c.fix_cmd {
                out.push_str(&format!("     fix: {fix}\n"));
            }
        }
        out.push_str(if self.healthy {
            "\nhealthy — ready to route.\n"
        } else {
            "\nnot healthy — fix the ✗ items above.\n"
        });
        out
    }
}

/// Validate a loaded config against the environment: routing sanity, provider key presence, and
/// that every configured gate's command actually exists. `env` looks up environment variables
/// (injected so this is testable).
#[must_use]
pub fn doctor(config: &ProxyConfig, env: impl Fn(&str) -> Option<String>) -> DoctorReport {
    let mut checks = Vec::new();

    // Config parsed (we hold a ProxyConfig), report the shape.
    let route_count = config.routing.as_ref().map_or(0, |c| c.routes.len());
    checks.push(Check::new(
        "config",
        CheckStatus::Ok,
        format!(
            "default mode {:?}, {route_count} route(s), sha256 {}",
            config.mode,
            config.config_hash.as_deref().unwrap_or("none")
        ),
    ));

    // Enforce is only meaningful with an enforce route to activate the engine.
    let enforce_routes = config.routing.as_ref().map_or(0, |c| {
        c.routes.iter().filter(|r| r.mode == Mode::Enforce).count()
    });
    if config.mode == Mode::Enforce && enforce_routes == 0 {
        checks.push(Check::new(
            "routing",
            CheckStatus::Warn,
            "mode is enforce but no enforce route is defined — all traffic will observe",
        ));
    } else {
        checks.push(Check::new(
            "routing",
            CheckStatus::Ok,
            format!("{enforce_routes} enforce route(s)"),
        ));
    }

    checks.push(Check::new(
        "agent-hints",
        CheckStatus::Ok,
        "request_class/agent_type routes need Claude Code run with \
         CLAUDE_CODE_GATEWAY_HINT_HEADERS=1 (`firstpass launch claude` sets it)",
    ));

    checks.extend(request_class_check(config));

    // A provider key in the environment. Observe uses the caller's key, so absence is a warning.
    if env("ANTHROPIC_API_KEY").is_some_and(|k| !k.is_empty()) {
        checks.push(Check::new("anthropic-key", CheckStatus::Ok, "present"));
    } else {
        checks.push(
            Check::new(
                "anthropic-key",
                CheckStatus::Warn,
                "ANTHROPIC_API_KEY not set — observe uses the caller's key; enforce needs one reachable",
            )
            .with_fix("export ANTHROPIC_API_KEY=<your-key>"),
        );
    }

    // A ladder rung on a built-in provider whose key is absent fails at the first REQUEST, not at
    // startup — the least useful moment to find out. Checked per rung actually configured rather
    // than for all eight built-ins, because warning about providers nobody is using is noise that
    // trains an operator to skip the report.
    let mut missing_keys: Vec<(String, &str)> = Vec::new();
    if let Some(routing) = config.routing.as_ref() {
        let mut seen = std::collections::HashSet::new();
        for rung in routing.routes.iter().flat_map(|r| r.ladder.iter()) {
            let Some((prov, _)) = rung.split_once('/') else {
                continue;
            };
            let Some(key_env) = crate::provider::builtin_key_env(prov) else {
                continue; // anthropic/openai are covered above; a [[provider]] block owns its own
            };
            if seen.insert(prov.to_owned()) && env(key_env).is_none_or(|k| k.is_empty()) {
                missing_keys.push((prov.to_owned(), key_env));
            }
        }
    }
    for (prov, key_env) in missing_keys {
        checks.push(
            Check::new(
                format!("provider:{prov}"),
                CheckStatus::Fail,
                format!("{key_env} not set — a rung on `{prov}` will fail at the first request"),
            )
            .with_fix(format!("export {key_env}=<your-key>")),
        );
    }

    // A rung with no known window is only found too small from the provider's error, a round trip
    // later. Informational: the vendor may not publish one.
    if let Some(routing) = config.routing.as_ref() {
        let prices = routing.price_table();
        let unknown: std::collections::BTreeSet<&str> = routing
            .routes
            .iter()
            .flat_map(|r| r.ladder.iter().map(String::as_str))
            .filter(|m| prices.context_window(m).is_none())
            .collect();
        if !unknown.is_empty() {
            let list = unknown.into_iter().collect::<Vec<_>>().join(", ");
            checks.push(Check::new(
                "context-window",
                CheckStatus::Ok,
                format!("unknown for {list} (no pre-flight skip; set [[price]] context_window)"),
            ));
        }
    }

    // Every configured gate command must resolve, or that gate silently abstains at runtime.
    let path = env("PATH");
    let gate_defs = config.routing.as_ref().map_or(&[][..], |c| &c.gate_defs);
    for def in gate_defs {
        match def.cmd.first() {
            Some(program) if command_on_path(program, path.as_deref()) => checks.push(Check::new(
                format!("gate:{}", def.id),
                CheckStatus::Ok,
                format!("`{program}` found"),
            )),
            Some(program) => checks.push(
                Check::new(
                    format!("gate:{}", def.id),
                    CheckStatus::Fail,
                    format!("`{program}` not found on PATH"),
                )
                .with_fix(format!(
                    "install `{program}` and ensure it is on PATH \
                     (see https://dshakes.github.io/firstpass/guide/gates.html)"
                )),
            ),
            None => checks.push(Check::new(
                format!("gate:{}", def.id),
                CheckStatus::Fail,
                "empty command",
            )),
        }
    }

    // MCP gateway (ADR 0018 D7). Silent unless the gateway switch is on or a `[[mcp_server]]` is
    // configured, so a setup that never uses it sees the same report as before.
    let gateway_on = env("FIRSTPASS_MCP_GATEWAY").as_deref() == Some("1");
    let mcp_servers = config.routing.as_ref().map_or(&[][..], |c| &c.mcp_servers);
    if gateway_on && mcp_servers.is_empty() {
        checks.push(Check::new(
            "mcp-gateway",
            CheckStatus::Warn,
            "FIRSTPASS_MCP_GATEWAY=1 but no [[mcp_server]] is configured — /mcp stays 404",
        ));
    }
    if gateway_on && !config.require_auth && !bind_is_loopback(&config.bind) {
        checks.push(Check::new(
            "mcp-gateway",
            CheckStatus::Fail,
            format!(
                "gateway on, FIRSTPASS_REQUIRE_AUTH off and bind {} is not loopback — it would be an open relay for your MCP tokens; turn auth on or bind to loopback",
                config.bind
            ),
        ));
    }
    for s in mcp_servers {
        let name = format!("mcp:{}", s.id);
        if let Some(var) = s.auth_env.as_deref() {
            if env(var).is_some_and(|v| !v.is_empty()) {
                checks.push(Check::new(
                    format!("{name}:auth"),
                    CheckStatus::Ok,
                    format!("{var} is set"),
                ));
            } else {
                checks.push(
                    Check::new(
                        format!("{name}:auth"),
                        CheckStatus::Fail,
                        format!(
                            "{var} is not set or empty — upstream calls would go out \
                             unauthenticated or fail"
                        ),
                    )
                    .with_fix(format!("export {var}=<your-token>")),
                );
            }
        }
        if config.require_auth && s.tenants.iter().any(|t| t == "*") {
            checks.push(Check::new(
                format!("{name}:tenants"),
                CheckStatus::Warn,
                "tenants = [\"*\"] — every tenant shares this server's one upstream identity",
            ));
        }
        if s.on_unsupported_schema == firstpass_core::config::McpOnUnsupportedSchema::Allow {
            checks.push(Check::new(
                format!("{name}:schema"),
                CheckStatus::Ok,
                "on_unsupported_schema = \"allow\" — argument validation can be partial (receipts record schema_check)",
            ));
        }
    }

    if let Some(routing) = config.routing.as_ref() {
        for (model, why) in crate::models::concerns(routing, crate::sunset::today()) {
            checks.push(
                Check::new(format!("price:{model}"), CheckStatus::Warn, why)
                    .with_fix(format!("firstpass models check {model}")),
            );
        }
        for s in crate::sunset::sunsets(routing, crate::sunset::today()) {
            let status = if s.due(routing.sunset_horizon_days) {
                CheckStatus::Warn
            } else {
                CheckStatus::Ok
            };
            checks.push(Check::new(
                format!("sunset:{}", s.model),
                status,
                format!("{} days remaining ({})", s.days, s.date),
            ));
        }
    }

    // The trace store must be writable, or we'd trade the audit trail (or availability) for it.
    if can_write_db(&config.db_path) {
        checks.push(Check::new(
            "trace-store",
            CheckStatus::Ok,
            format!("{} is writable", config.db_path),
        ));
    } else {
        let dir = std::path::Path::new(&config.db_path)
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .map(|d| d.display().to_string())
            .unwrap_or_else(|| ".".to_owned());
        checks.push(
            Check::new(
                "trace-store",
                CheckStatus::Fail,
                format!("cannot write near {}", config.db_path),
            )
            .with_fix(format!("mkdir -p {dir} && touch {}", config.db_path)),
        );
    }

    DoctorReport::new(checks)
}

/// Receipts `doctor` samples for [`request_class_check`]: one indexed page, so it stays cheap.
const CLASS_SAMPLE: usize = 200;

/// The share of recent receipts with no request class. When routes match on the agent's labels and
/// most requests carry none, those routes are dead. `None` without a readable store or receipts.
fn request_class_check(config: &ProxyConfig) -> Option<Check> {
    // Opening a missing database would create it.
    if !std::path::Path::new(&config.db_path).is_file() {
        return None;
    }
    let recent =
        crate::store::load_recent_tenant_traces(&config.db_path, &config.tenant_id, CLASS_SAMPLE)
            .ok()?;
    let total = recent.len();
    if total == 0 {
        return None;
    }
    let unknown = recent
        .iter()
        .filter(|t| t.request.features.request_class.is_unknown())
        .count();
    let routed_on_labels = config.routing.as_ref().is_some_and(|c| {
        c.routes
            .iter()
            .any(|r| r.match_.request_class.is_some() || r.match_.agent_type.is_some())
    });
    let dead = routed_on_labels && unknown * 2 > total;
    let mut detail = format!(
        "{unknown} of the last {total} requests ({}%) have request_class = unknown",
        unknown * 100 / total
    );
    if dead {
        detail.push_str(
            " — the class routes are not matching them. Start Claude Code with `firstpass launch \
             claude`; other clients may send no class",
        );
    }
    let status = if dead {
        CheckStatus::Warn
    } else {
        CheckStatus::Ok
    };
    Some(Check::new("request-class", status, detail))
}

/// Whether a `host:port` bind address is loopback-only. An unparseable host other than
/// `localhost` counts as NOT loopback (fail closed).
pub(crate) fn bind_is_loopback(bind: &str) -> bool {
    if let Ok(addr) = bind.parse::<std::net::SocketAddr>() {
        return addr.ip().is_loopback();
    }
    bind.rsplit_once(':')
        .is_some_and(|(h, _)| h.eq_ignore_ascii_case("localhost"))
}

/// Whether `program` is runnable: an explicit path (contains a separator) that exists, or a bare
/// name found in one of `PATH`'s directories.
#[must_use]
pub fn command_on_path(program: &str, path_var: Option<&str>) -> bool {
    if program.contains('/') || program.contains('\\') {
        return std::path::Path::new(program).is_file();
    }
    let Some(path) = path_var else { return false };
    std::env::split_paths(path).any(|dir| dir.join(program).is_file())
}

/// How this binary got onto the machine. Upgrading is channel-specific — running the wrong
/// updater either does nothing or fights the package manager that owns the file — so
/// `firstpass upgrade` detects the channel instead of guessing one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    /// The shell/powershell installer, which ships its own `firstpass-update` (dist-workspace.toml
    /// sets `install-updater = true`). This is the only channel we can upgrade in place.
    Dist,
    /// `brew install dshakes/tap/firstpass-proxy`.
    Homebrew,
    /// `cargo install --git`.
    Cargo,
    /// pip / uv / uvx wheel.
    Python,
    /// pipx-managed install (its own venv, symlinked onto PATH).
    Pipx,
    /// The npm installer package.
    Npm,
    /// Running inside the container image.
    Docker,
    /// Built from source, vendored, or something we do not recognise.
    Unknown,
}

impl Channel {
    /// Human label used in the report.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Dist => "installer script (self-updating)",
            Self::Homebrew => "Homebrew",
            Self::Cargo => "cargo install",
            Self::Python => "Python wheel (pip / uv / uvx)",
            Self::Pipx => "pipx",
            Self::Npm => "npm",
            Self::Docker => "Docker image",
            Self::Unknown => "unrecognised",
        }
    }

    /// The command that upgrades this channel. `None` when we cannot tell.
    #[must_use]
    pub const fn upgrade_command(self) -> Option<&'static str> {
        match self {
            Self::Dist => Some("firstpass-update"),
            Self::Homebrew => Some("brew upgrade firstpass-proxy"),
            Self::Cargo => Some(
                "cargo install --git https://github.com/dshakes/firstpass firstpass-proxy --force",
            ),
            Self::Python => Some("uv tool upgrade firstpass    # or: pip install -U firstpass"),
            Self::Pipx => Some("pipx upgrade firstpass"),
            Self::Npm => Some("npm install -g @dshakesnotbot/firstpass-proxy@latest"),
            Self::Docker => Some("docker pull ghcr.io/dshakes/firstpass:latest"),
            Self::Unknown => None,
        }
    }
}

/// Work out how this binary was installed from the path it runs as. Pure: the executable path,
/// the updater probe and the container check are all injected, so every branch is unit-tested
/// without installing anything.
///
/// Package-manager path markers are checked BEFORE the updater probe: a Homebrew or wheel install
/// can still carry the dist updater alongside it, and in that case the package manager owns the
/// file — running the self-updater would leave the manager's metadata pointing at a binary it no
/// longer controls.
#[must_use]
pub fn detect_channel(exe: &std::path::Path, updater_present: bool, in_container: bool) -> Channel {
    let p = exe.to_string_lossy().to_lowercase().replace('\\', "/");
    let has = |needle: &str| p.contains(needle);
    if in_container {
        return Channel::Docker;
    }
    if has("/.cargo/bin/") || has("/.cargo/registry/") {
        return Channel::Cargo;
    }
    if has("/cellar/") || has("/homebrew/") || has("/linuxbrew/") {
        return Channel::Homebrew;
    }
    if has("/pipx/") {
        return Channel::Pipx; // before the generic markers: a pipx venv also has site-packages
    }
    if has("/site-packages/")
        || has("/dist-packages/")
        || has("/.venv/")
        || has("/uv/")
        || has("/uv-cache/")
    {
        return Channel::Python;
    }
    if has("/node_modules/") {
        return Channel::Npm;
    }
    if updater_present {
        return Channel::Dist;
    }
    Channel::Unknown
}

/// The text `firstpass upgrade` prints. Separated from the doing so the wording is testable.
#[must_use]
pub fn upgrade_report(channel: Channel, current_version: &str) -> String {
    let mut out = format!(
        "firstpass {current_version} · installed via {}\n",
        channel.label()
    );
    match channel.upgrade_command() {
        Some(cmd) if channel == Channel::Dist => {
            out.push_str(&format!("\nupgrading in place — running `{cmd}`\n"));
        }
        Some(cmd) => {
            out.push_str(&format!(
                "\nthis channel is owned by its package manager, so upgrade with:\n    {cmd}\n"
            ));
        }
        None => {
            out.push_str(
                "\ncould not tell how this binary was installed. Pick the line that matches:\n\
                 \x20   firstpass-update                              # installer script\n\
                 \x20   brew upgrade firstpass-proxy                  # Homebrew\n\
                 \x20   uv tool upgrade firstpass                     # uv / pip: pip install -U firstpass\n\
                 \x20   pipx upgrade firstpass                        # pipx\n\
                 \x20   npm install -g @dshakesnotbot/firstpass-proxy@latest\n\
                 \x20   docker pull ghcr.io/dshakes/firstpass:latest\n\
                 \x20   cargo install --git https://github.com/dshakes/firstpass firstpass-proxy --force\n",
            );
        }
    }
    out
}

/// Probe whether the trace DB's directory is writable, without creating the DB itself.
fn can_write_db(db_path: &str) -> bool {
    let path = std::path::Path::new(db_path);
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .map_or_else(
            || std::path::PathBuf::from("."),
            std::path::Path::to_path_buf,
        );
    let probe = dir.join(format!(".firstpass-doctor-probe-{}", std::process::id()));
    match std::fs::File::create(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Per-gate and per-rung evaluation summary computed from receipts — the operator's live
/// eval suite: how each gate is verdict-ing, how often routing escalates, where serves land.
#[derive(Debug, serde::Serialize)]
pub struct EvalsSummary {
    /// Traces aggregated (enforce mode only — observe records no gate decisions on-path).
    pub enforce_traces: usize,
    /// Total escalations across those traces.
    pub escalations: u64,
    /// gate_id → (pass, fail, abstain) counts across every attempt.
    pub gates: std::collections::BTreeMap<String, (u64, u64, u64)>,
    /// rung index → times an attempt at that rung was the served one.
    pub served_by_rung: std::collections::BTreeMap<u32, u64>,
    /// Served, gate-passed answers that later got a downstream Pass/Fail (`/v1/feedback` or a
    /// deferred gate): `(labelled, failed)`. The only measure here the gate did not grade itself.
    pub gate_passed_labelled: (u64, u64),
    /// Answers that failed after part of them was shown (`stream = "window"`, ADR 0021): served
    /// failures that never passed, so not among the gate's false accepts above.
    pub failed_after_release: u64,
    /// Answers partly shown and never judged: the client left, or the upstream broke off (ADR
    /// 0021). Not in any rate here; the live and offline risk bounds charge them as failures.
    pub shown_unjudged: u64,
    /// The same measure over the randomized audit slice (ADR 0019 §D). Absent when no audited
    /// session has a gate-passed answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audit: Option<AuditEvals>,
}

/// Wrong answers served among sessions drawn at random. The session is the unit: answers within one
/// are correlated, so each session contributes its first labelled answer and the exact interval
/// applies to the count. Answers that count are those that passed their gates and, on a `stream =
/// "window"` route (ADR 0021), those shown before a verdict: one that then failed is a failure, one
/// never judged has no outcome. The draw is made before either is known, so including them keeps the
/// sample random; leaving them out would drop only bad answers.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct AuditEvals {
    /// Audited sessions with at least one such answer.
    pub sessions: u64,
    /// Those with an outcome on such an answer: a downstream Pass/Fail, or a window failure.
    pub labelled: u64,
    /// Labelled sessions whose answer failed.
    pub failed: u64,
    /// Smallest and largest logged propensity; they differ if the rate was changed.
    pub propensity_min: f64,
    /// See `propensity_min`.
    pub propensity_max: f64,
}

/// Aggregate gate verdicts + routing behavior over `traces` (enforce only).
#[must_use]
/// Prequential evaluation of the per-query gate-pass predictor (ADR 0008 Phase 2) — the honest
/// "is it any good yet" check before the predictor is ever allowed to *act*. Replays the receipts
/// in order through a fresh predictor: for each attempt with a clear Pass/Fail verdict, **predict
/// before update** (so every prediction is on data the model has not trained on), then update.
/// Reports AUC (predicted -> passed) and Brier score over those pairs.
#[derive(Debug, serde::Serialize)]
pub struct PredictorEval {
    /// Labeled attempts evaluated.
    pub n: usize,
    /// AUC of predicted P(pass) ranking actual passes above fails. 0.5 = no signal; 1.0 = perfect.
    /// `None` when one class is absent (all pass or all fail — AUC undefined).
    pub auc: Option<f64>,
    /// Mean squared error of the probabilistic prediction, in `[0, 1]`. Lower is better; 0.25 is
    /// the always-0.5 baseline.
    pub brier: f64,
}

/// AUC via the Mann-Whitney rank-sum identity (ties = 0.5). `None` if either class is empty.
fn predictor_auc(pairs: &[(f64, bool)]) -> Option<f64> {
    let pos: Vec<f64> = pairs.iter().filter(|(_, y)| *y).map(|(s, _)| *s).collect();
    let neg: Vec<f64> = pairs.iter().filter(|(_, y)| !*y).map(|(s, _)| *s).collect();
    if pos.is_empty() || neg.is_empty() {
        return None;
    }
    let mut wins = 0.0_f64;
    for &p in &pos {
        for &n in &neg {
            wins += if p > n {
                1.0
            } else if (p - n).abs() < f64::EPSILON {
                0.5
            } else {
                0.0
            };
        }
    }
    Some(wins / (pos.len() as f64 * neg.len() as f64))
}

/// Run the prequential predictor evaluation over `traces` with the given `lr`/`l2`.
pub fn evaluate_predictor(traces: &[Trace], lr: f64, l2: f64) -> PredictorEval {
    use firstpass_core::{PassPredictor, Verdict};
    let mut model = PassPredictor::new(lr, l2);
    let mut pairs: Vec<(f64, bool)> = Vec::new();
    let mut se = 0.0_f64;
    for t in traces {
        for a in &t.attempts {
            let y = match a.verdict {
                Verdict::Pass => true,
                Verdict::Fail => false,
                Verdict::Abstain => continue,
            };
            let p = model.predict(&t.request.features, a.rung);
            let target = f64::from(u8::from(y));
            se += (p - target) * (p - target);
            pairs.push((p, y));
            model.update(&t.request.features, a.rung, y);
        }
    }
    let n = pairs.len();
    PredictorEval {
        n,
        auc: predictor_auc(&pairs),
        brier: if n == 0 { 0.0 } else { se / n as f64 },
    }
}

pub fn summarize_evals(traces: &[Trace]) -> EvalsSummary {
    let mut s = EvalsSummary {
        enforce_traces: 0,
        escalations: 0,
        gates: std::collections::BTreeMap::new(),
        served_by_rung: std::collections::BTreeMap::new(),
        gate_passed_labelled: (0, 0),
        failed_after_release: 0,
        shown_unjudged: 0,
        audit: None,
    };
    // Audited sessions with a gate-passed answer → the outcome of the first labelled one.
    let mut audited: std::collections::BTreeMap<(&str, &str), Option<bool>> =
        std::collections::BTreeMap::new();
    for t in traces {
        if t.mode != Mode::Enforce {
            continue;
        }
        s.enforce_traces += 1;
        s.escalations += u64::from(t.final_.escalations);
        let window_failed = t.failed_after_release();
        s.failed_after_release += u64::from(window_failed);
        s.shown_unjudged += u64::from(t.shown_unjudged());
        let served = t.final_.served_rung;
        if let Some(rung) = served {
            *s.served_by_rung.entry(rung).or_insert(0) += 1;
        }
        // A window failure can carry a Pass (its score was under the threshold). It is its own
        // count, so it must not be a gate-passed answer as well.
        let gate_passed = !window_failed
            && t.attempts
                .iter()
                .any(|a| Some(a.rung) == served && a.verdict == firstpass_core::Verdict::Pass);
        // Any downstream Fail counts as a failure; Abstain is not a label.
        let has = |v| t.deferred.iter().any(|d| d.verdict == v);
        let failed = window_failed || has(firstpass_core::Verdict::Fail);
        let labelled = failed || has(firstpass_core::Verdict::Pass);
        if gate_passed && labelled {
            s.gate_passed_labelled.0 += 1;
            s.gate_passed_labelled.1 += u64::from(failed);
        }
        if let Some(a) = &t.audit
            && (gate_passed || t.charged_as_shown())
        {
            let label = labelled.then_some(failed);
            let seen = audited
                .entry((t.tenant_id.as_str(), t.session_id.as_str()))
                .or_default();
            *seen = seen.or(label);
            let e = s.audit.get_or_insert(AuditEvals {
                sessions: 0,
                labelled: 0,
                failed: 0,
                propensity_min: a.propensity,
                propensity_max: a.propensity,
            });
            e.propensity_min = e.propensity_min.min(a.propensity);
            e.propensity_max = e.propensity_max.max(a.propensity);
        }
        for attempt in &t.attempts {
            for g in &attempt.gates {
                let e = s.gates.entry(g.gate_id.clone()).or_insert((0, 0, 0));
                match g.verdict {
                    firstpass_core::Verdict::Pass => e.0 += 1,
                    firstpass_core::Verdict::Fail => e.1 += 1,
                    firstpass_core::Verdict::Abstain => e.2 += 1,
                }
            }
        }
    }
    if let Some(a) = &mut s.audit {
        a.sessions = audited.len() as u64;
        a.labelled = audited.values().flatten().count() as u64;
        a.failed = audited.values().flatten().filter(|f| **f).count() as u64;
    }
    s
}

/// The audit-slice lines of `firstpass evals`: the gate's false-accept rate on sessions drawn at
/// random, and what is missing from it.
fn format_audit(a: &AuditEvals) -> String {
    let drawn = if a.propensity_min < a.propensity_max {
        // Pooling periods sampled at different rates over-weights the busier-sampled ones.
        format!(
            "propensity changed ({} to {}), so periods weigh by their rate",
            a.propensity_min, a.propensity_max
        )
    } else {
        format!("propensity {}", a.propensity_min)
    };
    if a.labelled == 0 {
        return format!(
            "gate false accepts, audit slice: unmeasured ({} audited sessions, none with an \
             outcome; {drawn})\n",
            a.sessions
        );
    }
    let (lo, hi) = firstpass_core::clopper_pearson_95(a.failed as usize, a.labelled as usize);
    let mut out = format!(
        "gate false accepts, audit slice (random-sample estimate): {} of {} sessions failed \
         downstream = {:.1}% (95% exact interval {:.1}-{:.1}%)\n  \
         sessions drawn at random, {drawn}; one gate-passed answer per session\n",
        a.failed,
        a.labelled,
        100.0 * a.failed as f64 / a.labelled as f64,
        100.0 * lo,
        100.0 * hi,
    );
    let missing = a.sessions - a.labelled;
    if missing > 0 {
        out.push_str(&format!(
            "  {missing} of {} audited sessions have no outcome: label every one, or this is a \
             random sample only of the sessions you label\n",
            a.sessions
        ));
    }
    out
}

/// Render an [`EvalsSummary`] for humans (`--json` callers serialize the struct instead).
#[must_use]
pub fn format_evals(s: &EvalsSummary) -> String {
    if s.enforce_traces == 0 {
        return "no enforce traces yet — route some traffic in enforce mode first".to_owned();
    }
    let mut out = format!(
        "enforce traces: {} · escalations: {}\n",
        s.enforce_traces, s.escalations
    );
    out.push_str("gates (pass / fail / abstain):\n");
    for (id, (p, f, a)) in &s.gates {
        out.push_str(&format!("  {id:<24} {p:>6} / {f:>6} / {a:>6}\n"));
    }
    out.push_str("served by rung:\n");
    for (rung, n) in &s.served_by_rung {
        out.push_str(&format!("  rung {rung:<2} {n:>6}\n"));
    }
    if s.failed_after_release > 0 {
        out.push_str(&format!(
            "failed after part was sent (stream = \"window\"): {}\n",
            s.failed_after_release
        ));
    }
    if s.shown_unjudged > 0 {
        out.push_str(&format!(
            "partly shown, never judged (stream = \"window\"; client left or upstream broke off): \
             {}\n",
            s.shown_unjudged
        ));
    }
    let (n, k) = s.gate_passed_labelled;
    if n == 0 {
        out.push_str(
            "gate false accepts: unmeasured (no downstream outcomes; post them to /v1/feedback)\n",
        );
    } else {
        let (lo, hi) = firstpass_core::clopper_pearson_95(k as usize, n as usize);
        out.push_str(&format!(
            "gate false accepts: {k} of {n} gate-passed answers failed downstream = {:.1}% \
             (95% exact interval {:.1}-{:.1}%)\n  \
             over the answers that got an outcome, which is not a random sample of all answers\n",
            100.0 * k as f64 / n as f64,
            100.0 * lo,
            100.0 * hi,
        ));
    }
    if let Some(a) = &s.audit {
        out.push_str(&format_audit(a));
        if s.failed_after_release + s.shown_unjudged > 0 {
            out.push_str(
                "  includes window answers: failed after part was sent is a failure, shown and \
                 never judged is no outcome\n",
            );
        }
    }
    out.trim_end().to_owned()
}

/// A structured, agent-readable explanation of a single routing decision — why the ladder
/// went where it did, built purely from a sealed [`Trace`].
#[derive(Debug, serde::Serialize)]
pub struct RouteExplanation {
    pub trace_id: String,
    pub mode: String,
    pub policy: String,
    /// What the router matched on: the agent's own labels for this request.
    pub request_class: RequestClass,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_type: Option<AgentType>,
    pub task_kind: TaskKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub client_model: Option<String>,
    /// The model actually served, if any.
    pub served_model: Option<String>,
    pub served_rung: Option<u32>,
    pub escalations: u32,
    pub total_cost_usd: f64,
    pub baseline_usd: f64,
    pub savings_usd: f64,
    /// Per attempt, in ladder order: what was tried and how it was judged.
    pub attempts: Vec<AttemptExplanation>,
    /// One-line human summary.
    pub summary: String,
}

/// Per-attempt slice of a [`RouteExplanation`].
#[derive(Debug, serde::Serialize)]
pub struct AttemptExplanation {
    pub rung: u32,
    pub model: String,
    pub verdict: String,
    /// gate_id → verdict, for every gate that ran on this attempt.
    pub gates: Vec<(String, String)>,
    /// What translation dropped, rewrote or added on this attempt, in plain words.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub losses: Vec<String>,
}

fn loss_sentence(l: &firstpass_core::LossEntry) -> String {
    let detail = l
        .detail
        .as_ref()
        .map_or_else(String::new, |d| format!(" ({d})"));
    format!(
        "{}: {}{detail}, {} time(s)",
        l.direction.as_str(),
        l.kind.describe(),
        l.count
    )
}

fn verdict_str(v: firstpass_core::Verdict) -> &'static str {
    match v {
        firstpass_core::Verdict::Pass => "pass",
        firstpass_core::Verdict::Fail => "fail",
        firstpass_core::Verdict::Abstain => "abstain",
    }
}

/// Explain one routing decision from its sealed receipt — the "why this model" answer, as
/// structured data an agent can act on (and the backing for the MCP `explain_route` tool).
#[must_use]
pub fn explain_trace(t: &Trace) -> RouteExplanation {
    let attempts: Vec<AttemptExplanation> = t
        .attempts
        .iter()
        .map(|a| AttemptExplanation {
            rung: a.rung,
            model: a.model.clone(),
            verdict: verdict_str(a.verdict).to_owned(),
            gates: a
                .gates
                .iter()
                .map(|g| (g.gate_id.clone(), verdict_str(g.verdict).to_owned()))
                .collect(),
            losses: a.losses.iter().map(loss_sentence).collect(),
        })
        .collect();
    let served_model = t
        .final_
        .served_rung
        .and_then(|r| t.attempts.iter().find(|a| a.rung == r))
        .map(|a| a.model.clone());
    let summary = match &served_model {
        Some(m) => format!(
            "served {m} at rung {} after {} escalation(s); spent ${:.4} vs ${:.4} always-top (saved ${:.4})",
            t.final_.served_rung.unwrap_or(0),
            t.final_.escalations,
            t.final_.total_cost_usd,
            t.final_.counterfactual_baseline_usd,
            t.final_.savings_usd
        ),
        None => "no rung served (all attempts failed the gate or errored)".to_owned(),
    };
    RouteExplanation {
        trace_id: t.trace_id.to_string(),
        mode: match t.mode {
            Mode::Enforce => "enforce",
            Mode::Observe => "observe",
        }
        .to_owned(),
        policy: t.policy.id.clone(),
        request_class: t.request.features.request_class,
        agent_type: t.request.features.agent_type,
        task_kind: t.request.features.task_kind,
        client_model: t.request.features.client_model.clone(),
        served_model,
        served_rung: t.final_.served_rung,
        escalations: t.final_.escalations,
        total_cost_usd: t.final_.total_cost_usd,
        baseline_usd: t.final_.counterfactual_baseline_usd,
        savings_usd: t.final_.savings_usd,
        attempts,
        summary,
    }
}

/// What a report that read one replica's store must say about itself (ADR 0022).
#[must_use]
pub fn only_replica(r: &firstpass_core::ReplicaRef) -> String {
    format!(
        "replica {} of {} only: the other replicas keep their own receipts, which are not counted \
         here",
        r.id, r.of
    )
}

/// Outcome of an independent receipt-chain verification — the compliance artifact.
#[derive(Debug, serde::Serialize)]
pub struct VerifyReport {
    /// Receipts checked.
    pub receipts: usize,
    /// `true` iff the hash chain re-derives cleanly from genesis (tamper-evident proof).
    pub valid: bool,
    /// On failure, the 0-based index of the first broken link and why.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub broken_at: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Independently re-derive the hash chain over `traces` from genesis — the same computation an
/// external auditor runs, with no trust in the proxy or the database. A single altered or
/// reordered receipt breaks the chain at its index.
#[must_use]
pub fn verify_receipts(traces: &[Trace]) -> VerifyReport {
    match firstpass_core::verify_chain(traces, firstpass_core::GENESIS_HASH) {
        Ok(()) => VerifyReport {
            receipts: traces.len(),
            valid: true,
            broken_at: None,
            detail: None,
        },
        Err(firstpass_core::Error::ChainBroken { index, detail }) => VerifyReport {
            receipts: traces.len(),
            valid: false,
            broken_at: Some(index),
            detail: Some(detail),
        },
        Err(e) => VerifyReport {
            receipts: traces.len(),
            valid: false,
            broken_at: None,
            detail: Some(e.to_string()),
        },
    }
}

/// Outcome of verifying the MCP tool-receipt chain (ADR 0018 D6), reported separately from the
/// trace chain. Serialised as `tool_receipts` in `verify --json`.
#[derive(Debug, serde::Serialize)]
pub struct ToolReceiptsReport {
    /// Tool receipts checked.
    pub count: usize,
    /// `true` iff every stored hash re-derives and the chain links from genesis.
    pub valid: bool,
    /// On failure, the 0-based index of the first bad row.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub broken_at: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Verify the tool-receipt chain from `(receipt, stored hash column)` rows in `seq` order.
///
/// Two checks, earliest failure wins: each row's body must re-hash to its stored `hash` (pins an
/// edit to the edited row, including the last one, which no later `prev_hash` covers), and the
/// `prev_hash` links must run unbroken from genesis (catches a rewritten hash column, reordering
/// and deleted rows).
#[must_use]
pub fn verify_tool_receipts(
    rows: &[(firstpass_core::tool_receipt::ToolCallReceipt, String)],
) -> ToolReceiptsReport {
    let count = rows.len();
    let fail = |broken_at: Option<usize>, detail: String| ToolReceiptsReport {
        count,
        valid: false,
        broken_at,
        detail: Some(detail),
    };
    let mut hash_break = None;
    for (i, (r, stored)) in rows.iter().enumerate() {
        match r.hash() {
            Ok(h) if h == *stored => {}
            Ok(h) => {
                hash_break = Some((
                    i,
                    format!("stored hash {stored} does not match body hash {h}"),
                ));
                break;
            }
            Err(e) => return fail(Some(i), e.to_string()),
        }
    }
    let receipts: Vec<_> = rows.iter().map(|(r, _)| r.clone()).collect();
    let link_break = match firstpass_core::tool_receipt::verify_tool_receipts(&receipts) {
        Ok(()) => None,
        Err(firstpass_core::Error::ChainBroken { index, detail }) => Some((index, detail)),
        Err(e) => return fail(None, e.to_string()),
    };
    match (hash_break, link_break) {
        (None, None) => ToolReceiptsReport {
            count,
            valid: true,
            broken_at: None,
            detail: None,
        },
        (Some(a), Some(b)) => {
            let (i, d) = if a.0 <= b.0 { a } else { b };
            fail(Some(i), d)
        }
        (Some((i, d)), None) | (None, Some((i, d))) => fail(Some(i), d),
    }
}

/// Parse a JSONL receipt export (one [`Trace`] per line) back into traces, for offline
/// verification. Blank lines are skipped; a malformed line fails loudly with its line number.
///
/// # Errors
/// Returns the 1-based line number and parse error of the first unparseable line.
pub fn parse_receipt_jsonl(text: &str) -> Result<Vec<Trace>, String> {
    let mut traces = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let t: Trace = serde_json::from_str(line).map_err(|e| format!("line {}: {e}", i + 1))?;
        traces.push(t);
    }
    Ok(traces)
}

/// Render `traces` as a JSONL receipt export — one sealed receipt per line, in chain order.
/// This is the artifact an operator hands an auditor; the deferred-verdict side table is never
/// included (it is not part of the hashed body).
#[must_use]
/// One decision, reshaped as a training example: context, action, reward, propensity.
///
/// A receipt is an audit record — nested, provenance-heavy, and shaped for a human or an auditor.
/// A learner wants a flat row. The conversion is trivial except for one thing that is not, and is
/// the reason this is worth shipping rather than leaving to a downstream script:
///
/// **The propensity is already logged.** Firstpass records the probability its logging policy
/// assigned to the rung it chose, because it needs that denominator for IPS/SNIPS/DR off-policy
/// evaluation. That is exactly the field offline RL needs and exactly the field a routing log
/// normally lacks — without it, a learner trained on this data inherits the logging policy's bias
/// with no way to correct for it. Rows where it is absent are marked, not silently defaulted to 1.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TrainingRow {
    /// Decision id, so a row can be traced back to the receipt it came from.
    pub trace_id: String,
    /// Context the decision was made in.
    pub features: firstpass_core::Features,
    /// The action taken: which rung the ladder started on.
    pub start_rung: u32,
    /// Which rung actually served, if any.
    pub served_rung: Option<u32>,
    /// Whether the served output passed its gate — the reward signal, and the honest one, because
    /// it is a verified outcome rather than a predicted score.
    pub served_passed: bool,
    /// Total USD spent on the decision. Cost-aware objectives need this alongside the reward.
    pub cost_usd: f64,
    /// Probability the logging policy gave the chosen action. `None` for a deterministic policy —
    /// an un-corrected row, which a learner must handle rather than assume away.
    pub propensity: Option<f64>,
    /// Whether this was a deliberate exploration draw.
    pub explore: bool,
    /// Logging policy identity, so rows from different policies can be separated.
    pub policy_id: String,
}

impl TrainingRow {
    /// Reshape one receipt.
    pub fn from_trace(t: &Trace) -> Self {
        let served_rung = t.final_.served_rung;
        Self {
            trace_id: t.trace_id.to_string(),
            features: t.request.features.clone(),
            // The first attempt is where the ladder started; absent attempts means nothing ran.
            start_rung: t.attempts.first().map_or(0, |a| a.rung),
            served_rung,
            served_passed: served_rung.is_some_and(|r| {
                t.attempts
                    .iter()
                    .any(|a| a.rung == r && a.verdict == firstpass_core::Verdict::Pass)
            }),
            cost_usd: t.final_.total_cost_usd,
            propensity: t.policy.propensity,
            explore: t.policy.explore,
            policy_id: t.policy.id.clone(),
        }
    }
}

/// Firstpass's own added latency, summarized from receipts.
///
/// Percentiles rather than a mean: overhead is right-skewed (a cold gate process, a slow
/// subprocess spawn), and a mean hides exactly the tail a caller feels.
#[derive(Debug, Clone, serde::Serialize)]
pub struct OverheadSummary {
    /// Receipts that yielded an honest figure.
    pub n: usize,
    /// Receipts skipped because concurrency made the subtraction meaningless (speculation).
    ///
    /// Reported, never silently dropped: if most of a deployment's traffic is speculative, the
    /// percentiles below describe a minority of it and the reader needs to know that.
    pub skipped_concurrent: usize,
    pub p50_ms: u64,
    pub p95_ms: u64,
    pub p99_ms: u64,
    pub max_ms: u64,
    /// The four-way split for enforce receipts, one entry per route.
    pub routes: Vec<RouteLatency>,
}

/// p50 / p95, nearest rank, in whole milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct P50P95 {
    pub p50_ms: u64,
    pub p95_ms: u64,
}

/// Where one route's latency goes.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RouteLatency {
    /// Index of the route in the config; `None` for receipts written before it was recorded.
    pub route: Option<u32>,
    pub requests: usize,
    /// Time added beyond upstream calls and gates.
    pub proxy_overhead: P50P95,
    /// Gate wall time per request.
    pub gates: P50P95,
    /// Time to the first byte of the answer. Enforce calls upstream non-streaming, so upstream
    /// first-byte time is unknown: this is the whole wait, an upper bound on what buffering adds.
    pub ttfb: P50P95,
    /// Share of requests that escalated.
    pub escalated_share: f64,
    /// Mean upstream time spent on answers that were not served, over escalated requests.
    pub mean_extra_upstream_ms: f64,
    /// `escalated_share * mean_extra_upstream_ms`: the mean cost of escalation per request.
    pub escalation_tax_ms: f64,
}

/// Nearest-rank percentile of sorted `v`; 0 when empty.
fn nearest_rank(v: &[u64], p: f64) -> u64 {
    if v.is_empty() {
        return 0;
    }
    let rank = (p * v.len() as f64).ceil() as usize;
    v[rank.clamp(1, v.len()) - 1]
}

fn p50_p95(mut v: Vec<u64>) -> P50P95 {
    v.sort_unstable();
    P50P95 {
        p50_ms: nearest_rank(&v, 0.50),
        p95_ms: nearest_rank(&v, 0.95),
    }
}

fn route_latencies(traces: &[Trace]) -> Vec<RouteLatency> {
    let mut by_route: std::collections::BTreeMap<Option<u32>, Vec<&Trace>> = Default::default();
    for t in traces.iter().filter(|t| t.mode == Mode::Enforce) {
        by_route.entry(t.route_ix).or_default().push(t);
    }
    by_route
        .into_iter()
        .map(|(route, ts)| {
            let extra: Vec<u64> = ts
                .iter()
                .filter(|t| t.final_.escalations > 0)
                .map(|t| {
                    // The attempt that answered (else the last one tried) was not wasted.
                    let kept = t
                        .final_
                        .served_rung
                        .and_then(|r| t.attempts.iter().rev().find(|a| a.rung == r))
                        .or(t.attempts.last())
                        .map_or(0, |a| a.latency_ms);
                    let all: u64 = t.attempts.iter().map(|a| a.latency_ms).sum();
                    all.saturating_sub(kept)
                })
                .collect();
            let share = extra.len() as f64 / ts.len() as f64;
            let mean = extra.iter().sum::<u64>() as f64 / extra.len().max(1) as f64;
            RouteLatency {
                route,
                requests: ts.len(),
                proxy_overhead: p50_p95(ts.iter().filter_map(|t| t.overhead_ms()).collect()),
                gates: p50_p95(
                    ts.iter()
                        .map(|t| t.attempts.iter().map(|a| a.gate_wall_ms()).sum())
                        .collect(),
                ),
                ttfb: p50_p95(
                    ts.iter()
                        .map(|t| t.final_.ttfb_ms.unwrap_or(t.final_.total_latency_ms))
                        .collect(),
                ),
                escalated_share: share,
                mean_extra_upstream_ms: mean,
                escalation_tax_ms: share * mean,
            }
        })
        .collect()
}

/// Summarize proxy overhead across `traces`.
#[must_use]
pub fn summarize_overhead(traces: &[Trace]) -> OverheadSummary {
    let mut v: Vec<u64> = Vec::with_capacity(traces.len());
    let mut skipped = 0usize;
    for t in traces {
        match t.overhead_ms() {
            Some(ms) => v.push(ms),
            None => skipped += 1,
        }
    }
    v.sort_unstable();
    // Nearest-rank percentile: with a handful of receipts an interpolated one invents a value
    // between two real measurements, and every number here should be one we actually observed.
    let pct = |p: f64| nearest_rank(&v, p);
    OverheadSummary {
        n: v.len(),
        skipped_concurrent: skipped,
        p50_ms: pct(0.50),
        p95_ms: pct(0.95),
        p99_ms: pct(0.99),
        max_ms: v.last().copied().unwrap_or(0),
        routes: route_latencies(traces),
    }
}

/// Render [`summarize_overhead`] for a terminal.
#[must_use]
pub fn format_overhead(s: &OverheadSummary) -> String {
    if s.n == 0 {
        return format!(
            "no receipts with a measurable overhead ({} skipped as concurrent).\n\
             Route some traffic first, or run with speculation off to measure it.\n",
            s.skipped_concurrent
        );
    }
    // Built line by line rather than as one continued literal: a `\`-continuation silently keeps
    // the next line's indentation, which is how the first version of this shipped a wrapped
    // sentence indented fifteen spaces into the middle of a report.
    let mut lines = vec![
        "Firstpass overhead — time added beyond the provider calls and gates it ran".to_owned(),
        String::new(),
        format!("  p50  {:>6} ms", s.p50_ms),
        format!("  p95  {:>6} ms", s.p95_ms),
        format!("  p99  {:>6} ms", s.p99_ms),
        format!("  max  {:>6} ms", s.max_ms),
        String::new(),
        format!("  over {} receipt(s)", s.n),
    ];
    // A p95 of 0 is a real result for a Rust proxy, but printed bare it reads like the number is
    // not being measured at all. Receipt timings are whole milliseconds, so say what 0 means.
    if s.p95_ms == 0 {
        lines.push(
            "  0 ms is the floor, not a missing measurement: receipts record whole".to_owned(),
        );
        lines.push(
            "  milliseconds, so the proxy's own work stayed under 1 ms per request.".to_owned(),
        );
    }
    if s.skipped_concurrent > 0 {
        lines.push(format!(
            "  {} skipped: speculative rungs run concurrently, so subtracting dispatched",
            s.skipped_concurrent
        ));
        lines.push(
            "  work from wall-clock is meaningless there — excluded, not floored to 0.".to_owned(),
        );
    }
    for r in &s.routes {
        let route = r.route.map_or_else(|| "?".to_owned(), |i| i.to_string());
        let row = |name: &str, v: P50P95| {
            format!(
                "  {name:<28} p50 {:>6} ms   p95 {:>6} ms",
                v.p50_ms, v.p95_ms
            )
        };
        lines.push(String::new());
        lines.push(format!("route {route} ({} request(s))", r.requests));
        lines.push(row("proxy overhead", r.proxy_overhead));
        lines.push(row("gate time", r.gates));
        lines.push(row("time to first byte", r.ttfb));
        lines.push(format!(
            "  {:<28} {:.1}% escalated x {:.0} ms extra upstream = {:.0} ms/request",
            "escalation tax",
            r.escalated_share * 100.0,
            r.mean_extra_upstream_ms,
            r.escalation_tax_ms
        ));
    }
    if !s.routes.is_empty() {
        lines.push(String::new());
        lines.push(
            "time to first byte is the whole buffered wait: upstream first-byte time is not"
                .to_owned(),
        );
        lines.push("recorded (enforce calls upstream non-streaming).".to_owned());
    }
    lines.push(String::new());
    lines.join("\n")
}

/// Reshape receipts into JSONL training rows (`firstpass export --format rl`).
#[must_use]
pub fn export_training_jsonl(traces: &[Trace]) -> String {
    let mut out = String::new();
    for t in traces {
        if let Ok(line) = serde_json::to_string(&TrainingRow::from_trace(t)) {
            out.push_str(&line);
            out.push('\n');
        }
    }
    out
}

pub fn export_receipts_jsonl(traces: &[Trace]) -> String {
    let mut out = String::new();
    for t in traces {
        if let Ok(line) = serde_json::to_string(t) {
            out.push_str(&line);
            out.push('\n');
        }
    }
    out
}

/// Aggregated spend/savings over a set of traces — the number the operator screenshots.
/// Pure so it's unit-testable; `firstpass savings` feeds it the trace store.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SavingsSummary {
    /// Traces aggregated.
    pub traces: usize,
    /// Enforce-mode traces (the ones where routing actually decided).
    pub enforce_traces: usize,
    /// USD actually spent (model + gate calls), summed over all traces.
    pub spent_usd: f64,
    /// USD spent on gates alone (the price of proof).
    pub gate_usd: f64,
    /// What always calling the top rung would have cost (§9.1 counterfactual), summed.
    pub baseline_usd: f64,
    /// `baseline - spent` — the savings the receipts prove.
    pub savings_usd: f64,
    /// Savings as a fraction of baseline, `0.0` when there is no baseline.
    pub savings_pct: f64,
    /// Message batches and background responses whose cost was not recorded, so it is in none of the
    /// USD figures.
    pub cost_not_recorded: u64,
}

/// Aggregate spend vs the always-top counterfactual over `traces`.
#[must_use]
pub fn summarize_savings(traces: &[Trace]) -> SavingsSummary {
    let mut s = SavingsSummary {
        traces: traces.len(),
        enforce_traces: 0,
        spent_usd: 0.0,
        gate_usd: 0.0,
        baseline_usd: 0.0,
        savings_usd: 0.0,
        savings_pct: 0.0,
        cost_not_recorded: 0,
    };
    for t in traces {
        s.cost_not_recorded += u64::from(crate::relay::is_cost_unknown(t));
        if t.mode == Mode::Enforce {
            s.enforce_traces += 1;
        }
        s.spent_usd += t.final_.total_cost_usd;
        s.gate_usd += t.final_.gate_cost_usd;
        s.baseline_usd += t.final_.counterfactual_baseline_usd;
    }
    s.savings_usd = s.baseline_usd - s.spent_usd;
    if s.baseline_usd > 0.0 {
        s.savings_pct = s.savings_usd / s.baseline_usd;
    }
    s
}

/// Render a [`SavingsSummary`] for humans (`--json` callers serialize the struct instead).
#[must_use]
pub fn format_savings(s: &SavingsSummary) -> String {
    if s.traces == 0 {
        return "no traces recorded yet — route some traffic through the proxy first".to_owned();
    }
    let mut out = format!(
        "traces: {} ({} enforce)\nspent:    ${:.4}  (gates ${:.4})\nbaseline: ${:.4}  (always top rung, estimated from the served tokens)\nsavings:  ${:.4}  ({:.1}%)",
        s.traces,
        s.enforce_traces,
        s.spent_usd,
        s.gate_usd,
        s.baseline_usd,
        s.savings_usd,
        s.savings_pct * 100.0
    );
    if s.cost_not_recorded > 0 {
        out.push_str("\nnot in spent: ");
        out.push_str(&crate::relay::cost_unknown_text(s.cost_not_recorded));
    }
    out
}

/// Render the most recent `limit` traces as JSON lines — machine-first (SPEC §0.2): each line is a
/// full [`Trace`], newest last.
#[must_use]
pub fn format_traces(traces: &[Trace], limit: usize) -> String {
    let mut lines: Vec<String> = traces
        .iter()
        .rev()
        .take(limit)
        .filter_map(|t| serde_json::to_string(t).ok())
        .collect();
    lines.reverse();
    if lines.is_empty() {
        "no traces recorded yet".to_owned()
    } else {
        lines.join("\n")
    }
}

/// What `firstpass experiment` prints when there is nothing to report: the SPECIFIC reason and the
/// next step, instead of an empty table. `routing` is the loaded config, `db_exists` whether the
/// receipt store file is on disk.
#[must_use]
pub fn experiment_next_step(
    routing: Option<&firstpass_core::Config>,
    db_path: &str,
    db_exists: bool,
) -> String {
    const SNIPPET: &str = "  [[route]]\n  mode   = \"enforce\"\n  ladder = [\"anthropic/claude-opus-4-5\"]   # what you run today\n\n  [route.challenger]\n  ladder  = [\"openrouter/minimax-m2.5\"]    # what you would like to switch to\n  percent = 10                              # % of sessions served by it\n";
    let challengers = routing.map_or(0, |c| {
        c.routes.iter().filter(|r| !r.challenger.is_empty()).count()
    });
    if challengers == 0 {
        let why = if routing.is_none() {
            "no routing config is loaded (set FIRSTPASS_CONFIG=./firstpass.toml, or run \
             `firstpass onboard`)"
        } else {
            "no route in the loaded config has a [route.challenger]"
        };
        return format!(
            "No experiment to report: {why}.\n\nAdd a challenger to the route you want to \
             re-evaluate, then restart the proxy:\n\n{SNIPPET}\nThen post task outcomes to \
             POST /v1/feedback as you already do, and run `firstpass experiment` again.\n\
             Guide: docs/guide/experiments.html\n"
        );
    }
    let store = if db_exists {
        format!("The receipt store ({db_path}) has no experiment traffic for this tenant yet.")
    } else {
        format!("No receipt store at {db_path} yet: the proxy has not served a request.")
    };
    format!(
        "{challengers} route(s) have a [route.challenger], but there is nothing to report yet.\n\
         {store}\n\nNext: send requests through the proxy (each session is randomized to an arm), \
         then post one task outcome per session:\n\n  curl -s localhost:8080/v1/feedback -d \
         '{{\"trace_id\":\"<id from the receipt>\",\"gate_id\":\"tests\",\"verdict\":\"pass\",\
         \"reporter\":\"ci\"}}'\n\nThe panel at /panel shows the same evidence live. Nothing is \
         adopted for you.\n"
    )
}

// ── `firstpass key` (ADR 0017 D6): operator-only virtual-key management ─────────────────────────
// Filesystem access to `FIRSTPASS_DB` is the authorisation; nothing here is reachable over HTTP.

/// Usage text for `firstpass key`.
pub const KEY_USAGE: &str = "\
USAGE:
    firstpass key team-budget <tenant> <usd>
    firstpass key create --tenant T --daily-usd X [--rps N] [--max-inflight N]
                         [--models a,b*] [--expires 30d|12h] [--label S]
    firstpass key revoke <key_id>
    firstpass key forget-replica <ordinal>...   (shared Redis: a replica that is gone for good)
    firstpass key list [--tenant T] [--json]
    firstpass key import      (copy this store's keys and teams into the shared store)

With FIRSTPASS_REDIS_URL set, every command works on the store all replicas share, from any
machine that can reach it. Otherwise on the database FIRSTPASS_DB names.";

/// What `firstpass key` prints: `stdout` is the machine-readable result, `stderr` the guidance.
#[derive(Debug, Default)]
pub struct KeyOutput {
    /// Standard output.
    pub stdout: String,
    /// Standard error.
    pub stderr: String,
}

/// Why `firstpass key` failed. `Usage` maps to exit 2, everything else to exit 1.
#[derive(Debug, thiserror::Error)]
pub enum KeyCliError {
    /// Bad arguments.
    #[error("{0}\n\n{KEY_USAGE}")]
    Usage(String),
    /// The key store refused or failed.
    #[error(transparent)]
    Vk(#[from] crate::vk::VkError),
    /// The environment says several replicas but not which store they share.
    #[error("{0}")]
    Refused(&'static str),
    /// JSON output could not be produced.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// No such key.
    #[error("no such key {0}")]
    NotFound(String),
    /// The shared store took the revocation, but not every replica is on that store.
    #[error("{0}")]
    NotInForce(String),
    /// `forget-replica` named a replica that reports.
    #[error(
        "replica {0} has reported in the last 15 seconds, so nothing was changed for any of them. \
         If it has stopped, wait 15 seconds and run this again; if it is running, stop it first"
    )]
    StillReports(String),
}

fn usage<T>(msg: impl Into<String>) -> Result<T, KeyCliError> {
    Err(KeyCliError::Usage(msg.into()))
}

/// Split `args` into positionals and `--flag value` pairs. A flag in `bare` takes no value; any
/// flag in neither list is an error, so a typo never silently becomes a default.
pub(crate) fn split_flags<'a>(
    args: &'a [String],
    valued: &[&str],
    bare: &[&str],
) -> Result<(Vec<&'a str>, std::collections::HashMap<&'a str, &'a str>), KeyCliError> {
    let mut pos = Vec::new();
    let mut flags = std::collections::HashMap::new();
    let mut it = args.iter().map(String::as_str);
    while let Some(a) = it.next() {
        if bare.contains(&a) {
            flags.insert(a, "");
        } else if valued.contains(&a) {
            match it.next() {
                Some(v) => {
                    flags.insert(a, v);
                }
                None => return usage(format!("{a} needs a value")),
            }
        } else if a.starts_with("--") {
            return usage(format!("unknown flag {a}"));
        } else {
            pos.push(a);
        }
    }
    Ok((pos, flags))
}

fn parse_num<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, KeyCliError> {
    v.parse()
        .or_else(|_| usage(format!("{flag}: {v:?} is not a valid number")))
}

/// `30d` or `12h` -> a duration. Zero and anything else is rejected.
pub(crate) fn parse_expiry(s: &str) -> Result<jiff::SignedDuration, KeyCliError> {
    let (n, unit) = s.split_at(s.len().saturating_sub(1));
    let n: i64 = match n.parse() {
        Ok(n) if n > 0 => n,
        _ => return usage(format!("--expires: {s:?} is not like 30d or 12h")),
    };
    let secs = match unit {
        "d" => n.checked_mul(86_400),
        "h" => n.checked_mul(3_600),
        _ => None,
    };
    match secs {
        Some(secs) => Ok(jiff::SignedDuration::from_secs(secs)),
        None => usage(format!("--expires: {s:?} is not like 30d or 12h")),
    }
}

/// The tenant ids of a `FIRSTPASS_TENANT_KEYS` JSON roster (`{ tenant_id: hash }`); empty when
/// there is none or it does not parse (the server refuses to start on a bad roster anyway).
#[must_use]
pub fn tenant_ids_of(roster: Option<&str>) -> Vec<String> {
    roster
        .and_then(|j| {
            serde_json::from_str::<std::collections::HashMap<String, serde_json::Value>>(j).ok()
        })
        .map(|m| m.into_keys().collect())
        .unwrap_or_default()
}

/// One row of `key list`: the stored record (never the hash) plus today's spend and status.
#[derive(Debug, serde::Serialize)]
struct KeyListing {
    #[serde(flatten)]
    record: crate::vk::KeyRecord,
    spent_today_usd: f64,
    status: &'static str,
}

/// Where the keys are: this proxy's own database, or the store its replicas share (ADR 0025).
#[derive(Debug, Clone, Copy)]
pub enum KeyHome<'a> {
    /// The SQLite database at this path.
    Local(&'a str),
    /// The Redis at `url`. `db_path` is only read, by `key import`.
    Shared {
        /// `FIRSTPASS_REDIS_URL`.
        url: &'a str,
        /// `FIRSTPASS_DB`.
        db_path: &'a str,
    },
}

impl<'a> KeyHome<'a> {
    /// Decide from the environment. Refuses a multi-replica environment without a shared store:
    /// changing one replica's database would look like it worked.
    ///
    /// # Errors
    /// [`KeyCliError::Refused`] in that case.
    pub fn new(
        redis_url: Option<&'a str>,
        replicas: Option<&str>,
        db_path: &'a str,
    ) -> Result<Self, KeyCliError> {
        match redis_url.map(str::trim).filter(|u| !u.is_empty()) {
            Some(url) => Ok(Self::Shared { url, db_path }),
            None if replicas.is_some_and(|n| n.trim() != "1") => Err(KeyCliError::Refused(
                "FIRSTPASS_REPLICAS says there are several replicas: set FIRSTPASS_REDIS_URL to \
                 the store they share",
            )),
            None => Ok(Self::Local(db_path)),
        }
    }

    async fn admin(url: &str) -> Result<crate::shared::Admin, crate::vk::VkError> {
        Ok(crate::shared::Admin::open(url).await?)
    }

    async fn set_team_budget(self, team: &str, usd: f64) -> Result<(), crate::vk::VkError> {
        match self {
            Self::Local(db) => crate::vk::VkStore::open(db)?.set_team_budget(team, usd),
            Self::Shared { url, .. } => Self::admin(url).await?.set_team_budget(team, usd).await,
        }
    }

    async fn create(
        self,
        new: &crate::vk::NewKey,
        now: jiff::Timestamp,
    ) -> Result<crate::vk::CreatedKey, crate::vk::VkError> {
        match self {
            Self::Local(db) => crate::vk::VkStore::open(db)?.create(new, now),
            Self::Shared { url, .. } => Self::admin(url).await?.create(new, now).await,
        }
    }

    async fn revoke(
        self,
        id: &str,
        now: jiff::Timestamp,
    ) -> Result<(crate::vk::Revoked, Option<String>, bool), crate::vk::VkError> {
        match self {
            Self::Local(db) => Ok((crate::vk::VkStore::open(db)?.revoke(id, now)?, None, true)),
            Self::Shared { url, .. } => Self::admin(url).await?.revoke(id, now).await,
        }
    }

    /// The keys, what each has spent today, and whether every replica has confirmed that.
    async fn list(
        self,
        team: Option<&str>,
        now: jiff::Timestamp,
    ) -> Result<(Vec<crate::vk::KeyRecord>, Vec<(String, f64)>, bool), crate::vk::VkError> {
        match self {
            Self::Local(db) => {
                let store = crate::vk::VkStore::open(db)?;
                let spend = store.spend_since(&crate::vk::utc_day(now))?;
                let spend = spend.into_iter().map(|(id, _, usd)| (id, usd)).collect();
                Ok((store.list(team)?, spend, true))
            }
            Self::Shared { url, .. } => Self::admin(url).await?.list(team).await,
        }
    }
}

/// Run `firstpass key <args…>` against `home`, at time `now`.
///
/// # Errors
/// [`KeyCliError::Usage`] for bad arguments; [`KeyCliError::Vk`] when the store refuses (for
/// example a team with no budget, or a non-positive `--daily-usd`).
/// `legacy_tenants` are the `FIRSTPASS_TENANT_KEYS` tenant ids when the caller could read them
/// (see [`tenant_ids_of`]); `team-budget` and `create` refuse those names (finding 6). Server
/// startup re-checks against the store either way.
pub async fn key_run(
    args: &[String],
    home: KeyHome<'_>,
    now: jiff::Timestamp,
    legacy_tenants: &[String],
) -> Result<KeyOutput, KeyCliError> {
    use crate::vk::{self, NewKey, Revoked};
    let Some((sub, rest)) = args.split_first() else {
        return usage("missing subcommand");
    };
    match sub.as_str() {
        "team-budget" => {
            let (pos, _) = split_flags(rest, &[], &[])?;
            let [tenant, usd] = pos[..] else {
                return usage("team-budget takes <tenant> <usd>");
            };
            let usd: f64 = parse_num("<usd>", usd)?;
            if legacy_tenants.iter().any(|t| t == tenant) {
                return Err(vk::VkError::TenantCollision(tenant.to_owned()).into());
            }
            home.set_team_budget(tenant, usd).await?;
            Ok(KeyOutput {
                stdout: format!("team {tenant}: daily budget ${usd:.2}\n"),
                ..KeyOutput::default()
            })
        }
        "create" => {
            let (pos, f) = split_flags(
                rest,
                &[
                    "--tenant",
                    "--daily-usd",
                    "--rps",
                    "--max-inflight",
                    "--models",
                    "--expires",
                    "--label",
                ],
                &[],
            )?;
            if !pos.is_empty() {
                return usage(format!("unexpected argument {:?}", pos[0]));
            }
            let (Some(tenant), Some(daily)) = (f.get("--tenant"), f.get("--daily-usd")) else {
                return usage("create needs --tenant and --daily-usd");
            };
            if legacy_tenants.iter().any(|t| t == tenant) {
                return Err(vk::VkError::TenantCollision((*tenant).to_owned()).into());
            }
            let new = NewKey {
                tenant: (*tenant).to_owned(),
                daily_usd: parse_num("--daily-usd", daily)?,
                rps: f.get("--rps").map(|v| parse_num("--rps", v)).transpose()?,
                max_inflight: match f.get("--max-inflight") {
                    Some(v) => parse_num("--max-inflight", v)?,
                    None => vk::DEFAULT_MAX_INFLIGHT,
                },
                models: f
                    .get("--models")
                    .map(|m| m.split(',').map(|s| s.trim().to_owned()).collect())
                    .unwrap_or_default(),
                label: f.get("--label").map(|s| (*s).to_owned()),
                expires_at: match f.get("--expires") {
                    Some(e) => Some(
                        now.checked_add(parse_expiry(e)?)
                            .or_else(|_| usage("--expires is out of range"))?,
                    ),
                    None => None,
                },
            };
            let created = home.create(&new, now).await?;
            Ok(KeyOutput {
                stdout: format!("{}\n", created.plaintext()),
                stderr: format!(
                    "created {} for team {}. The key above is shown ONCE and is not stored; \
                     keep it now.\n",
                    created.key_id, new.tenant
                ),
            })
        }
        "forget-replica" => {
            let (pos, _) = split_flags(rest, &[], &[])?;
            let KeyHome::Shared { url, .. } = home else {
                return Err(KeyCliError::Refused(
                    "forget-replica is for replicas that share a Redis: set FIRSTPASS_REDIS_URL",
                ));
            };
            if pos.is_empty() {
                return usage("forget-replica takes <ordinal>...");
            }
            let ordinals = (pos.iter().map(|o| parse_num::<u32>("<ordinal>", o)))
                .collect::<Result<Vec<_>, _>>()?;
            let admin = KeyHome::admin(url).await?;
            if let Some(o) = (admin.forget_replicas(&ordinals).await).map_err(vk::VkError::from)? {
                return Err(KeyCliError::StillReports(o));
            }
            let list = pos.join(", ");
            Ok(KeyOutput {
                stdout: format!("no longer waited for: {list}\n"),
                ..KeyOutput::default()
            })
        }
        "revoke" => {
            let (pos, _) = split_flags(rest, &[], &[])?;
            let [id] = pos[..] else {
                return usage("revoke takes <key_id>");
            };
            let (revoked, note, in_force) = home.revoke(id, now).await?;
            if !in_force {
                return Err(KeyCliError::NotInForce(note.unwrap_or_default()));
            }
            let msg = match revoked {
                Revoked::Now => format!("revoked {id}\n"),
                Revoked::Already => format!("{id} was already revoked\n"),
                Revoked::NotFound => return Err(KeyCliError::NotFound(id.to_owned())),
            };
            Ok(KeyOutput {
                stdout: msg,
                stderr: note.map(|n| format!("{n}\n")).unwrap_or_default(),
            })
        }
        "list" => {
            let (pos, f) = split_flags(rest, &["--tenant"], &["--json"])?;
            if !pos.is_empty() {
                return usage(format!("unexpected argument {:?}", pos[0]));
            }
            let (keys, spend, confirmed) = home.list(f.get("--tenant").copied(), now).await?;
            let stderr = if confirmed {
                String::new()
            } else {
                "warning: not every replica has confirmed this since redis last started. Keys, \
                 revocations or spend may be missing, and every key is refused until then\n"
                    .to_owned()
            };
            let rows: Vec<KeyListing> =
                keys.into_iter()
                    .map(|record| {
                        let spent = spend
                            .iter()
                            .find(|(id, _)| *id == record.key_id)
                            .map_or(0.0, |s| s.1);
                        let status = if record.revoked_at.is_some() {
                            "revoked"
                        } else if record.expires_at.as_deref().is_some_and(|e| {
                            e.parse::<jiff::Timestamp>().map_or(true, |t| t <= now)
                        }) {
                            "expired"
                        } else {
                            "active"
                        };
                        KeyListing {
                            record,
                            spent_today_usd: spent,
                            status,
                        }
                    })
                    .collect();
            let stdout = if f.contains_key("--json") {
                format!("{}\n", serde_json::to_string_pretty(&rows)?)
            } else {
                render_key_table(&rows)
            };
            Ok(KeyOutput { stdout, stderr })
        }
        "import" => {
            if !rest.is_empty() {
                return usage("import takes no arguments: it reads FIRSTPASS_DB");
            }
            let KeyHome::Shared { url, db_path } = home else {
                return usage("import needs FIRSTPASS_REDIS_URL: the store to copy into");
            };
            let defs = vk::VkStore::open(db_path)?.defs()?;
            let n = crate::shared::Admin::open(url)
                .await
                .map_err(vk::VkError::from)?
                .import(&defs)
                .await?;
            Ok(KeyOutput {
                stdout: format!("imported {n} new keys from {db_path}\n"),
                ..KeyOutput::default()
            })
        }
        other => usage(format!("unknown subcommand {other:?}")),
    }
}

fn render_key_table(rows: &[KeyListing]) -> String {
    if rows.is_empty() {
        return "no virtual keys\n".to_owned();
    }
    let mut out = String::from(
        "KEY_ID               TENANT       STATUS   DAILY_USD  SPENT_TODAY  RPS  INFLIGHT  EXPIRES               LABEL\n",
    );
    for r in rows {
        let k = &r.record;
        out.push_str(&format!(
            "{:<20} {:<12} {:<8} {:>9.2}  {:>11.4}  {:>3}  {:>8}  {:<21} {}\n",
            k.key_id,
            k.tenant,
            r.status,
            k.daily_usd,
            r.spent_today_usd,
            k.rps.map_or("-".to_owned(), |n| n.to_string()),
            k.max_inflight,
            k.expires_at.as_deref().unwrap_or("never"),
            k.label.as_deref().unwrap_or(""),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experiment_next_step_names_the_missing_piece() {
        // No config at all: say how to load one and show the snippet.
        let none = experiment_next_step(None, "x.db", false);
        assert!(none.contains("no routing config is loaded"));
        assert!(none.contains("[route.challenger]"));

        // Config without a challenger: a different reason, same snippet.
        let plain = config_with(
            Some(
                "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-sonnet-5\"]\n",
            ),
            "x.db",
        );
        let r = experiment_next_step(plain.routing.as_ref(), "x.db", false);
        assert!(r.contains("no route in the loaded config has a [route.challenger]"));

        // Challenger configured: the next step is traffic + feedback, not config.
        let with = config_with(
            Some(
                "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-sonnet-5\"]\n\
                 [route.challenger]\nladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 10.0\n",
            ),
            "x.db",
        );
        let r = experiment_next_step(with.routing.as_ref(), "x.db", false);
        assert!(r.contains("1 route(s) have a [route.challenger]"));
        assert!(r.contains("has not served a request"));
        assert!(r.contains("/v1/feedback"));
        let r = experiment_next_step(with.routing.as_ref(), "x.db", true);
        assert!(r.contains("no experiment traffic"));
    }

    fn config_with(toml: Option<&str>, db_path: &str) -> ProxyConfig {
        ProxyConfig::from_lookup(|k| match k {
            "FIRSTPASS_MODE" if toml.is_some() => Some("enforce".to_owned()),
            "FIRSTPASS_CONFIG_TOML" => toml.map(str::to_owned),
            "FIRSTPASS_DB" => Some(db_path.to_owned()),
            _ => None,
        })
        .unwrap()
    }

    #[test]
    fn doctor_flags_a_ladder_rung_whose_provider_key_is_missing() {
        // Without this the failure surfaces on the first real request, in production, as an
        // upstream error — the least useful moment to learn the key was never set.
        let toml = "[[route]]\nmode = \"enforce\"\nladder = [\"groq/llama-3.3-70b-versatile\"]\n\
                    [[price]]\nmodel = \"groq/llama-3.3-70b-versatile\"\n\
                    input_per_mtok = 0.59\noutput_per_mtok = 0.79\n";
        let config = config_with(Some(toml), "/tmp/doctor-groq.db");

        let report = doctor(&config, |k| match k {
            "PATH" => Some("/usr/bin".to_owned()),
            _ => None, // no GROQ_API_KEY
        });

        let groq = report
            .checks
            .iter()
            .find(|c| c.name == "provider:groq")
            .expect("groq rung should be checked");
        assert_eq!(groq.status, CheckStatus::Fail);
        assert!(groq.detail.contains("GROQ_API_KEY"), "{}", groq.detail);
        assert!(
            !report.healthy(),
            "a rung that cannot authenticate is not healthy"
        );
    }

    #[test]
    fn doctor_stays_quiet_about_providers_the_ladder_does_not_use() {
        // Warning about all eight built-ins would be noise, and noise trains an operator to skip
        // the report — which is how the one real warning gets missed.
        let toml = "[[route]]\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n";
        let config = config_with(Some(toml), "/tmp/doctor-quiet.db");

        let report = doctor(&config, |k| match k {
            "PATH" => Some("/usr/bin".to_owned()),
            "ANTHROPIC_API_KEY" => Some("sk-test".to_owned()),
            _ => None,
        });

        assert!(
            !report
                .checks
                .iter()
                .any(|c| c.name.starts_with("provider:")),
            "unused providers must not be reported: {:?}",
            report.checks.iter().map(|c| &c.name).collect::<Vec<_>>()
        );
    }

    #[test]
    fn command_on_path_finds_real_and_rejects_fake() {
        let path = std::env::var("PATH").ok();
        assert!(command_on_path("sh", path.as_deref()), "sh is on PATH");
        assert!(!command_on_path(
            "firstpass-definitely-not-a-real-binary",
            path.as_deref()
        ));
        assert!(!command_on_path("/nonexistent/abs/path", None));
    }

    #[test]
    fn doctor_flags_a_missing_gate_binary() {
        let toml = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\ngates = [\"good\", \"bad\"]\n\
                    [[gate]]\nid = \"good\"\ncmd = [\"sh\"]\n\
                    [[gate]]\nid = \"bad\"\ncmd = [\"firstpass-nope-not-real\"]\n";
        let db = std::env::temp_dir().join("firstpass-doctor-test.db");
        let config = config_with(Some(toml), db.to_str().unwrap());

        // Real PATH so `sh` resolves; no ANTHROPIC_API_KEY -> a warning, not a failure.
        let report = doctor(&config, |k| match k {
            "PATH" => std::env::var("PATH").ok(),
            _ => None,
        });

        assert!(
            !report.healthy(),
            "a missing gate binary must fail the report"
        );
        let bad = report.checks.iter().find(|c| c.name == "gate:bad").unwrap();
        assert_eq!(bad.status, CheckStatus::Fail);
        let good = report
            .checks
            .iter()
            .find(|c| c.name == "gate:good")
            .unwrap();
        assert_eq!(good.status, CheckStatus::Ok);
        let key = report
            .checks
            .iter()
            .find(|c| c.name == "anthropic-key")
            .unwrap();
        assert_eq!(key.status, CheckStatus::Warn);
    }

    #[tokio::test]
    async fn doctor_reports_the_share_of_unlabelled_requests() {
        let dir = std::env::temp_dir().join(format!("fp-class-{}", uuid::Uuid::now_v7()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("fp.db");
        let labelled =
            crate::onboard::render_coding_agent(crate::onboard::Provider::Anthropic, Mode::Enforce);
        let config = |toml: &str| {
            let db = db.to_string_lossy().into_owned();
            let toml = toml.to_owned();
            ProxyConfig::from_lookup(move |k| match k {
                "FIRSTPASS_DB" => Some(db.clone()),
                "FIRSTPASS_CONFIG_TOML" => Some(toml.clone()),
                _ => None,
            })
            .unwrap()
        };
        let cfg = config(&labelled);
        assert!(request_class_check(&cfg).is_none(), "no store yet");
        assert!(!db.exists(), "doctor must not create the store");

        let append = async |classes: &[RequestClass]| {
            let (tx, writer) = crate::store::open(&db).unwrap();
            for class in classes {
                let mut t = trace_with_timing(1, &[]);
                t.tenant_id.clone_from(&cfg.tenant_id);
                t.request.features.request_class = *class;
                tx.send(t).await.unwrap();
            }
            drop(tx);
            writer.await.unwrap();
        };
        append(&[
            RequestClass::Unknown,
            RequestClass::Unknown,
            RequestClass::Main,
        ])
        .await;
        let check = request_class_check(&cfg).unwrap();
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("2 of the last 3"), "{}", check.detail);
        // Without label routes the same share is information, not a problem.
        let plain = config("[[route]]\nmatch = {}\nmode = \"observe\"\n");
        assert_eq!(request_class_check(&plain).unwrap().status, CheckStatus::Ok);
        // Half is not "most".
        append(&[RequestClass::Main]).await;
        assert_eq!(request_class_check(&cfg).unwrap().status, CheckStatus::Ok);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn doctor_is_healthy_for_a_plain_observe_setup() {
        let db = std::env::temp_dir().join("firstpass-doctor-ok.db");
        let config = config_with(None, db.to_str().unwrap());
        let report = doctor(&config, |k| {
            (k == "ANTHROPIC_API_KEY").then(|| "sk-test".to_owned())
        });
        assert!(report.healthy(), "{}", report.render());
    }

    // ---- doctor: [[mcp_server]] (ADR 0018 D7) ----------------------------------------------

    const MCP_TOML: &str = "[[mcp_server]]\nid = \"gh\"\nurl = \"https://mcp.example.com/mcp\"\ntenants = [\"acme\"]\nauth_env = \"GH_MCP_TOK\"\n";

    fn mcp_doctor(toml: &str, proc_env: &[(&str, &str)], cfg_env: &[(&str, &str)]) -> DoctorReport {
        let db = std::env::temp_dir().join("firstpass-doctor-mcp.db");
        let cfg_env: Vec<(String, String)> = cfg_env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        let config = ProxyConfig::from_lookup(|k| match k {
            "FIRSTPASS_CONFIG_TOML" => Some(toml.to_owned()),
            "FIRSTPASS_DB" => Some(db.to_str().unwrap().to_owned()),
            _ => cfg_env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()),
        })
        .unwrap();
        let proc_env: Vec<(String, String)> = proc_env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        doctor(&config, |k| {
            proc_env
                .iter()
                .find(|(n, _)| n == k)
                .map(|(_, v)| v.clone())
        })
    }

    /// A valid tenant-keys roster (Argon2 PHC hash), so `FIRSTPASS_REQUIRE_AUTH=1` configs load.
    fn keys_json() -> String {
        let hash = crate::tenant_auth::TenantKeys::hash_key("doctor-test-secret").unwrap();
        serde_json::json!({ "acme": hash }).to_string()
    }

    fn named<'a>(r: &'a DoctorReport, name: &str) -> Option<&'a Check> {
        r.checks.iter().find(|c| c.name == name)
    }

    #[test]
    fn doctor_lists_configured_sunsets_with_days_remaining() {
        let toml = "[[price]]\nmodel = \"anthropic/m\"\ninput_per_mtok = 1.0\n\
                    output_per_mtok = 1.0\nsunset = \"2020-01-01\"\n[[route]]\nmatch = {}\n\
                    mode = \"enforce\"\nladder = [\"anthropic/m\"]\ngates = [\"non-empty\"]\n";
        let r = mcp_doctor(toml, &[], &[]);
        let c = named(&r, "sunset:anthropic/m").unwrap();
        assert_eq!(c.status, CheckStatus::Warn);
        assert!(
            c.detail.contains("days remaining (2020-01-01)"),
            "{}",
            c.detail
        );
    }

    #[test]
    fn doctor_warns_about_a_noted_catalog_price_until_the_operator_sets_one() {
        const M: &str = "openai/gpt-5.3-codex";
        let note = firstpass_core::catalog::get(M).unwrap().note.clone();
        let route = format!(
            "[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"{M}\"]\n\
             gates = [\"non-empty\"]\n"
        );
        let r = mcp_doctor(&route, &[], &[]);
        let c = named(&r, "price:openai/gpt-5.3-codex").unwrap();
        assert_eq!(c.status, CheckStatus::Warn);
        assert!(c.detail.contains(&note.unwrap()), "{}", c.detail);
        assert!(named(&r, "context-window").is_none(), "the catalog has it");

        let own = format!(
            "[[price]]\nmodel = \"{M}\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n{route}"
        );
        assert!(named(&mcp_doctor(&own, &[], &[]), "price:openai/gpt-5.3-codex").is_none());
    }

    #[test]
    fn doctor_without_mcp_config_adds_no_mcp_lines() {
        let r = mcp_doctor("", &[], &[]);
        assert!(
            !r.checks.iter().any(|c| c.name.starts_with("mcp")),
            "{}",
            r.render()
        );
    }

    #[test]
    fn doctor_checks_the_upstream_token_env_var() {
        let r = mcp_doctor(MCP_TOML, &[], &[]);
        let c = named(&r, "mcp:gh:auth").unwrap();
        assert_eq!(c.status, CheckStatus::Fail);
        assert!(
            c.detail.contains("GH_MCP_TOK"),
            "names the variable, never a value"
        );
        assert!(!r.healthy());
        // Set but empty is also a failure.
        let r = mcp_doctor(MCP_TOML, &[("GH_MCP_TOK", "")], &[]);
        assert_eq!(named(&r, "mcp:gh:auth").unwrap().status, CheckStatus::Fail);
        // Set: ok; and no auth_env at all: no auth line.
        let r = mcp_doctor(MCP_TOML, &[("GH_MCP_TOK", "x")], &[]);
        assert_eq!(named(&r, "mcp:gh:auth").unwrap().status, CheckStatus::Ok);
        let no_auth = MCP_TOML.replace("auth_env = \"GH_MCP_TOK\"\n", "");
        assert!(named(&mcp_doctor(&no_auth, &[], &[]), "mcp:gh:auth").is_none());
    }

    #[test]
    fn doctor_warns_on_gateway_without_servers_and_on_wildcard_tenants() {
        let r = mcp_doctor("", &[("FIRSTPASS_MCP_GATEWAY", "1")], &[]);
        assert_eq!(named(&r, "mcp-gateway").unwrap().status, CheckStatus::Warn);
        // Gateway off: no such warning.
        assert!(named(&mcp_doctor("", &[], &[]), "mcp-gateway").is_none());

        let star = MCP_TOML.replace("[\"acme\"]", "[\"*\"]");
        let keys = &keys_json();
        let auth_on = [
            ("FIRSTPASS_REQUIRE_AUTH", "1"),
            ("FIRSTPASS_TENANT_KEYS_JSON", keys),
        ];
        let r = mcp_doctor(&star, &[("GH_MCP_TOK", "x")], &auth_on);
        assert_eq!(
            named(&r, "mcp:gh:tenants").unwrap().status,
            CheckStatus::Warn
        );
        // require_auth off: the wildcard warning does not apply.
        let r = mcp_doctor(&star, &[("GH_MCP_TOK", "x")], &[]);
        assert!(named(&r, "mcp:gh:tenants").is_none());
        // Explicit tenant list under auth: no warning.
        let r = mcp_doctor(MCP_TOML, &[("GH_MCP_TOK", "x")], &auth_on);
        assert!(named(&r, "mcp:gh:tenants").is_none());
    }

    #[test]
    fn doctor_fails_gateway_on_with_auth_off_on_a_non_loopback_bind() {
        let gw = [("FIRSTPASS_MCP_GATEWAY", "1"), ("GH_MCP_TOK", "x")];
        let open = mcp_doctor(MCP_TOML, &gw, &[("FIRSTPASS_BIND", "0.0.0.0:8080")]);
        let c = named(&open, "mcp-gateway").unwrap();
        assert_eq!(c.status, CheckStatus::Fail);
        assert!(!open.healthy());
        for bind in ["127.0.0.1:8080", "[::1]:8080", "localhost:8080"] {
            let r = mcp_doctor(MCP_TOML, &gw, &[("FIRSTPASS_BIND", bind)]);
            assert!(named(&r, "mcp-gateway").is_none(), "{bind}");
        }
        // Auth on makes a public bind acceptable.
        let keys = &keys_json();
        let r = mcp_doctor(
            MCP_TOML,
            &gw,
            &[
                ("FIRSTPASS_BIND", "0.0.0.0:8080"),
                ("FIRSTPASS_REQUIRE_AUTH", "1"),
                ("FIRSTPASS_TENANT_KEYS_JSON", keys),
            ],
        );
        assert!(named(&r, "mcp-gateway").is_none());
        // Gateway off: a public bind is not this feature's business.
        let r = mcp_doctor(
            MCP_TOML,
            &[("GH_MCP_TOK", "x")],
            &[("FIRSTPASS_BIND", "0.0.0.0:8080")],
        );
        assert!(named(&r, "mcp-gateway").is_none());
    }

    #[test]
    fn doctor_notes_that_allow_schema_validation_can_be_partial() {
        let r = mcp_doctor(MCP_TOML, &[("GH_MCP_TOK", "x")], &[]);
        let c = named(&r, "mcp:gh:schema").unwrap();
        assert_eq!(c.status, CheckStatus::Ok);
        assert!(c.detail.contains("partial"));
        let deny = format!("{MCP_TOML}on_unsupported_schema = \"deny\"\n");
        assert!(
            named(
                &mcp_doctor(&deny, &[("GH_MCP_TOK", "x")], &[]),
                "mcp:gh:schema"
            )
            .is_none()
        );
    }

    // ---- verify_tool_receipts (pure) -------------------------------------------------------

    #[test]
    fn verify_tool_receipts_reports_empty_as_valid_and_pins_edits_to_their_row() {
        use firstpass_core::tool_receipt::{Decision, Outcome, SchemaCheck, ToolCallReceipt};
        assert!(verify_tool_receipts(&[]).valid);
        let mk = |prev: &str, tool: &str| ToolCallReceipt {
            receipt_id: uuid::Uuid::now_v7(),
            prev_hash: prev.to_owned(),
            tenant_id: "a".into(),
            key_id: None,
            session_id: None,
            ts: jiff::Timestamp::UNIX_EPOCH,
            server_id: "s".into(),
            protocol_version: None,
            tool: tool.into(),
            args_hash: "00".into(),
            args_bytes: 0,
            tool_def_hash: None,
            schema_check: SchemaCheck::Full,
            decision: Decision::Forwarded,
            deny_reason: None,
            deny_rule: None,
            upstream_status: None,
            outcome: Outcome::Complete,
            is_error: None,
            latency_ms: 0,
        };
        let r0 = mk(firstpass_core::GENESIS_HASH, "a");
        let h0 = r0.hash().unwrap();
        let r1 = mk(&h0, "b");
        let h1 = r1.hash().unwrap();
        let rows = vec![(r0, h0), (r1, h1)];
        assert!(verify_tool_receipts(&rows).valid);
        // Edit the LAST row's body: only the stored-hash check can see it.
        let mut bad = rows.clone();
        bad[1].0.tool = "evil".into();
        let rep = verify_tool_receipts(&bad);
        assert!(!rep.valid);
        assert_eq!(rep.broken_at, Some(1));
    }

    #[test]
    fn format_traces_handles_empty() {
        assert_eq!(format_traces(&[], 10), "no traces recorded yet");
    }

    #[test]
    fn savings_summary_empty_and_nonempty() {
        let empty = summarize_savings(&[]);
        assert_eq!(empty.traces, 0);
        assert!(format_savings(&empty).contains("no traces"));
    }

    #[test]
    fn evals_summary_empty_zero_state() {
        let s = summarize_evals(&[]);
        assert_eq!(s.enforce_traces, 0);
        assert!(format_evals(&s).contains("no enforce traces"));
    }

    #[test]
    fn verify_and_export_round_trip_detects_tampering() {
        use firstpass_core::{
            Attempt, Features, FinalOutcome, GENESIS_HASH, PolicyRef, RequestInfo, ServedFrom,
            TaskKind, Verdict,
        };

        // Build a valid 3-link chain: each prev_hash = the previous record's hash.
        let mk = |prev: &str, session: &str| Trace {
            trace_id: uuid::Uuid::now_v7(),
            prev_hash: prev.to_owned(),
            tenant_id: "default".to_owned(),
            session_id: session.to_owned(),
            ts: jiff::Timestamp::UNIX_EPOCH,
            mode: Mode::Observe,
            policy: PolicyRef {
                id: "observe-passthrough@v0".to_owned(),
                explore: false,
                propensity: None,
                mode_profile: None,
            },
            request: RequestInfo {
                api: "anthropic.messages".to_owned(),
                prompt_hash: "deadbeef".to_owned(),
                features: Features::new(TaskKind::Other),
                cache_key: None,
            },
            attempts: vec![Attempt {
                gate_ms: None,
                losses: Vec::new(),
                reported_model: None,
                rung: 0,
                model: "anthropic/claude-haiku-4-5".to_owned(),
                provider: "anthropic".to_owned(),
                in_tokens: 10,
                cache_write_tokens: 0,
                cache_write_1h_tokens: 0,
                stop_reason: None,
                cache_read_tokens: 0,
                out_tokens: 5,
                cost_usd: 0.001,
                latency_ms: 12,
                gates: vec![],
                verdict: Verdict::Pass,
                truncated: false,
                rate_limit_retries: 0,
            }],
            deferred: Vec::new(),
            final_: FinalOutcome {
                ttfb_ms: None,
                served_rung: Some(0),
                served_from: ServedFrom::Attempt,
                total_cost_usd: 0.001,
                gate_cost_usd: 0.0,
                total_latency_ms: 12,
                escalations: 0,
                counterfactual_baseline_usd: 0.001,
                savings_usd: 0.0,
                cache_source: None,
                cache_similarity: None,
                budget_stop: None,
                breaker: None,
            },
            probe: None,
            rollout: None,
            shadow: None,
            route_ix: None,
            predicted_pass: None,
            decision_prior: None,
            elastic: None,
            risk: None,
            experiment: None,
            upstream_provider: String::new(),
            key_id: None,
            ungated_reason: None,
            skipped_rungs: Vec::new(),
            session_pin: None,
            replica: None,
            stream_window: None,
            client_gone: false,
            cost_estimated: false,
            price_sources: Default::default(),
            audit: None,
        };
        let t0 = mk(GENESIS_HASH, "s0");
        let t1 = mk(&t0.hash().unwrap(), "s1");
        let t2 = mk(&t1.hash().unwrap(), "s2");
        let chain = vec![t0, t1, t2];

        // Clean chain verifies.
        let report = verify_receipts(&chain);
        assert!(report.valid, "intact chain must verify: {report:?}");
        assert_eq!(report.receipts, 3);

        // Export → parse round-trips and still verifies (the auditor's offline path).
        let jsonl = export_receipts_jsonl(&chain);
        assert_eq!(jsonl.lines().count(), 3);
        let reparsed = parse_receipt_jsonl(&jsonl).expect("export must re-parse");
        assert!(
            verify_receipts(&reparsed).valid,
            "round-tripped chain must verify"
        );

        // Tamper with a middle receipt's body → verification catches it at that index.
        let mut tampered = reparsed;
        tampered[1].final_.total_cost_usd = 999.0; // alter a sealed field
        let bad = verify_receipts(&tampered);
        assert!(!bad.valid, "a mutated receipt must break the chain");
        assert_eq!(
            bad.broken_at,
            Some(2),
            "the break surfaces at the next link"
        );

        // Reordering is also caught.
        let mut reordered = parse_receipt_jsonl(&jsonl).unwrap();
        reordered.swap(0, 1);
        assert!(
            !verify_receipts(&reordered).valid,
            "reordering breaks the chain"
        );
    }

    #[test]
    fn parse_receipt_jsonl_reports_bad_line() {
        let err = parse_receipt_jsonl("not json\n").unwrap_err();
        assert!(err.starts_with("line 1:"), "must name the bad line: {err}");
        assert!(
            parse_receipt_jsonl("\n\n").unwrap().is_empty(),
            "blank lines skipped"
        );
    }

    /// The gate's false-accept count comes from downstream outcomes, never from the gate itself.
    #[test]
    fn evals_counts_gate_passed_answers_that_failed_downstream() {
        let labelled = |v: firstpass_core::Verdict| {
            let mut t = trace_with_timing(1, &[(1, 0)]);
            t.deferred.push(firstpass_core::DeferredVerdict {
                gate_id: "feedback:ci".to_owned(),
                verdict: v,
                score: None,
                reported_at: jiff::Timestamp::UNIX_EPOCH,
                reporter: "ci".to_owned(),
            });
            t
        };
        use firstpass_core::Verdict::{Abstain, Fail, Pass};
        let mut gate_failed = labelled(Fail);
        gate_failed.attempts[0].verdict = Fail;
        let traces = [
            labelled(Pass),
            labelled(Pass),
            labelled(Fail),
            labelled(Abstain),               // not a label
            trace_with_timing(1, &[(1, 0)]), // no outcome
            gate_failed,                     // served best-effort, not a gate pass
        ];
        let s = summarize_evals(&traces);
        assert_eq!(s.gate_passed_labelled, (3, 1));
        let out = format_evals(&s);
        assert!(
            out.contains("1 of 3 gate-passed answers failed downstream"),
            "{out}"
        );
        assert!(out.contains("not a random sample"), "{out}");
        assert!(format_evals(&summarize_evals(&traces[4..5])).contains("unmeasured"));
    }

    /// A window failure is a served failure, reported apart from the gate's false accepts.
    #[test]
    fn b7_evals_and_scorecard_count_an_answer_that_failed_after_release() {
        let mut t = trace_with_timing(1, &[(1, 0)]);
        t.attempts[0].verdict = firstpass_core::Verdict::Fail;
        t.stream_window = Some(firstpass_core::WindowRecord {
            hold_chars: 20,
            released_chars: 40,
            outcome: firstpass_core::WindowOutcome::FailedAfterRelease,
            reason: Some("gate_failed".to_owned()),
            first_release_ms: Some(1),
            cost_estimated: false,
        });
        let s = summarize_evals(std::slice::from_ref(&t));
        assert_eq!(
            (s.gate_passed_labelled, s.failed_after_release),
            ((0, 0), 1)
        );
        assert!(format_evals(&s).contains("failed after part was sent"));
        let card = crate::scorecard::Scorecard::from_traces(
            vec![t],
            &crate::scorecard::Options::default(),
        );
        assert!(
            matches!(
                card.served_failure,
                crate::scorecard::ServedFailure::Measured {
                    n: 1,
                    failed: 1,
                    ..
                }
            ),
            "{:?}",
            card.served_failure
        );
        assert!(card.render().contains("failed after part sent"));
    }

    fn window_trace(outcome: firstpass_core::WindowOutcome, released_chars: u64) -> Trace {
        let mut t = trace_with_timing(1, &[(1, 0)]);
        t.stream_window = Some(firstpass_core::WindowRecord {
            hold_chars: 20,
            released_chars,
            outcome,
            reason: None,
            first_release_ms: Some(1),
            cost_estimated: false,
        });
        if outcome != firstpass_core::WindowOutcome::FailedAfterRelease {
            t.final_.served_rung = None;
        }
        t
    }

    /// Gates passed, score under the threshold, and a report arrived: still one answer.
    #[test]
    fn s3_a_window_failure_with_feedback_is_counted_once() {
        use firstpass_core::Verdict::{Fail, Pass};
        for verdict in [Pass, Fail] {
            let mut t = window_trace(firstpass_core::WindowOutcome::FailedAfterRelease, 40);
            assert_eq!(t.attempts[0].verdict, Pass);
            t.deferred.push(firstpass_core::DeferredVerdict {
                gate_id: "feedback:ci".to_owned(),
                verdict,
                score: None,
                reported_at: jiff::Timestamp::UNIX_EPOCH,
                reporter: "ci".to_owned(),
            });
            let s = summarize_evals(std::slice::from_ref(&t));
            assert_eq!(
                (s.gate_passed_labelled, s.failed_after_release),
                ((0, 0), 1)
            );
            let card = crate::scorecard::Scorecard::from_traces(
                vec![t],
                &crate::scorecard::Options::default(),
            );
            assert!(
                matches!(
                    card.served_failure,
                    crate::scorecard::ServedFailure::Measured {
                        n: 1,
                        failed: 1,
                        ..
                    }
                ),
                "{:?}",
                card.served_failure
            );
        }
    }

    /// A sampled session's window failure is a failure; an answer shown and never judged is an
    /// answer without an outcome.
    #[test]
    fn s4_the_audit_slice_includes_window_answers() {
        use firstpass_core::WindowOutcome::{ClientDisconnected, FailedAfterRelease, UpstreamCut};
        let t = |session: &str, outcome, released| {
            let mut t = window_trace(outcome, released);
            t.session_id = session.to_owned();
            t.audit = Some(firstpass_core::AuditRecord {
                propensity: 0.01,
                bucket: 0,
            });
            t
        };
        let mut failed_gate = t("a", FailedAfterRelease, 40);
        failed_gate.attempts[0].verdict = firstpass_core::Verdict::Fail;
        let s = summarize_evals(&[
            failed_gate,
            t("b", ClientDisconnected, 40),
            t("c", UpstreamCut, 40),
            t("d", ClientDisconnected, 0), // nothing was shown
        ]);
        let a = s.audit.expect("audited sessions");
        assert_eq!((a.sessions, a.labelled, a.failed), (3, 1, 1));
        let out = format_evals(&s);
        assert!(
            out.contains("2 of 3 audited sessions have no outcome"),
            "{out}"
        );
        assert!(out.contains("window"), "{out}");
    }

    /// The audit slice is counted by session, only over marked receipts, and says what is missing.
    #[test]
    fn evals_reports_the_audit_slice_per_session() {
        use firstpass_core::Verdict::{Fail, Pass};
        let t = |session: &str, p: Option<f64>, label: Option<firstpass_core::Verdict>| {
            let mut t = trace_with_timing(1, &[(1, 0)]);
            t.session_id = session.to_owned();
            t.audit = p.map(|propensity| firstpass_core::AuditRecord {
                propensity,
                bucket: 0,
            });
            t.deferred
                .extend(label.map(|verdict| firstpass_core::DeferredVerdict {
                    gate_id: "feedback:ci".to_owned(),
                    verdict,
                    score: None,
                    reported_at: jiff::Timestamp::UNIX_EPOCH,
                    reporter: "ci".to_owned(),
                }));
            t
        };
        let p = Some(0.01);
        let mut best_effort = t("d", p, Some(Fail));
        best_effort.attempts[0].verdict = Fail;
        let traces = [
            t("a", p, None), // unlabelled turn, then the labelled one counts
            t("a", p, Some(Fail)),
            t("a", p, Some(Pass)), // later label of the same session: ignored
            t("b", p, Some(Pass)),
            t("c", p, None),
            best_effort, // not a gate pass, so not a false accept candidate
            t("e", None, Some(Fail)),
        ];
        let s = summarize_evals(&traces);
        assert_eq!(
            s.gate_passed_labelled,
            (4, 2),
            "the old measure is unchanged"
        );
        let a = s.audit.expect("audited sessions");
        assert_eq!((a.sessions, a.labelled, a.failed), (3, 2, 1));
        let out = format_evals(&s);
        for want in [
            "not a random sample",
            "audit slice (random-sample estimate): 1 of 2 sessions failed downstream = 50.0% \
             (95% exact interval 1.3-98.7%)",
            "propensity 0.01",
            "1 of 3 audited sessions have no outcome",
        ] {
            assert!(out.contains(want), "missing {want:?} in\n{out}");
        }

        let none = format_evals(&summarize_evals(&traces[4..5]));
        assert!(
            none.contains("audit slice: unmeasured (1 audited"),
            "{none}"
        );
        let off = summarize_evals(&traces[6..]);
        assert!(off.audit.is_none() && !format_evals(&off).contains("audit slice"));
        let mixed = summarize_evals(&[t("a", p, Some(Pass)), t("b", Some(0.1), Some(Pass))]);
        assert!(format_evals(&mixed).contains("propensity changed (0.01 to 0.1)"));
    }

    fn trace_with_timing(total_ms: u64, attempts: &[(u64, u64)]) -> Trace {
        use firstpass_core::{
            Attempt, Features, FinalOutcome, GENESIS_HASH, GateResult, PolicyRef, RequestInfo,
            ServedFrom, TaskKind, Verdict,
        };
        Trace {
            trace_id: uuid::Uuid::now_v7(),
            prev_hash: GENESIS_HASH.to_owned(),
            tenant_id: "default".to_owned(),
            session_id: "s".to_owned(),
            ts: jiff::Timestamp::UNIX_EPOCH,
            mode: Mode::Enforce,
            policy: PolicyRef {
                id: "static-ladder@v0".to_owned(),
                explore: false,
                propensity: None,
                mode_profile: None,
            },
            request: RequestInfo {
                api: "anthropic.messages".to_owned(),
                prompt_hash: "x".to_owned(),
                features: Features::new(TaskKind::CodeEdit),
                cache_key: None,
            },
            attempts: attempts
                .iter()
                .enumerate()
                .map(|(i, (model_ms, gate_ms))| Attempt {
                    gate_ms: None,
                    losses: Vec::new(),
                    reported_model: None,
                    rung: i as u32,
                    model: "anthropic/claude-haiku-4-5".to_owned(),
                    provider: "anthropic".to_owned(),
                    in_tokens: 1,
                    cache_write_tokens: 0,
                    cache_write_1h_tokens: 0,
                    stop_reason: None,
                    cache_read_tokens: 0,
                    out_tokens: 1,
                    cost_usd: 0.0,
                    latency_ms: *model_ms,
                    gates: vec![GateResult::deterministic(
                        "non-empty",
                        Verdict::Pass,
                        *gate_ms,
                    )],
                    verdict: Verdict::Pass,
                    truncated: false,
                    rate_limit_retries: 0,
                })
                .collect(),
            final_: FinalOutcome {
                ttfb_ms: None,
                served_rung: Some(0),
                served_from: ServedFrom::Attempt,
                total_cost_usd: 0.0,
                gate_cost_usd: 0.0,
                total_latency_ms: total_ms,
                escalations: 0,
                counterfactual_baseline_usd: 0.0,
                savings_usd: 0.0,
                cache_source: None,
                cache_similarity: None,
                budget_stop: None,
                breaker: None,
            },
            deferred: vec![],
            predicted_pass: None,
            decision_prior: None,
            probe: None,
            elastic: None,
            risk: None,
            rollout: None,
            shadow: None,
            route_ix: None,
            experiment: None,
            upstream_provider: String::new(),
            key_id: None,
            ungated_reason: None,
            skipped_rungs: Vec::new(),
            session_pin: None,
            replica: None,
            stream_window: None,
            client_gone: false,
            cost_estimated: false,
            price_sources: Default::default(),
            audit: None,
        }
    }

    #[test]
    fn overhead_is_wall_clock_minus_the_work_actually_dispatched() {
        // 500ms total, 400ms in the provider, 60ms in the gate → 40ms is ours.
        let t = trace_with_timing(500, &[(400, 60)]);
        assert_eq!(t.overhead_ms(), Some(40));

        // Escalation: two provider calls and two gate runs all count against wall-clock.
        let t = trace_with_timing(1000, &[(400, 50), (500, 20)]);
        assert_eq!(t.overhead_ms(), Some(30));
    }

    #[test]
    fn a_concurrent_receipt_is_excluded_rather_than_floored_to_zero() {
        // Speculation runs rungs in parallel, so dispatched work legitimately exceeds wall-clock.
        // Flooring that to 0 would be a fabricated measurement that drags a p95 down — exactly the
        // kind of quietly-wrong number this codebase keeps having to remove.
        let t = trace_with_timing(600, &[(400, 50), (500, 50)]);
        assert_eq!(t.overhead_ms(), None, "must not report a made-up 0");

        let s = summarize_overhead(&[t, trace_with_timing(500, &[(400, 60)])]);
        assert_eq!(s.n, 1, "only the measurable one counts");
        assert_eq!(
            s.skipped_concurrent, 1,
            "and the skip is reported, not hidden"
        );
        assert_eq!(s.p50_ms, 40);
    }

    #[test]
    fn latency_splits_four_ways_per_route() {
        let mut plain = trace_with_timing(500, &[(400, 60)]);
        plain.route_ix = Some(0);
        plain.mode = Mode::Enforce;
        plain.final_.ttfb_ms = Some(470);
        let mut escalated = trace_with_timing(900, &[(300, 10), (500, 20)]);
        escalated.route_ix = Some(0);
        escalated.mode = Mode::Enforce;
        escalated.final_.escalations = 1;
        escalated.final_.served_rung = Some(1);
        escalated.attempts[1].rung = 1;
        escalated.final_.ttfb_ms = Some(850);
        let mut other = trace_with_timing(100, &[(90, 1)]);
        other.route_ix = Some(1);
        other.mode = Mode::Enforce;

        let s = summarize_overhead(&[plain, escalated, other]);
        assert_eq!(s.routes.len(), 2);
        let r = &s.routes[0];
        assert_eq!((r.route, r.requests), (Some(0), 2));
        assert_eq!((r.proxy_overhead.p50_ms, r.proxy_overhead.p95_ms), (10, 20));
        assert_eq!((r.gates.p50_ms, r.gates.p95_ms), (30, 60));
        assert_eq!((r.ttfb.p50_ms, r.ttfb.p95_ms), (470, 850));
        assert!((r.escalated_share - 0.5).abs() < 1e-9);
        assert!((r.escalation_tax_ms - 150.0).abs() < 1e-9);
        // No `ttfb_ms` (older receipt): the total stands in.
        assert_eq!(s.routes[1].ttfb.p50_ms, 100);
        let text = format_overhead(&s);
        assert!(text.contains("route 0 (2 request(s))"), "{text}");
        assert!(text.contains("escalation tax"), "{text}");
    }

    #[test]
    fn percentiles_are_observed_values_not_interpolated_ones() {
        // Nearest-rank: every number printed is one we actually measured. Interpolation would
        // invent a value between two real observations and report it as fact.
        let traces: Vec<Trace> = [10u64, 20, 30, 40, 100]
            .iter()
            .map(|ms| trace_with_timing(100 + ms, &[(100, 0)]))
            .collect();

        let s = summarize_overhead(&traces);

        assert_eq!(s.n, 5);
        assert_eq!(s.p50_ms, 30);
        assert_eq!(s.p95_ms, 100);
        assert_eq!(s.p99_ms, 100);
        assert_eq!(s.max_ms, 100);
        for v in [s.p50_ms, s.p95_ms, s.p99_ms] {
            assert!([10, 20, 30, 40, 100].contains(&v), "{v} was never observed");
        }
    }

    #[test]
    fn no_receipts_reports_that_rather_than_zeros() {
        let s = summarize_overhead(&[]);
        assert_eq!(s.n, 0);
        assert!(
            format_overhead(&s).contains("no receipts"),
            "{}",
            format_overhead(&s)
        );
    }

    #[test]
    fn training_rows_carry_the_logged_propensity() {
        use firstpass_core::{
            Attempt, Features, FinalOutcome, GENESIS_HASH, GateResult, PolicyRef, RequestInfo,
            ServedFrom, TaskKind, Verdict,
        };
        let mk = |propensity: Option<f64>, explore: bool| Trace {
            trace_id: uuid::Uuid::now_v7(),
            prev_hash: GENESIS_HASH.to_owned(),
            tenant_id: "default".to_owned(),
            session_id: "s".to_owned(),
            ts: jiff::Timestamp::UNIX_EPOCH,
            mode: Mode::Enforce,
            policy: PolicyRef {
                id: "bandit@v1+eps".to_owned(),
                explore,
                propensity,
                mode_profile: None,
            },
            request: RequestInfo {
                api: "anthropic.messages".to_owned(),
                prompt_hash: "x".to_owned(),
                features: Features::new(TaskKind::CodeEdit),
                cache_key: None,
            },
            attempts: vec![Attempt {
                gate_ms: None,
                losses: Vec::new(),
                reported_model: None,
                rung: 1,
                model: "anthropic/claude-sonnet-5".to_owned(),
                provider: "anthropic".to_owned(),
                in_tokens: 10,
                cache_write_tokens: 0,
                cache_write_1h_tokens: 0,
                stop_reason: None,
                cache_read_tokens: 0,
                out_tokens: 5,
                cost_usd: 0.004,
                latency_ms: 7,
                gates: vec![GateResult::deterministic("non-empty", Verdict::Pass, 0)],
                verdict: Verdict::Pass,
                truncated: false,
                rate_limit_retries: 0,
            }],
            final_: FinalOutcome {
                ttfb_ms: None,
                served_rung: Some(1),
                served_from: ServedFrom::Attempt,
                total_cost_usd: 0.004,
                gate_cost_usd: 0.0,
                total_latency_ms: 7,
                escalations: 0,
                counterfactual_baseline_usd: 0.02,
                savings_usd: 0.016,
                cache_source: None,
                cache_similarity: None,
                budget_stop: None,
                breaker: None,
            },
            deferred: vec![],
            predicted_pass: None,
            decision_prior: None,
            probe: None,
            elastic: None,
            risk: None,
            rollout: None,
            shadow: None,
            route_ix: None,
            experiment: None,
            upstream_provider: String::new(),
            key_id: None,
            ungated_reason: None,
            skipped_rungs: Vec::new(),
            session_pin: None,
            replica: None,
            stream_window: None,
            client_gone: false,
            cost_estimated: false,
            price_sources: Default::default(),
            audit: None,
        };

        let rows = export_training_jsonl(&[mk(Some(0.25), true), mk(None, false)]);
        let lines: Vec<&str> = rows.lines().collect();
        assert_eq!(lines.len(), 2);

        let a: serde_json::Value = serde_json::from_str(lines[0]).expect("row is json");
        // The whole point: the propensity survives into the training row. Without it a learner
        // inherits the logging policy's bias with no way to correct for it.
        assert_eq!(a["propensity"], 0.25);
        assert_eq!(a["explore"], true);
        assert_eq!(a["start_rung"], 1);
        assert_eq!(a["served_rung"], 1);
        assert_eq!(a["served_passed"], true);
        assert_eq!(a["policy_id"], "bandit@v1+eps");

        // A deterministic decision must be marked un-corrected, NOT silently defaulted to 1.0 —
        // that would look like a uniformly-sampled row and quietly bias any estimate built on it.
        let b: serde_json::Value = serde_json::from_str(lines[1]).expect("row is json");
        assert!(b["propensity"].is_null(), "got {}", b["propensity"]);
    }

    #[test]
    fn explain_trace_summarizes_served_and_escalation() {
        use firstpass_core::{
            Attempt, Features, FinalOutcome, GENESIS_HASH, GateResult, PolicyRef, RequestInfo,
            ServedFrom, TaskKind, Verdict,
        };
        let t = Trace {
            trace_id: uuid::Uuid::now_v7(),
            prev_hash: GENESIS_HASH.to_owned(),
            tenant_id: "default".to_owned(),
            session_id: "s".to_owned(),
            ts: jiff::Timestamp::UNIX_EPOCH,
            mode: Mode::Enforce,
            policy: PolicyRef {
                id: "static-ladder@v0".to_owned(),
                explore: false,
                propensity: None,
                mode_profile: None,
            },
            request: RequestInfo {
                api: "anthropic.messages".to_owned(),
                prompt_hash: "x".to_owned(),
                features: Features::new(TaskKind::Other),
                cache_key: None,
            },
            attempts: vec![
                Attempt {
                    gate_ms: None,
                    losses: Vec::new(),
                    reported_model: None,
                    rung: 0,
                    model: "anthropic/claude-haiku-4-5".to_owned(),
                    provider: "anthropic".to_owned(),
                    in_tokens: 1,
                    cache_write_tokens: 0,
                    cache_write_1h_tokens: 0,
                    stop_reason: None,
                    cache_read_tokens: 0,
                    out_tokens: 1,
                    cost_usd: 0.001,
                    latency_ms: 5,
                    gates: vec![GateResult::deterministic("non-empty", Verdict::Fail, 0)],
                    verdict: Verdict::Fail,
                    truncated: false,
                    rate_limit_retries: 0,
                },
                Attempt {
                    gate_ms: None,
                    losses: Vec::new(),
                    reported_model: None,
                    rung: 1,
                    model: "anthropic/claude-sonnet-5".to_owned(),
                    provider: "anthropic".to_owned(),
                    in_tokens: 1,
                    cache_write_tokens: 0,
                    cache_write_1h_tokens: 0,
                    stop_reason: None,
                    cache_read_tokens: 0,
                    out_tokens: 1,
                    cost_usd: 0.01,
                    latency_ms: 9,
                    gates: vec![GateResult::deterministic("non-empty", Verdict::Pass, 0)],
                    verdict: Verdict::Pass,
                    truncated: false,
                    rate_limit_retries: 0,
                },
            ],
            deferred: Vec::new(),
            final_: FinalOutcome {
                ttfb_ms: None,
                served_rung: Some(1),
                served_from: ServedFrom::Attempt,
                total_cost_usd: 0.011,
                gate_cost_usd: 0.0,
                total_latency_ms: 14,
                escalations: 1,
                counterfactual_baseline_usd: 0.02,
                savings_usd: 0.009,
                cache_source: None,
                cache_similarity: None,
                budget_stop: None,
                breaker: None,
            },
            probe: None,
            rollout: None,
            shadow: None,
            route_ix: None,
            predicted_pass: None,
            decision_prior: None,
            elastic: None,
            risk: None,
            experiment: None,
            upstream_provider: String::new(),
            key_id: None,
            ungated_reason: None,
            skipped_rungs: Vec::new(),
            session_pin: None,
            replica: None,
            stream_window: None,
            client_gone: false,
            cost_estimated: false,
            price_sources: Default::default(),
            audit: None,
        };
        let ex = explain_trace(&t);
        assert_eq!(
            ex.served_model.as_deref(),
            Some("anthropic/claude-sonnet-5")
        );
        assert_eq!(ex.escalations, 1);
        assert_eq!(ex.attempts.len(), 2);
        assert_eq!(ex.attempts[0].verdict, "fail");
        assert_eq!(
            ex.attempts[1].gates[0],
            ("non-empty".to_owned(), "pass".to_owned())
        );
        assert!(ex.summary.contains("served anthropic/claude-sonnet-5"));
    }

    #[test]
    fn evaluate_predictor_empty_and_signal() {
        // empty store => n=0, no crash
        let e = evaluate_predictor(&[], 0.05, 1e-4);
        assert_eq!(e.n, 0);
        assert!(e.auc.is_none());
    }

    /// Each channel must be recognised from a realistic install path. Getting this wrong is not
    /// cosmetic: it would print an upgrade command that silently does nothing.
    #[test]
    fn detect_channel_reads_real_install_paths() {
        use std::path::Path;
        let cases = [
            ("/Users/u/.cargo/bin/firstpass", Channel::Cargo),
            (
                "/opt/homebrew/Cellar/firstpass-proxy/0.2.2/bin/firstpass",
                Channel::Homebrew,
            ),
            (
                "/home/linuxbrew/.linuxbrew/bin/firstpass",
                Channel::Homebrew,
            ),
            (
                "/Users/u/.venv/lib/python3.12/site-packages/firstpass/firstpass",
                Channel::Python,
            ),
            // Both observed on a real machine rather than invented: uvx runs from an ephemeral
            // env under archive-v0, and `uv tool install` lands under the uv tools dir.
            (
                "/Users/u/.cache/uv/archive-v0/DQ4usH_XuqNyywgHKB8qB/bin/firstpass",
                Channel::Python,
            ),
            (
                "/Users/u/.local/share/uv/tools/firstpass/bin/firstpass",
                Channel::Python,
            ),
            (
                "/usr/local/lib/node_modules/@dshakesnotbot/firstpass-proxy/bin/firstpass",
                Channel::Npm,
            ),
            (r"C:\Users\u\.cargo\bin\firstpass.exe", Channel::Cargo),
        ];
        for (path, want) in cases {
            assert_eq!(
                detect_channel(Path::new(path), false, false),
                want,
                "misread {path}"
            );
        }
        // The installer channel is identified by its updater, not by its path.
        assert_eq!(
            detect_channel(Path::new("/Users/u/.local/bin/firstpass"), true, false),
            Channel::Dist
        );
        assert_eq!(
            detect_channel(Path::new("/Users/u/.local/bin/firstpass"), false, false),
            Channel::Unknown
        );
        // A container wins outright — nothing on the host owns that file.
        assert_eq!(
            detect_channel(Path::new("/usr/local/bin/firstpass"), true, true),
            Channel::Docker
        );
    }

    /// A package manager owning the file must beat the updater probe: a brew or wheel install can
    /// carry the updater too, and self-updating underneath the manager desynchronises its metadata.
    #[test]
    fn package_manager_paths_win_over_the_self_updater() {
        use std::path::Path;
        for (path, want) in [
            (
                "/opt/homebrew/Cellar/firstpass-proxy/0.2.2/bin/firstpass",
                Channel::Homebrew,
            ),
            ("/Users/u/.venv/bin/firstpass", Channel::Python),
            ("/Users/u/.cargo/bin/firstpass", Channel::Cargo),
        ] {
            assert_eq!(detect_channel(Path::new(path), true, false), want, "{path}");
        }
    }

    /// Only the channel we own may be upgraded in place; the rest must be advice, and the
    /// unknown case must still leave the user with something runnable.
    #[test]
    fn upgrade_report_runs_only_our_own_channel() {
        assert!(upgrade_report(Channel::Dist, "0.2.2").contains("upgrading in place"));
        for c in [
            Channel::Homebrew,
            Channel::Python,
            Channel::Npm,
            Channel::Docker,
            Channel::Cargo,
        ] {
            let r = upgrade_report(c, "0.2.2");
            assert!(
                !r.contains("upgrading in place"),
                "{c:?} must not self-update"
            );
            assert!(
                r.contains("owned by its package manager"),
                "{c:?} must explain why"
            );
            assert!(
                r.contains(c.upgrade_command().expect("has a command")),
                "{c:?} must print its exact command"
            );
        }
        let unknown = upgrade_report(Channel::Unknown, "0.2.2");
        assert!(unknown.contains("brew upgrade") && unknown.contains("docker pull"));
        assert!(
            unknown.contains("0.2.2"),
            "always states the running version"
        );
    }

    /// Regression: reported from a real machine. pipx installs into its own venv and puts a
    /// symlink on PATH, so the launch path is `~/.local/bin/firstpass` and carries no marker at
    /// all. Detection runs on the CANONICAL path; these are the two forms of that install.
    #[test]
    fn pipx_install_is_recognised_from_its_real_path() {
        use std::path::Path;
        let real = "/Users/u/.local/pipx/venvs/firstpass/bin/firstpass";
        assert_eq!(detect_channel(Path::new(real), false, false), Channel::Pipx);
        assert_eq!(
            Channel::Pipx.upgrade_command(),
            Some("pipx upgrade firstpass")
        );

        // The launch path alone is genuinely unidentifiable — which is why the caller must
        // canonicalize rather than this function pretending it can tell.
        assert_eq!(
            detect_channel(Path::new("/Users/u/.local/bin/firstpass"), false, false),
            Channel::Unknown
        );

        // A pipx venv also contains site-packages; pipx must win so the command is right.
        assert_eq!(
            detect_channel(
                Path::new(
                    "/Users/u/.local/pipx/venvs/firstpass/lib/python3.14/site-packages/x/firstpass"
                ),
                false,
                false
            ),
            Channel::Pipx
        );
    }

    // ---- doctor --json + fix_cmd (onboarding UX) -------------------------------------------

    fn plain_config() -> ProxyConfig {
        config_with(None, "/tmp/firstpass-test.db")
    }

    /// `doctor` with a missing API key must carry a `fix_cmd` and serialize to valid JSON.
    #[test]
    fn doctor_json_has_fix_cmd_on_missing_key() {
        let report = doctor(&plain_config(), |_| None);
        // The anthropic-key warn must carry a fix.
        let key_check = report
            .checks
            .iter()
            .find(|c| c.name == "anthropic-key")
            .expect("anthropic-key check present");
        assert_eq!(key_check.status, CheckStatus::Warn);
        assert!(
            key_check.fix_cmd.is_some(),
            "warn check must carry a fix command"
        );
        // The fix must name the env var but never a value.
        let fix = key_check.fix_cmd.as_deref().unwrap();
        assert!(
            fix.contains("ANTHROPIC_API_KEY"),
            "fix names the env var: {fix}"
        );
        // JSON round-trip: the shape must include healthy + checks[].
        let json_str = serde_json::to_string(&report).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(val["healthy"], true, "healthy field present");
        let checks = val["checks"].as_array().unwrap();
        assert!(!checks.is_empty(), "checks array non-empty");
        // fix_cmd appears only on non-ok checks.
        for c in checks {
            if c["status"] == "ok" {
                assert!(
                    c.get("fix_cmd").is_none(),
                    "ok check must not carry fix_cmd"
                );
            }
        }
    }

    /// A missing provider key must produce a Fail check with a fix command naming the env var.
    /// Uses groq — an OpenAI-compatible built-in that is checked by `builtin_key_env`.
    /// (openai and anthropic are handled by separate dedicated checks, not via builtin_key_env.)
    #[test]
    fn doctor_provider_key_fail_carries_fix_cmd() {
        let toml = "[[route]]\nmatch = {}\nmode = \"enforce\"\n\
                    ladder = [\"groq/llama-3.3-70b-versatile\"]\n\
                    gates = [\"non-empty\"]\n\
                    [[price]]\nmodel = \"groq/llama-3.3-70b-versatile\"\n\
                    input_per_mtok = 0.59\noutput_per_mtok = 0.79\n";
        let db = std::env::temp_dir().join("firstpass-doctor-groq.db");
        let cfg = config_with(Some(toml), db.to_str().unwrap());
        // No keys in env.
        let report = doctor(&cfg, |_| None);
        let groq_check = report
            .checks
            .iter()
            .find(|c| c.name == "provider:groq")
            .expect("provider:groq check present");
        assert_eq!(groq_check.status, CheckStatus::Fail);
        let fix = groq_check
            .fix_cmd
            .as_deref()
            .expect("fail check carries fix_cmd");
        assert!(
            fix.contains("GROQ_API_KEY"),
            "fix names the right env var: {fix}"
        );
        // Key VALUE must not appear anywhere in fix or detail.
        assert!(
            !fix.contains("gsk_") && !fix.contains("secret"),
            "fix must not contain a key value"
        );
        let _ = std::fs::remove_file(&db);
    }

    /// `DoctorReport` serializes to `{"healthy":..., "checks":[...]}` stable shape.
    #[test]
    fn doctor_report_serializes_stable_shape() {
        let report = doctor(&plain_config(), |k| {
            (k == "ANTHROPIC_API_KEY").then(|| "sk-test".to_owned())
        });
        let val: serde_json::Value = serde_json::to_value(&report).unwrap();
        // Top-level keys.
        assert!(val.get("healthy").is_some());
        assert!(val.get("checks").is_some());
        // Every check has name, status, detail.
        for c in val["checks"].as_array().unwrap() {
            assert!(c.get("name").is_some());
            assert!(c.get("status").is_some());
            assert!(c.get("detail").is_some());
        }
        // Status values are lowercase strings.
        let statuses: Vec<&str> = val["checks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["status"].as_str().unwrap())
            .collect();
        for s in &statuses {
            assert!(
                ["ok", "warn", "fail"].contains(s),
                "unexpected status value: {s}"
            );
        }
    }

    /// `render()` shows the fix command indented under a failed check.
    #[test]
    fn doctor_render_shows_fix_cmd() {
        let toml = "[[route]]\nmatch = {}\nmode = \"enforce\"\n\
                    ladder = [\"groq/llama-3.3-70b-versatile\"]\n\
                    gates = [\"non-empty\"]\n\
                    [[price]]\nmodel = \"groq/llama-3.3-70b-versatile\"\n\
                    input_per_mtok = 0.59\noutput_per_mtok = 0.79\n";
        let db = std::env::temp_dir().join("firstpass-doctor-render-fix.db");
        let cfg = config_with(Some(toml), db.to_str().unwrap());
        let report = doctor(&cfg, |_| None);
        let rendered = report.render();
        // The fix line is indented with "     fix:".
        assert!(
            rendered.contains("     fix: export GROQ_API_KEY"),
            "fix shown in render: {rendered}"
        );
        let _ = std::fs::remove_file(&db);
    }
}

#[cfg(test)]
mod key_tests {
    use super::*;
    use crate::vk::{Verification, VkError, VkStore};

    const NOW: &str = "2026-12-16T12:00:00Z";

    fn now() -> jiff::Timestamp {
        NOW.parse().unwrap()
    }

    /// The CLI against one database, as it is without a shared store.
    fn key_run(
        args: &[String],
        db: &str,
        now: jiff::Timestamp,
        legacy: &[String],
    ) -> Result<KeyOutput, KeyCliError> {
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(super::key_run(args, KeyHome::Local(db), now, legacy))
    }

    /// Several replicas and no shared store: one database is not where the keys are.
    #[test]
    fn several_replicas_need_the_shared_store_named() {
        let home = |url, n| KeyHome::new(url, n, "x.db");
        assert!(matches!(home(None, None), Ok(KeyHome::Local("x.db"))));
        assert!(matches!(home(Some(" "), Some("1")), Ok(KeyHome::Local(_))));
        assert!(matches!(
            home(None, Some("2")),
            Err(KeyCliError::Refused(_))
        ));
        let shared = home(Some("redis://r"), Some("2"));
        assert!(matches!(
            shared,
            Ok(KeyHome::Shared {
                url: "redis://r",
                ..
            })
        ));
    }

    fn db() -> String {
        std::env::temp_dir()
            .join(format!("firstpass-key-cli-{}.db", uuid::Uuid::now_v7()))
            .to_string_lossy()
            .into_owned()
    }

    fn run(db: &str, line: &str) -> Result<KeyOutput, KeyCliError> {
        let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        key_run(&args, db, now(), &[])
    }

    /// Create a team + key through the CLI; returns the plaintext from stdout.
    fn create(db: &str, extra: &str) -> String {
        run(db, "team-budget acme 100").unwrap();
        let out = run(db, &format!("create --tenant acme --daily-usd 5 {extra}")).unwrap();
        out.stdout.trim_end().to_owned()
    }

    /// Finding 6: with the legacy roster known, `team-budget` and `create` refuse a legacy
    /// tenant's name; other names work. The roster parser reads only the tenant ids.
    #[test]
    fn team_named_like_a_legacy_tenant_is_refused_by_the_cli() {
        let db = db();
        let legacy = tenant_ids_of(Some(r#"{"acme": "h1", "beta": "h2"}"#));
        assert_eq!(legacy.len(), 2);
        assert!(tenant_ids_of(Some("not json")).is_empty() && tenant_ids_of(None).is_empty());
        let go = |line: &str| {
            let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
            key_run(&args, &db, now(), &legacy)
        };
        for line in ["team-budget acme 100", "create --tenant beta --daily-usd 5"] {
            let e = go(line).unwrap_err();
            assert!(
                matches!(e, KeyCliError::Vk(crate::vk::VkError::TenantCollision(_))),
                "{line}: {e}"
            );
        }
        go("team-budget gamma 100").unwrap();
        go("create --tenant gamma --daily-usd 5").unwrap();
    }

    #[test]
    fn create_prints_the_key_once_and_it_verifies() {
        let db = db();
        let out = {
            run(&db, "team-budget acme 100").unwrap();
            run(&db, "create --tenant acme --daily-usd 5 --label ci --rps 3").unwrap()
        };
        let key = out.stdout.trim_end();
        assert_eq!(out.stdout.matches(key).count(), 1);
        assert!(key.starts_with("vk_") && key.contains('.'));
        let secret = key.split_once('.').unwrap().1;
        assert!(
            !out.stderr.contains(secret),
            "stderr must not repeat the secret"
        );
        let store = VkStore::open(&db).unwrap();
        assert!(matches!(
            store.verify(key, now()).unwrap(),
            Verification::Valid(_)
        ));
    }

    /// Neither `key list` (table or JSON) nor the DB row contains the secret or its hash.
    #[test]
    fn list_never_shows_secret_or_hash() {
        let db = db();
        let key = create(&db, "");
        let secret = key.split_once('.').unwrap().1.to_owned();
        let conn = rusqlite::Connection::open(&db).unwrap();
        let stored: String = conn
            .query_row("SELECT secret_hash FROM virtual_keys", [], |r| r.get(0))
            .unwrap();
        assert_ne!(stored, secret);
        for line in [
            "list",
            "list --json",
            "list --tenant acme",
            "list --tenant acme --json",
        ] {
            let out = run(&db, line).unwrap();
            let all = format!("{}{}", out.stdout, out.stderr);
            assert!(
                all.contains(key.split_once('.').unwrap().0),
                "{line}: lists the id"
            );
            assert!(!all.contains(&secret), "{line}: secret leaked");
            assert!(!all.contains(&stored), "{line}: hash leaked");
            assert!(!all.contains("secret_hash"), "{line}");
        }
        let raw: String = conn
            .query_row(
                "SELECT group_concat(key_id||tenant||secret_hash||ifnull(label,''), '|') FROM virtual_keys",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(!raw.contains(&secret));
    }

    #[test]
    fn list_json_reports_spend_status_and_filters() {
        let db = db();
        let key = create(&db, "--expires 30d");
        let id = key.split_once('.').unwrap().0.to_owned();
        run(&db, "team-budget other 9").unwrap();
        run(&db, "create --tenant other --daily-usd 1").unwrap();
        let conn = rusqlite::Connection::open(&db).unwrap();
        for (ts, cost) in [
            ("2026-12-16T01:00:00Z", 0.5),
            ("2026-12-15T23:00:00Z", 40.0),
        ] {
            conn.execute(
                "INSERT INTO traces (trace_id, ts, prev_hash, hash, tenant, session, body, key_id)
                 VALUES (?1, ?2, 'p', 'h', 'acme', 's', ?3, ?4)",
                rusqlite::params![
                    uuid::Uuid::now_v7().to_string(),
                    ts,
                    format!("{{\"final\":{{\"total_cost_usd\":{cost}}}}}"),
                    id
                ],
            )
            .unwrap();
        }
        let v: serde_json::Value =
            serde_json::from_str(&run(&db, "list --tenant acme --json").unwrap().stdout).unwrap();
        let rows = v.as_array().unwrap();
        assert_eq!(rows.len(), 1, "tenant filter");
        let r = &rows[0];
        assert_eq!(r["key_id"], id);
        assert_eq!(r["status"], "active");
        assert_eq!(r["daily_usd"], 5.0);
        assert!(
            (r["spent_today_usd"].as_f64().unwrap() - 0.5).abs() < 1e-9,
            "{r}"
        );
        assert_eq!(r["expires_at"], "2027-01-15T12:00:00Z");
        let all: serde_json::Value =
            serde_json::from_str(&run(&db, "list --json").unwrap().stdout).unwrap();
        assert_eq!(all.as_array().unwrap().len(), 2);
    }

    #[test]
    fn revoke_shows_in_list_and_invalidates_the_key() {
        let db = db();
        let key = create(&db, "");
        let id = key.split_once('.').unwrap().0;
        assert!(
            run(&db, &format!("revoke {id}"))
                .unwrap()
                .stdout
                .contains("revoked")
        );
        assert!(run(&db, "list").unwrap().stdout.contains("revoked"));
        assert_eq!(
            VkStore::open(&db).unwrap().verify(&key, now()).unwrap(),
            Verification::Invalid
        );
        assert!(
            run(&db, &format!("revoke {id}"))
                .unwrap()
                .stdout
                .contains("already")
        );
        assert!(matches!(
            run(&db, "revoke vk_0000000000000000"),
            Err(KeyCliError::NotFound(_))
        ));
        assert!(matches!(
            run(&db, "revoke nonsense"),
            Err(KeyCliError::Vk(VkError::InvalidKeyId(_)))
        ));
    }

    #[test]
    fn create_rejects_bad_budgets_and_unbudgeted_teams() {
        let db = db();
        assert!(matches!(
            run(&db, "create --tenant ghost --daily-usd 5"),
            Err(KeyCliError::Vk(VkError::NoTeamBudget(_)))
        ));
        run(&db, "team-budget acme 100").unwrap();
        for bad in ["0", "-1", "NaN", "inf", "-inf"] {
            let r = run(&db, &format!("create --tenant acme --daily-usd {bad}"));
            assert!(
                matches!(r, Err(KeyCliError::Vk(VkError::InvalidBudget))),
                "{bad}: {r:?}"
            );
            let r = run(&db, &format!("team-budget acme {bad}"));
            assert!(
                matches!(r, Err(KeyCliError::Vk(VkError::InvalidBudget))),
                "{bad}: {r:?}"
            );
        }
        assert_eq!(run(&db, "list").unwrap().stdout, "no virtual keys\n");
    }

    #[test]
    fn usage_errors_are_usage_errors() {
        let db = db();
        for line in [
            "",
            "frobnicate",
            "create --tenant a",
            "create --tenant a --daily-usd",
            "create --tenant a --daily-usd 1 --bogus 2",
            "create --tenant a --daily-usd x",
            "create --tenant a --daily-usd 1 --expires 0d",
            "create --tenant a --daily-usd 1 --expires 5m",
            "create --tenant a --daily-usd 1 --expires d",
            "create --tenant a --daily-usd 1 --expires 99999999999999999d",
            "team-budget onlyone",
            "revoke",
            "list extra",
        ] {
            assert!(
                matches!(run(&db, line), Err(KeyCliError::Usage(_))),
                "{line:?}"
            );
        }
    }

    #[test]
    fn models_expiry_and_limits_are_stored() {
        let db = db();
        run(&db, "team-budget acme 100").unwrap();
        run(
            &db,
            "create --tenant acme --daily-usd 2 --max-inflight 3 --models anthropic/claude-haiku-4-5,openai/* --expires 12h",
        )
        .unwrap();
        let r = &VkStore::open(&db).unwrap().list(None).unwrap()[0];
        assert_eq!(r.allowed_models, ["anthropic/claude-haiku-4-5", "openai/*"]);
        assert_eq!(r.max_inflight, 3);
        assert_eq!(r.rps, None);
        assert_eq!(r.expires_at.as_deref(), Some("2026-12-17T00:00:00Z"));
    }

    /// T15 (CLI half): nothing the create path logs contains the secret.
    #[test]
    fn create_logs_never_contain_the_secret() {
        use std::sync::{Arc, Mutex};
        #[derive(Clone, Default)]
        struct Buf(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Buf {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Buf {
            type Writer = Buf;
            fn make_writer(&'a self) -> Buf {
                self.clone()
            }
        }
        let buf = Buf::default();
        let sub = tracing_subscriber::fmt()
            .with_writer(buf.clone())
            .with_max_level(tracing::Level::TRACE)
            .finish();
        let db = db();
        let key = tracing::subscriber::with_default(sub, || create(&db, "--label x"));
        let secret = key.split_once('.').unwrap().1;
        let logged = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert!(!logged.contains(secret), "secret in logs: {logged}");
    }
}

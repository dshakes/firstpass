//! Proxy configuration, loaded from the environment (SPEC §7.4: agent-first, zero-config
//! by default — every knob has a sane local default and can be overridden by env var).

use std::env;
use std::num::NonZeroU32;
use std::time::Duration;

use firstpass_core::{Config as RoutingConfig, Mode, PriceTable, ReplicaRef, RoutingMode};

/// The built-in prompt salt used when `FIRSTPASS_PROMPT_SALT` is unset. Fine for local
/// development; an operator should set their own before handling real traffic, since a
/// shared default salt makes `prompt_hash` comparable/guessable across installs.
const DEFAULT_PROMPT_SALT: &str = "firstpass-dev-salt";

/// Controls what happens to audit traces when the background writer channel is full.
///
/// - [`BestEffort`](ReceiptsMode::BestEffort) — `try_send` drops the trace and increments
///   `firstpass_traces_dropped_total`; bounded memory, zero added latency. The hash chain over
///   persisted traces stays valid; a dropped trace is simply absent.
/// - [`Durable`](ReceiptsMode::Durable) — on `TrySendError::Full` the trace is serialised as a
///   JSON line and appended (with `sync_data`) to `<db_path>.spill.jsonl`. The background writer
///   drains the spill file at startup and whenever the channel empties, inserting spilled traces
///   BEFORE new channel arrivals so the hash chain remains append-only and valid.
///   The blocking fs append on the hot path is the DELIBERATE tradeoff of durable mode —
///   it only fires under sustained backpressure; switch to `best_effort` if disk latency
///   under load is unacceptable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReceiptsMode {
    /// Drop traces when the writer channel is full (default — bounded memory, zero latency impact).
    #[default]
    BestEffort,
    /// Spill traces to disk when the writer channel is full; drain and recover on the next boot
    /// or whenever the channel empties.
    Durable,
}

/// Runtime configuration for the proxy.
#[derive(Debug, Clone)]
pub struct ProxyConfig {
    /// Address to bind the HTTP server to, e.g. `127.0.0.1:8080`.
    pub bind: String,
    /// Base URL of the upstream Anthropic-compatible API.
    pub upstream_anthropic: String,
    /// Base URL of the upstream OpenAI-compatible API.
    pub upstream_openai: String,
    /// Base URL of the upstream Gemini API (overridable via `FIRSTPASS_UPSTREAM_GEMINI`).
    /// Default: `https://generativelanguage.googleapis.com`.
    pub upstream_gemini: String,
    /// Path to the SQLite trace database.
    pub db_path: String,
    /// Tenant identifier stamped on every trace when `require_auth` is off (single-operator
    /// default). When `require_auth` is on, the per-request tenant comes from the verified API
    /// key instead, and this is only the fallback for operator-scoped tooling.
    pub tenant_id: String,
    /// Multi-tenant auth gate (ADR 0004 §D1). Default `false` — single-operator behavior is
    /// byte-identical: no auth checks, tenant is the static [`Self::tenant_id`]. Set via
    /// `FIRSTPASS_REQUIRE_AUTH`. **Experimental / pre-external-review (ADR 0004 §D7).**
    pub require_auth: bool,
    /// Per-tenant Argon2id API-key hashes (ADR 0004 §D1). Empty unless configured via
    /// `FIRSTPASS_TENANT_KEYS` (path to a JSON `{ tenant_id: hash }`) or `FIRSTPASS_TENANT_KEYS_JSON`
    /// (inline JSON). Only consulted when `require_auth` is on.
    ///
    /// The stored `hash` is the Argon2id hash of a tenant's **secret** (make one with
    /// `TenantKeys::hash_key`). A tenant then authenticates with the key `<tenant_id>.<secret>` —
    /// the tenant id names which hash to verify, so a request does exactly one Argon2 check. Tenant
    /// ids must not contain a `.` (the first `.` splits id from secret).
    pub tenant_keys: crate::tenant_auth::TenantKeys,
    /// Salt mixed into the prompt hash so raw prompt text never touches storage.
    pub prompt_salt: String,
    /// Default mode when no routing config matches (`observe` unless overridden).
    pub mode: Mode,
    /// Optional declarative routing config (§8.4). When present, its routes decide the mode,
    /// ladder, and gates per request; enforce routes activate the escalation engine.
    pub routing: Option<RoutingConfig>,
    /// Model pricing table used to cost each attempt.
    pub prices: PriceTable,
    /// Max in-flight requests before new ones queue behind the concurrency limiter
    /// (`FIRSTPASS_MAX_CONCURRENCY`, default 512). A load-shed valve, not a timeout — it never
    /// severs an in-flight SSE stream.
    pub max_concurrency: usize,
    /// How long a vendor call goes on after its client has hung up, so that what it cost is known
    /// (`FIRSTPASS_DISCONNECT_GRACE_SECS`, default 30, at most 600). It holds a concurrency slot
    /// until then.
    pub disconnect_grace: Duration,
    /// How long a client may take to send a request's whole body (`FIRSTPASS_BODY_TIMEOUT_SECS`,
    /// default 60, 1 to 600). It holds a concurrency slot meanwhile; after that it gets a 408.
    pub body_timeout: Duration,
    /// Per-tenant request rate limit, requests/sec (ADR 0004 §D6). `None` (the default) means
    /// unlimited — single-operator and existing deployments are unaffected. Set via
    /// `FIRSTPASS_TENANT_RATE_PER_SEC`; only enforced when configured.
    pub tenant_rate_per_sec: Option<NonZeroU32>,
    /// Whether to guarantee audit-trace durability under backpressure (`FIRSTPASS_RECEIPTS`).
    /// Default [`ReceiptsMode::BestEffort`] is byte-identical to the previous behavior.
    pub receipts_mode: ReceiptsMode,
    /// Global default routing-mode preset (`FIRSTPASS_MODE_PROFILE`). Overridden by per-route
    /// `routing_mode` and the per-request `x-firstpass-mode` header. Default `Balanced` is
    /// byte-identical to existing behaviour (no knob changes at all).
    pub default_routing_mode: RoutingMode,
    /// Virtual-key mode (`FIRSTPASS_VIRTUAL_KEYS`, ADR 0017). Default `false`. When set,
    /// [`crate::run::serve`] validates the startup rules ([`crate::vk::validate_config`]) and the
    /// model-call routes accept only virtual keys. **Experimental.**
    pub virtual_keys: bool,
    /// The operator's own provider credentials, read once from the environment (ADR 0017 D2).
    /// Read only in virtual-key mode, where the auth middleware injects them; `Debug` redacts them.
    pub operator_keys: OperatorKeys,
    /// SHA-256 of the routing config text `routing` was parsed from; `None` without one.
    pub config_hash: Option<String>,
    /// Whether `GET /metrics` requires a valid tenant API key (default `false` = open).
    ///
    /// Set `FIRSTPASS_REQUIRE_METRICS_AUTH=true` to restrict Prometheus scraping to tenants or
    /// operators that can supply a key. See the threat model for the tradeoff: opening `/metrics`
    /// to unauthenticated scrapers leaks route-shape and cost metadata but no prompt content.
    pub require_metrics_auth: bool,
    /// Whether `GET /panel` requires a valid tenant API key (default `false` = open).
    ///
    /// The panel page fetches `/v1/receipts` (behind auth) itself; serving the HTML unauthenticated
    /// leaks no receipt data. Set `FIRSTPASS_REQUIRE_PANEL_AUTH=true` if you do not want the UI
    /// reachable without credentials (e.g. behind a corp proxy where the HTML URL itself is sensitive).
    pub require_panel_auth: bool,
    /// Which replica this process is, and of how many (`FIRSTPASS_REPLICA_ID` and
    /// `FIRSTPASS_REPLICAS`, ADR 0022). `None` with both unset. Stamped on every receipt.
    pub replica: Option<ReplicaRef>,
    /// The Redis that virtual keys and the MCP gateway share between replicas
    /// (`FIRSTPASS_REDIS_URL`, ADR 0025). `None`: both are per process, which needs one replica.
    pub redis_url: Option<RedisUrl>,
}

/// A Redis URL, which may hold a password. `Debug` never prints it.
#[derive(Clone, PartialEq, Eq)]
pub struct RedisUrl(String);

impl RedisUrl {
    /// The URL itself, for connecting.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for RedisUrl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<set>")
    }
}

/// The operator's provider API keys, as read from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and
/// `GEMINI_API_KEY`. An unset or empty variable is `None`. `Debug` never prints a value.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct OperatorKeys {
    /// `ANTHROPIC_API_KEY`.
    pub anthropic: Option<String>,
    /// `OPENAI_API_KEY`.
    pub openai: Option<String>,
    /// `GEMINI_API_KEY`.
    pub gemini: Option<String>,
}

impl std::fmt::Debug for OperatorKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let p = |k: &Option<String>| if k.is_some() { "<set>" } else { "<unset>" };
        f.debug_struct("OperatorKeys")
            .field("anthropic", &p(&self.anthropic))
            .field("openai", &p(&self.openai))
            .field("gemini", &p(&self.gemini))
            .finish()
    }
}

/// Default for [`ProxyConfig::max_concurrency`] when `FIRSTPASS_MAX_CONCURRENCY` is unset.
const DEFAULT_MAX_CONCURRENCY: usize = 512;
/// Default for [`ProxyConfig::disconnect_grace`].
const DEFAULT_DISCONNECT_GRACE: Duration = Duration::from_secs(30);
/// Default for [`ProxyConfig::body_timeout`].
const DEFAULT_BODY_TIMEOUT: Duration = Duration::from_secs(60);

/// Errors that prevent the proxy from starting.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// `FIRSTPASS_MODE` named an unknown mode (valid: `observe`, `enforce`).
    #[error(
        "FIRSTPASS_MODE={0:?} is not a known mode; set `observe` or `enforce`, or leave it unset"
    )]
    UnsupportedMode(String),

    /// `FIRSTPASS_RECEIPTS` named an unknown mode (valid: `best_effort`, `durable`).
    #[error("FIRSTPASS_RECEIPTS={0:?} is not valid; set `best_effort` (default) or `durable`")]
    UnsupportedReceiptsMode(String),

    /// `FIRSTPASS_MODE_PROFILE` named an unknown routing mode.
    #[error(
        "FIRSTPASS_MODE_PROFILE={0:?} is not a known routing mode; \
         valid: observe|cost|balanced|quality|latency|max"
    )]
    UnsupportedModeProfile(String),

    /// The routing config file could not be read or parsed.
    #[error("routing config error: {0}")]
    Config(String),

    /// The multi-tenant auth config (`FIRSTPASS_TENANT_KEYS`) is invalid (ADR 0004 §D1). The
    /// message never echoes hash material — only the structural problem.
    #[error("tenant auth config error: {0}")]
    Auth(#[from] crate::tenant_auth::AuthConfigError),

    /// `FIRSTPASS_VIRTUAL_KEYS` is set but a startup rule of ADR 0017 is violated (auth off,
    /// receipts not durable, a `[[provider]]` without `api_key_env`, a rung with no credential, a
    /// `vk_` tenant id). Refusing to start is deliberate: serving would be a silent fail-open.
    #[error("virtual keys: {0}")]
    VirtualKeys(String),

    /// The replica settings are incomplete, malformed, or ask for something more than one replica
    /// cannot do correctly (ADR 0022).
    #[error("replicas: {0}")]
    Replica(String),
}

impl ProxyConfig {
    /// Load configuration from environment variables, falling back to local defaults.
    ///
    /// # Errors
    /// [`ConfigError::UnsupportedMode`] for an unknown `FIRSTPASS_MODE`; [`ConfigError::Config`]
    /// if the `FIRSTPASS_CONFIG` routing file cannot be read or parsed.
    pub fn from_env() -> Result<Self, ConfigError> {
        // Read the routing config file (if any) here, then hand its *content* to the pure
        // `from_lookup` seam via the synthetic `FIRSTPASS_CONFIG_TOML` key — keeping file I/O
        // out of the unit-testable path.
        let routing_toml = match env::var("FIRSTPASS_CONFIG").ok() {
            Some(path) => Some(
                std::fs::read_to_string(&path)
                    .map_err(|e| ConfigError::Config(format!("reading {path}: {e}")))?,
            ),
            None => None,
        };
        // Read the tenant-keys file (if any) here and hand its *content* to `from_lookup` via the
        // synthetic `FIRSTPASS_TENANT_KEYS_JSON` key, keeping file I/O out of the testable path.
        // An inline `FIRSTPASS_TENANT_KEYS_JSON` in the real env takes precedence if both are set.
        let tenant_keys_json = match env::var("FIRSTPASS_TENANT_KEYS").ok() {
            Some(path) => Some(
                std::fs::read_to_string(&path)
                    .map_err(|e| ConfigError::Config(format!("reading {path}: {e}")))?,
            ),
            None => None,
        };
        Self::from_lookup(|key| match key {
            "FIRSTPASS_CONFIG_TOML" => routing_toml.clone(),
            "FIRSTPASS_TENANT_KEYS_JSON" => env::var(key).ok().or_else(|| tenant_keys_json.clone()),
            other => env::var(other).ok().or_else(|| vendor_host(other)),
        })
    }

    /// Load configuration from an arbitrary key lookup — the seam `from_env` uses, exposed
    /// so tests can exercise defaulting/validation without touching real process env vars.
    /// The routing config is supplied inline via the `FIRSTPASS_CONFIG_TOML` key.
    ///
    /// An upstream the lookup leaves out is unroutable ([`UNROUTABLE`]), not a vendor's real host:
    /// only [`Self::from_env`] supplies those. A test that forgets a mock fails instead of calling
    /// a provider.
    ///
    /// # Errors
    /// [`ConfigError::UnsupportedMode`] for an unknown `FIRSTPASS_MODE`; [`ConfigError::Config`]
    /// if the inline routing TOML fails to parse.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, ConfigError> {
        let bind = lookup("FIRSTPASS_BIND").unwrap_or_else(|| "127.0.0.1:8080".to_owned());
        let upstream_anthropic =
            lookup("FIRSTPASS_UPSTREAM_ANTHROPIC").unwrap_or_else(|| UNROUTABLE.to_owned());
        let upstream_openai =
            lookup("FIRSTPASS_UPSTREAM_OPENAI").unwrap_or_else(|| UNROUTABLE.to_owned());
        let upstream_gemini =
            lookup("FIRSTPASS_UPSTREAM_GEMINI").unwrap_or_else(|| UNROUTABLE.to_owned());
        let db_path = lookup("FIRSTPASS_DB").unwrap_or_else(|| "firstpass.db".to_owned());
        let tenant_id = lookup("FIRSTPASS_TENANT").unwrap_or_else(|| "default".to_owned());
        // Blank is unset: an empty Secret key must not leave hashes with no secret in them.
        let salt = lookup("FIRSTPASS_PROMPT_SALT").filter(|s| !s.trim().is_empty());
        let prompt_salt = salt.unwrap_or_else(|| {
            tracing::warn!(
                "FIRSTPASS_PROMPT_SALT is unset or blank — using the built-in dev default; \
                 set a real secret before handling production traffic"
            );
            DEFAULT_PROMPT_SALT.to_owned()
        });
        let mode_str = lookup("FIRSTPASS_MODE").unwrap_or_else(|| "observe".to_owned());
        let mode = match mode_str.as_str() {
            "observe" => Mode::Observe,
            "enforce" => Mode::Enforce,
            other => return Err(ConfigError::UnsupportedMode(other.to_owned())),
        };
        let replica = replica_from(lookup("FIRSTPASS_REPLICA_ID"), lookup("FIRSTPASS_REPLICAS"))?;
        let (routing, config_hash) = match lookup("FIRSTPASS_CONFIG_TOML") {
            Some(toml) => (
                Some(parse_routing(&toml, replica.as_ref())?),
                Some(hash_of(&toml)),
            ),
            None => (None, None),
        };
        let max_concurrency = match lookup("FIRSTPASS_MAX_CONCURRENCY") {
            Some(s) => s.parse().map_err(|e| {
                ConfigError::Config(format!("FIRSTPASS_MAX_CONCURRENCY={s:?}: {e}"))
            })?,
            None => DEFAULT_MAX_CONCURRENCY,
        };
        let seconds = |name: &str, least: u64, default: Duration| match lookup(name) {
            Some(s) => match s.trim().parse::<u64>() {
                Ok(secs) if (least..=600).contains(&secs) => Ok(Duration::from_secs(secs)),
                _ => Err(ConfigError::Config(format!(
                    "{name}={s:?}: a whole number of seconds from {least} to 600"
                ))),
            },
            None => Ok(default),
        };
        let disconnect_grace = seconds(
            "FIRSTPASS_DISCONNECT_GRACE_SECS",
            0,
            DEFAULT_DISCONNECT_GRACE,
        )?;
        let body_timeout = seconds("FIRSTPASS_BODY_TIMEOUT_SECS", 1, DEFAULT_BODY_TIMEOUT)?;

        // Multi-tenant auth (ADR 0004 §D1) — default OFF. Anything other than an explicit truthy
        // value leaves single-operator behavior byte-identical.
        let require_auth = lookup("FIRSTPASS_REQUIRE_AUTH")
            .map(|s| {
                matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false);
        let tenant_keys = match lookup("FIRSTPASS_TENANT_KEYS_JSON") {
            Some(json) => crate::tenant_auth::TenantKeys::from_json(&json)?,
            None => crate::tenant_auth::TenantKeys::default(),
        };
        if require_auth && tenant_keys.is_empty() {
            tracing::warn!(
                "FIRSTPASS_REQUIRE_AUTH is on but no tenant keys are configured — every request \
                 will be rejected with 401 until FIRSTPASS_TENANT_KEYS is set"
            );
        }

        // Per-tenant rate limiting (ADR 0004 §D6) — default OFF (unlimited).
        let tenant_rate_per_sec = match lookup("FIRSTPASS_TENANT_RATE_PER_SEC") {
            Some(s) => Some(s.trim().parse::<NonZeroU32>().map_err(|e| {
                ConfigError::Config(format!("FIRSTPASS_TENANT_RATE_PER_SEC={s:?}: {e}"))
            })?),
            None => None,
        };

        // Receipts durability mode — default BestEffort (byte-identical to pre-Phase-3 behavior).
        let receipts_mode = match lookup("FIRSTPASS_RECEIPTS").as_deref() {
            None | Some("best_effort") => ReceiptsMode::BestEffort,
            Some("durable") => ReceiptsMode::Durable,
            Some(other) => {
                return Err(ConfigError::UnsupportedReceiptsMode(other.to_owned()));
            }
        };

        // Global routing-mode profile — default Balanced (byte-identical to existing behaviour).
        let default_routing_mode = match lookup("FIRSTPASS_MODE_PROFILE").as_deref() {
            None | Some("balanced") => RoutingMode::Balanced,
            Some("observe") => RoutingMode::Observe,
            Some("cost") => RoutingMode::Cost,
            Some("quality") => RoutingMode::Quality,
            Some("latency") => RoutingMode::Latency,
            Some("max") => RoutingMode::Max,
            Some(other) => {
                return Err(ConfigError::UnsupportedModeProfile(other.to_owned()));
            }
        };

        // Virtual keys (ADR 0017) -- default OFF; same truthy set as FIRSTPASS_REQUIRE_AUTH.
        let virtual_keys = lookup("FIRSTPASS_VIRTUAL_KEYS").is_some_and(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });
        let is_truthy = |k: &str| {
            lookup(k).is_some_and(|s| {
                matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
        };
        let require_metrics_auth = is_truthy("FIRSTPASS_REQUIRE_METRICS_AUTH");
        let require_panel_auth = is_truthy("FIRSTPASS_REQUIRE_PANEL_AUTH");
        let operator_key = |name: &str| lookup(name).filter(|v| !v.trim().is_empty());
        let operator_keys = OperatorKeys {
            anthropic: operator_key("ANTHROPIC_API_KEY"),
            openai: operator_key("OPENAI_API_KEY"),
            gemini: operator_key("GEMINI_API_KEY"),
        };

        let redis_url = lookup("FIRSTPASS_REDIS_URL")
            .map(|u| u.trim().to_owned())
            .filter(|u| !u.is_empty())
            .map(RedisUrl);
        let mcp_gateway = lookup("FIRSTPASS_MCP_GATEWAY").as_deref() == Some("1");
        if redis_url.is_some() && (virtual_keys || mcp_gateway) && !cfg!(feature = "redis-cache") {
            return Err(ConfigError::Replica(crate::shared::NO_FEATURE.to_owned()));
        }
        if shares(replica.as_ref()).is_some() {
            let refuse = |why: &str| Err(ConfigError::Replica(why.to_owned()));
            if virtual_keys && redis_url.is_none() {
                return refuse(
                    "FIRSTPASS_VIRTUAL_KEYS with more than one replica needs FIRSTPASS_REDIS_URL: \
                     without a shared store a key revoked on one replica keeps working on the \
                     others, and each enforces the whole of every budget",
                );
            }
            if mcp_gateway && redis_url.is_none() {
                return refuse(
                    "FIRSTPASS_MCP_GATEWAY with more than one replica needs FIRSTPASS_REDIS_URL: \
                     without a shared store MCP sessions and tool pins are kept in one process",
                );
            }
            if prompt_salt == DEFAULT_PROMPT_SALT {
                return refuse(
                    "set FIRSTPASS_PROMPT_SALT to one secret value, the same on every replica: it \
                     decides which sessions a rollout, challenger or audit slice picks",
                );
            }
        }

        Ok(Self {
            bind,
            upstream_anthropic,
            upstream_openai,
            upstream_gemini,
            db_path,
            tenant_id,
            require_auth,
            tenant_keys,
            prompt_salt,
            mode,
            prices: price_table(routing.as_ref()),
            routing,
            max_concurrency,
            disconnect_grace,
            body_timeout,
            tenant_rate_per_sec,
            receipts_mode,
            default_routing_mode,
            virtual_keys,
            operator_keys,
            config_hash,
            require_metrics_auth,
            require_panel_auth,
            replica,
            redis_url,
        })
    }

    /// This configuration with its routing document replaced (config reload). Every
    /// environment-derived setting is kept; the document is validated exactly as at startup.
    ///
    /// # Errors
    /// [`ConfigError::Config`] if `toml` fails to parse or validate.
    pub fn with_routing_toml(&self, toml: &str) -> Result<Self, ConfigError> {
        let routing = Some(parse_routing(toml, self.replica.as_ref())?);
        Ok(Self {
            prices: price_table(routing.as_ref()),
            routing,
            config_hash: Some(hash_of(toml)),
            ..self.clone()
        })
    }

    /// How many replicas the configured caps are divided between, when there is more than one.
    #[must_use]
    pub fn shares(&self) -> Option<u32> {
        shares(self.replica.as_ref())
    }
}

fn shares(replica: Option<&ReplicaRef>) -> Option<u32> {
    replica.map(|r| r.of).filter(|n| *n > 1)
}

/// The replica identity from its two variables: both or neither.
fn replica_from(id: Option<String>, of: Option<String>) -> Result<Option<ReplicaRef>, ConfigError> {
    match (id, of) {
        (None, None) => Ok(None),
        (Some(id), Some(of)) => {
            let of = of.trim().parse().map_err(|_| {
                ConfigError::Replica(format!("FIRSTPASS_REPLICAS={of:?} is not a whole number"))
            })?;
            ReplicaRef::new(id.trim(), of)
                .map(Some)
                .map_err(|e| ConfigError::Replica(e.to_string()))
        }
        _ => Err(ConfigError::Replica(
            "set FIRSTPASS_REPLICA_ID and FIRSTPASS_REPLICAS together, or neither".to_owned(),
        )),
    }
}

/// Parse a routing document into what THIS process may enforce. The only way in, at startup and on
/// reload, so a reload cannot restore the undivided caps.
fn parse_routing(toml: &str, replica: Option<&ReplicaRef>) -> Result<RoutingConfig, ConfigError> {
    let mut c = RoutingConfig::parse(toml).map_err(|e| ConfigError::Config(e.to_string()))?;
    let Some(n) = shares(replica) else {
        return Ok(c);
    };
    if let Some((ix, _)) = c
        .routes
        .iter()
        .enumerate()
        .find(|(_, r)| r.challenger.iter().any(|ch| ch.redis_url.is_none()))
    {
        return Err(ConfigError::Replica(format!(
            "route {ix} has a [route.challenger] with no redis_url: each replica would run its own \
             test, and a halt on one would not reach the others. Set redis_url (it needs a build \
             with the redis-cache feature), or run one replica"
        )));
    }
    // ADR 0022: the replicas share no counter, so each enforces an equal share and the shares add
    // up to the cap. `per_request_usd` is not divided (a request runs on one replica), nor is a
    // paired challenger's ceiling (its spend is counted in the shared log).
    let n = f64::from(n);
    let share = |cap: &mut Option<f64>| {
        if let Some(cap) = cap {
            *cap /= n;
        }
    };
    share(&mut c.budget.per_session_usd);
    share(&mut c.budget.per_day_usd);
    for shadow in c.routes.iter_mut().filter_map(|r| r.shadow.as_mut()) {
        shadow.max_usd_per_day /= n;
    }
    // Each replica certifies on its own stream; at delta/n each, all n hold together at delta.
    if let Some(e) = &mut c.escalation.eprocess {
        e.delta /= n;
    }
    Ok(c)
}

fn hash_of(toml: &str) -> String {
    firstpass_core::hashchain::sha256_hex(toml.as_bytes())
}

/// Built-in prices with the operator's `[[price]]` overrides pinned on top, so savings math
/// tracks the contract, not a stale list.
fn price_table(routing: Option<&RoutingConfig>) -> PriceTable {
    routing.map_or_else(PriceTable::defaults, RoutingConfig::price_table)
}

/// A local address nothing listens on.
pub const UNROUTABLE: &str = "http://127.0.0.1:1";

/// The vendor's own host, the production default for an upstream variable.
pub(crate) fn vendor_host(key: &str) -> Option<String> {
    let host = match key {
        "FIRSTPASS_UPSTREAM_ANTHROPIC" => "https://api.anthropic.com",
        "FIRSTPASS_UPSTREAM_OPENAI" => "https://api.openai.com",
        "FIRSTPASS_UPSTREAM_GEMINI" => "https://generativelanguage.googleapis.com",
        _ => return None,
    };
    Some(host.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every test harness builds its config through `from_lookup`, so none of them can reach a
    /// vendor by leaving an upstream out. Production gets the hosts from `from_env`.
    #[test]
    fn a_config_without_upstreams_reaches_no_vendor() {
        let cfg = ProxyConfig::from_lookup(|_| None).unwrap();
        for upstream in [
            &cfg.upstream_anthropic,
            &cfg.upstream_openai,
            &cfg.upstream_gemini,
        ] {
            assert_eq!(upstream, UNROUTABLE);
        }
        for (key, host) in [
            ("ANTHROPIC", "https://api.anthropic.com"),
            ("OPENAI", "https://api.openai.com"),
            ("GEMINI", "https://generativelanguage.googleapis.com"),
        ] {
            let key = format!("FIRSTPASS_UPSTREAM_{key}");
            assert_eq!(vendor_host(&key).as_deref(), Some(host));
        }
        assert_eq!(vendor_host("FIRSTPASS_DB"), None);
    }

    #[test]
    fn defaults_are_sane_when_unset() {
        let cfg = ProxyConfig::from_lookup(|_| None).unwrap();
        assert_eq!(cfg.bind, "127.0.0.1:8080");
        assert_eq!(cfg.db_path, "firstpass.db");
        assert_eq!(cfg.tenant_id, "default");
        assert_eq!(cfg.prompt_salt, DEFAULT_PROMPT_SALT);
        assert_eq!(cfg.mode, Mode::Observe);
        assert_eq!(cfg.max_concurrency, DEFAULT_MAX_CONCURRENCY);
    }

    #[test]
    fn max_concurrency_is_parsed_from_env() {
        let cfg = ProxyConfig::from_lookup(|key| {
            (key == "FIRSTPASS_MAX_CONCURRENCY").then(|| "64".to_owned())
        })
        .unwrap();
        assert_eq!(cfg.max_concurrency, 64);
    }

    #[test]
    fn the_disconnect_grace_is_bounded() {
        let grace = |v: Option<&str>| {
            ProxyConfig::from_lookup(|k| {
                v.filter(|_| k == "FIRSTPASS_DISCONNECT_GRACE_SECS")
                    .map(str::to_owned)
            })
            .map(|c| c.disconnect_grace.as_secs())
        };
        assert_eq!(grace(None).unwrap(), 30);
        for (v, secs) in [("0", 0), ("45", 45), ("600", 600)] {
            assert_eq!(grace(Some(v)).unwrap(), secs);
        }
        for bad in ["601", "-1", "1.5", "", "30s"] {
            assert!(grace(Some(bad)).is_err(), "{bad:?}");
        }
        let body = |v: Option<&str>| {
            ProxyConfig::from_lookup(|k| {
                v.filter(|_| k == "FIRSTPASS_BODY_TIMEOUT_SECS")
                    .map(str::to_owned)
            })
            .map(|c| c.body_timeout.as_secs())
        };
        assert_eq!((body(None).unwrap(), body(Some("5")).unwrap()), (60, 5));
        assert!(body(Some("0")).is_err() && body(Some("601")).is_err());
    }

    #[test]
    fn bad_max_concurrency_is_an_error() {
        let result = ProxyConfig::from_lookup(|key| {
            (key == "FIRSTPASS_MAX_CONCURRENCY").then(|| "not-a-number".to_owned())
        });
        assert!(matches!(result, Err(ConfigError::Config(_))));
    }

    #[test]
    fn overrides_are_applied() {
        let cfg = ProxyConfig::from_lookup(|key| match key {
            "FIRSTPASS_BIND" => Some("0.0.0.0:9090".to_owned()),
            "FIRSTPASS_TENANT" => Some("acme".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(cfg.bind, "0.0.0.0:9090");
        assert_eq!(cfg.tenant_id, "acme");
    }

    #[test]
    fn enforce_mode_is_accepted() {
        let cfg =
            ProxyConfig::from_lookup(|key| (key == "FIRSTPASS_MODE").then(|| "enforce".to_owned()))
                .unwrap();
        assert_eq!(cfg.mode, Mode::Enforce);
    }

    #[test]
    fn replica_identity_is_both_variables_or_neither() {
        let load = |id: Option<&str>, of: Option<&str>| {
            ProxyConfig::from_lookup(|k| {
                match k {
                    "FIRSTPASS_REPLICA_ID" => id,
                    "FIRSTPASS_REPLICAS" => of,
                    "FIRSTPASS_PROMPT_SALT" => Some("s3cret"),
                    _ => None,
                }
                .map(str::to_owned)
            })
            .map(|c| c.replica)
        };
        assert_eq!(load(None, None).unwrap(), None);
        let r = load(Some("my-fp-2"), Some("3")).unwrap().unwrap();
        assert_eq!((r.id.as_str(), r.of), ("my-fp-2", 3));
        for (id, of) in [
            (Some("fp-0"), None),
            (None, Some("3")),
            (Some("fp-3"), Some("3")), // ordinals start at 0
            (Some("fp-0"), Some("0")),
            (Some("fp-0"), Some("1001")),
            (Some("fp-0"), Some("three")),
            (Some("fp"), Some("3")),
            (Some("fp-"), Some("3")),
            (Some("-0"), Some("3")),
            (Some("fp-01"), Some("3")),
            (Some("FP-0"), Some("3")),
            (Some("fp.x-0"), Some("3")),
            (Some(""), Some("")),
        ] {
            let got = load(id, of);
            assert!(
                matches!(got, Err(ConfigError::Replica(_))),
                "{id:?} {of:?}: {got:?}"
            );
        }
    }

    /// Two replicas, with `env` on top of a working configuration.
    fn of_two(env: &[(&str, &str)]) -> Result<ProxyConfig, ConfigError> {
        let base = [
            ("FIRSTPASS_REPLICA_ID", "fp-1"),
            ("FIRSTPASS_REPLICAS", "2"),
            ("FIRSTPASS_PROMPT_SALT", "s3cret"),
        ];
        let set: std::collections::HashMap<&str, &str> = base.iter().chain(env).copied().collect();
        ProxyConfig::from_lookup(|k| set.get(k).map(|v| (*v).to_owned()))
    }

    const CAPPED: &str = "[budget]\nper_request_usd = 1.0\nper_session_usd = 6.0\n\
         per_day_usd = 10.0\n[escalation.eprocess]\nalpha = 0.1\ndelta = 0.05\n\
         [[route]]\nmatch = {}\nmode = \"observe\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n\
         gates = [\"non-empty\"]\n[route.shadow]\nsample_rate = 0.5\nmax_usd_per_day = 4.0\n";

    #[test]
    fn caps_and_delta_are_shared_out_at_startup_and_on_reload() {
        let read = |c: &ProxyConfig| {
            let r = c.routing.as_ref().unwrap();
            [
                r.budget.per_request_usd.unwrap(),
                r.budget.per_session_usd.unwrap(),
                r.budget.per_day_usd.unwrap(),
                r.routes[0].shadow.as_ref().unwrap().max_usd_per_day,
                r.escalation.eprocess.as_ref().unwrap().delta,
            ]
        };
        let shared = [1.0, 3.0, 5.0, 2.0, 0.025];
        let c = of_two(&[("FIRSTPASS_CONFIG_TOML", CAPPED)]).unwrap();
        assert_eq!(read(&c), shared);
        assert_eq!(read(&c.with_routing_toml(CAPPED).unwrap()), shared);
        // The controller, and so every receipt's certificate, is built at the divided delta.
        let e = crate::run::build_eprocess(&c).unwrap();
        assert_eq!(e.lock().unwrap().delta(), 0.025);
        // One replica, named or not, keeps the caps as written.
        let whole = [1.0, 6.0, 10.0, 4.0, 0.05];
        for env in [
            &[
                ("FIRSTPASS_REPLICA_ID", "fp-0"),
                ("FIRSTPASS_REPLICAS", "1"),
            ][..],
            &[],
        ] {
            let one = ProxyConfig::from_lookup(|k| match k {
                "FIRSTPASS_CONFIG_TOML" => Some(CAPPED.to_owned()),
                _ => env
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| (*v).to_owned()),
            })
            .unwrap();
            assert_eq!(read(&one), whole);
            assert_eq!(read(&one.with_routing_toml(CAPPED).unwrap()), whole);
        }
    }

    #[test]
    fn more_than_one_replica_refuses_what_it_cannot_do_correctly() {
        let challenger = "[[route]]\nmatch = {}\nmode = \"enforce\"\n\
             ladder = [\"anthropic/claude-sonnet-5\"]\ngates = [\"non-empty\"]\n\
             [[route.challenger]]\nladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 50.0\n";
        let shared = format!("{challenger}redis_url = \"redis://127.0.0.1:1\"\n");
        for name in ["FIRSTPASS_VIRTUAL_KEYS", "FIRSTPASS_MCP_GATEWAY"] {
            for url in ["", "  "] {
                let err = of_two(&[(name, "1"), ("FIRSTPASS_REDIS_URL", url)]).unwrap_err();
                assert!(err.to_string().contains(name), "{err}");
                assert!(
                    err.to_string().contains("needs FIRSTPASS_REDIS_URL"),
                    "{err}"
                );
            }
            let url = "redis://u:hunter2@r:6379";
            let with = of_two(&[(name, "1"), ("FIRSTPASS_REDIS_URL", url)]);
            if cfg!(feature = "redis-cache") {
                let config = with.unwrap();
                assert_eq!(config.redis_url.as_ref().unwrap().expose(), url);
                assert!(!format!("{config:?}").contains("hunter2"));
            } else {
                let err = with.unwrap_err().to_string();
                assert!(err.contains("without the redis-cache feature"), "{err}");
            }
        }
        for (env, names) in [
            (("FIRSTPASS_VIRTUAL_KEYS", "1"), "FIRSTPASS_VIRTUAL_KEYS"),
            (("FIRSTPASS_MCP_GATEWAY", "1"), "FIRSTPASS_MCP_GATEWAY"),
            (("FIRSTPASS_PROMPT_SALT", ""), "FIRSTPASS_PROMPT_SALT"),
            (("FIRSTPASS_PROMPT_SALT", " \t\n"), "FIRSTPASS_PROMPT_SALT"),
            (
                ("FIRSTPASS_PROMPT_SALT", DEFAULT_PROMPT_SALT),
                "FIRSTPASS_PROMPT_SALT",
            ),
            (("FIRSTPASS_CONFIG_TOML", challenger), "redis_url"),
        ] {
            let err = of_two(&[env]).unwrap_err();
            assert!(matches!(err, ConfigError::Replica(_)), "{err}");
            assert!(err.to_string().contains(names), "{err}");
            // All of it still works with one.
            assert!(
                of_two(&[
                    ("FIRSTPASS_REPLICA_ID", "fp-0"),
                    ("FIRSTPASS_REPLICAS", "1"),
                    env
                ])
                .is_ok()
            );
        }
        let ok = of_two(&[("FIRSTPASS_CONFIG_TOML", &shared)]).unwrap();
        // Nor can a reload bring one in.
        assert!(ok.with_routing_toml(challenger).is_err());
    }

    /// An empty Secret key is not a secret: nothing may be hashed with it.
    #[test]
    fn a_blank_salt_is_no_salt() {
        for (salt, want) in [("", None), ("  ", None), ("\n", None), (" s ", Some(" s "))] {
            let c = ProxyConfig::from_lookup(|k| {
                (k == "FIRSTPASS_PROMPT_SALT").then(|| salt.to_owned())
            });
            assert_eq!(c.unwrap().prompt_salt, want.unwrap_or(DEFAULT_PROMPT_SALT));
        }
    }

    #[test]
    fn unknown_mode_is_rejected() {
        let result =
            ProxyConfig::from_lookup(|key| (key == "FIRSTPASS_MODE").then(|| "banana".to_owned()));
        assert!(matches!(result, Err(ConfigError::UnsupportedMode(m)) if m == "banana"));
    }

    #[test]
    fn routing_config_parses_inline() {
        let toml = r#"
[[route]]
match = { task_kind = "code_edit" }
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-5"]
gates = ["non-empty"]
"#;
        let cfg = ProxyConfig::from_lookup(|key| match key {
            "FIRSTPASS_CONFIG_TOML" => Some(toml.to_owned()),
            _ => None,
        })
        .unwrap();
        let routing = cfg.routing.expect("routing config present");
        assert_eq!(routing.routes.len(), 1);
        assert_eq!(routing.routes[0].mode, Mode::Enforce);
    }

    #[test]
    fn bad_routing_config_is_an_error() {
        let result = ProxyConfig::from_lookup(|key| match key {
            "FIRSTPASS_CONFIG_TOML" => Some("this is not valid = = toml".to_owned()),
            _ => None,
        });
        assert!(matches!(result, Err(ConfigError::Config(_))));
    }

    #[test]
    fn receipts_mode_defaults_to_best_effort() {
        let cfg = ProxyConfig::from_lookup(|_| None).unwrap();
        assert_eq!(cfg.receipts_mode, ReceiptsMode::BestEffort);
    }

    #[test]
    fn receipts_mode_durable_is_accepted() {
        let cfg =
            ProxyConfig::from_lookup(|k| (k == "FIRSTPASS_RECEIPTS").then(|| "durable".to_owned()))
                .unwrap();
        assert_eq!(cfg.receipts_mode, ReceiptsMode::Durable);
    }

    #[test]
    fn receipts_mode_best_effort_explicit_is_accepted() {
        let cfg = ProxyConfig::from_lookup(|k| {
            (k == "FIRSTPASS_RECEIPTS").then(|| "best_effort".to_owned())
        })
        .unwrap();
        assert_eq!(cfg.receipts_mode, ReceiptsMode::BestEffort);
    }

    #[test]
    fn receipts_mode_unknown_is_rejected() {
        let result = ProxyConfig::from_lookup(|k| {
            (k == "FIRSTPASS_RECEIPTS").then(|| "never_drop".to_owned())
        });
        assert!(
            matches!(result, Err(ConfigError::UnsupportedReceiptsMode(m)) if m == "never_drop")
        );
    }

    #[test]
    fn default_routing_mode_is_balanced() {
        let cfg = ProxyConfig::from_lookup(|_| None).unwrap();
        assert_eq!(cfg.default_routing_mode, RoutingMode::Balanced);
    }

    #[test]
    fn firstpass_mode_profile_is_parsed() {
        let cfg = ProxyConfig::from_lookup(|k| {
            (k == "FIRSTPASS_MODE_PROFILE").then(|| "quality".to_owned())
        })
        .unwrap();
        assert_eq!(cfg.default_routing_mode, RoutingMode::Quality);
    }

    #[test]
    fn unknown_mode_profile_is_rejected() {
        let result = ProxyConfig::from_lookup(|k| {
            (k == "FIRSTPASS_MODE_PROFILE").then(|| "turbo".to_owned())
        });
        assert!(matches!(result, Err(ConfigError::UnsupportedModeProfile(m)) if m == "turbo"));
    }

    #[test]
    fn price_overrides_reach_the_price_table() {
        let toml = "[[route]]\nmatch = {}\nmode = \"observe\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n\n[[price]]\nmodel = \"anthropic/claude-haiku-4-5\"\ninput_per_mtok = 2.0\noutput_per_mtok = 10.0\n";
        let cfg = ProxyConfig::from_lookup(|k| match k {
            "FIRSTPASS_CONFIG_TOML" => Some(toml.to_owned()),
            _ => None,
        })
        .unwrap();
        // 1000 in + 1000 out at 2.0/10.0 per Mtok = 0.002 + 0.010.
        let cost = cfg
            .prices
            .cost_usd("anthropic/claude-haiku-4-5", 1000, 1000)
            .unwrap();
        assert!((cost - 0.012).abs() < 1e-9, "override must win: {cost}");
    }

    #[test]
    fn virtual_keys_default_off_and_parse_truthy() {
        assert!(!ProxyConfig::from_lookup(|_| None).unwrap().virtual_keys);
        for (v, want) in [
            ("1", true),
            ("TRUE", true),
            (" on ", true),
            ("0", false),
            ("no", false),
            ("", false),
        ] {
            let cfg =
                ProxyConfig::from_lookup(|k| (k == "FIRSTPASS_VIRTUAL_KEYS").then(|| v.to_owned()))
                    .unwrap();
            assert_eq!(cfg.virtual_keys, want, "{v:?}");
        }
    }

    #[test]
    fn operator_keys_read_via_lookup_and_debug_redacts() {
        let secret = ["operator", "-secret", "-value"].concat();
        let s2 = secret.clone();
        let cfg = ProxyConfig::from_lookup(move |k| match k {
            "ANTHROPIC_API_KEY" => Some(s2.clone()),
            "OPENAI_API_KEY" => Some("  ".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            cfg.operator_keys.anthropic.as_deref(),
            Some(secret.as_str())
        );
        assert_eq!(cfg.operator_keys.openai, None, "blank counts as unset");
        assert_eq!(cfg.operator_keys.gemini, None);
        assert!(!format!("{cfg:?}").contains(&secret));
    }
}

//! Routing configuration (SPEC §8.4) — declarative, agent-first.
//!
//! Config is the policy an operator (or agent) hands Firstpass: an ordered list of routes,
//! each matching a slice of traffic to a mode, a model ladder, and gates; plus budget caps
//! and escalation rules. The first matching route wins, so specific routes go first and a
//! bare `match = {}` catch-all goes last.

use crate::error::{Error, Result};
use crate::features::{AgentType, Features, RequestClass, TaskKind};
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Serving mode for a route (SPEC glossary).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Gate before serving; escalate on fail. The output is proven before the caller sees it.
    Enforce,
    /// Serve immediately, gate asynchronously — verdicts feed learning only. Zero added latency,
    /// zero risk; the default for onboarding unfamiliar traffic.
    Observe,
}

/// Named routing-mode presets: coherent (accuracy/cost/latency) constraint bundles layered
/// on top of the existing escalation knobs. A mode is a **resolver** over existing config,
/// not a new engine — it overrides only the knobs it has an opinion on; everything else
/// comes from the route/global config unchanged.
///
/// `Balanced` (the default) is a strict no-op: with no mode set anywhere, behaviour is
/// byte-identical to existing behaviour. All other modes are opt-in overlays.
///
/// Set per-request via the `x-firstpass-mode` header, per-route via `routing_mode = "..."`,
/// or globally via the `FIRSTPASS_MODE_PROFILE` env var.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RoutingMode {
    /// Forward without routing or gating; verdicts are asynchronous learning signals only.
    /// Maps to the existing observe passthrough path. Zero added latency, zero quality proof.
    Observe,
    /// Prefer cheapest start; no speculative prefetch.
    /// Tradeoff: lowest token spend; can serve lower quality on hard or heavy traffic.
    Cost,
    /// Today's default — bandit start, configured thresholds, configured speculation.
    /// **This preset is a strict no-op: byte-identical to existing behaviour when applied.**
    #[default]
    Balanced,
    /// One extra escalation rung allowed; serial (no speculative prefetch waste).
    /// Tradeoff: higher quality ceiling at higher cost; still bounded by gate verification.
    Quality,
    /// `speculation = 1` always: always prefetch one rung ahead to cut p95 latency.
    /// Tradeoff: pays 1 wasted speculative call when the cheap rung passes.
    Latency,
    /// Start at the top (most expensive) ladder rung; verification as insurance.
    /// Tradeoff: highest quality, highest cost per call; bandit is bypassed; savings are minimal.
    Max,
}

impl RoutingMode {
    /// Lowercase string name, for use in headers and trace fields.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Observe => "observe",
            Self::Cost => "cost",
            Self::Balanced => "balanced",
            Self::Quality => "quality",
            Self::Latency => "latency",
            Self::Max => "max",
        }
    }

    /// All named modes in display order, for discovery surfaces (capabilities, MCP, CLI).
    pub const ALL: &'static [Self] = &[
        Self::Observe,
        Self::Cost,
        Self::Balanced,
        Self::Quality,
        Self::Latency,
        Self::Max,
    ];

    /// The knob overrides this mode applies on top of the route/global escalation config.
    /// `None` fields are left unchanged — modes only override where they have an opinion.
    ///
    /// **`Balanced` returns all `None`/`false`: it is a strict no-op by invariant.**
    #[must_use]
    pub fn preset(self) -> ModePreset {
        match self {
            // Observe: handled as a passthrough redirect before EnforceCtx; preset is unused.
            Self::Observe => ModePreset {
                speculation: None,
                max_rungs_delta: None,
                start_at_top: false,
                description: "shadow mode: forward without gating; verdicts are async learning signals only",
                tradeoff: "zero added latency, zero quality proof; use to observe before enforcing",
            },
            // Cost: kill speculative spend; let the bandit start cheap.
            Self::Cost => ModePreset {
                speculation: Some(0),
                max_rungs_delta: None,
                start_at_top: false,
                description: "no speculative prefetch; bandit start on cheapest rung",
                tradeoff: "lowest token spend; can serve lower quality on hard or heavy traffic",
            },
            // Balanced: all None — strict no-op so existing behaviour is preserved.
            Self::Balanced => ModePreset {
                speculation: None,
                max_rungs_delta: None,
                start_at_top: false,
                description: "bandit start, configured thresholds and speculation (default — no behavioral change)",
                tradeoff: "today's tuned balance; add a mode only when you need a different point",
            },
            // Quality: one more rung; no speculative waste.
            Self::Quality => ModePreset {
                speculation: Some(0),
                max_rungs_delta: Some(1),
                start_at_top: false,
                description: "one extra escalation rung; serial (no speculative waste)",
                tradeoff: "higher quality ceiling at higher cost; still bounded by gate verification",
            },
            // Latency: speculation=1 always; pay 1 wasted call to cut p95.
            Self::Latency => ModePreset {
                speculation: Some(1),
                max_rungs_delta: None,
                start_at_top: false,
                description: "speculation=1: always prefetch one rung ahead to cut p95 latency",
                tradeoff: "pays 1 wasted speculative call when cheap rung passes; speculation_band is overridden",
            },
            // Max: jump to top rung immediately; verification as insurance.
            Self::Max => ModePreset {
                speculation: Some(0),
                max_rungs_delta: None,
                start_at_top: true,
                description: "start at the top (most expensive) ladder rung; verification as insurance",
                tradeoff: "highest quality, highest cost per call; bandit bypassed; savings minimal",
            },
        }
    }
}

/// Knob overrides a [`RoutingMode`] applies on top of the route/global escalation config.
/// Only non-`None` fields override; absent fields leave the config value unchanged.
///
/// `Balanced` returns all `None`/`false` — it is a strict no-op.
#[derive(Debug, Clone, Copy)]
pub struct ModePreset {
    /// Override for `escalation.speculation`. `None` = no override (config value unchanged).
    pub speculation: Option<u32>,
    /// Additive delta applied to `max_rungs_per_request`. `None` = no change.
    /// Applied as `(current + delta).max(1)`.
    pub max_rungs_delta: Option<i32>,
    /// When `true`, start at the last ladder rung (top quality), bypassing the bandit.
    pub start_at_top: bool,
    /// One-line description of what this mode targets.
    pub description: &'static str,
    /// Honest tradeoff: what you gain and what you give up.
    pub tradeoff: &'static str,
}

/// Top-level configuration document.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Ordered routes; first match wins.
    #[serde(rename = "route", default)]
    pub routes: Vec<Route>,
    /// Spend caps.
    #[serde(default)]
    pub budget: Budget,
    /// Non-monetary circuit breakers for runaway agents. All off by default.
    #[serde(default)]
    pub breaker: Breaker,
    /// Escalation limits and promotion rules.
    #[serde(default)]
    pub escalation: Escalation,
    /// Served-failure guardrail (ADR 0009 D3). Absent (the default) means nothing watches the
    /// served-failure rate and behaviour is byte-identical to before.
    #[serde(default)]
    pub guardrail: Option<crate::guardrail::Guardrail>,
    /// Output guard gates (ADR 0015). Empty (the default) means guard hits are record-only.
    #[serde(default)]
    pub guard: GuardConfig,
    /// Seconds a demoted route stays demoted before the guardrail will consider it again.
    /// Deliberately long: re-promoting on one good window makes routing flap, and every flap is
    /// a visible behaviour change for real users.
    #[serde(default = "default_guardrail_cooldown")]
    pub guardrail_cooldown_secs: i64,
    /// User-defined subprocess gates (SPEC §8.1), referenced by `id` from a route's `gates` /
    /// `deferred_gates`. Declared as `[[gate]]` sections in TOML.
    #[serde(rename = "gate", default)]
    pub gate_defs: Vec<GateDef>,
    /// Per-deployment price overrides, replacing the bundled catalog's price for the named models.
    /// List prices drift and enterprise contracts differ — savings math is only honest when the
    /// operator can pin THEIR prices. Declared as `[[price]]` sections in TOML.
    #[serde(rename = "price", default)]
    pub price_defs: Vec<PriceDef>,
    /// Names a ladder (or a judge / consistency gate) may use instead of a concrete
    /// `provider/model`, so one line retargets every use. Declared as `[[model_alias]]`. Resolved
    /// by [`Config::parse`]: nothing downstream, receipts included, ever sees the alias.
    #[serde(rename = "model_alias", default)]
    pub model_aliases: Vec<ModelAlias>,
    /// How many days ahead of a `[[price]] sunset` date the proxy starts warning.
    #[serde(default = "default_sunset_horizon_days")]
    pub sunset_horizon_days: u32,
    /// Extra model providers a ladder can route to, beyond the built-in `anthropic` / `openai`.
    /// Any OpenAI-compatible endpoint (Groq, Together, Fireworks, DeepSeek, Mistral, xAI,
    /// OpenRouter, Ollama, vLLM, Azure, …) is one `[[provider]]` entry — no rebuild. Declared as
    /// `[[provider]]` sections; a ladder rung is then `<id>/<model>`.
    #[serde(rename = "provider", default)]
    pub providers: Vec<ProviderDef>,
    /// `[cache_ttl_secs]`: how long each provider id's prompt cache is assumed to stay warm after
    /// a response, in seconds (e.g. `openai = 600`). Unlisted providers use 300. Only the
    /// per-session cache ledger reads it; it changes no routing.
    #[serde(default)]
    pub cache_ttl_secs: std::collections::HashMap<String, u64>,
    /// Upstream MCP servers for the (default-off) MCP gateway, ADR 0018 D7. Declared as
    /// `[[mcp_server]]` sections. Parsed and validated here; nothing reads them at request time
    /// until the gateway lands, so an absent table changes no behaviour.
    #[serde(rename = "mcp_server", default)]
    pub mcp_servers: Vec<McpServerDef>,
}

/// `[guard]` (ADR 0015): which gates are **blocking**. A response that fails a gate listed in
/// `block_on_fail` is never served, whatever the rest of the ladder does. Gates not listed stay
/// record-only (verdict on the receipt, serving unchanged).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuardConfig {
    /// Gate ids (built-in or `[[gate]]`) whose failure withholds the response.
    #[serde(default)]
    pub block_on_fail: Vec<String>,
}

/// The wire API a provider speaks. `anthropic` = Messages API; `openai` = Chat Completions API
/// (the de-facto standard that nearly every hosted and open-source model host implements);
/// `gemini` = Google's Generative Language API (`generateContent`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dialect {
    /// Anthropic Messages API (`POST /v1/messages`).
    Anthropic,
    /// OpenAI Chat Completions API (`POST /v1/chat/completions`).
    Openai,
    /// Google Gemini Generative Language API (`POST /v1beta/models/<model>:generateContent`),
    /// authenticated with an API key in the `x-goog-api-key` header.
    Gemini,
}

/// How a provider call is credentialed — orthogonal to [`Dialect`] (ADR 0006): dialect shapes the
/// request/response body, auth scheme shapes how the request is signed/credentialed. Default
/// (`api_key_env` / BYOK header) is unchanged for every existing `[[provider]]` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthScheme {
    /// API key in a header (`x-api-key`, `Authorization: Bearer`, or `x-goog-api-key`) — today's
    /// behavior for `anthropic` / `openai` / `gemini`.
    #[default]
    ApiKey,
    /// AWS SigV4 request signing (Bedrock) — credentials from `AWS_ACCESS_KEY_ID` /
    /// `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN`, region-scoped.
    AwsSigv4,
    /// GCP OAuth2 bearer token (Vertex AI) — minted and cached by `gcp_auth` from
    /// `GOOGLE_APPLICATION_CREDENTIALS` or the ambient environment.
    GcpOauth,
    /// Azure OpenAI: the key in an `api-key` header, the rung's model as the deployment in the
    /// path, and [`ProviderDef::api_version`] in the query.
    AzureApiKey,
}

/// OpenAI-compatible providers registered out of the box: `(id, base_url, api_key_env)`.
///
/// Every one of these speaks the OpenAI Chat Completions wire format, so a ladder can name
/// `groq/…` or `deepseek/…` without a `[[provider]]` block. A user block with the same id still
/// wins — this is a default, not a lock.
///
/// **Endpoints only.** Prices are in the bundled [`crate::catalog`], each with its source and date
/// (ADR 0024), because they change without notice and a base URL does not. A model in neither the
/// catalog nor a `[[price]]` block is refused by `Config::parse`, which names it and prints the
/// block to paste.
///
/// A self-hosted runtime (Ollama, vLLM, LM Studio) has no key and no fixed host, so it stays a
/// `[[provider]]` block: guessing `localhost:11434` for someone would be a default that silently
/// points at the wrong machine.
pub const BUILTIN_OPENAI_COMPATIBLE: &[(&str, &str, &str)] = &[
    ("groq", "https://api.groq.com/openai", "GROQ_API_KEY"),
    ("deepseek", "https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    ("together", "https://api.together.xyz", "TOGETHER_API_KEY"),
    (
        "fireworks",
        "https://api.fireworks.ai/inference",
        "FIREWORKS_API_KEY",
    ),
    ("mistral", "https://api.mistral.ai", "MISTRAL_API_KEY"),
    (
        "openrouter",
        "https://openrouter.ai/api",
        "OPENROUTER_API_KEY",
    ),
    ("xai", "https://api.x.ai", "XAI_API_KEY"),
    ("cerebras", "https://api.cerebras.ai", "CEREBRAS_API_KEY"),
];

/// A model provider a ladder can route to. Declared as `[[provider]]` in TOML; referenced from a
/// ladder as `<id>/<model>` (e.g. `groq/llama-3.3-70b-versatile`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderDef {
    /// Ladder prefix for this provider, e.g. `"groq"`. Overrides a built-in of the same id.
    pub id: String,
    /// Which wire API it speaks.
    pub dialect: Dialect,
    /// Base URL, e.g. `"https://api.groq.com/openai"` or `"http://localhost:11434"` for Ollama.
    /// Unused for `aws_sigv4/gcp_oauth` auth (those construct the URL from `region`/`project`).
    #[serde(default)]
    pub base_url: String,
    /// Env var the API key is read from at call time, e.g. `"GROQ_API_KEY"`. Omit for a keyless
    /// endpoint (local Ollama / vLLM): it is then sent no credential at all. The caller's own key
    /// goes to the built-in `anthropic` / `openai` providers only (see `forward_caller_key`).
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Env vars holding several keys for this host, instead of `api_key_env`. Each call starts
    /// with the first and moves to the next when the host answers 429. An unset one is passed
    /// over. OpenAI-dialect and Azure providers only.
    #[serde(default)]
    pub api_key_envs: Vec<String>,
    /// Send this host the caller's own credential for its dialect (else the server's ambient
    /// `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`). Default `false`: a key never leaves its vendor
    /// unless the operator says this host is that vendor, or is trusted with its keys.
    #[serde(default)]
    pub forward_caller_key: bool,
    /// How this provider's requests are credentialed. `api_key` (default) is byte-identical to
    /// today; `aws_sigv4` / `gcp_oauth` are the Bedrock/Vertex auth schemes (ADR 0006);
    /// `azure_api_key` is Azure OpenAI.
    #[serde(default)]
    pub auth: AuthScheme,
    /// Cloud region, e.g. `"us-east-1"` — required for `aws_sigv4` (Bedrock) and `gcp_oauth`
    /// (Vertex).
    #[serde(default)]
    pub region: Option<String>,
    /// GCP project id — required for `gcp_oauth` (Vertex).
    #[serde(default)]
    pub project: Option<String>,
    /// Azure OpenAI's `api-version`, e.g. `"2024-10-21"`. Required for `azure_api_key`, refused
    /// with any other auth.
    #[serde(default)]
    pub api_version: Option<String>,
}

/// Most keys in one [`ProviderDef::api_key_envs`]: each is one more upstream call a rate-limited
/// request may make.
pub const MAX_KEY_POOL: usize = 8;

impl ProviderDef {
    /// The variables this provider's own key or keys are read from, in the order they are tried.
    pub fn key_envs(&self) -> impl Iterator<Item = &str> {
        self.api_key_env
            .iter()
            .chain(&self.api_key_envs)
            .map(String::as_str)
    }
}

/// Whether `s` can be one path segment or query value of a URL as it is: letters, digits, `.`,
/// `_`, `-` and `extra`, starting with a letter or digit (so never `.` or `..`), at most `max`
/// bytes. No `/`, `?`, `#` or `%`, which is what keeps it one segment.
fn is_url_safe_name(s: &str, max: usize, extra: &[u8]) -> bool {
    s.len() <= max
        && s.starts_with(|c: char| c.is_ascii_alphanumeric())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b) || extra.contains(&b))
}

/// Whether `s` is a Bedrock ARN, written raw or with its `:` and `/` percent-encoded. An
/// application inference profile has no other name. No other escape is allowed, and no part
/// between slashes is empty, `.` or `..`, so once its `/` are encoded it is one path segment.
fn is_bedrock_arn(s: &str) -> bool {
    let mut arn = s.to_owned();
    for (escape, c) in [("%3A", ":"), ("%3a", ":"), ("%2F", "/"), ("%2f", "/")] {
        arn = arn.replace(escape, c);
    }
    arn.starts_with("arn:")
        && is_url_safe_name(&arn, 2048, b":/")
        && !arn.split('/').any(|part| matches!(part, "" | "." | ".."))
}

/// What to do when an upstream MCP tool's definition changes after first being seen (ADR 0018 D3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpOnToolChange {
    /// Update the cache, log and count it (default).
    #[default]
    Warn,
    /// Filter the tool from lists and deny calls until restart.
    Deny,
}

/// What to do with a tool whose input schema uses keywords the validator ignores (ADR 0018 D3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpOnUnsupportedSchema {
    /// Forward; the receipt records `schema_check: "partial"` (default).
    #[default]
    Allow,
    /// Deny the call.
    Deny,
}

/// A server-to-client request kind an upstream may ask the caller for (ADR 0018 D3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpInputRequest {
    /// `elicitation/create`.
    Elicitation,
    /// `sampling/createMessage`.
    Sampling,
    /// `roots/list`.
    Roots,
}

/// One upstream MCP server the gateway may forward to (ADR 0018 D7). Declared as
/// `[[mcp_server]]`. The upstream URL comes from here and ONLY from here — never from a request.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerDef {
    /// `^[a-z0-9_-]{1,64}$`, unique. The `{server_id}` in `POST /mcp/{server_id}`.
    pub id: String,
    /// Absolute upstream URL. `https` unless the host is loopback; link-local literals are always
    /// rejected; private/loopback hosts need `allow_private_network`.
    pub url: String,
    /// Tenants admitted to this server. Required and non-empty; `["*"]` = every tenant.
    pub tenants: Vec<String>,
    /// Env var NAME (never the value) holding the upstream credential. Absent = no upstream auth.
    #[serde(default)]
    pub auth_env: Option<String>,
    /// Header carrying the credential. `authorization` is `Bearer `-prefixed; others are raw.
    #[serde(default = "default_mcp_auth_header")]
    pub auth_header: String,
    /// Exact names or trailing-`*` prefixes. Absent = all tools.
    #[serde(default)]
    pub allow_tools: Option<Vec<String>>,
    /// Same pattern syntax; deny wins over allow.
    #[serde(default)]
    pub deny_tools: Vec<String>,
    /// Behaviour when a tool definition changes.
    #[serde(default)]
    pub on_tool_change: McpOnToolChange,
    /// Behaviour for schemas the validator can only partly check.
    #[serde(default)]
    pub on_unsupported_schema: McpOnUnsupportedSchema,
    /// Server-to-client request kinds passed through. Default none (block all).
    #[serde(default)]
    pub input_requests: Vec<McpInputRequest>,
    /// Allow a loopback/private upstream host.
    #[serde(default)]
    pub allow_private_network: bool,
    /// Largest accepted request body, bytes. `1..=16 MiB`.
    #[serde(default = "default_mcp_max_request_bytes")]
    pub max_request_bytes: u64,
    /// Largest accepted upstream JSON body or SSE event, bytes. `>= 1`.
    #[serde(default = "default_mcp_max_response_bytes")]
    pub max_response_bytes: u64,
    /// Seconds to wait for upstream response headers. `1..=600`.
    #[serde(default = "default_mcp_response_timeout_secs")]
    pub response_timeout_secs: u64,
    /// Longest tolerated gap between SSE bytes, seconds. `1..=86400`.
    #[serde(default = "default_mcp_idle_timeout_secs")]
    pub idle_timeout_secs: u64,
    /// Concurrent long-lived streams per tenant. `>= 1`.
    #[serde(default = "default_mcp_max_streams_per_tenant")]
    pub max_streams_per_tenant: u32,
}

fn default_mcp_auth_header() -> String {
    "authorization".to_owned()
}
const fn default_mcp_max_request_bytes() -> u64 {
    1024 * 1024
}
const fn default_mcp_max_response_bytes() -> u64 {
    8 * 1024 * 1024
}
const fn default_mcp_response_timeout_secs() -> u64 {
    60
}
const fn default_mcp_idle_timeout_secs() -> u64 {
    300
}
const fn default_mcp_max_streams_per_tenant() -> u32 {
    4
}

/// Upper bound for `max_request_bytes`; mirrors the proxy's body limit (`MAX_BODY_BYTES`).
const MCP_MAX_REQUEST_BYTES_CEILING: u64 = 16 * 1024 * 1024;

impl McpServerDef {
    /// Check every D7 rule for this entry (uniqueness across entries is checked by
    /// [`Config::parse`]).
    ///
    /// # Errors
    /// Returns a message naming the offending key.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let id_ok = (1..=64).contains(&self.id.len())
            && self
                .id
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-');
        if !id_ok {
            return Err(format!("id {:?} must match ^[a-z0-9_-]{{1,64}}$", self.id));
        }
        validate_mcp_url(&self.url, self.allow_private_network)
            .map_err(|e| format!("url {:?}: {e}", self.url))?;
        if self.tenants.is_empty() || self.tenants.iter().any(|t| t.trim().is_empty()) {
            return Err(
                "tenants must be a non-empty list of non-blank tenant ids (use [\"*\"] for every tenant)"
                    .to_owned(),
            );
        }
        let lists = [
            ("allow_tools", self.allow_tools.as_deref().unwrap_or(&[])),
            ("deny_tools", &self.deny_tools[..]),
        ];
        for (key, pats) in lists {
            for p in pats {
                // `*` is allowed only as the final character: exact names or `prefix*`.
                if p.is_empty() || p.strip_suffix('*').unwrap_or(p).contains('*') {
                    return Err(format!(
                        "{key} pattern {p:?} must be non-empty with `*` only at the end"
                    ));
                }
            }
        }
        let range = |key: &str, v: u64, lo: u64, hi: u64| {
            if (lo..=hi).contains(&v) {
                Ok(())
            } else {
                Err(format!("{key} = {v} must be in {lo}..={hi}"))
            }
        };
        range(
            "max_request_bytes",
            self.max_request_bytes,
            1,
            MCP_MAX_REQUEST_BYTES_CEILING,
        )?;
        range("max_response_bytes", self.max_response_bytes, 1, u64::MAX)?;
        range("response_timeout_secs", self.response_timeout_secs, 1, 600)?;
        range("idle_timeout_secs", self.idle_timeout_secs, 1, 86_400)?;
        range(
            "max_streams_per_tenant",
            u64::from(self.max_streams_per_tenant),
            1,
            u64::from(u32::MAX),
        )?;
        Ok(())
    }
}

/// SSRF validation of an `[[mcp_server]]` URL (ADR 0018 D5). Hand-rolled because `firstpass-core`
/// has no URL crate; it is deliberately STRICTER than a URL parser so nothing can parse here as a
/// public name and then resolve elsewhere: userinfo, `%`-escapes, backslashes, whitespace and
/// non-ASCII are rejected, and a host whose last label is numeric is rejected unless it is a plain
/// dotted-quad (a URL parser would normalise `2852039166` or `0xa9fea9fe` to 169.254.169.254).
///
/// **Not the SSRF boundary by itself.** This checks the configured text only: a DNS name that
/// resolves (or is later re-bound) to a loopback, private or link-local address passes here. The
/// gateway must apply the same address policy to the resolved peer at connect time (ADR 0018 D5).
fn validate_mcp_url(url: &str, allow_private: bool) -> std::result::Result<(), String> {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

    if !url.bytes().all(|b| b.is_ascii_graphic()) || url.contains('\\') {
        return Err("must be ASCII with no whitespace or backslashes".to_owned());
    }
    let (scheme, rest) = url.split_once("://").ok_or("must be an absolute URL")?;
    let https = scheme.eq_ignore_ascii_case("https");
    if !https && !scheme.eq_ignore_ascii_case("http") {
        return Err("scheme must be http or https".to_owned());
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.contains('@') {
        return Err("userinfo (user:pass@) is not allowed".to_owned());
    }
    let (host, port) = if let Some(inner) = authority.strip_prefix('[') {
        let (h, after) = inner.split_once(']').ok_or("unterminated [ipv6] host")?;
        (
            h,
            after.strip_prefix(':').or(after.is_empty().then_some("")),
        )
    } else {
        match authority.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, Some("")),
        }
    };
    match port {
        None => return Err("garbage after [ipv6] host".to_owned()),
        Some("") => {}
        Some(p) => {
            if p.parse::<u16>().ok().filter(|n| *n != 0).is_none() {
                return Err(format!("invalid port {p:?}"));
            }
        }
    }
    if host.is_empty() || host.contains('%') {
        return Err("host must be non-empty with no %-escapes or zone id".to_owned());
    }
    let host = host.to_ascii_lowercase();
    let bracketed = authority.starts_with('[');
    let host = if bracketed {
        host.as_str()
    } else {
        host.strip_suffix('.').unwrap_or(&host)
    };

    let ip = if bracketed {
        Some(IpAddr::V6(
            host.parse::<Ipv6Addr>()
                .map_err(|_| "invalid IPv6 literal".to_owned())?,
        ))
    } else {
        let labels_ok = host.split('.').all(|l| {
            !l.is_empty()
                && l.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        });
        if !labels_ok {
            return Err("invalid host".to_owned());
        }
        let v4 = host.parse::<Ipv4Addr>().ok();
        let last = host.rsplit('.').next().unwrap_or_default();
        let numeric_last = last.bytes().all(|b| b.is_ascii_digit())
            || last
                .strip_prefix("0x")
                .is_some_and(|h| h.bytes().all(|b| b.is_ascii_hexdigit()));
        if v4.is_none() && numeric_last {
            return Err("ambiguous numeric host; write a plain dotted-quad IPv4".to_owned());
        }
        v4.map(IpAddr::V4)
    };

    let (mut loopback, mut private, mut link_local) = (false, false, false);
    match ip {
        Some(IpAddr::V4(a)) => classify_v4(a, &mut loopback, &mut private, &mut link_local),
        Some(IpAddr::V6(a)) => {
            if let Some(m) = a.to_ipv4_mapped() {
                classify_v4(m, &mut loopback, &mut private, &mut link_local);
            } else {
                loopback = a.is_loopback();
                private = a.is_unspecified() || (a.segments()[0] & 0xfe00) == 0xfc00;
                link_local = (a.segments()[0] & 0xffc0) == 0xfe80;
            }
        }
        None => loopback = host == "localhost" || host.ends_with(".localhost"),
    }
    if link_local {
        return Err("link-local / cloud-metadata addresses are never allowed".to_owned());
    }
    if !https && !loopback {
        return Err("must be https unless the host is loopback".to_owned());
    }
    if (loopback || private) && !allow_private {
        return Err("loopback/private host requires allow_private_network = true".to_owned());
    }
    Ok(())
}

fn classify_v4(
    a: std::net::Ipv4Addr,
    loopback: &mut bool,
    private: &mut bool,
    link_local: &mut bool,
) {
    let o = a.octets();
    *loopback = a.is_loopback();
    *link_local = o[0] == 169 && o[1] == 254;
    // RFC 1918, 0.0.0.0/8 (incl. unspecified) and CGNAT 100.64/10 (some clouds put metadata there).
    *private = a.is_private() || o[0] == 0 || (o[0] == 100 && (o[1] & 0xc0) == 64);
}

/// A per-deployment price override for one model (`provider/model`), USD per 1M tokens.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriceDef {
    /// The ladder id this price applies to, e.g. `"anthropic/claude-haiku-4-5"`.
    pub model: String,
    /// USD per 1M input (prompt) tokens, for requests at or below the long-context threshold.
    pub input_per_mtok: f64,
    /// USD per 1M output (completion) tokens, for requests at or below the long-context threshold.
    pub output_per_mtok: f64,
    /// Fraction of the input rate billed for prompt-cache reads. Omit to keep the model's
    /// catalog value, or 0.1 for a model the catalog does not have.
    #[serde(default)]
    pub cache_read_multiplier: Option<f64>,
    /// Fraction of the input rate billed for prompt-cache writes. Omit to keep the model's
    /// catalog value, or 1.25 for a model the catalog does not have; set 1.0 for a provider that
    /// charges no write premium.
    #[serde(default)]
    pub cache_write_multiplier: Option<f64>,
    /// The same for writes with a one-hour lifetime. Omit to keep the catalog value, or 2.0.
    #[serde(default)]
    pub cache_write_1h_multiplier: Option<f64>,
    /// Context window in tokens (input plus output). A rung whose window the request cannot fit
    /// is skipped before it is called. Omit to keep the catalog's; unknown is never skipped.
    #[serde(default)]
    pub context_window: Option<u64>,
    /// The date (`YYYY-MM-DD`) the provider retires this model, as announced to YOU. Never
    /// built in: an invented retirement date is worse than none.
    #[serde(default)]
    pub sunset: Option<jiff::civil::Date>,
    /// Total input-token count (prompt + cache_write + cache_read) above which the long-context
    /// rates apply. Required to activate tiered pricing; omit for flat pricing. Example: `200000`
    /// for Gemini Pro's 200k threshold.
    #[serde(default)]
    pub long_context_threshold: Option<u64>,
    /// USD per 1M input tokens above the threshold. Defaults to `input_per_mtok` when absent.
    #[serde(default)]
    pub long_context_input_per_mtok: Option<f64>,
    /// USD per 1M output tokens above the threshold. Defaults to `output_per_mtok` when absent.
    #[serde(default)]
    pub long_context_output_per_mtok: Option<f64>,
}

/// `[[model_alias]]`: a stable name for a model.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelAlias {
    /// The name used in ladders. No `/` or `@`, so it can never shadow a `provider/model` id.
    pub alias: String,
    /// `provider/model` (optionally with `@effort` / `@batch`), or another alias.
    pub target: String,
}

const fn default_sunset_horizon_days() -> u32 {
    30
}
/// Gate ids the proxy provides without a `[[gate]]` block. Any other id in a route's `gates` or in
/// `escalation.elastic.expensive_gates` must be defined by a `[[gate]]` block, or
/// [`Config::parse`] rejects it. `deferred_gates` are exempt: they name feedback sources.
pub const BUILTIN_GATES: &[&str] = &[
    "non-empty",
    "json-valid",
    "tool-args-valid",
    "no-secrets",
    "no-pii",
    "injection-markers",
];

/// A user-defined gate (SPEC §8.1). Exactly one kind per definition:
/// - **subprocess** (`cmd`): any executable that reads the candidate as JSON on **stdin** (never
///   argv — injection-resistant) and emits `{"verdict":"pass|fail|abstain", ...}` on stdout.
/// - **judge** (`judge`): a native LLM-judge gate that grades the candidate against a rubric.
/// - **consistency** (`consistency`): a self-consistency uncertainty gate that scores the
///   candidate by agreement with k fresh samples of the same model (Wang et al. 2022).
/// - **schema** (`schema`): validates the candidate (parsed as JSON) against a JSON-Schema
///   subset (top-level `type` / `required` / per-property `type`).
/// - **decision** (`decision`): a cheap external decision-model verifier (TypeSafe's Jev) that
///   answers a single yes/no "does this response satisfy the request?" question. **Unmeasured**:
///   its precision/recall against real failures has not been benchmarked.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateDef {
    /// The id a route references this gate by (must be unique and not shadow a built-in gate id).
    pub id: String,
    /// Subprocess command: program first, then its args — e.g. `["pytest", "-q"]`. Set this **or**
    /// `judge` / `consistency` / `schema` / `decision`, not both.
    #[serde(default)]
    pub cmd: Vec<String>,
    /// Hard timeout in milliseconds for a subprocess gate; it abstains (`timeout`) if the process
    /// runs longer.
    #[serde(default = "default_gate_timeout_ms")]
    pub timeout_ms: u64,
    /// LLM-judge configuration. Set this **or** `cmd` / `consistency` / `schema` / `decision`,
    /// not both.
    #[serde(default)]
    pub judge: Option<JudgeDef>,
    /// Self-consistency configuration. Set this **or** `cmd` / `judge` / `schema` / `decision`,
    /// not both.
    #[serde(default)]
    pub consistency: Option<ConsistencyDef>,
    /// JSON-Schema (subset) the candidate must satisfy. Set this **or** `cmd` / `judge` /
    /// `consistency` / `decision`, not both.
    #[serde(default)]
    pub schema: Option<serde_json::Value>,
    /// TypeSafe Jev decision-model configuration. Set this **or** `cmd` / `judge` / `consistency`
    /// / `schema`, not both.
    #[serde(default)]
    pub decision: Option<DecisionDef>,
    /// What an **abstain** from this gate means for serving (§7.2). `fail_open` (default): an
    /// abstaining gate never blocks serving — availability over strictness, today's behavior.
    /// `fail_closed`: an abstain blocks serving exactly like a `Fail` — strictness over
    /// availability, for gates whose silence must never be mistaken for approval.
    #[serde(default)]
    pub on_abstain: AbstainPolicy,
}

impl GateDef {
    /// Whether this gate's verdict depends on the **text of the request** (not just the response).
    ///
    /// Used to decide where a similarity cache hit may be re-gated meaningfully: a gate that never
    /// reads the prompt text returns the same verdict for the cached answer whatever the new prompt
    /// says. `cmd` gates get the messages on stdin, `consistency` re-samples the new request, and
    /// `decision` sends the query text to the decision model. `judge` grades the candidate against
    /// a fixed rubric and never sees the request; `schema` only validates the response shape.
    /// Kept in step with `Gate::reads_request_text` in the proxy (a test cross-checks them).
    #[must_use]
    pub fn reads_request_text(&self) -> bool {
        !self.cmd.is_empty() || self.consistency.is_some() || self.decision.is_some()
    }
}

/// Per-gate abstain policy (§7.2): what happens to serving when the gate can't produce a verdict.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstainPolicy {
    /// An abstain never blocks serving (the historical behavior).
    #[default]
    FailOpen,
    /// An abstain blocks serving exactly like a `Fail`.
    FailClosed,
}

/// Configuration for a native LLM-judge gate (SPEC §8.3): a separate model grades the candidate
/// against a rubric. The runner enforces maker ≠ checker (a model never grades its own output) and
/// treats the candidate as data, not instructions.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JudgeDef {
    /// The judge model, as `provider/model` (must differ from the candidate's model at runtime).
    pub model: String,
    /// Pass iff the judge's score ≥ this threshold, in `[0, 1]`.
    #[serde(default = "default_judge_threshold")]
    pub threshold: f64,
    /// What "good" means for this route — handed to the judge as the grading rubric.
    #[serde(default)]
    pub rubric: Option<String>,
}

/// Configuration for a self-consistency uncertainty gate: resample the original request `k` times
/// on the same model and score the candidate by agreement with the fresh samples.
///
/// Research basis: Wang et al. 2022 (self-consistency) and Farquhar et al., *Nature* 2024
/// (semantic entropy). Answers a model reliably reproduces are far likelier correct; disagreement
/// flags hallucination. This produces a continuous confidence score the conformal threshold
/// machinery can calibrate.
///
/// **maker == checker is intentional** — unlike a judge gate, self-consistency is definitionally
/// self-referential. This is the mechanism, not a bug.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsistencyDef {
    /// The model used for resampling, as `provider/model`. May equal the candidate's model —
    /// self-consistency is self-referential by design.
    pub model: String,
    /// Number of resample calls. Must be in `[2, 8]`; defaults to `3`.
    #[serde(default = "default_consistency_k")]
    pub k: u32,
    /// Pass iff the mean agreement score ≥ this threshold, in `[0, 1]`.
    pub threshold: f64,
}

/// Configuration for a TypeSafe Jev decision-model gate: a cheap (~$0.042/M input tokens) external
/// verifier, orders of magnitude cheaper than a frontier LLM-judge call. It asks Jev's
/// `POST {base_url}/v1/systemone` a single `noul` (probability-of-yes) question — "does this
/// response fully and correctly satisfy this request?" — and passes iff `P(yes) >= threshold`.
///
/// The request and candidate response are carried only inside the `state` payload, as DATA — never
/// interpolated into `instructions` — so a candidate that tries to talk the verifier into a pass
/// cannot reach the instruction the model actually follows.
///
/// **Unmeasured**: this gate's precision/recall against real failures has not been benchmarked.
/// Treat it as an unvalidated cheap pre-filter, not a drop-in replacement for `judge`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionDef {
    /// Decision-model provider. Only `"typesafe"` is built in today; validated by
    /// [`Config::parse`].
    pub provider: String,
    /// Model name passed to the provider's API.
    #[serde(default = "default_decision_model")]
    pub model: String,
    /// Env var naming the API key. Read once at gate-build time; never logged, never put on the
    /// trace.
    #[serde(default = "default_decision_api_key_env")]
    pub api_key_env: String,
    /// Provider API base URL.
    #[serde(default = "default_decision_base_url")]
    pub base_url: String,
    /// Hard timeout for the decision call. A timeout, transport error, non-2xx response, or a
    /// reply this gate cannot parse all ABSTAIN (fail-safe) — never a fabricated `Pass`.
    #[serde(default = "default_decision_timeout_ms")]
    pub timeout_ms: u64,
    /// Pass iff `P(yes) >= threshold`. Must be in the open interval `(0, 1)`; validated by
    /// [`Config::parse`].
    #[serde(default = "default_decision_threshold")]
    pub threshold: f64,
    /// Override the default yes/no verification question. `None` (default) uses a generic
    /// "does the response satisfy the request" instruction.
    #[serde(default)]
    pub instructions: Option<String>,
}

/// Default subprocess-gate timeout: 30s. Long enough for a test suite, short enough to bound the
/// enforce-path tail.
fn default_gate_timeout_ms() -> u64 {
    30_000
}

/// Default judge pass threshold.
fn default_judge_threshold() -> f64 {
    0.7
}

/// Default self-consistency k (resample count).
fn default_consistency_k() -> u32 {
    3
}

fn default_decision_model() -> String {
    "jev-latest".to_owned()
}

fn default_decision_api_key_env() -> String {
    "TYPESAFE_API_KEY".to_owned()
}

fn default_decision_base_url() -> String {
    "https://api.typesafe.ai".to_owned()
}

fn default_decision_timeout_ms() -> u64 {
    1_000
}

fn default_decision_threshold() -> f64 {
    0.5
}

/// One routing rule.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    /// The traffic this route claims. An empty match (`{}`) matches everything.
    #[serde(rename = "match", default)]
    pub match_: Match,
    /// Serving mode.
    pub mode: Mode,
    /// Model ladder, cheapest first, as `provider/model` strings.
    #[serde(default)]
    pub ladder: Vec<String>,
    /// Inline gates run before serving (enforce mode).
    #[serde(default)]
    pub gates: Vec<String>,
    /// Gates run asynchronously after serving; their verdicts attach to the trace as a
    /// learning signal and never block the response.
    #[serde(default)]
    pub deferred_gates: Vec<String>,
    /// Per-route routing-mode preset. Overrides `FIRSTPASS_MODE_PROFILE`; overridden by the
    /// per-request `x-firstpass-mode` header. Absent (default `None`) falls through to the
    /// global default, then `Balanced` — byte-identical to existing behaviour.
    #[serde(default)]
    pub routing_mode: Option<RoutingMode>,
    /// Percentage rollout (ADR 0009 D1): enforce only a slice of this route's matched traffic,
    /// held constant per session so a conversation never flips arm mid-thread. Absent (the
    /// default) enforces all matched traffic — byte-identical to existing behaviour.
    #[serde(default)]
    pub rollout: Option<crate::rollout::Rollout>,
    /// Shadow scoring (ADR 0009 D2): on a sample of *observed* requests, run the ladder off the
    /// hot path and record what would have been served and what it would have cost. Absent (the
    /// default) leaves observe exactly as it was. Makes real model calls when enabled, which is
    /// why `max_usd_per_day` is required rather than defaulted.
    #[serde(default)]
    pub shadow: Option<crate::rollout::Shadow>,
    /// Certified model selection (ADR 0014): serve a randomized fraction of *sessions* from a
    /// challenger ladder, collect task outcomes through the feedback API, and let a sequential
    /// non-inferiority test decide certified / halted / undecided. Requires `mode = "enforce"`.
    /// Absent (the default) leaves the route exactly as it was.
    ///
    /// One `[route.challenger]` table, or several `[[route.challenger]]` tables (paired mode only),
    /// certified together with Holm's family-wise correction (ADR 0019 §A).
    #[serde(default, deserialize_with = "one_or_many_challengers")]
    pub challenger: Vec<crate::rollout::Challenger>,
    /// Cache-aware session pinning (ADR 0020). `None` (default) = today's per-request routing,
    /// byte-identical receipts for existing configs.
    #[serde(default)]
    pub session: Option<SessionConfig>,
    /// How an enforced answer reaches a streaming client. Absent = `buffer`.
    #[serde(default)]
    pub stream: StreamMode,
    /// `stream = "window"` only: answer characters held back until the gates have run. Absent =
    /// [`DEFAULT_STREAM_WINDOW_CHARS`]; `1..=`[`MAX_STREAM_WINDOW_CHARS`]. Read it with
    /// [`Route::window_chars`].
    #[serde(default)]
    pub stream_window_chars: Option<u32>,
    /// What a refusal does to the ladder. Absent = `serve`.
    #[serde(default)]
    pub on_refusal: OnRefusal,
}

/// Characters `stream = "window"` holds back when the route does not say.
pub const DEFAULT_STREAM_WINDOW_CHARS: u32 = 400;
/// Largest accepted `stream_window_chars`. A longer window than this is `buffer` in all but name.
pub const MAX_STREAM_WINDOW_CHARS: u32 = 100_000;

impl Route {
    /// The tail to hold back, or `None` when the route is not `stream = "window"`.
    #[must_use]
    pub fn window_chars(&self) -> Option<u32> {
        (self.stream == StreamMode::Window).then(|| {
            self.stream_window_chars
                .unwrap_or(DEFAULT_STREAM_WINDOW_CHARS)
        })
    }
}

/// A route's `on_refusal` key: what happens when a rung declines to answer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnRefusal {
    /// Stop and hand the client the refusal, with its reason on the receipt.
    #[default]
    Serve,
    /// Treat it as a failed attempt and climb.
    Escalate,
}

/// A route's `stream` key: how an enforced answer reaches a streaming client.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StreamMode {
    /// Generate the whole answer, gate it, then send it (escalation stays possible).
    #[default]
    Buffer,
    /// Forward the first rung's text as it arrives, holding back a tail until the gates have run
    /// (ADR 0021). An answer can fail after part of it was shown, so the served-failure bound
    /// covers less than in `buffer`. Rejected with a blocking guard gate on the route.
    Window,
}

/// Predicate over a request's [`Features`]. Every present field is an AND-constraint; absent
/// fields are wildcards.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Match {
    /// Require a specific calling agent.
    #[serde(default)]
    pub agent: Option<String>,
    /// Require the subagent to be one of these (or this one, if a bare string).
    #[serde(default)]
    pub subagent: Option<StringOrVec>,
    /// Require a specific task kind.
    #[serde(default)]
    pub task_kind: Option<TaskKind>,
    /// Reserved: rejected by [`Config::parse`], because nothing sets [`Features::language`] on a
    /// request and a route that names one could never fire.
    #[serde(default)]
    pub language: Option<StringOrVec>,
    /// Require what the agent says this request is: `main`, `subagent`, `workflow`,
    /// `compaction`, `auxiliary` or `unknown`.
    #[serde(default)]
    pub request_class: Option<RequestClass>,
    /// Require a kind of spawned agent: `explore`, `plan`, `general-purpose`, `custom`,
    /// `teammate`, `fork` or `review`.
    #[serde(default)]
    pub agent_type: Option<AgentType>,
    /// Require the model name the client asked for: exact, or a prefix ending in `*`.
    #[serde(default)]
    pub client_model: Option<String>,
}

impl Match {
    /// Whether `f` satisfies every present constraint.
    #[must_use]
    pub fn matches(&self, f: &Features) -> bool {
        if let Some(agent) = &self.agent
            && f.agent.as_deref() != Some(agent.as_str())
        {
            return false;
        }
        if let Some(subs) = &self.subagent {
            match &f.subagent {
                Some(s) if subs.contains(s) => {}
                _ => return false,
            }
        }
        if let Some(tk) = self.task_kind
            && f.task_kind != tk
        {
            return false;
        }
        if let Some(langs) = &self.language {
            match &f.language {
                Some(l) if langs.contains(l) => {}
                _ => return false,
            }
        }
        if let Some(class) = self.request_class
            && f.request_class != class
        {
            return false;
        }
        if let Some(kind) = self.agent_type
            && f.agent_type != Some(kind)
        {
            return false;
        }
        if let Some(pattern) = &self.client_model {
            let Some(model) = &f.client_model else {
                return false;
            };
            let hit = match pattern.strip_suffix('*') {
                Some(prefix) => model.starts_with(prefix),
                None => model == pattern,
            };
            if !hit {
                return false;
            }
        }
        true
    }
}

/// Per-route cache-aware session pinning policy (ADR 0020).
///
/// Absent (the default) = today's per-request routing: every request independently selects
/// a start rung through the bandit/prior/promotion chain. Byte-identical receipts for
/// existing configs — the `session_pin` field on [`crate::trace::Trace`] is `None` unless
/// a `[route.session]` block is present and `policy = "pin"`.
///
/// # Config constraint
/// `policy = "pin"` on a route is incompatible with:
/// - `[escalation.session_promotion]` (they are two independent session-affinity mechanisms)
/// - `[escalation.speculation] > 0` (parallel arms cannot agree on a single pin)
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionConfig {
    /// Routing policy for this route's sessions.
    pub policy: SessionPolicy,
    /// Safety margin applied to the break-even calls estimate. `0.5` means the session must have
    /// 50% more calls remaining than break-even before a switch is authorised. Must be ≥ 0.
    /// Default `0.5`.
    #[serde(default = "default_session_safety_margin")]
    pub safety_margin: f64,
    /// Override for the expected remaining calls. When absent, the pinner estimates it from a
    /// running mean of calls-per-turn for this session.
    #[serde(default)]
    pub expected_remaining_calls: Option<f64>,
    /// Which events trigger a rung upgrade mid-session. Default `["gate_fail"]`.
    #[serde(default = "default_upgrade_on")]
    pub upgrade_on: Vec<UpgradeSignal>,
    /// When to consider a rung downgrade. Default `at_turn_boundary`.
    #[serde(default)]
    pub downgrade: DowngradePolicy,
}

fn default_session_safety_margin() -> f64 {
    0.5
}
fn default_upgrade_on() -> Vec<UpgradeSignal> {
    vec![UpgradeSignal::GateFail]
}

/// High-level session routing policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionPolicy {
    /// Re-evaluate the cheapest rung on every request (the default when no `[route.session]`
    /// block is present).
    PerRequest,
    /// Latch to the first rung that passes gates; switch only when cache arithmetic authorises it.
    Pin,
}

/// When to consider downgrading to a cheaper rung.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DowngradePolicy {
    /// Consider a downgrade only at a detected turn boundary (`turn_boundary = true` feature).
    #[default]
    AtTurnBoundary,
    /// Never downgrade; pin is strictly non-decreasing.
    Never,
}

/// Signals that authorise raising the pinned rung.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpgradeSignal {
    /// A gate failure on the pinned rung triggers an escalation; the session re-pins to the rung
    /// that passed.
    GateFail,
    /// Reserved: rejected by [`Config::parse`], because nothing acts on it.
    RepeatToolErrors,
}

/// A field that accepts either a single string or a list of strings in TOML/JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StringOrVec {
    /// A single value.
    One(String),
    /// A set of values.
    Many(Vec<String>),
}

impl StringOrVec {
    /// Whether `needle` is contained in this value.
    #[must_use]
    pub fn contains(&self, needle: &str) -> bool {
        match self {
            StringOrVec::One(s) => s == needle,
            StringOrVec::Many(v) => v.iter().any(|s| s == needle),
        }
    }
}

/// What to do when a spend cap is hit (SPEC §8.4 — never brick the customer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnExhausted {
    /// Serve the best attempt seen so far (default).
    #[default]
    ServeBestAttempt,
    /// Return a structured error instead of serving.
    Error,
}

/// Spend caps. `None` means "no cap". A cap must be a finite number `>= 0`.
///
/// Spend is what receipts record (model attempts plus gate costs), plus the worst case of any call
/// whose usage was never read. Shadow, paired-challenger and probe calls are measurement: they count
/// against `per_day_usd` and no other cap. All caps are enforced
/// **per process**; with `FIRSTPASS_REPLICAS` = N the proxy divides the session and day caps by N (ADR
/// 0022). A restart reads today's settled spend back from the store.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    /// Max USD per single request (across all rungs + gates).
    #[serde(default)]
    pub per_request_usd: Option<f64>,
    /// Max USD per session (`x-firstpass-session`, an agent session header, or a hash of the
    /// conversation prefix) within a tenant, on enforce and observe passthrough. A request with
    /// no session is a session of its own. A session idle for 24 h starts over. A caller that
    /// changes its session id gets a new budget; `per_day_usd` is the backstop.
    #[serde(default)]
    pub per_session_usd: Option<f64>,
    /// Max USD per caller credential per UTC day, on enforce and observe passthrough
    /// (requests with no credential share one budget per tenant). Virtual-key requests are capped
    /// by their own key and team budgets instead.
    #[serde(default)]
    pub per_day_usd: Option<f64>,
    /// Behaviour when a cap stops escalation. A request that has no attempt to serve (refused
    /// before the first call, including every observe-passthrough refusal) is rejected with 402
    /// whatever this says.
    #[serde(default)]
    pub on_exhausted: OnExhausted,
}

/// Most distinct agent ids tracked per session; the ceiling for `max_agents_per_session`.
pub const MAX_TRACKED_AGENTS: u32 = 256;

/// `[breaker]`: deterministic circuit breakers that stop a runaway agent before a money cap does.
/// Every key is optional; an absent key leaves that breaker off. No model is called.
///
/// Applied to enforce and observe passthrough, all inbound dialects, before anything is sent
/// upstream. Session-scoped breakers use the `(tenant, session)` identity `[budget]` uses; a
/// request with no derivable session is exempt from them. State is **per process** and in memory:
/// a session spread over N replicas can reach N times each limit, a restart forgets it, and a session idle for 24 h
/// starts over. A config reload keeps it.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Breaker {
    /// Requests admitted per session; request N+1 trips.
    #[serde(default)]
    pub max_requests_per_session: Option<u32>,
    /// Distinct agent ids (`x-claude-code-agent-id`, else `x-firstpass-subagent`) per session; a
    /// request from agent N+1 trips, already-seen agents keep working. At most
    /// [`MAX_TRACKED_AGENTS`].
    #[serde(default)]
    pub max_agents_per_session: Option<u32>,
    /// Agent nesting depth from `x-claude-code-parent-agent-id` links; depth N+1 trips. An agent
    /// with no parent, or one this process has not seen, is depth 1.
    #[serde(default)]
    pub max_agent_depth: Option<u32>,
    /// Trips when the conversation ends in N (at least 2) identical failed tool calls.
    #[serde(default)]
    pub max_repeat_tool_calls: Option<u32>,
    /// Trips when the estimated input size exceeds N. The estimate is the request body's byte
    /// length, the same upper bound `[budget]` reserves with: real token counts are typically
    /// several times smaller, and inline images inflate it further.
    #[serde(default)]
    pub max_context_bytes: Option<u64>,
    /// Whether a trip refuses the request or only records it.
    #[serde(default)]
    pub on_trip: crate::trace::BreakerAction,
}

impl Breaker {
    /// Whether any breaker needs a session.
    #[must_use]
    pub const fn session_scoped(&self) -> bool {
        self.max_requests_per_session.is_some()
            || self.max_agents_per_session.is_some()
            || self.max_agent_depth.is_some()
    }

    /// Whether any breaker is on.
    #[must_use]
    pub const fn any(&self) -> bool {
        self.session_scoped()
            || self.max_repeat_tool_calls.is_some()
            || self.max_context_bytes.is_some()
    }

    fn validate(&self) -> Result<()> {
        let max = u64::from(u32::MAX);
        for (key, value, lo, hi) in [
            (
                "max_requests_per_session",
                self.max_requests_per_session.map(u64::from),
                1,
                max,
            ),
            (
                "max_agents_per_session",
                self.max_agents_per_session.map(u64::from),
                1,
                u64::from(MAX_TRACKED_AGENTS),
            ),
            (
                "max_agent_depth",
                self.max_agent_depth.map(u64::from),
                1,
                max,
            ),
            // 1 would refuse after any single failed call, which is not a repeat.
            (
                "max_repeat_tool_calls",
                self.max_repeat_tool_calls.map(u64::from),
                2,
                max,
            ),
            ("max_context_bytes", self.max_context_bytes, 1, u64::MAX),
        ] {
            if value.is_some_and(|v| v < lo || v > hi) {
                return Err(Error::InvalidConfig(format!(
                    "[breaker] {key} must be between {lo} and {hi}"
                )));
            }
        }
        Ok(())
    }
}

/// Escalation limits and session-level promotion.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Escalation {
    /// Hard ceiling on rungs climbed within one request.
    #[serde(default = "default_max_rungs")]
    pub max_rungs_per_request: u32,
    /// Same-rung retries of an upstream HTTP 429 before failing over to the next rung. `0`
    /// fails over at once. `@batch` rungs are never retried (a resubmit could bill twice).
    #[serde(default = "default_rate_limit_retries")]
    pub rate_limit_retries: u32,
    /// Most time one rung may spend waiting between those retries. A wait (the upstream's
    /// `retry-after`, else exponential backoff) that would exceed it fails over instead.
    #[serde(default = "default_rate_limit_max_wait_ms")]
    pub rate_limit_max_wait_ms: u64,
    /// Optionally start higher for the rest of a session that keeps failing.
    #[serde(default)]
    pub session_promotion: Option<SessionPromotion>,
    /// Prefetch depth: fire this many rungs ahead concurrently to trade wasted spend for latency.
    /// `0` (default) is serial — one call at a time. The served result is identical either way.
    #[serde(default)]
    pub speculation: u32,
    /// Calibrated conformal serve threshold: a rung is served iff its aggregate gate score is
    /// `>=` this value (SPEC §10.1). `None` (default) keeps the original rule — serve iff the
    /// aggregate gate verdict is `Pass` — byte-identical to today.
    #[serde(default)]
    pub serve_threshold: Option<f64>,
    /// Online/adaptive conformal (Gibbs-Candès ACI): when set, the serve threshold is tracked
    /// **live** from deferred feedback instead of held fixed, so served-failure stays at target under
    /// distribution shift. `None` (default) uses the fixed `serve_threshold` above — byte-identical.
    #[serde(default)]
    pub adaptive: Option<AdaptiveConfig>,
    /// Anytime-valid risk control (ADR 0011). Takes precedence over `adaptive` once it certifies.
    #[serde(default)]
    pub eprocess: Option<EProcessConfig>,
    /// Route tool-calling / multimodal requests through enforce (ADR 0005). **Default `true`**:
    /// agent traffic — the target workload — is gated out of the box. A per-request fidelity
    /// guard still applies: structured content only routes when every ladder rung's provider
    /// carries it verbatim (Anthropic-dialect today); otherwise the request falls back to
    /// transparent observe passthrough rather than risking corruption. Set `false` to restore
    /// the pre-ADR-0005 behavior (structured requests always pass through un-gated).
    #[serde(default = "default_enforce_structured")]
    pub enforce_structured: bool,
    /// UCB1 start-rung bandit: learn which rung to START the ladder on per request context, to
    /// cut expected cost by skipping rungs that almost always fail for this context. `None`
    /// (default) starts every request at rung 0 — byte-identical to today. Prediction may only
    /// choose where the ladder STARTS; gating, escalation, and serving are untouched.
    #[serde(default)]
    pub bandit: Option<BanditConfig>,
    /// Last-resort context condensing. `None` (default) = a conversation that overflows every
    /// rung's context window fails, which is today's behaviour.
    ///
    /// Deliberately not a general trimming knob: condensing routinely would mean the gate verifies
    /// an answer produced from a prompt the client never sent, and the receipt would attest to a
    /// decision about a different question than the one asked. This fires only once the ladder is
    /// exhausted, where the choice is no longer "faithful vs degraded" but "degraded vs failed".
    #[serde(default)]
    pub condense: Option<CondenseConfig>,
    /// Insert Anthropic prompt-cache breakpoints on the stable prefix (system + tools).
    /// `false` (default) = today's behaviour: whatever the caller sent, unchanged.
    ///
    /// Opt-in because it is a bet on your traffic, not a free optimisation. A cache write costs
    /// 1.25x base input and a read 0.1x, so roughly one reuse of the prefix covers the premium and
    /// everything after it saves heavily. A long agent session with a fixed system prompt and tool
    /// set reuses constantly; single-shot traffic never does, and pays a 25% surcharge on the
    /// prefix for nothing.
    #[serde(default)]
    pub prompt_cache: bool,
    /// Replay a previously **verified** answer for an identical prompt, skipping the ladder
    /// entirely. `None` (default) = every request runs the ladder, byte-identical to today.
    ///
    /// Unlike an ordinary response cache, an entry is written only when the receipt shows the
    /// request was served on a passing verdict — so a hit cannot serve something that was never
    /// proven. The receipt records `served_from: cache` and `cache_source`, naming the decision
    /// whose gate passed.
    #[serde(default)]
    pub verified_cache: Option<VerifiedCacheConfig>,
    /// Speculative-deferral band: when set (and the bandit has a warm gate-pass estimate for
    /// the chosen start rung), speculative prefetch fires **only** when that estimate falls
    /// inside `[low, high]` — the marginal zone where the next rung is *probably but not
    /// certainly* needed, which is where parallel spend buys the most latency (speculative
    /// cascades). Outside the band (confident pass or confident fail-through) requests run
    /// serial and the speculative tokens are saved. `None` (default) = `speculation` applies
    /// unconditionally, byte-identical to today. No bandit / cold context ⇒ band inapplicable
    /// ⇒ configured `speculation` applies.
    #[serde(default)]
    pub speculation_band: Option<[f64; 2]>,
    /// Epsilon-greedy start-rung exploration: randomise a fraction of start-rung choices and
    /// record propensities so IPS/SNIPS off-policy estimates are valid. `None` (default) →
    /// deterministic policy — byte-identical to today. See [`ExplorationConfig`].
    #[serde(default)]
    pub exploration: Option<ExplorationConfig>,
    /// Randomized session-level audit slice (ADR 0019 §D). Absent (the default) marks nothing.
    #[serde(default)]
    pub audit: Option<crate::rollout::AuditConfig>,
    /// Shadow probe (ADR 0008 Phase 1): measure the k-sample gate-pass-count signal on a
    /// sampled fraction of enforce requests without changing serving or the served cost.
    /// `None` (default) = off = zero extra provider calls = byte-identical to today.
    #[serde(default)]
    pub probe: Option<ProbeConfig>,
    /// Per-query gate-pass predictor (ADR 0008 Phase 2): a learned `P(gate-pass | rung,
    /// features)` model, trained online from receipts and recorded on the receipt in shadow.
    /// `None` (default) = off = byte-identical to today (no predictor, no `predicted_pass`).
    #[serde(default)]
    pub predictor: Option<PredictorConfig>,
    /// Verified predictive routing: an optional pre-generation decision-model **prior** over
    /// which ladder rung is the least capable one that fully handles this request, fed into the
    /// existing start-rung expected-cost argmin as `P(pass | rung)`. `None` (default) = off =
    /// byte-identical to today — no extra call, no `decision_prior` on the trace. The gate still
    /// verifies every output regardless of the prior; a failed rung is never served.
    #[serde(default)]
    pub prior: Option<PriorConfig>,
    /// Elastic verification (ADR 0008 Phase 3): skip the named expensive gates on a serve when the
    /// cheap **visible** gate score clears the conformally-calibrated threshold λ. `None` (default)
    /// runs every gate on every serve — byte-identical to today's uniform verification. See
    /// [`ElasticConfig`].
    #[serde(default)]
    pub elastic: Option<ElasticConfig>,
}

/// Per-query gate-pass predictor configuration (ADR 0008 Phase 2). The model is an online
/// logistic regression (`firstpass_core::predictor::PassPredictor`) trained from the trace
/// store. Its prediction is recorded on the receipt in **shadow** — it does not change routing
/// in this phase; whether it is good enough to act on is decided offline (`firstpass
/// predictor-eval`).
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictorConfig {
    /// SGD learning rate, in `(0, 1]`. Validated by [`Config::parse`].
    #[serde(default = "default_predictor_lr")]
    pub lr: f64,
    /// L2 shrinkage on the weights (bias excluded), `>= 0`. Validated by [`Config::parse`].
    #[serde(default = "default_predictor_l2")]
    pub l2: f64,
}

fn default_predictor_lr() -> f64 {
    0.05
}

fn default_predictor_l2() -> f64 {
    1e-4
}

/// Verified predictive routing config: a pre-generation decision-model **prior** (TypeSafe's
/// Jev today — `provider` is a discriminator on purpose, so a future second provider is an
/// additive match arm, not a breaking rename) that answers, per query, "which is the least
/// capable ladder rung that fully and correctly handles this?" The answer's probabilities become
/// a `P(pass | rung)` prior fed into the existing start-rung expected-cost argmin
/// ([`crate::prior::cumulative_pass`]).
///
/// This is a PRIOR, not a verifier: the enforce gate still runs on every served attempt exactly
/// as before. A confident prior can only change *where the ladder starts*, never whether a
/// failing output is served. `None` (default) = off = byte-identical to today.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriorConfig {
    /// Decision-model provider. Only `"typesafe"` is built in today; validated by
    /// [`Config::parse`].
    pub provider: String,
    /// Model name passed to the provider's API.
    #[serde(default = "default_prior_model")]
    pub model: String,
    /// Env var naming the API key. Read once at startup; never logged, never put on the trace.
    #[serde(default = "default_prior_api_key_env")]
    pub api_key_env: String,
    /// Provider API base URL.
    #[serde(default = "default_prior_base_url")]
    pub base_url: String,
    /// Hard timeout for the prior call. A timeout or any other error fails open (no prior for
    /// this request, `decision_prior` absent, start rung falls back to the prior-free choice) —
    /// this is a cost hint, never a serving dependency.
    #[serde(default = "default_prior_timeout_ms")]
    pub timeout_ms: u64,
    /// Beta pseudo-count weight: how many observations the prior is worth relative to the
    /// bandit's own learned counts at a context. Higher = the prior dominates longer before
    /// real data overrides it. Must be finite and `> 0`; validated by [`Config::parse`].
    #[serde(default = "default_prior_strength")]
    pub strength: f64,
    /// Ladder rung names, in the same order as the route's `ladder`, used as the choice
    /// question's criteria labels (`r0`, `r1`, ... map to `rungs[0]`, `rungs[1]`, ...). Must be
    /// non-empty and match the length of every enforce route's ladder; validated by
    /// [`Config::parse`].
    pub rungs: Vec<String>,
}

fn default_prior_model() -> String {
    "jev-latest".to_owned()
}

fn default_prior_api_key_env() -> String {
    "TYPESAFE_API_KEY".to_owned()
}

fn default_prior_base_url() -> String {
    "https://api.typesafe.ai".to_owned()
}

fn default_prior_timeout_ms() -> u64 {
    150
}

fn default_prior_strength() -> f64 {
    10.0
}

/// Config for anytime-valid risk control ([`crate::eprocess::EProcessRiskControl`], ADR 0011).
///
/// Opt-in and additive. Absent, the router behaves exactly as before. Present, the certified
/// threshold takes precedence over `[escalation.adaptive]` **once something is certified** — before
/// that it contributes nothing, because a controller that has proven nothing must not hand out a
/// number.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EProcessConfig {
    /// Target served-failure rate the bound holds to.
    pub alpha: f64,
    /// Family-wise error budget, across every grid threshold and every round jointly.
    pub delta: f64,
    /// Betting fraction. Clamped internally so a large value cannot annihilate a threshold.
    #[serde(default = "default_bet")]
    pub bet: f64,
    /// Candidate thresholds. Kept small on purpose: the Bonferroni crossing level is `n/delta`, so
    /// evidence required per threshold grows linearly in grid size.
    #[serde(default = "default_grid")]
    pub grid: Vec<f64>,
}

fn default_bet() -> f64 {
    0.5
}

/// A 21-point grid over `[0,1]`. Fine enough to pick a useful threshold, coarse enough that the
/// Bonferroni correction stays affordable.
fn default_grid() -> Vec<f64> {
    (0..=20).map(|i| f64::from(i) / 20.0).collect()
}

/// Config for online/adaptive conformal serving ([`crate::conformal::AdaptiveConformal`]).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveConfig {
    /// Target served-failure rate the online loop holds to.
    pub alpha: f64,
    /// Step size (default 0.02) — larger tracks shift faster but noisier.
    #[serde(default = "default_adaptive_gamma")]
    pub gamma: f64,
}

fn default_adaptive_gamma() -> f64 {
    0.02
}

/// `challenger` as one table or an array of tables. A visitor rather than an untagged enum, so an
/// unknown or missing key still names itself in the error.
fn one_or_many_challengers<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<crate::rollout::Challenger>, D::Error> {
    use serde::de::value::{MapAccessDeserializer, SeqAccessDeserializer};
    struct OneOrMany;
    impl<'de> serde::de::Visitor<'de> for OneOrMany {
        type Value = Vec<crate::rollout::Challenger>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a [route.challenger] table or [[route.challenger]] tables")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            map: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            Deserialize::deserialize(MapAccessDeserializer::new(map)).map(|c| vec![c])
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            Deserialize::deserialize(SeqAccessDeserializer::new(seq))
        }
    }
    d.deserialize_any(OneOrMany)
}

/// Rules for several challengers on one route. A single challenger always passes.
fn validate_challenger_family(
    family: &[crate::rollout::Challenger],
) -> std::result::Result<(), String> {
    let [head, rest @ ..] = family else {
        return Ok(());
    };
    if rest.is_empty() {
        return Ok(());
    }
    if family.iter().any(|c| !c.is_paired()) {
        return Err(
            "several challengers on one route all need mode = \"paired\": live mode splits \
             sessions between two arms"
                .to_owned(),
        );
    }
    #[expect(clippy::float_cmp, reason = "the operator must write the same number")]
    if rest.iter().any(|c| c.alpha != head.alpha) {
        return Err(
            "every [[route.challenger]] on a route must set the same alpha: it is the \
                    family-wise error rate they share"
                .to_owned(),
        );
    }
    for (i, c) in family.iter().enumerate() {
        if family[..i].iter().any(|o| o.ladder == c.ladder) {
            return Err(format!(
                "two [[route.challenger]] tables have the same ladder {:?}",
                c.ladder
            ));
        }
    }
    Ok(())
}

/// Epsilon-greedy start-rung exploration: a fraction `epsilon` of requests start at a
/// uniformly-random rung so that propensities are logged and IPS/SNIPS off-policy estimates
/// are valid (Horvitz-Thompson 1952; SNIPS: Swaminathan & Joachims 2015). The bandit still
/// observes all gate verdicts — including from exploration draws — so learning is uninterrupted.
///
/// Every request under this policy records `policy.propensity` in the trace: the probability the
/// logging policy had of choosing the start rung it actually chose. Old traces (before this field
/// was added) serialize byte-identically (propensity is omitted when `None`). It is also omitted
/// when some rung could not run for the request, since the rung drawn may not be the one that ran.
///
/// Absent (default) → deterministic policy — no exploration, no propensity recorded,
/// byte-identical to today.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExplorationConfig {
    /// Fraction of requests routed to a uniformly-random start rung instead of the greedy
    /// choice. Must be finite and in `(0, 0.5]`; validated by [`Config::parse`].
    /// A small `epsilon` (0.05–0.1) is usually enough: it keeps learning alive and makes
    /// IPS/SNIPS estimates valid at low cost in exploration waste.
    pub epsilon: f64,
}

/// Shadow-probe configuration (ADR 0008 Phase 1): measure the validated k-sample
/// gate-pass-count signal on a sampled fraction of requests WITHOUT changing serving.
///
/// **Cost caveat**: `sample_rate × k` extra model calls (at the `start_rung` model) per
/// sampled request — measurement only, nothing served changes. Default absent = off = zero
/// extra provider calls, byte-identical to today. Enable only when you want to collect the
/// regime signal for offline analysis.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeConfig {
    /// Number of parallel probe samples per request. Must be in `[2, 8]`; validated by
    /// [`Config::parse`]. Each sample is one model call at the `start_rung` model.
    pub k: u32,
    /// Fraction of requests that trigger the probe, in `[0, 1]`. `0.0` = never; `1.0` = always.
    /// Must be finite; validated by [`Config::parse`].
    pub sample_rate: f64,
}

/// Elastic-verification serving config (ADR 0008 Phase 3). When present, the gates named in
/// `expensive_gates` are treated as *skippable*: a rung serves without running them when the
/// **visible** (cheap, always-run) gate score is `>= lambda` — the elastic three-regime rule,
/// validated offline (`firstpass-bench --elastic`, artifact `docs/benchmarks/elastic-validation.txt`).
///
/// The load-bearing invariant (ADR 0008): the un-verified serves carry the *same* distribution-free
/// served-failure bound as the verified ones **only when `lambda` was conformally calibrated on
/// representative data and the workload has not drifted**. `lambda` is therefore operator-supplied
/// from a calibration run — obtain it from `firstpass calibrate` / the offline `--elastic` harness,
/// never hand-tuned. `alpha`/`delta`/`calibration_id` are recorded verbatim on every skip receipt so
/// an auditor can check the bound held against realized deferred outcomes.
///
/// Default-off: absent config = today's uniform cascade, byte-identical. Applies to the serial
/// engine only; if `speculation > 0` is also configured the expensive gates still run (conservative
/// — running more gates never weakens the bound).
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ElasticConfig {
    /// Gate ids that may be skipped when the visible signal clears `lambda`. Ids **not** listed
    /// here are "visible" (cheap, e.g. `non-empty`/`json-valid`/`schema`) and always run — they are
    /// the probe signal. Must be non-empty; validated by [`Config::parse`].
    pub expensive_gates: Vec<String>,
    /// Calibrated skip threshold λ: serve without the expensive gates iff the visible gate score is
    /// `>= lambda`. Must be finite and in `[0, 1]`; validated by [`Config::parse`].
    pub lambda: f64,
    /// Target served-failure rate α the λ was calibrated at. Recorded on every skip receipt for
    /// audit; not enforced per-request (the calibration already baked it into λ).
    #[serde(default)]
    pub alpha: Option<f64>,
    /// Confidence level (1−δ) the λ was calibrated at. Recorded on every skip receipt for audit.
    #[serde(default)]
    pub delta: Option<f64>,
    /// Provenance id of the calibration run that produced λ. Recorded on every skip receipt so the
    /// skip traces back to the exact conformal calibration that authorized it.
    #[serde(default)]
    pub calibration_id: Option<String>,
}

/// Last-resort context condensing (§8.4). See [`Escalation::condense`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CondenseConfig {
    /// Opening turns to keep — usually where the task definition lives.
    #[serde(default = "default_condense_keep_head")]
    pub keep_head: usize,
    /// Closing turns to keep — the live thread.
    #[serde(default = "default_condense_keep_tail")]
    pub keep_tail: usize,
}

const fn default_condense_keep_head() -> usize {
    2
}

const fn default_condense_keep_tail() -> usize {
    6
}

/// Verified-response cache (§8.4). See [`Escalation::verified_cache`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifiedCacheConfig {
    /// How long a proven answer stays replayable.
    ///
    /// A proof has a shelf life: the model, the gate, and the world all move. Short by default
    /// because replaying a stale answer confidently is worse than paying to re-derive it.
    #[serde(default = "default_cache_ttl_secs")]
    pub ttl_secs: u64,
    /// Hard cap on entries; oldest evicted first. In-process store only — a Redis-backed cache is
    /// bounded by its TTL and the server's own eviction policy.
    #[serde(default = "default_cache_max_entries")]
    pub max_entries: usize,
    /// Redis URL for a **shared** cache across replicas. Absent (default) = in-process only.
    ///
    /// Without it the cache is per-replica: behind N instances the same answer is cached N times
    /// over, the hit rate drops roughly by N, and — the part that matters — a retraction only
    /// reaches the replica that received the feedback, leaving the other N-1 serving an answer
    /// that has been disproven.
    ///
    /// Requires the `redis-cache` build feature. Configuring a URL without it is rejected at
    /// startup rather than silently ignored: a cache that quietly stays per-replica looks
    /// identical to one that is working.
    #[serde(default)]
    pub redis_url: Option<String>,
    /// What the cache key hashes. `"raw"` (default) = the raw request bytes, exactly as before.
    /// `"canonical"` = the canonical JSON of the parsed body minus transport-only fields (see
    /// `firstpass_proxy::verified_cache::TRANSPORT_ONLY_FIELDS`), so key order and `stream` do
    /// not split otherwise identical requests. A body that is not JSON falls back to raw.
    #[serde(default)]
    pub key: CacheKeyMode,
    /// Similarity lookup with re-gating (ADR 0016). Absent (default) = off. See
    /// [`SimilarCacheConfig`].
    #[serde(default)]
    pub similar: Option<SimilarCacheConfig>,
}

/// `[escalation.verified_cache.similar]` — serve a cached answer for a *near-identical* prompt, but
/// only after the route's gates are re-run against that answer for the new request.
///
/// Lexical, not semantic: Jaccard similarity over word 3-shingles of the final user message. Two
/// requests are comparable only when everything except that message's text is identical.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimilarCacheConfig {
    /// Minimum Jaccard similarity, in `(0, 1]`. Required: there is no safe default for "how alike
    /// is alike enough".
    pub threshold: f64,
    /// Cap on cached entries compared per lookup (most recent first). Bounds lookup cost.
    #[serde(default = "default_similar_max_candidates")]
    pub max_candidates: usize,
}

const fn default_similar_max_candidates() -> usize {
    256
}

impl SimilarCacheConfig {
    /// # Errors
    /// A message naming the bad field when `threshold` is not in `(0, 1]` or `max_candidates` is 0.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if !(self.threshold > 0.0 && self.threshold <= 1.0) {
            return Err(format!(
                "[escalation.verified_cache.similar] threshold must be in (0, 1], got {}",
                self.threshold
            ));
        }
        if self.max_candidates == 0 {
            return Err(
                "[escalation.verified_cache.similar] max_candidates must be >= 1".to_owned(),
            );
        }
        Ok(())
    }
}

/// How [`VerifiedCacheConfig::key`] derives the cache key.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheKeyMode {
    /// Salted hash of the raw body bytes (the receipt's `prompt_hash`).
    #[default]
    Raw,
    /// Salted hash of the canonical JSON of the body without transport-only fields.
    Canonical,
}

const fn default_cache_ttl_secs() -> u64 {
    15 * 60
}

const fn default_cache_max_entries() -> usize {
    10_000
}

/// Config for the UCB1 start-rung bandit (`firstpass_proxy::bandit::StartRungBandit`).
///
/// Absent (`None`) → start every request at rung 0 (byte-identical to today).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BanditConfig {
    /// Minimum total gate-verdict observations in a context bucket before the bandit's
    /// prediction kicks in. Below this, every request starts at rung 0 (cold-start safety).
    #[serde(default = "default_bandit_min_observations")]
    pub min_observations: usize,
    /// UCB1 exploration constant `c` (Auer et al. 2002). Higher values explore more; 1.0 is the
    /// theoretical default. Must be finite and `>= 0`; validated by [`Config::parse`].
    #[serde(default = "default_bandit_exploration")]
    pub exploration: f64,
    /// Selection algorithm. `"ucb1"` (default) is deterministic and auditable; `"thompson"`
    /// samples Beta posteriors — stochastic by nature, so every decision logs a non-degenerate
    /// propensity (clean IPS/SNIPS/DR off-policy estimates without the epsilon overlay) and
    /// pairs with `discount` for non-stationary traffic.
    #[serde(default)]
    pub algorithm: BanditAlgorithm,
    /// Per-observation multiplicative decay of a context's counts, in `(0, 1]`. `1.0`
    /// (default) = no forgetting. `0.99` adapts to model churn / workload drift at the cost
    /// of a slightly noisier estimate. Validated by [`Config::parse`].
    #[serde(default = "default_bandit_discount")]
    pub discount: f64,
}

/// Start-rung bandit selection algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BanditAlgorithm {
    /// Deterministic UCB1 (Auer et al. 2002).
    #[default]
    Ucb1,
    /// Thompson sampling with Beta posteriors (Chapelle & Li 2011).
    Thompson,
}

fn default_bandit_discount() -> f64 {
    1.0
}

fn default_bandit_min_observations() -> usize {
    50
}

fn default_bandit_exploration() -> f64 {
    1.0
}

const fn default_rate_limit_retries() -> u32 {
    2
}

const fn default_rate_limit_max_wait_ms() -> u64 {
    3_000
}

const fn default_max_rungs() -> u32 {
    3
}

/// Structured (tools/images) enforce is on by default — the fidelity guard in the proxy keeps
/// it safe (verbatim-carry rungs only).
fn default_enforce_structured() -> bool {
    true
}

impl Default for Escalation {
    fn default() -> Self {
        Self {
            max_rungs_per_request: default_max_rungs(),
            rate_limit_retries: default_rate_limit_retries(),
            rate_limit_max_wait_ms: default_rate_limit_max_wait_ms(),
            session_promotion: None,
            speculation: 0,
            serve_threshold: None,
            adaptive: None,
            eprocess: None,
            enforce_structured: default_enforce_structured(),
            speculation_band: None,
            bandit: None,
            condense: None,
            prompt_cache: false,
            verified_cache: None,
            exploration: None,
            audit: None,
            probe: None,
            predictor: None,
            prior: None,
            elastic: None,
        }
    }
}

/// "After N failures within a window, promote this session's starting rung."
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionPromotion {
    /// Failure count that triggers promotion.
    pub after_failures: u32,
    /// Sliding window, e.g. `"30m"`. Also the idle TTL: a session untouched for this long forgets
    /// its promotion, so a reused session id never inherits a stale rung.
    pub window: String,
    /// Re-probe one rung below the promotion every `probe_every` turns.
    ///
    /// Without this, promotion is a **ratchet**: a session that escalates once stays expensive for
    /// its whole life, so every later turn — including the trivial ones — pays the higher rung.
    /// The periodic probe is the only way a promotion comes back down. `1` re-probes every turn
    /// (promotion effectively off); large values approach a permanent ratchet.
    #[serde(default = "default_promotion_probe_every")]
    pub probe_every: u32,
    /// Hard cap on tracked sessions; oldest evicted first. A routing optimisation must never be
    /// able to exhaust memory on a proxy under load. In-process only — a Redis-backed store is
    /// bounded by its TTL and the server's own eviction policy, and a per-replica cap on a shared
    /// store would have each replica evicting the others' sessions.
    #[serde(default = "default_promotion_max_sessions")]
    pub max_sessions: usize,
    /// Redis URL for promotion state shared across replicas. Absent (default) = in-process only.
    ///
    /// Without it, promotion fragments behind a load balancer: a session that escalated on one
    /// replica starts cold on the next, so the escalation tax this exists to remove is paid again
    /// on roughly (N-1)/N of turns — configured, reporting nothing wrong, doing a fraction of its
    /// job. Requires the `redis-cache` build feature.
    #[serde(default)]
    pub redis_url: Option<String>,
}

const fn default_promotion_probe_every() -> u32 {
    // Every 5th turn probes one rung down: quick enough to recover from an over-promotion, rare
    // enough that the escalation tax is still mostly avoided.
    5
}

const fn default_promotion_max_sessions() -> usize {
    10_000
}

impl SessionPromotion {
    /// Parse [`SessionPromotion::window`] into a [`Duration`].
    ///
    /// # Errors
    /// Returns [`Error::BadDuration`] if the window is not `<int><unit>` with unit in `s`/`m`/`h`/`d`.
    pub fn window_duration(&self) -> Result<Duration> {
        parse_window(&self.window)
    }
}

/// Parse a compact duration like `30m`, `2h`, `90s`, `1d`.
///
/// # Errors
/// Returns [`Error::BadDuration`] if `s` is not `<int><unit>` with unit in `s`/`m`/`h`/`d`.
pub fn parse_window(s: &str) -> Result<Duration> {
    let s = s.trim();
    let split = s
        .find(|c: char| c.is_ascii_alphabetic())
        .ok_or_else(|| Error::BadDuration(s.to_owned()))?;
    let (num, unit) = s.split_at(split);
    let n: u64 = num
        .trim()
        .parse()
        .map_err(|_| Error::BadDuration(s.to_owned()))?;
    let secs = match unit {
        "s" => n,
        "m" => n.saturating_mul(60),
        "h" => n.saturating_mul(3600),
        "d" => n.saturating_mul(86_400),
        _ => return Err(Error::BadDuration(s.to_owned())),
    };
    Ok(Duration::from_secs(secs))
}

/// A parsed `provider/model` reference. The provider is the text before the first `/`; the model is
/// all of the rest, so it may hold more (`openrouter/anthropic/claude-sonnet-5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRef {
    /// Provider segment, e.g. `anthropic`.
    pub provider: String,
    /// Model segment, e.g. `claude-haiku-4-5`.
    pub model: String,
}

impl ModelRef {
    /// Parse a `provider/model` string.
    ///
    /// # Errors
    /// Returns [`Error::BadModelRef`] if there is no `/`, a part between slashes is empty, `.` or
    /// `..`, or it holds whitespace or a control character. A provider that puts the model in a
    /// URL allows less: see [`Config::parse`].
    pub fn parse(s: &str) -> Result<Self> {
        let clean = !s.chars().any(|c| c.is_whitespace() || c.is_control())
            && s.split('/').all(|part| !matches!(part, "" | "." | ".."));
        match s.split_once('/') {
            Some((p, m)) if clean => Ok(Self {
                provider: p.to_owned(),
                model: m.to_owned(),
            }),
            _ => Err(Error::BadModelRef(s.to_owned())),
        }
    }
}

const fn default_guardrail_cooldown() -> i64 {
    3_600
}

impl Config {
    /// Parse a TOML configuration document.
    ///
    /// # Errors
    /// Returns [`Error::Config`] on invalid TOML or unknown fields, or [`Error::InvalidConfig`] on
    /// an invalid gate definition (not exactly one of `cmd`/`judge`, a judge threshold outside
    /// `[0,1]`, or a duplicate/blank `id`).
    pub fn parse(toml_str: &str) -> Result<Self> {
        let mut config: Self = toml::from_str(toml_str)?;
        // First, so every check below sees concrete models.
        config.resolve_aliases()?;
        config.validate_models()?;
        // A nonsensical rollout percent must fail loudly at parse: silently clamping it would
        // ramp a different amount of traffic than the operator asked for, and they would only
        // notice via a savings figure that never moved.
        let b = &config.budget;
        for (key, cap) in [
            ("per_request_usd", b.per_request_usd),
            ("per_session_usd", b.per_session_usd),
            ("per_day_usd", b.per_day_usd),
        ] {
            // `nan` compares false against every spend, so it would be a cap that never trips.
            if cap.is_some_and(|c| !c.is_finite() || c < 0.0) {
                return Err(Error::InvalidConfig(format!(
                    "[budget] {key} must be a finite number >= 0"
                )));
            }
        }
        config.breaker.validate()?;
        for (i, route) in config.routes.iter().enumerate() {
            if let Some(n) = route.stream_window_chars {
                if route.stream != StreamMode::Window {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}]: stream_window_chars does nothing without stream = \"window\""
                    )));
                }
                if !(1..=MAX_STREAM_WINDOW_CHARS).contains(&n) {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}]: stream_window_chars must be 1 to {MAX_STREAM_WINDOW_CHARS}, \
                         got {n}"
                    )));
                }
            }
            if route.stream == StreamMode::Window
                && let Some(g) = config
                    .guard
                    .block_on_fail
                    .iter()
                    .find(|g| route.gates.contains(g))
            {
                return Err(Error::InvalidConfig(format!(
                    "route[{i}]: stream = \"window\" sends text before the gates have run, so the \
                     blocking gate {g:?} (guard.block_on_fail) could not withhold it; use \
                     stream = \"buffer\" on this route"
                )));
            }
            // Both parsed for a while and did nothing. The keys stay known so the message can say
            // why, where `unknown field` could not.
            if route.match_.language.is_some() {
                return Err(Error::InvalidConfig(format!(
                    "route[{i}]: match.language can never match: nothing detects a request's \
                     language, so this route would silently never fire; remove the key (match on \
                     agent, subagent, request_class, agent_type or client_model instead)"
                )));
            }
            if let Some(s) = &route.session
                && s.upgrade_on.contains(&UpgradeSignal::RepeatToolErrors)
            {
                return Err(Error::InvalidConfig(format!(
                    "route[{i}]: session.upgrade_on = \"repeat_tool_errors\" is not implemented \
                     and would never upgrade a session; use \"gate_fail\" ([breaker] \
                     max_repeat_tool_calls stops repeated failing calls)"
                )));
            }
            // A `*` anywhere else would be compared literally, so the route would never match.
            if let Some(m) = &route.match_.client_model
                && (m.is_empty() || m.strip_suffix('*').unwrap_or(m).contains('*'))
            {
                return Err(Error::InvalidConfig(format!(
                    "route[{i}]: match.client_model must be a model name, optionally ending in one `*`"
                )));
            }
            // An unknown inline gate id would be skipped at runtime with only a log line, silently
            // removing a check the operator believes is enforcing (e.g. a typo in
            // `tool-args-valid`). Reject it at parse, like an unpriced rung. `deferred_gates` are
            // not checked: they name feedback sources (`/v1/feedback` ids such as `feedback:ci`)
            // that the proxy never runs, so they need no `[[gate]]` block.
            for g in &route.gates {
                if !BUILTIN_GATES.contains(&g.as_str())
                    && !config.gate_defs.iter().any(|d| d.id == *g)
                {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}]: gate {g:?} is neither a built-in ({}) nor defined in a \
                         [[gate]] block",
                        BUILTIN_GATES.join(", ")
                    )));
                }
            }
            if let Some(r) = &route.rollout {
                r.validate()
                    .map_err(|e| Error::InvalidConfig(format!("route[{i}]: {e}")))?;
            }
            if let Some(sh) = &route.shadow {
                sh.validate()
                    .map_err(|e| Error::InvalidConfig(format!("route[{i}]: {e}")))?;
            }
            validate_challenger_family(&route.challenger)
                .map_err(|e| Error::InvalidConfig(format!("route[{i}]: {e}")))?;
            for ch in &route.challenger {
                ch.validate()
                    .map_err(|e| Error::InvalidConfig(format!("route[{i}]: {e}")))?;
                if route.mode != Mode::Enforce {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}]: route.challenger requires mode = \"enforce\" — a challenger \
                         is served through the enforce path, and observe never runs a ladder"
                    )));
                }
                if ch.ladder == route.ladder {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}]: route.challenger.ladder is identical to the route ladder — \
                         both arms would serve the same models and the experiment could prove nothing"
                    )));
                }
                if ch.is_paired() {
                    // A pass-everything gate makes gate-pass non-inferiority meaningless (finding 1
                    // of ADR 0014): if every response passes, the challenger always "wins" and the
                    // test certifies nothing useful. Require at least one gate beyond `non-empty`.
                    let has_meaningful_gate = route.gates.iter().any(|g| g != "non-empty");
                    if !has_meaningful_gate {
                        return Err(Error::InvalidConfig(format!(
                            "route[{i}]: paired challenger mode requires at least one gate other \
                             than `non-empty` (e.g. `json-valid`, a judge, or a test gate) — \
                             a pass-everything gate makes gate-pass non-inferiority meaningless"
                        )));
                    }
                }
            }
            // Session pin validation (ADR 0020).
            if let Some(sc) = &route.session
                && sc.policy == SessionPolicy::Pin
            {
                if !sc.safety_margin.is_finite() || sc.safety_margin < 0.0 {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}]: session.safety_margin must be a finite number >= 0"
                    )));
                }
                if sc
                    .expected_remaining_calls
                    .is_some_and(|v| !v.is_finite() || v <= 0.0)
                {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}]: session.expected_remaining_calls must be > 0"
                    )));
                }
                if config.escalation.speculation > 0 {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}]: session.policy = \"pin\" is incompatible with \
                         escalation.speculation > 0 — parallel arms cannot agree on a \
                         single session pin; set speculation = 0 or remove the session block"
                    )));
                }
                if config.escalation.session_promotion.is_some() {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}]: session.policy = \"pin\" is incompatible with \
                         [escalation.session_promotion] — both are session-affinity mechanisms; \
                         use one or the other"
                    )));
                }
            }
        }
        for g in &config.guard.block_on_fail {
            if !BUILTIN_GATES.contains(&g.as_str()) && !config.gate_defs.iter().any(|d| d.id == *g)
            {
                return Err(Error::InvalidConfig(format!(
                    "guard.block_on_fail: gate {g:?} is neither a built-in ({}) nor defined in a \
                     [[gate]] block",
                    BUILTIN_GATES.join(", ")
                )));
            }
            if config
                .escalation
                .elastic
                .as_ref()
                .is_some_and(|e| e.expensive_gates.contains(g))
            {
                return Err(Error::InvalidConfig(format!(
                    "guard.block_on_fail gate {g:?} is also in escalation.elastic.expensive_gates — \
                     elastic verification could skip a blocking gate"
                )));
            }
        }
        if let Some(g) = &config.guardrail {
            g.validate().map_err(Error::InvalidConfig)?;
        }
        let mut mcp_ids = std::collections::HashSet::new();
        for (i, s) in config.mcp_servers.iter().enumerate() {
            s.validate()
                .map_err(|e| Error::InvalidConfig(format!("mcp_server[{i}]: {e}")))?;
            if !mcp_ids.insert(s.id.as_str()) {
                return Err(Error::InvalidConfig(format!(
                    "mcp_server[{i}]: duplicate id {:?}",
                    s.id
                )));
            }
        }
        if let Some(p) = &config.escalation.session_promotion {
            // `window` is also the idle TTL, so an unparseable one would silently disable expiry.
            p.window_duration()?;
            // probe_every = 0 would make promotion one-way: a session that escalated once stays on
            // the expensive rung for its whole life, including the trivial turns at the end. That
            // is a cost regression an operator would only find in a bill, so it is rejected here
            // rather than quietly coerced to something they did not ask for.
            if p.probe_every == 0 {
                return Err(Error::InvalidConfig(
                    "[escalation.session_promotion] probe_every must be >= 1. It is how a promoted \
                     session ever returns to a cheaper rung; 0 would pin it permanently."
                        .to_owned(),
                ));
            }
            if p.max_sessions == 0 {
                return Err(Error::InvalidConfig(
                    "[escalation.session_promotion] max_sessions must be >= 1".to_owned(),
                ));
            }
        }
        if let Some(sim) = config
            .escalation
            .verified_cache
            .as_ref()
            .and_then(|c| c.similar.as_ref())
        {
            sim.validate().map_err(Error::InvalidConfig)?;
            // A similar hit is only as safe as the re-gate. Response-only gates (`non-empty`,
            // `json-valid`, `schema`, `judge`, ...) cannot tell whether an answer fits a different
            // prompt, so similarity on a route made only of them would serve unchecked answers.
            let any = config.routes.iter().any(|r| {
                r.mode == Mode::Enforce
                    && r.gates.iter().any(|g| {
                        config
                            .gate_defs
                            .iter()
                            .any(|d| d.id == *g && d.reads_request_text())
                    })
            });
            if !any {
                return Err(Error::InvalidConfig(
                    "[escalation.verified_cache.similar] requires at least one enforce route with \
                     a gate that reads the request text (a `cmd`, `consistency`, or `decision` \
                     [[gate]]). Response-only gates (non-empty, json-valid, tool-args-valid, \
                     schema, judge) give the same verdict for a cached answer whatever the new \
                     prompt says, so a similar hit would be served without a check that applies \
                     to it."
                        .to_owned(),
                ));
            }
        }
        let mut seen = std::collections::HashSet::new();
        for def in &config.gate_defs {
            if def.id.trim().is_empty() {
                return Err(Error::InvalidConfig("gate id must not be empty".to_owned()));
            }
            // Exactly one kind: `cmd`, `judge`, `consistency`, `schema`, or `decision` — never
            // more, never none.
            let kinds_set = [
                !def.cmd.is_empty(),
                def.judge.is_some(),
                def.consistency.is_some(),
                def.schema.is_some(),
                def.decision.is_some(),
            ]
            .iter()
            .filter(|&&b| b)
            .count();
            if kinds_set != 1 {
                return Err(Error::InvalidConfig(format!(
                    "gate {:?} must set exactly one of `cmd`, `judge`, `consistency`, `schema`, \
                     or `decision`",
                    def.id
                )));
            }
            if let Some(judge) = &def.judge
                && !(0.0..=1.0).contains(&judge.threshold)
            {
                return Err(Error::InvalidConfig(format!(
                    "gate {:?} judge threshold {} is outside [0, 1]",
                    def.id, judge.threshold
                )));
            }
            if let Some(c) = &def.consistency {
                if !(2..=8).contains(&c.k) {
                    return Err(Error::InvalidConfig(format!(
                        "gate {:?} consistency k {} is outside [2, 8]",
                        def.id, c.k
                    )));
                }
                if !(0.0..=1.0).contains(&c.threshold) {
                    return Err(Error::InvalidConfig(format!(
                        "gate {:?} consistency threshold {} is outside [0, 1]",
                        def.id, c.threshold
                    )));
                }
            }
            if let Some(d) = &def.decision {
                if d.provider != "typesafe" {
                    return Err(Error::InvalidConfig(format!(
                        "gate {:?} decision provider {:?} is not supported — only \"typesafe\" \
                         is built in",
                        def.id, d.provider
                    )));
                }
                if !(d.threshold.is_finite() && d.threshold > 0.0 && d.threshold < 1.0) {
                    return Err(Error::InvalidConfig(format!(
                        "gate {:?} decision threshold {} must be finite and in (0, 1)",
                        def.id, d.threshold
                    )));
                }
                if d.timeout_ms == 0 {
                    return Err(Error::InvalidConfig(format!(
                        "gate {:?} decision timeout_ms must be >= 1",
                        def.id
                    )));
                }
            }
            if !seen.insert(def.id.as_str()) {
                return Err(Error::InvalidConfig(format!(
                    "duplicate gate id {:?}",
                    def.id
                )));
            }
        }
        if let Some((id, secs)) = config
            .cache_ttl_secs
            .iter()
            .find(|(_, secs)| !(1..=86_400).contains(*secs))
        {
            return Err(Error::InvalidConfig(format!(
                "[cache_ttl_secs] {id}: {secs} must be between 1 and 86400"
            )));
        }
        for price in &config.price_defs {
            if price.model.trim().is_empty() {
                return Err(Error::InvalidConfig(
                    "price model must not be empty".to_owned(),
                ));
            }
            let ok = |v: f64| v.is_finite() && v >= 0.0;
            if !ok(price.input_per_mtok)
                || !ok(price.output_per_mtok)
                || !price.cache_read_multiplier.is_none_or(ok)
                || !price.cache_write_multiplier.is_none_or(ok)
                || !price.cache_write_1h_multiplier.is_none_or(ok)
            {
                return Err(Error::InvalidConfig(format!(
                    "price for {:?} must be finite and >= 0",
                    price.model
                )));
            }
        }
        if let Some(p) = config
            .price_defs
            .iter()
            .find(|p| p.context_window == Some(0))
        {
            return Err(Error::InvalidConfig(format!(
                "price for {:?}: context_window must be greater than 0",
                p.model
            )));
        }
        config.validate_ladders_are_priced()?;
        config.validate_forward_caller_key()?;
        config.validate_key_pools()?;
        config.validate_azure()?;
        config.validate_challenger_ladders()?;
        if let Some(b) = &config.escalation.bandit {
            if !b.exploration.is_finite() || b.exploration < 0.0 {
                return Err(Error::InvalidConfig(format!(
                    "bandit.exploration must be finite and >= 0, got {}",
                    b.exploration
                )));
            }
            if !b.discount.is_finite() || b.discount <= 0.0 || b.discount > 1.0 {
                return Err(Error::InvalidConfig(format!(
                    "bandit.discount must be in (0, 1], got {}",
                    b.discount
                )));
            }
        }
        if let Some([lo, hi]) = config.escalation.speculation_band {
            let ok = |v: f64| v.is_finite() && (0.0..=1.0).contains(&v);
            if !ok(lo) || !ok(hi) || lo > hi {
                return Err(Error::InvalidConfig(format!(
                    "escalation.speculation_band must satisfy 0 <= low <= high <= 1, got [{lo}, {hi}]"
                )));
            }
        }
        // An out-of-range e-process grid must be REJECTED, not silently filtered.
        // `EProcessRiskControl::new` drops non-finite entries so a bad grid cannot panic, but
        // dropping is the wrong contract for config: an operator who writes a grid of `[2.0, 3.0]`
        // gets an empty grid, which certifies nothing, and the report then reads "no threshold
        // certified" — indistinguishable from insufficient data. Same failure shape as the
        // Bonferroni collapse in ADR 0011, arriving through a typo instead. Flagged in review.
        if let Some(ep) = &config.escalation.eprocess {
            if !ep.alpha.is_finite() || ep.alpha <= 0.0 || ep.alpha >= 1.0 {
                return Err(Error::InvalidConfig(format!(
                    "escalation.eprocess.alpha must be finite and in (0, 1), got {}",
                    ep.alpha
                )));
            }
            if !ep.delta.is_finite() || ep.delta <= 0.0 || ep.delta >= 1.0 {
                return Err(Error::InvalidConfig(format!(
                    "escalation.eprocess.delta must be finite and in (0, 1), got {}",
                    ep.delta
                )));
            }
            // `bet` completes the set. The runtime clamps it to a safe range so it cannot
            // annihilate a threshold, but clamping is not validation: `bet = 0.0` clamps to 0.0,
            // the betting factor becomes exactly 1 on every update, the e-value never moves, and
            // NOTHING can ever certify. Silent and permanent — the same "reads as insufficient
            // data" failure as an empty grid. I validated alpha, delta and grid and left this one,
            // which review caught.
            if !ep.bet.is_finite() || ep.bet <= 0.0 || ep.bet > 1.0 {
                return Err(Error::InvalidConfig(format!(
                    "escalation.eprocess.bet must be finite and in (0, 1], got {}",
                    ep.bet
                )));
            }
            if ep.grid.is_empty() {
                return Err(Error::InvalidConfig(
                    "escalation.eprocess.grid must not be empty — an empty grid certifies nothing"
                        .to_owned(),
                ));
            }
            if let Some(bad) = ep
                .grid
                .iter()
                .find(|g| !g.is_finite() || **g < 0.0 || **g > 1.0)
            {
                return Err(Error::InvalidConfig(format!(
                    "escalation.eprocess.grid values must be finite and in [0, 1], got {bad}"
                )));
            }
        }
        if let Some(audit) = &config.escalation.audit {
            audit.validate().map_err(Error::InvalidConfig)?;
        }
        if let Some(exp) = &config.escalation.exploration
            && (!exp.epsilon.is_finite() || exp.epsilon <= 0.0 || exp.epsilon > 0.5)
        {
            return Err(Error::InvalidConfig(format!(
                "escalation.exploration.epsilon must be finite and in (0, 0.5], got {}",
                exp.epsilon
            )));
        }
        if let Some(probe) = &config.escalation.probe {
            if !(2..=8).contains(&probe.k) {
                return Err(Error::InvalidConfig(format!(
                    "escalation.probe.k must be in [2, 8], got {}",
                    probe.k
                )));
            }
            if !probe.sample_rate.is_finite() || !(0.0..=1.0).contains(&probe.sample_rate) {
                return Err(Error::InvalidConfig(format!(
                    "escalation.probe.sample_rate must be finite and in [0, 1], got {}",
                    probe.sample_rate
                )));
            }
        }
        if let Some(pred) = &config.escalation.predictor {
            if !pred.lr.is_finite() || !(0.0..=1.0).contains(&pred.lr) || pred.lr == 0.0 {
                return Err(Error::InvalidConfig(format!(
                    "escalation.predictor.lr must be finite and in (0, 1], got {}",
                    pred.lr
                )));
            }
            if !pred.l2.is_finite() || pred.l2 < 0.0 {
                return Err(Error::InvalidConfig(format!(
                    "escalation.predictor.l2 must be finite and >= 0, got {}",
                    pred.l2
                )));
            }
        }
        if let Some(prior) = &config.escalation.prior {
            if prior.provider != "typesafe" {
                return Err(Error::InvalidConfig(format!(
                    "escalation.prior.provider {:?} is not supported — only \"typesafe\" is \
                     built in",
                    prior.provider
                )));
            }
            if !prior.strength.is_finite() || prior.strength <= 0.0 {
                return Err(Error::InvalidConfig(format!(
                    "escalation.prior.strength must be finite and > 0, got {}",
                    prior.strength
                )));
            }
            if prior.timeout_ms == 0 {
                return Err(Error::InvalidConfig(
                    "escalation.prior.timeout_ms must be >= 1".to_owned(),
                ));
            }
            if prior.rungs.is_empty() {
                return Err(Error::InvalidConfig(
                    "escalation.prior.rungs must not be empty".to_owned(),
                ));
            }
            // A prior with the wrong arity can't be mapped onto the ladder it is meant to score,
            // so it is rejected at parse rather than silently truncated/padded at request time.
            for (i, route) in config.routes.iter().enumerate() {
                if route.mode == Mode::Enforce && prior.rungs.len() != route.ladder.len() {
                    return Err(Error::InvalidConfig(format!(
                        "escalation.prior.rungs has {} entries but route[{i}]'s enforce ladder \
                         has {} — they must match 1:1",
                        prior.rungs.len(),
                        route.ladder.len()
                    )));
                }
            }
        }
        if let Some(elastic) = &config.escalation.elastic {
            if elastic.expensive_gates.is_empty() {
                return Err(Error::InvalidConfig(
                    "escalation.elastic.expensive_gates must name at least one gate to skip".into(),
                ));
            }
            // A typo here never matches a running gate, so elastic verification silently never
            // skips anything. Same rule as route gates.
            for g in &elastic.expensive_gates {
                if !BUILTIN_GATES.contains(&g.as_str())
                    && !config.gate_defs.iter().any(|d| d.id == *g)
                {
                    return Err(Error::InvalidConfig(format!(
                        "escalation.elastic.expensive_gates: gate {g:?} is neither a built-in nor \
                         defined in a [[gate]] block"
                    )));
                }
            }
            if !elastic.lambda.is_finite() || !(0.0..=1.0).contains(&elastic.lambda) {
                return Err(Error::InvalidConfig(format!(
                    "escalation.elastic.lambda must be finite and in [0, 1], got {}",
                    elastic.lambda
                )));
            }
        }
        Ok(config)
    }

    /// Replace every alias reference with its concrete `provider/model`. Rejects malformed or
    /// duplicate names, cycles, and an alias whose final target is not a priced model (used or
    /// not: a dormant broken alias is a failed reload waiting for the day it is needed).
    fn resolve_aliases(&mut self) -> Result<()> {
        let bad = |m: String| Error::InvalidConfig(m);
        let mut targets = std::collections::BTreeMap::new();
        for a in &self.model_aliases {
            if a.alias.is_empty()
                || a.alias
                    .chars()
                    .any(|c| c == '/' || c == '@' || c.is_whitespace())
            {
                return Err(bad(format!(
                    "model_alias {:?}: a name must be non-empty with no `/`, `@` or spaces (it \
                     would shadow a `provider/model` id)",
                    a.alias
                )));
            }
            if targets.insert(a.alias.clone(), a.target.clone()).is_some() {
                return Err(bad(format!("duplicate model_alias {:?}", a.alias)));
            }
        }
        let prices = self.price_table();
        let mut resolved = std::collections::BTreeMap::new();
        for (name, first) in &targets {
            let mut target = first;
            // A chain longer than the number of aliases has revisited one.
            for _ in 0..targets.len() {
                match targets.get(target) {
                    Some(next) => target = next,
                    None => break,
                }
            }
            if targets.contains_key(target) {
                return Err(bad(format!("model_alias {name:?} is part of a cycle")));
            }
            if ModelRef::parse(target).is_err() {
                return Err(bad(format!(
                    "model_alias {name:?}: target {target:?} is neither a `provider/model` nor an \
                     alias"
                )));
            }
            if prices.get(target).is_none() {
                return Err(bad(format!(
                    "model_alias {name:?}: target {target:?} has no price; add a [[price]] block"
                )));
            }
            resolved.insert(name.clone(), target.clone());
        }
        let swap = |model: &mut String| {
            if let Some(target) = resolved.get(model.as_str()) {
                model.clone_from(target);
            }
        };
        for route in &mut self.routes {
            route.ladder.iter_mut().for_each(swap);
            for ch in &mut route.challenger {
                ch.ladder.iter_mut().for_each(swap);
            }
        }
        for gate in &mut self.gate_defs {
            if let Some(j) = &mut gate.judge {
                swap(&mut j.model);
            }
            if let Some(c) = &mut gate.consistency {
                swap(&mut c.model);
            }
        }
        Ok(())
    }

    /// The operator's retirement date for `model` (a ladder rung; suffixes fall back to the base
    /// model's `[[price]]`).
    #[must_use]
    pub fn sunset_of(&self, model: &str) -> Option<jiff::civil::Date> {
        let find = |id: &str| {
            self.price_defs
                .iter()
                .rev()
                .find_map(|p| p.sunset.filter(|_| p.model == id))
        };
        find(model).or_else(|| find(crate::cost::split_rung(model).0))
    }

    /// Every model this config can call: route and challenger rungs, judge and consistency gates.
    pub fn configured_models(&self) -> impl Iterator<Item = &str> {
        let rungs = self.routes.iter().flat_map(|r| {
            r.ladder
                .iter()
                .chain(r.challenger.iter().flat_map(|c| &c.ladder))
        });
        let gates = self.gate_defs.iter().flat_map(|g| {
            let judge = g.judge.iter().map(|j| &j.model);
            judge.chain(g.consistency.iter().map(|c| &c.model))
        });
        rungs.chain(gates).map(String::as_str)
    }

    /// The configured models that have a sunset date, keyed by base model id.
    #[must_use]
    pub fn configured_sunsets(&self) -> std::collections::BTreeMap<String, jiff::civil::Date> {
        self.configured_models()
            .filter_map(|m| {
                let base = crate::cost::split_rung(m).0.to_owned();
                self.sunset_of(m).map(|d| (base, d))
            })
            .collect()
    }

    /// The first route whose match claims `f`, or `None` if no route matches.
    #[must_use]
    pub fn route_for(&self, f: &Features) -> Option<&Route> {
        self.routes.iter().find(|r| r.match_.matches(f))
    }

    /// The effective price table: the bundled catalog with this config's `[[price]]` blocks applied
    /// on top.
    #[must_use]
    pub fn price_table(&self) -> crate::cost::PriceTable {
        self.price_defs
            .iter()
            .fold(crate::cost::PriceTable::defaults(), |table, p| {
                table
                    .with_rates(
                        &p.model,
                        p.input_per_mtok,
                        p.output_per_mtok,
                        p.cache_read_multiplier,
                    )
                    .with_cache_write_multipliers(
                        &p.model,
                        p.cache_write_multiplier,
                        p.cache_write_1h_multiplier,
                    )
                    .with_context_window(&p.model, p.context_window)
                    .with_long_context_tier(
                        &p.model,
                        p.long_context_threshold,
                        p.long_context_input_per_mtok,
                        p.long_context_output_per_mtok,
                    )
            })
    }

    /// Every challenger rung must be a well-formed `provider/model` whose provider resolves
    /// (built-in `anthropic` / `openai`, or a `[[provider]]` block) and whose price is known, for
    /// the same reason route rungs must be priced: an unpriced rung would record $0.00 receipts
    /// and make the experiment's cost comparison — the whole point of adopting a challenger —
    /// meaningless.
    fn validate_challenger_ladders(&self) -> Result<()> {
        let prices = self.price_table();
        for (i, route) in self.routes.iter().enumerate() {
            for rung in route.challenger.iter().flat_map(|ch| &ch.ladder) {
                let m = ModelRef::parse(rung).map_err(|_| {
                    Error::InvalidConfig(format!(
                        "route[{i}] challenger rung {rung:?} is not a `provider/model` string"
                    ))
                })?;
                let builtin = matches!(m.provider.as_str(), "anthropic" | "openai")
                    || BUILTIN_OPENAI_COMPATIBLE
                        .iter()
                        .any(|(id, _, _)| *id == m.provider);
                if !builtin && !self.providers.iter().any(|p| p.id == m.provider) {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}] challenger rung {rung:?}: provider {:?} is not built in and \
                         has no `[[provider]]` block",
                        m.provider
                    )));
                }
                if prices.get(rung).is_none() {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}] challenger rung {rung:?} has no price. Declare it:\n\n\
                         [[price]]\n\
                         model = {rung:?}\n\
                         input_per_mtok  = 0.0\n\
                         output_per_mtok = 0.0\n\
                         # Optional: long-context tiering (e.g. Gemini Pro > 200k tokens)\n\
                         # long_context_threshold        = 200000\n\
                         # long_context_input_per_mtok   = 0.0\n\
                         # long_context_output_per_mtok  = 0.0\n\n\
                         (0.0 is correct only for a model you host yourself)"
                    )));
                }
            }
        }
        Ok(())
    }

    /// `forward_caller_key` names a credential source, so it cannot sit beside another one.
    fn validate_forward_caller_key(&self) -> Result<()> {
        let clash = |p: &&ProviderDef| {
            p.forward_caller_key && (p.key_envs().next().is_some() || p.auth != AuthScheme::ApiKey)
        };
        self.providers.iter().find(clash).map_or(Ok(()), |p| {
            Err(Error::InvalidConfig(format!(
                "[[provider]] {:?}: forward_caller_key cannot be combined with api_key_env or a \
                 cloud auth scheme",
                p.id
            )))
        })
    }

    /// A key pool that some setting would make inert, or that names a key twice, is a mistake the
    /// operator should hear about now.
    fn validate_key_pools(&self) -> Result<()> {
        for p in self.providers.iter().filter(|p| !p.api_key_envs.is_empty()) {
            let envs = &p.api_key_envs;
            let rotates = p.auth == AuthScheme::AzureApiKey
                || (p.auth == AuthScheme::ApiKey && p.dialect == Dialect::Openai);
            let distinct: std::collections::HashSet<_> = envs.iter().collect();
            let why = if !rotates {
                "works with dialect = \"openai\" and api_key or azure_api_key auth only"
            } else if p.api_key_env.is_some() {
                "replaces api_key_env: set one of them"
            } else if !(2..=MAX_KEY_POOL).contains(&envs.len()) {
                "takes 2 to 8 variables (use api_key_env for one)"
            } else if distinct.len() != envs.len() || envs.iter().any(|e| e.trim().is_empty()) {
                "has an empty or repeated name"
            } else {
                continue;
            };
            return Err(Error::InvalidConfig(format!(
                "[[provider]] {:?}: api_key_envs {why}",
                p.id
            )));
        }
        Ok(())
    }

    /// Every rung is a `provider/model`, so none is refused for its form on the first request
    /// instead. A judge or consistency model may be a bare name: it is looked up as a provider and
    /// is also the model. Most providers take the model in the request body. Four build their URL
    /// from it, and there it may hold nothing that could add to the path or query.
    fn validate_models(&self) -> Result<()> {
        // (where it was written, whether it is a rung, the model)
        let mut models: Vec<(String, bool, &String)> = Vec::new();
        for (i, r) in self.routes.iter().enumerate() {
            let ladder = r.ladder.iter();
            models.extend(ladder.map(|m| (format!("route[{i}] ladder rung"), true, m)));
            let challengers = r.challenger.iter().flat_map(|c| &c.ladder);
            models.extend(challengers.map(|m| (format!("route[{i}] challenger rung"), true, m)));
        }
        for g in &self.gate_defs {
            let judge = g.judge.as_ref().map(|j| &j.model);
            let used = judge
                .into_iter()
                .chain(g.consistency.as_ref().map(|c| &c.model));
            models.extend(used.map(|m| (format!("gate {:?} model", g.id), false, m)));
        }
        for (what, is_rung, name) in models {
            // `@low` and `@batch` are the rung's, not the model's.
            let base = crate::cost::split_rung(name).0;
            if is_rung && ModelRef::parse(base).is_err() {
                return Err(Error::InvalidConfig(format!(
                    "{what} {name:?} is not a `provider/model` string (no spaces, no empty, `.` or \
                     `..` part)"
                )));
            }
            if base.contains(char::is_control) {
                return Err(Error::InvalidConfig(format!(
                    "{what} {name:?} holds a control character"
                )));
            }
            let (provider, model) = base.split_once('/').unwrap_or((base, base));
            let Some(p) = self.providers.iter().rev().find(|p| p.id == provider) else {
                continue;
            };
            let (max, extra, kind) = match (p.auth, p.dialect) {
                (AuthScheme::AzureApiKey, _) => (64, "", "an Azure deployment"),
                (AuthScheme::AwsSigv4, _) if is_bedrock_arn(model) => continue,
                // Model ids like `anthropic.claude-3-5-haiku-20241022-v1:0`.
                (AuthScheme::AwsSigv4, _) => (256, ":", "a Bedrock model"),
                // Model ids like `claude-haiku-4-5@20251001`.
                (AuthScheme::GcpOauth, _) => (256, "@", "a Vertex model"),
                // No `:`: what follows one is the method to call.
                (AuthScheme::ApiKey, Dialect::Gemini) => (256, "", "a Gemini model"),
                (AuthScheme::ApiKey, Dialect::Openai | Dialect::Anthropic) => continue,
            };
            if !is_url_safe_name(model, max, extra.as_bytes()) {
                return Err(Error::InvalidConfig(format!(
                    "{what} {name:?}: {model:?} is not {kind} name. It becomes part of the URL, so \
                     it may hold letters, digits and `._-{extra}` only, start with a letter or \
                     digit, and be at most {max} long"
                )));
            }
        }
        Ok(())
    }

    /// Settings an Azure provider needs, and `api_version`, which goes into its URL.
    fn validate_azure(&self) -> Result<()> {
        for p in &self.providers {
            let bad = |why: String| {
                Err(Error::InvalidConfig(format!(
                    "[[provider]] {:?}: {why}",
                    p.id
                )))
            };
            if p.auth != AuthScheme::AzureApiKey {
                if p.api_version.is_some() {
                    return bad("api_version is only used with auth = \"azure_api_key\"".to_owned());
                }
                continue;
            }
            if p.dialect != Dialect::Openai {
                return bad("auth = \"azure_api_key\" needs dialect = \"openai\"".to_owned());
            }
            if p.key_envs().next().is_none() {
                return bad("auth = \"azure_api_key\" needs api_key_env or api_key_envs".to_owned());
            }
            if !p
                .api_version
                .as_deref()
                .is_some_and(|v| is_url_safe_name(v, 64, b""))
            {
                return bad(
                    "auth = \"azure_api_key\" needs api_version, e.g. \"2024-10-21\"".to_owned(),
                );
            }
            let base = p.base_url.trim_end_matches('/');
            let is_http = base.starts_with("https://") || base.starts_with("http://");
            if !is_http || base.contains(['?', '#']) || base.ends_with("/openai") {
                // Not quoted: it may hold a password.
                return bad(
                    "base_url must be the resource address, https://<resource>.openai.azure.com, \
                     with no /openai, query or fragment: the rest of the path is added per request"
                        .to_owned(),
                );
            }
        }
        Ok(())
    }

    /// Every ladder rung must resolve to a price.
    ///
    /// An unpriced rung is not a missing number, it is a **fabricated one**: the router falls
    /// back to `$0.00` for that call, so the receipt reports a spend nobody measured and a
    /// `[budget]` cap fed by that total can never trip. The bundled catalog does not know every
    /// model, and knows none you host, so this is the bring-your-own-provider path.
    ///
    /// A genuinely free rung (a local model you host) is still legal — declare it as an
    /// explicit `[[price]]` of `0`, so the receipt's `$0.00` is a stated fact rather than a
    /// silent fallback.
    fn validate_ladders_are_priced(&self) -> Result<()> {
        let prices = self.price_table();
        for (i, route) in self.routes.iter().enumerate() {
            for rung in &route.ladder {
                if prices.get(rung).is_none() {
                    return Err(Error::InvalidConfig(format!(
                        "route[{i}] ladder rung {rung:?} has no price, so its cost would be \
                         recorded as $0.00 and any [budget] cap would never trip. Declare it:\n\n\
                         [[price]]\n\
                         model = {rung:?}\n\
                         input_per_mtok  = 0.0\n\
                         output_per_mtok = 0.0\n\
                         # Optional: long-context tiering (e.g. Gemini Pro > 200k tokens)\n\
                         # long_context_threshold        = 200000\n\
                         # long_context_input_per_mtok   = 0.0\n\
                         # long_context_output_per_mtok  = 0.0\n\n\
                         (use the real per-1M-token prices; 0.0 is correct only for a model you \
                         host yourself)"
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::Features;

    const SPEC_CONFIG: &str = r#"
[[route]]
match = { agent = "claude-code", subagent = ["test-runner", "explore"] }
mode  = "enforce"
ladder = ["anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-5"]
gates  = ["schema", "judge-diff"]

[[route]]
match = { task_kind = "code_edit" }
mode  = "enforce"
ladder = ["anthropic/claude-sonnet-5", "anthropic/claude-opus-4-8"]
gates  = ["patch-applies", "lint-diff", "judge-diff"]
deferred_gates = ["compiles", "tests"]

[[route]]
match = {}
mode  = "observe"
ladder = ["anthropic/claude-opus-4-8"]

[budget]
per_request_usd = 0.50
per_session_usd = 10.00
per_day_usd     = 250.00
on_exhausted    = "serve_best_attempt"

[escalation]
max_rungs_per_request = 3
session_promotion = { after_failures = 3, window = "30m" }
# The SPEC example's inline gates need a [[gate]] block each (an undefined inline gate id is
# rejected at parse rather than silently skipped at runtime); its deferred gates do not.
[[gate]]
id = "schema"
cmd = ["true"]
[[gate]]
id = "judge-diff"
cmd = ["true"]
[[gate]]
id = "patch-applies"
cmd = ["true"]
[[gate]]
id = "lint-diff"
cmd = ["true"]

"#;

    #[test]
    fn a_budget_cap_that_could_never_bind_is_rejected() {
        for key in ["per_request_usd", "per_session_usd", "per_day_usd"] {
            for bad in ["nan", "inf", "-1.0"] {
                let err = Config::parse(&format!("[budget]\n{key} = {bad}\n")).unwrap_err();
                assert!(err.to_string().contains(key), "{key} = {bad}: {err}");
            }
            assert!(Config::parse(&format!("[budget]\n{key} = 0.0\n")).is_ok());
        }
    }

    #[test]
    fn breaker_ranges_are_checked_at_parse() {
        for (key, bad, good) in [
            ("max_requests_per_session", "0", "1"),
            ("max_agents_per_session", "0", "1"),
            ("max_agents_per_session", "257", "256"),
            ("max_agent_depth", "0", "1"),
            ("max_repeat_tool_calls", "1", "2"),
            ("max_context_bytes", "0", "1"),
        ] {
            let parse = |v: &str| Config::parse(&format!("[breaker]\n{key} = {v}\n"));
            assert!(parse(bad).unwrap_err().to_string().contains(key), "{bad}");
            assert!(parse(good).is_ok(), "{key} = {good}");
        }
        assert!(Config::parse("[breaker]\nmax_retries = 3\n").is_err());
        assert!(Config::parse("[breaker]\non_trip = \"block\"\n").is_err());
        let off = Config::parse("").unwrap().breaker;
        assert!(!off.any());
        assert_eq!(off.on_trip, crate::trace::BreakerAction::Refuse);
    }

    #[test]
    fn parses_the_spec_example() {
        let c = Config::parse(SPEC_CONFIG).unwrap();
        assert_eq!(c.routes.len(), 3);
        assert_eq!(c.routes[0].mode, Mode::Enforce);
        assert_eq!(
            c.routes[0].ladder,
            ["anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-5"]
        );
        assert_eq!(c.routes[1].deferred_gates, ["compiles", "tests"]);
        assert_eq!(c.budget.per_request_usd, Some(0.50));
        assert_eq!(c.budget.on_exhausted, OnExhausted::ServeBestAttempt);
        assert_eq!(c.escalation.max_rungs_per_request, 3);
        let sp = c.escalation.session_promotion.as_ref().unwrap();
        assert_eq!(sp.after_failures, 3);
        assert_eq!(sp.window_duration().unwrap(), Duration::from_secs(1800));
    }

    #[test]
    fn first_matching_route_wins() {
        let c = Config::parse(SPEC_CONFIG).unwrap();

        // claude-code / test-runner -> route 0
        let mut f = Features::new(TaskKind::Explore);
        f.agent = Some("claude-code".into());
        f.subagent = Some("test-runner".into());
        let r = c.route_for(&f).unwrap();
        assert_eq!(r.ladder[0], "anthropic/claude-haiku-4-5");

        // a code_edit with no agent -> route 1 (route 0's agent constraint fails)
        let f2 = Features::new(TaskKind::CodeEdit);
        let r2 = c.route_for(&f2).unwrap();
        assert_eq!(r2.gates, ["patch-applies", "lint-diff", "judge-diff"]);

        // anything else -> catch-all observe route
        let f3 = Features::new(TaskKind::Chat);
        let r3 = c.route_for(&f3).unwrap();
        assert_eq!(r3.mode, Mode::Observe);
    }

    #[test]
    fn wire_signal_match_keys_are_all_required() {
        let c = Config::parse(
            "[[route]]\nmatch = { request_class = \"subagent\", agent_type = \"general-purpose\", \
             client_model = \"claude-opus*\" }\nmode = \"observe\"\n",
        )
        .unwrap();
        let m = &c.routes[0].match_;
        let mut f = Features::new(TaskKind::Other);
        f.request_class = RequestClass::Subagent;
        f.agent_type = Some(AgentType::GeneralPurpose);
        f.client_model = Some("claude-opus-4-8".into());
        assert!(m.matches(&f));

        type Break = fn(&mut Features);
        let breaks: [Break; 5] = [
            |f| f.request_class = RequestClass::Main,
            |f| f.agent_type = Some(AgentType::Plan),
            |f| f.agent_type = None,
            |f| f.client_model = Some("claude-sonnet-5".into()),
            |f| f.client_model = None,
        ];
        for (i, break_one) in breaks.iter().enumerate() {
            let mut g = f.clone();
            break_one(&mut g);
            assert!(!m.matches(&g), "case {i}");
        }
    }

    #[test]
    fn client_model_is_exact_unless_it_ends_in_a_star() {
        for (pattern, model, want) in [
            ("claude-opus-4-8", "claude-opus-4-8", true),
            ("claude-opus-4-8", "claude-opus-4-8-20260101", false),
            ("claude-opus*", "claude-opus-4-8", true),
            ("claude-opus*", "claude-opu", false),
            ("*", "anything", true),
        ] {
            let m = Match {
                client_model: Some(pattern.into()),
                ..Match::default()
            };
            let mut f = Features::new(TaskKind::Other);
            f.client_model = Some(model.into());
            assert_eq!(m.matches(&f), want, "{pattern} vs {model}");
        }
    }

    #[test]
    fn a_match_value_that_could_never_match_is_rejected() {
        for bad in [
            "client_model = \"claude-*-5\"",
            "client_model = \"claude**\"",
            "client_model = \"\"",
            "request_class = \"side\"",
            "agent_type = \"Explore\"",
        ] {
            let toml = format!("[[route]]\nmatch = {{ {bad} }}\nmode = \"observe\"\n");
            assert!(Config::parse(&toml).is_err(), "{bad}");
        }
    }

    #[test]
    fn shipped_example_config_parses() {
        // The repo ships `firstpass.example.toml` for users to copy. If it drifts
        // from the schema, this fails in CI rather than at a user's first run.
        let toml = include_str!("../../../firstpass.example.toml");
        let c = Config::parse(toml).expect("firstpass.example.toml must parse");
        assert_eq!(c.routes.len(), 3);
        assert_eq!(c.routes[0].mode, Mode::Enforce);
    }

    #[test]
    fn parses_gate_definitions() {
        let toml = r#"
[[route]]
match = {}
mode  = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]
gates  = ["my-tests"]

[[gate]]
id  = "my-tests"
cmd = ["pytest", "-q"]

[[gate]]
id         = "judge"
cmd        = ["bash", "-c", "./judge.sh"]
timeout_ms = 60000
"#;
        let c = Config::parse(toml).unwrap();
        assert_eq!(c.gate_defs.len(), 2);
        assert_eq!(c.gate_defs[0].id, "my-tests");
        assert_eq!(c.gate_defs[0].cmd, ["pytest", "-q"]);
        assert_eq!(c.gate_defs[0].timeout_ms, 30_000, "default timeout applies");
        assert_eq!(c.gate_defs[1].timeout_ms, 60_000);
    }

    #[test]
    fn rejects_invalid_gate_definitions() {
        let empty_cmd = "[[gate]]\nid = \"g\"\ncmd = []\n";
        assert!(matches!(
            Config::parse(empty_cmd),
            Err(Error::InvalidConfig(_))
        ));

        let dup = "[[gate]]\nid = \"g\"\ncmd = [\"a\"]\n[[gate]]\nid = \"g\"\ncmd = [\"b\"]\n";
        assert!(matches!(Config::parse(dup), Err(Error::InvalidConfig(_))));
    }

    #[test]
    fn parses_consistency_gate_definition() {
        let toml = r#"
[[gate]]
id          = "uncertainty"
consistency = { model = "anthropic/claude-haiku-4-5", k = 5, threshold = 0.6 }
"#;
        let c = Config::parse(toml).unwrap();
        assert_eq!(c.gate_defs.len(), 1);
        let cons = c.gate_defs[0].consistency.as_ref().unwrap();
        assert_eq!(cons.model, "anthropic/claude-haiku-4-5");
        assert_eq!(cons.k, 5);
        assert!((cons.threshold - 0.6).abs() < 1e-9);
    }

    #[test]
    fn consistency_k_defaults_to_3() {
        let toml = "[[gate]]\nid = \"u\"\nconsistency = { model = \"anthropic/claude-haiku-4-5\", threshold = 0.7 }\n";
        let c = Config::parse(toml).unwrap();
        assert_eq!(c.gate_defs[0].consistency.as_ref().unwrap().k, 3);
    }

    #[test]
    fn rejects_exactly_one_of_violations_for_consistency() {
        // cmd + consistency — two kinds set
        let both = "[[gate]]\nid = \"g\"\ncmd = [\"x\"]\nconsistency = { model = \"a/b\", threshold = 0.5 }\n";
        assert!(matches!(Config::parse(both), Err(Error::InvalidConfig(_))));

        // consistency k out of bounds
        let bad_k =
            "[[gate]]\nid = \"g\"\nconsistency = { model = \"a/b\", k = 1, threshold = 0.5 }\n";
        assert!(matches!(Config::parse(bad_k), Err(Error::InvalidConfig(_))));

        let bad_k2 =
            "[[gate]]\nid = \"g\"\nconsistency = { model = \"a/b\", k = 9, threshold = 0.5 }\n";
        assert!(matches!(
            Config::parse(bad_k2),
            Err(Error::InvalidConfig(_))
        ));

        // consistency threshold out of bounds
        let bad_thresh =
            "[[gate]]\nid = \"g\"\nconsistency = { model = \"a/b\", threshold = 1.1 }\n";
        assert!(matches!(
            Config::parse(bad_thresh),
            Err(Error::InvalidConfig(_))
        ));
    }

    #[test]
    fn parses_adaptive_conformal_config() {
        let c = Config::parse("[escalation.adaptive]\nalpha = 0.1\n").unwrap();
        let a = c
            .escalation
            .adaptive
            .expect("[escalation.adaptive] should parse");
        assert!((a.alpha - 0.1).abs() < 1e-9);
        assert!((a.gamma - 0.02).abs() < 1e-9, "gamma defaults to 0.02");
        // Absent => None (fixed-threshold serving, default byte-identical behavior).
        assert!(Config::parse("").unwrap().escalation.adaptive.is_none());
    }

    #[test]
    fn forward_caller_key_is_off_by_default_and_excludes_other_credentials() {
        let parse = |extra: &str| {
            Config::parse(&format!(
                "[[provider]]\nid = \"p\"\ndialect = \"openai\"\n{extra}"
            ))
        };
        assert!(!parse("").unwrap().providers[0].forward_caller_key);
        let on = parse("forward_caller_key = true\n").unwrap();
        assert!(on.providers[0].forward_caller_key);
        for other in [
            "api_key_env = \"K\"\n",
            "auth = \"aws_sigv4\"\nregion = \"r\"\n",
        ] {
            let e = parse(&format!("forward_caller_key = true\n{other}")).unwrap_err();
            assert!(e.to_string().contains("forward_caller_key"), "{e}");
        }
    }

    #[test]
    fn a_key_pool_that_would_be_ignored_or_unbounded_is_rejected() {
        let parse = |dialect: &str, lines: &str| {
            Config::parse(&format!(
                "[[provider]]\nid = \"p\"\ndialect = \"{dialect}\"\nbase_url = \"http://h\"\n{lines}"
            ))
        };
        let two = "api_key_envs = [\"A\", \"B\"]\n";
        let ok = parse("openai", two).unwrap();
        assert_eq!(ok.providers[0].key_envs().collect::<Vec<_>>(), ["A", "B"]);
        let azure = format!("{two}auth = \"azure_api_key\"\napi_version = \"v1\"");
        assert!(parse("openai", &azure).is_ok());

        let nine: Vec<String> = (0..9).map(|i| format!("\"K{i}\"")).collect();
        let nine = format!("api_key_envs = [{}]", nine.join(","));
        let caller = format!("{two}forward_caller_key = true");
        let both = format!("{two}api_key_env = \"C\"");
        let cloud = format!("{two}auth = \"aws_sigv4\"");
        for (dialect, lines, want) in [
            ("anthropic", two, "works with"),
            ("gemini", two, "works with"),
            ("openai", cloud.as_str(), "works with"),
            ("openai", both.as_str(), "replaces api_key_env"),
            ("openai", caller.as_str(), "forward_caller_key"),
            ("openai", "api_key_envs = [\"A\"]", "2 to 8"),
            ("openai", nine.as_str(), "2 to 8"),
            ("openai", "api_key_envs = [\"A\", \"A\"]", "repeated"),
            ("openai", "api_key_envs = [\"A\", \" \"]", "empty"),
        ] {
            let e = parse(dialect, lines).unwrap_err().to_string();
            assert!(e.contains(want), "{dialect} {lines}: {e}");
        }
    }

    #[test]
    fn azure_names_that_could_change_the_url_are_rejected_at_parse() {
        let parse = |lines: &str, rung: &str, extra: &str| {
            Config::parse(&format!(
                "[[provider]]\nid = \"azure\"\nauth = \"azure_api_key\"\n{lines}\n\
                 [[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"{rung}\"]\n\
                 [[price]]\nmodel = \"{rung}\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n{extra}"
            ))
        };
        let good = "dialect = \"openai\"\napi_key_env = \"K\"\napi_version = \"2024-10-21\"\n\
                    base_url = \"https://r.openai.azure.com\"";
        let ok = parse(good, "azure/gpt-4.1_mini", "").unwrap();
        assert_eq!(ok.providers[0].auth, AuthScheme::AzureApiKey);
        // `@high` is the rung's effort, not part of the deployment.
        assert!(parse(good, "azure/m@high", "").is_ok());

        let long = format!("azure/{}", "a".repeat(65));
        for rung in [
            "azure/a/b",
            "azure/../../../evil",
            "azure/..",
            "azure/.",
            "azure/x?y=1#z",
            "azure/x%2Fy",
            "azure/a b",
            "azure/",
            long.as_str(),
        ] {
            let e = parse(good, rung, "").unwrap_err().to_string();
            assert!(e.contains(&format!("{rung:?}")), "{rung}: {e}");
        }
        let judge = "[[gate]]\nid = \"j\"\njudge = { model = \"azure/../x\", threshold = 0.5, rubric = \"r\" }\n";
        let e = parse(good, "azure/m", judge).unwrap_err().to_string();
        assert!(e.contains("azure/../x"), "judge: {e}");

        for (from, to, want) in [
            ("2024-10-21", "2024&x=1", "needs api_version"),
            ("2024-10-21", "", "needs api_version"),
            ("api_version = \"2024-10-21\"\n", "", "needs api_version"),
            ("api_key_env = \"K\"\n", "", "needs api_key_env"),
            ("\"openai\"", "\"anthropic\"", "needs dialect"),
            (".com", ".com/openai/", "with no /openai"),
            (".com", ".com?x=1", "with no /openai"),
            ("https://r", "r", "with no /openai"),
        ] {
            let e = parse(&good.replacen(from, to, 1), "azure/m", "").unwrap_err();
            assert!(e.to_string().contains(want), "{from} -> {to}: {e}");
        }
        let stray = "[[provider]]\nid = \"x\"\ndialect = \"openai\"\nbase_url = \"http://h\"\n\
                     api_version = \"v\"";
        let e = Config::parse(stray).unwrap_err().to_string();
        assert!(e.contains("only used with"), "{e}");
    }

    #[test]
    fn parses_provider_entries_and_ladders_can_reference_them() {
        let c = Config::parse(
            r#"
[[provider]]
id = "groq"
dialect = "openai"
base_url = "https://api.groq.com/openai"
api_key_env = "GROQ_API_KEY"

[[provider]]
id = "ollama"
dialect = "openai"
base_url = "http://localhost:11434"

# A bring-your-own provider has no built-in price, so the ladder must declare one or the
# receipt would report $0.00 for every Groq call.
[[price]]
model = "groq/llama-3.3-70b-versatile"
input_per_mtok = 0.59
output_per_mtok = 0.79

[[route]]
match = {}
mode = "enforce"
ladder = ["groq/llama-3.3-70b-versatile", "anthropic/claude-sonnet-5"]
"#,
        )
        .unwrap();
        assert_eq!(c.providers.len(), 2);
        let groq = &c.providers[0];
        assert_eq!(groq.id, "groq");
        assert_eq!(groq.dialect, Dialect::Openai);
        assert_eq!(groq.base_url, "https://api.groq.com/openai");
        assert_eq!(groq.api_key_env.as_deref(), Some("GROQ_API_KEY"));
        // A keyless local endpoint (Ollama) parses with no api_key_env.
        assert_eq!(c.providers[1].id, "ollama");
        assert!(c.providers[1].api_key_env.is_none());
        // Absent => no extra providers (built-ins only).
        assert!(Config::parse("").unwrap().providers.is_empty());
    }

    #[test]
    fn parses_aws_sigv4_provider_and_defaults_auth_to_api_key() {
        let c = Config::parse(
            r#"
[[provider]]
id = "bedrock"
dialect = "anthropic"
auth = "aws_sigv4"
region = "us-east-1"
"#,
        )
        .unwrap();
        let bedrock = &c.providers[0];
        assert_eq!(bedrock.auth, AuthScheme::AwsSigv4);
        assert_eq!(bedrock.region.as_deref(), Some("us-east-1"));
        assert!(bedrock.project.is_none());

        // Omitting `auth` on an existing provider entry defaults to ApiKey (I1: no behavior
        // change for today's `[[provider]]` entries).
        let c2 = Config::parse(
            r#"
[[provider]]
id = "groq"
dialect = "openai"
base_url = "https://api.groq.com/openai"
"#,
        )
        .unwrap();
        assert_eq!(c2.providers[0].auth, AuthScheme::ApiKey);
    }

    #[test]
    fn all_documented_provider_shapes_parse() {
        // The exact `[[provider]]` shapes shown in the README / usage page / firstpass.example.toml.
        // This is the guard that the documented provider instructions stay valid — one entry per
        // dialect/auth combination we tell users to write.
        let c = Config::parse(
            r#"
[[provider]]
id = "groq"
dialect = "openai"
base_url = "https://api.groq.com/openai"
api_key_env = "GROQ_API_KEY"

[[provider]]
id = "ollama"
dialect = "openai"
base_url = "http://localhost:11434"

[[provider]]
id = "gemini"
dialect = "gemini"
base_url = "https://generativelanguage.googleapis.com"
api_key_env = "GEMINI_API_KEY"

[[provider]]
id = "bedrock"
dialect = "anthropic"
auth = "aws_sigv4"
region = "us-east-1"

[[provider]]
id = "vertex"
dialect = "anthropic"
auth = "gcp_oauth"
region = "us-east5"
project = "my-gcp-project"
"#,
        )
        .expect("every documented provider shape must parse");
        assert_eq!(c.providers.len(), 5);

        let gemini = c.providers.iter().find(|p| p.id == "gemini").unwrap();
        assert_eq!(gemini.dialect, Dialect::Gemini);
        assert_eq!(gemini.auth, AuthScheme::ApiKey);

        let vertex = c.providers.iter().find(|p| p.id == "vertex").unwrap();
        assert_eq!(vertex.auth, AuthScheme::GcpOauth);
        assert_eq!(vertex.region.as_deref(), Some("us-east5"));
        assert_eq!(vertex.project.as_deref(), Some("my-gcp-project"));
    }

    #[test]
    fn empty_match_is_wildcard() {
        let m = Match::default();
        assert!(m.matches(&Features::new(TaskKind::Other)));
    }

    #[test]
    fn unknown_elastic_expensive_gate_is_rejected_at_parse() {
        let base = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\ngates = [\"non-empty\", \"judge\"]\n[[gate]]\nid = \"judge\"\ncmd = [\"true\"]\n";
        let typo =
            format!("{base}[escalation.elastic]\nexpensive_gates = [\"jugde\"]\nlambda = 0.5\n");
        let e = Config::parse(&typo)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(e.contains("jugde"), "{e}");
        let ok =
            format!("{base}[escalation.elastic]\nexpensive_gates = [\"judge\"]\nlambda = 0.5\n");
        assert!(Config::parse(&ok).is_ok(), "{ok}");
    }

    #[test]
    fn unknown_gate_id_is_rejected_at_parse() {
        let base = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n";
        // A typo in a built-in would otherwise be skipped at runtime, silently dropping the check.
        let typo = format!("{base}gates = [\"tool-args-vaild\"]\n");
        let e = Config::parse(&typo)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(e.contains("tool-args-vaild"), "{e}");
        // Deferred gates name feedback sources the proxy never runs: no definition required.
        let deferred = format!("{base}deferred_gates = [\"feedback:ci\"]\n");
        assert!(Config::parse(&deferred).is_ok());
        for ok in [
            format!("{base}gates = [\"non-empty\", \"json-valid\", \"tool-args-valid\"]\n"),
            format!("{base}gates = [\"tests\"]\n[[gate]]\nid = \"tests\"\ncmd = [\"true\"]\n"),
        ] {
            assert!(Config::parse(&ok).is_ok(), "{ok}");
        }
    }

    #[test]
    fn verified_cache_key_mode_parses_and_defaults_to_raw() {
        let base = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\ngates = [\"non-empty\"]\n";
        let key = |extra: &str| {
            Config::parse(&format!("{base}[escalation.verified_cache]\n{extra}"))
                .map(|c| c.escalation.verified_cache.map(|v| v.key))
        };
        assert_eq!(key("").ok().flatten(), Some(CacheKeyMode::Raw));
        assert_eq!(
            key("key = \"canonical\"\n").ok().flatten(),
            Some(CacheKeyMode::Canonical)
        );
        assert!(
            key("key = \"fuzzy\"\n").is_err(),
            "unknown mode must not parse"
        );
    }

    #[test]
    fn similar_cache_requires_a_request_reading_gate_and_a_sane_threshold() {
        let route = |gates: &str| {
            format!(
                "[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\ngates = [{gates}]\n"
            )
        };
        let sim = |t: &str| format!("[escalation.verified_cache.similar]\nthreshold = {t}\n");
        let cmd = "[[gate]]\nid = \"tests\"\ncmd = [\"true\"]\n";
        let judge = "[[gate]]\nid = \"j\"\njudge = { model = \"openai/gpt-5-mini\" }\n";
        let err = |s: String| {
            Config::parse(&s)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };

        // Response-only routes (built-ins, a judge, a schema) are rejected, with the reason.
        for gates in [
            format!(
                "{}{}",
                route("\"non-empty\", \"json-valid\", \"tool-args-valid\""),
                sim("0.9")
            ),
            format!("{}{judge}{}", route("\"non-empty\", \"j\""), sim("0.9")),
        ] {
            let e = err(gates);
            assert!(e.contains("reads the request text"), "{e}");
        }
        // A subprocess gate reads the messages: accepted.
        assert!(
            Config::parse(&format!(
                "{}{cmd}{}",
                route("\"non-empty\", \"tests\""),
                sim("0.9")
            ))
            .is_ok()
        );
        // Bounds: (0, 1].
        for bad in ["0.0", "1.5", "-0.1"] {
            let e = err(format!("{}{cmd}{}", route("\"tests\""), sim(bad)));
            assert!(e.contains("threshold must be in (0, 1]"), "{bad}: {e}");
        }
        assert!(Config::parse(&format!("{}{cmd}{}", route("\"tests\""), sim("1.0"))).is_ok());
        // `threshold` is required.
        let e = err(format!(
            "{}{cmd}[escalation.verified_cache.similar]\n",
            route("\"tests\"")
        ));
        assert!(e.contains("threshold"), "{e}");
        // Absent table = off, no constraint on gates.
        assert!(Config::parse(&route("\"non-empty\"")).is_ok());
    }

    #[test]
    fn guard_block_on_fail_is_validated_at_parse() {
        let base = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\ngates = [\"no-secrets\"]\n";
        let err = |t: &str| {
            Config::parse(t)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };
        // Absent or empty `[guard]` is the default: record-only.
        assert!(Config::parse(base).unwrap().guard.block_on_fail.is_empty());
        let empty = format!("[guard]\n{base}");
        assert!(
            Config::parse(&empty)
                .unwrap()
                .guard
                .block_on_fail
                .is_empty()
        );
        // Built-in and `[[gate]]`-defined ids are accepted.
        let ok = format!(
            "[guard]\nblock_on_fail = [\"no-secrets\", \"clf\"]\n[[gate]]\nid = \"clf\"\ncmd = [\"true\"]\n{base}"
        );
        assert_eq!(
            Config::parse(&ok).unwrap().guard.block_on_fail,
            ["no-secrets", "clf"]
        );
        // A typo would silently leave a response unblocked.
        let e = err(&format!("[guard]\nblock_on_fail = [\"no-secrts\"]\n{base}"));
        assert!(
            e.contains("no-secrts") && e.contains("block_on_fail"),
            "{e}"
        );
        // Elastic must not be able to skip a blocking gate.
        let overlap = format!(
            "[guard]\nblock_on_fail = [\"no-secrets\"]\n[escalation.elastic]\nexpensive_gates = [\"no-secrets\"]\nlambda = 0.5\n{base}"
        );
        let e = err(&overlap);
        assert!(
            e.contains("no-secrets") && e.contains("expensive_gates"),
            "{e}"
        );
        // A different elastic gate is fine.
        let disjoint = format!(
            "[guard]\nblock_on_fail = [\"no-secrets\"]\n[escalation.elastic]\nexpensive_gates = [\"json-valid\"]\nlambda = 0.5\n{base}"
        );
        assert!(Config::parse(&disjoint).is_ok());
        // Unknown keys under [guard] are a hard failure like everywhere else.
        assert!(Config::parse(&format!("[guard]\nblok = []\n{base}")).is_err());
    }

    #[test]
    fn guard_gates_are_builtin_route_gates() {
        let base = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n";
        let t = format!("{base}gates = [\"no-secrets\", \"no-pii\", \"injection-markers\"]\n");
        assert!(Config::parse(&t).is_ok(), "{t}");
    }

    #[test]
    fn subagent_list_membership() {
        let c = Config::parse(SPEC_CONFIG).unwrap();
        let route0 = &c.routes[0];
        let mut f = Features::new(TaskKind::Other);
        f.agent = Some("claude-code".into());
        f.subagent = Some("docs-writer".into()); // not in [test-runner, explore]
        assert!(!route0.match_.matches(&f));
        f.subagent = Some("explore".into());
        assert!(route0.match_.matches(&f));
    }

    #[test]
    fn model_ref_parsing() {
        let m = ModelRef::parse("anthropic/claude-haiku-4-5").unwrap();
        assert_eq!(m.provider, "anthropic");
        assert_eq!(m.model, "claude-haiku-4-5");
        assert!(ModelRef::parse("no-slash").is_err());
        assert!(ModelRef::parse("/model").is_err());
        for (rung, provider, model) in [
            (
                "openrouter/anthropic/claude-sonnet-5",
                "openrouter",
                "anthropic/claude-sonnet-5",
            ),
            (
                "fireworks/accounts/fireworks/models/x",
                "fireworks",
                "accounts/fireworks/models/x",
            ),
            ("ollama/qwen2.5-coder:7b", "ollama", "qwen2.5-coder:7b"),
            (
                "vertex/claude-haiku-4-5@20251001",
                "vertex",
                "claude-haiku-4-5@20251001",
            ),
        ] {
            let m = ModelRef::parse(rung).unwrap();
            assert_eq!((m.provider.as_str(), m.model.as_str()), (provider, model));
            assert_eq!(format!("{}/{}", m.provider, m.model), rung);
        }
        for bad in [
            "",
            "/",
            "a/",
            "a//b",
            "a/b/",
            "a/b//c",
            "a/..",
            "a/../b",
            "a/b/..",
            "a/./b",
            "../b",
            "a/b c",
            " a/b",
            "a/b\n",
            "a/b\u{0}c",
            "a/b\u{a0}c",
        ] {
            assert!(ModelRef::parse(bad).is_err(), "{bad:?}");
        }
    }

    const PRICED: &str = "input_per_mtok = 2.0\noutput_per_mtok = 4.0\n";

    /// One provider and every place a model can be named, each a `provider/model`.
    fn with_models(
        provider: &str,
        ladder: &str,
        challenger: &str,
        judge: &str,
        cons: &str,
    ) -> String {
        let mut toml = format!(
            "{provider}\n[[route]]\nmatch = {{}}\nmode = \"enforce\"\n\
             ladder = [{ladder:?}, \"anthropic/claude-haiku-4-5\"]\n[route.challenger]\nladder = [{challenger:?}]\npercent = 10\n\
             [[gate]]\nid = \"j\"\njudge = {{ model = {judge:?}, threshold = 0.5 }}\n\
             [[gate]]\nid = \"c\"\nconsistency = {{ model = {cons:?}, threshold = 0.5 }}\n"
        );
        for m in std::collections::BTreeSet::from([ladder, challenger]) {
            let base = crate::cost::split_rung(m).0;
            toml += &format!("[[price]]\nmodel = {base:?}\n{PRICED}");
        }
        toml
    }

    /// A model with slashes loads wherever a model is named, prices, and keeps its suffixes.
    #[test]
    fn a_model_name_with_slashes_loads_and_is_priced() {
        const M: &str = "openrouter/anthropic/claude-sonnet-5";
        for rung in [M.to_owned(), format!("{M}@low"), format!("{M}@high@batch")] {
            let c = Config::parse(&with_models("", &rung, M, M, M)).unwrap();
            let price = c.price_table().get(&rung).unwrap();
            let want = if rung.ends_with("@batch") { 1.0 } else { 2.0 };
            assert_eq!(price.input_per_mtok, want, "{rung}");
            assert_eq!(crate::cost::split_rung(&rung).0, M);
        }
        let alias = format!(
            "[[model_alias]]\nalias = \"best\"\ntarget = {M:?}\n[[price]]\nmodel = {M:?}\n{PRICED}\
             [[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"best\"]\n"
        );
        let c = Config::parse(&alias);
        assert_eq!(c.unwrap().routes[0].ladder, [M]);
    }

    /// A rung no request could be served by is refused here, with the place it was written.
    #[test]
    fn a_rung_that_is_no_reference_is_refused_at_parse() {
        const OK: &str = "openai/gpt-4.1-mini";
        for bad in [
            "no-slash",
            "openai/",
            "/m",
            "openai//m",
            "openai/a/../b",
            "openai/..",
            "openai/a b",
            "openai/a\tb",
            "openai/@low",
            "openai/..@low",
        ] {
            for (m, want) in [
                ([bad, OK], "route[0] ladder rung"),
                ([OK, bad], "route[0] challenger rung"),
            ] {
                let e = Config::parse(&with_models("", m[0], m[1], OK, OK))
                    .unwrap_err()
                    .to_string();
                assert!(
                    e.contains(want) && e.contains(&format!("{bad:?}")),
                    "{bad:?}: {e}"
                );
            }
        }
    }

    /// A judge or consistency model needs no `provider/`: a bare provider id is called with that
    /// name as its model, and one naming no provider is skipped with a warning. Neither ever
    /// stopped the config from loading. A control character does.
    #[test]
    fn a_gate_model_needs_no_provider_prefix() {
        const OK: &str = "openai/gpt-4.1-mini";
        let qwen = "[[provider]]\nid = \"qwen\"\ndialect = \"openai\"\nbase_url = \"http://h\"\n";
        for m in [
            "qwen",
            "claude-haiku-4-5",
            "qwen/",
            "qwen//m",
            "qwen/a b",
            "qwen/../m",
        ] {
            let c = Config::parse(&with_models(qwen, OK, "qwen/m", m, m)).unwrap();
            assert_eq!(c.gate_defs[0].judge.as_ref().unwrap().model, m);
        }
        for bad in ["qwen\n", "qwen/a\tb", "a\r"] {
            for m in [[bad, OK], [OK, bad]] {
                let e = Config::parse(&with_models("", OK, "qwen/m", m[0], m[1])).unwrap_err();
                assert!(e.to_string().contains("control character"), "{bad:?}: {e}");
            }
        }
    }

    /// A Bedrock ARN loads as written or percent-encoded, since an application inference profile
    /// has no other name. It is the one name with a `/` or `%` that a URL-path provider takes.
    #[test]
    fn a_bedrock_arn_loads_raw_or_encoded_and_nothing_else_with_a_percent() {
        let bedrock = "[[provider]]\nid = \"p\"\ndialect = \"anthropic\"\nauth = \"aws_sigv4\"\nregion = \"us-east-1\"\n";
        for arn in [
            "p/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a1b2c3",
            "p/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Aapplication-inference-profile%2Fa1b2c3",
            "p/arn%3aaws%3abedrock%3aus-east-1%3a123456789012%3ainference-profile%2fa1b2c3",
        ] {
            Config::parse(&with_models(bedrock, arn, "openai/m", arn, arn)).unwrap();
        }
        const OK: &str = "openai/gpt-4.1-mini";
        for bad in [
            "p/arn:aws:x/../y",
            "p/arn%3Aaws%3Ax%2F..%2Fy",
            "p/arn%3Aaws%3Ax%2F%2e%2e%2Fy",
            "p/arn:aws:x%252Fy",
            "p/arn:aws:x//y",
            "p/arn:aws:x/",
            "p/arn:aws:x?y",
            "p/arn:aws:x#y",
            "p/arn:aws:x%3Fy",
            "p/x%2Fy",
            "p/x/y",
        ] {
            for m in [[bad, OK], [OK, bad]] {
                let e = Config::parse(&with_models(bedrock, m[0], "openai/m", m[1], OK));
                let e = e.unwrap_err().to_string();
                assert!(e.contains(&format!("{bad:?}")), "{bad}: {e}");
            }
        }
        // A bare id is checked too: it is the model name that goes in the URL.
        Config::parse(&with_models(bedrock, OK, "openai/m", "p", "p")).unwrap();
        let odd = bedrock.replace("\"p\"", "\"p?x\"");
        assert!(Config::parse(&with_models(&odd, OK, "openai/m", "p?x", OK)).is_err());
    }

    /// On the providers that build a URL from the model, nothing that could add a path segment, a
    /// query, a fragment or another method gets past the parser, wherever the model is named.
    #[test]
    fn a_model_that_could_change_a_url_is_refused_at_parse() {
        let block = |lines: &str| format!("[[provider]]\nid = \"p\"\n{lines}\n");
        let gemini = block("dialect = \"gemini\"\nbase_url = \"http://h\"");
        let bedrock =
            block("dialect = \"anthropic\"\nauth = \"aws_sigv4\"\nregion = \"us-east-1\"");
        let vertex =
            block("dialect = \"anthropic\"\nauth = \"gcp_oauth\"\nregion = \"r\"\nproject = \"p\"");
        let azure = block(
            "dialect = \"openai\"\nauth = \"azure_api_key\"\nbase_url = \"https://r.openai.azure.com\"\n\
             api_version = \"2024-10-21\"\napi_key_env = \"K\"",
        );
        let body = block("dialect = \"openai\"\nbase_url = \"http://h\"");
        let anthropic = block("dialect = \"anthropic\"\nbase_url = \"http://h\"");
        let long = "a".repeat(257);
        for (provider, good, bad) in [
            (&gemini, "gemini-2.5-pro", "m:streamGenerateContent"),
            (
                &bedrock,
                "us.anthropic.claude-3-5-haiku-20241022-v1:0",
                "m@1",
            ),
            (&vertex, "claude-haiku-4-5@20251001", "m:streamRawPredict"),
            (&azure, "gpt-4.1_mini", "m:x"),
        ] {
            let good = format!("p/{good}");
            let parse =
                |m: [&str; 4]| Config::parse(&with_models(provider, m[0], m[1], m[2], m[3]));
            parse([&good; 4]).unwrap();
            for bad in [
                bad,
                "a/b",
                "../../evil",
                "a/../../evil",
                "..",
                ".",
                ".a",
                "x?y=1",
                "x#z",
                "x%2Fy",
                "x%2e%2e",
                "x\\y",
                "a b",
                "\u{e9}",
                "",
                &long,
            ] {
                let bad = format!("p/{bad}");
                for at in 0..4 {
                    let mut m = [good.as_str(); 4];
                    m[at] = &bad;
                    let e = parse(m).unwrap_err().to_string();
                    assert!(e.contains(&format!("{bad:?}")), "{provider}{bad}: {e}");
                }
            }
        }
        // These send the model in the body, where its punctuation means nothing.
        for provider in [&body, &anthropic] {
            for m in ["p/a/b:free", "p/a?b#c%2F"] {
                Config::parse(&with_models(provider, m, m, m, m)).unwrap();
            }
        }
    }

    #[test]
    fn window_parsing_units_and_errors() {
        assert_eq!(parse_window("90s").unwrap(), Duration::from_secs(90));
        assert_eq!(parse_window("30m").unwrap(), Duration::from_secs(1800));
        assert_eq!(parse_window("2h").unwrap(), Duration::from_secs(7200));
        assert_eq!(parse_window("1d").unwrap(), Duration::from_secs(86_400));
        assert!(parse_window("30x").is_err());
        assert!(parse_window("abc").is_err());
    }

    #[test]
    fn empty_config_defaults() {
        let c = Config::parse("").unwrap();
        assert!(c.routes.is_empty());
        assert_eq!(c.escalation.max_rungs_per_request, 3);
        assert_eq!(c.budget.on_exhausted, OnExhausted::ServeBestAttempt);
    }

    // ── ExplorationConfig parse / validation ──────────────────────────────────

    #[test]
    fn parses_exploration_config() {
        let c = Config::parse("[escalation.exploration]\nepsilon = 0.1\n").unwrap();
        let exp = c
            .escalation
            .exploration
            .expect("[escalation.exploration] should parse");
        assert!((exp.epsilon - 0.1).abs() < 1e-12);
        // Absent => None (deterministic policy, byte-identical behavior).
        assert!(Config::parse("").unwrap().escalation.exploration.is_none());
    }

    /// An out-of-range e-process grid must be REJECTED at parse, not silently filtered.
    ///
    /// `EProcessRiskControl::new` drops non-finite entries so a bad grid cannot panic — correct for
    /// a library, wrong for config. An operator who writes `grid = [2.0, 3.0]` would otherwise get
    /// an empty grid, certify nothing, and read "no threshold certified" in the report:
    /// indistinguishable from insufficient data. The same silent-collapse shape as the Bonferroni
    /// failure in ADR 0011, arriving through a typo. Flagged in review.
    #[test]
    fn an_out_of_range_eprocess_grid_is_rejected_not_filtered() {
        let good = "[escalation.eprocess]\nalpha = 0.1\ndelta = 0.05\ngrid = [0.0, 0.5, 1.0]\n";
        assert!(Config::parse(good).is_ok(), "a valid grid must parse");

        for bad in [
            "[escalation.eprocess]\nalpha = 0.1\ndelta = 0.05\ngrid = [2.0]\n",
            "[escalation.eprocess]\nalpha = 0.1\ndelta = 0.05\ngrid = [-0.5, 0.5]\n",
            "[escalation.eprocess]\nalpha = 0.1\ndelta = 0.05\ngrid = []\n",
        ] {
            assert!(
                matches!(Config::parse(bad), Err(Error::InvalidConfig(_))),
                "must reject: {bad}"
            );
        }
    }

    /// `alpha` and `delta` are probabilities. Zero or one makes the guarantee vacuous or
    /// unreachable — `delta = 0` in particular means the crossing level is infinite and nothing can
    /// ever certify, which is a silent no-op rather than an error at runtime.
    #[test]
    fn degenerate_eprocess_alpha_or_delta_is_rejected() {
        for bad in [
            "[escalation.eprocess]\nalpha = 0.0\ndelta = 0.05\n",
            "[escalation.eprocess]\nalpha = 1.0\ndelta = 0.05\n",
            "[escalation.eprocess]\nalpha = 0.1\ndelta = 0.0\n",
            "[escalation.eprocess]\nalpha = 0.1\ndelta = 1.0\n",
            // bet = 0 clamps to 0 at runtime: the betting factor is always 1, the e-value never
            // moves, and nothing can ever certify. Silent, permanent, and indistinguishable from
            // insufficient data.
            "[escalation.eprocess]\nalpha = 0.1\ndelta = 0.05\nbet = 0.0\n",
            "[escalation.eprocess]\nalpha = 0.1\ndelta = 0.05\nbet = 1.5\n",
        ] {
            assert!(
                matches!(Config::parse(bad), Err(Error::InvalidConfig(_))),
                "must reject: {bad}"
            );
        }
    }

    #[test]
    fn exploration_epsilon_boundary_valid() {
        // Upper bound 0.5 is allowed.
        let c = Config::parse("[escalation.exploration]\nepsilon = 0.5\n").unwrap();
        assert!((c.escalation.exploration.unwrap().epsilon - 0.5).abs() < 1e-12);
    }

    #[test]
    fn exploration_epsilon_above_half_rejected() {
        let bad = "[escalation.exploration]\nepsilon = 0.51\n";
        assert!(
            matches!(Config::parse(bad), Err(Error::InvalidConfig(_))),
            "epsilon > 0.5 must be rejected"
        );
    }

    #[test]
    fn exploration_epsilon_zero_rejected() {
        let bad = "[escalation.exploration]\nepsilon = 0.0\n";
        assert!(
            matches!(Config::parse(bad), Err(Error::InvalidConfig(_))),
            "epsilon = 0 must be rejected (must be strictly positive)"
        );
    }

    #[test]
    fn exploration_epsilon_negative_rejected() {
        let bad = "[escalation.exploration]\nepsilon = -0.1\n";
        assert!(
            matches!(Config::parse(bad), Err(Error::InvalidConfig(_))),
            "epsilon < 0 must be rejected"
        );
    }

    #[test]
    fn gate_def_schema_and_on_abstain_parse() {
        let toml = r#"
[[route]]
match = {}
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]
gates = ["extract-shape"]

[[gate]]
id = "extract-shape"
schema = { type = "object", required = ["name"] }
on_abstain = "fail_closed"
"#;
        let config = Config::parse(toml).expect("schema gate def must parse");
        let def = &config.gate_defs[0];
        assert_eq!(def.id, "extract-shape");
        let schema = def.schema.as_ref().expect("schema captured");
        assert_eq!(schema["type"], "object");
        assert_eq!(def.on_abstain, AbstainPolicy::FailClosed);
    }

    #[test]
    fn gate_def_on_abstain_defaults_fail_open() {
        let toml = r#"
[[route]]
match = {}
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]

[[gate]]
id = "tests"
cmd = ["true"]
"#;
        let config = Config::parse(toml).expect("parse");
        assert_eq!(config.gate_defs[0].on_abstain, AbstainPolicy::FailOpen);
    }

    #[test]
    fn gate_def_rejects_schema_plus_cmd() {
        let toml = r#"
[[route]]
match = {}
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]

[[gate]]
id = "both"
cmd = ["true"]
schema = { type = "object" }
"#;
        let err = Config::parse(toml).unwrap_err();
        assert!(
            err.to_string().contains("exactly one"),
            "two kinds must be rejected: {err}"
        );
    }

    #[test]
    fn gate_def_decision_parses_with_defaults() {
        let toml = r#"
[[route]]
match = {}
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]
gates = ["verify"]

[[gate]]
id = "verify"
decision = { provider = "typesafe" }
"#;
        let config = Config::parse(toml).expect("decision gate def must parse");
        let def = &config.gate_defs[0];
        let d = def.decision.as_ref().expect("decision captured");
        assert_eq!(d.provider, "typesafe");
        assert_eq!(d.model, "jev-latest");
        assert_eq!(d.api_key_env, "TYPESAFE_API_KEY");
        assert_eq!(d.base_url, "https://api.typesafe.ai");
        assert_eq!(d.timeout_ms, 1_000);
        assert!((d.threshold - 0.5).abs() < 1e-12);
        assert!(d.instructions.is_none());
    }

    #[test]
    fn gate_def_decision_overrides_every_field() {
        let toml = r#"
[[route]]
match = {}
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]
gates = ["verify"]

[[gate]]
id = "verify"
decision = { provider = "typesafe", model = "jev-mini", api_key_env = "MY_KEY", base_url = "https://example.test", timeout_ms = 250, threshold = 0.9, instructions = "be strict" }
"#;
        let config = Config::parse(toml).expect("parse");
        let d = config.gate_defs[0].decision.as_ref().unwrap();
        assert_eq!(d.model, "jev-mini");
        assert_eq!(d.api_key_env, "MY_KEY");
        assert_eq!(d.base_url, "https://example.test");
        assert_eq!(d.timeout_ms, 250);
        assert!((d.threshold - 0.9).abs() < 1e-12);
        assert_eq!(d.instructions.as_deref(), Some("be strict"));
    }

    #[test]
    fn gate_def_rejects_decision_plus_judge() {
        let toml = r#"
[[route]]
match = {}
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]

[[gate]]
id = "both"
decision = { provider = "typesafe" }
judge = { model = "anthropic/claude-opus-4-8" }
"#;
        let err = Config::parse(toml).unwrap_err();
        assert!(
            err.to_string().contains("exactly one"),
            "two kinds must be rejected: {err}"
        );
    }

    #[test]
    fn gate_def_rejects_unsupported_decision_provider() {
        let toml = r#"
[[route]]
match = {}
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]

[[gate]]
id = "verify"
decision = { provider = "acme" }
"#;
        let err = Config::parse(toml).unwrap_err();
        assert!(
            matches!(err, Error::InvalidConfig(_)),
            "unsupported provider must be rejected: {err}"
        );
    }

    #[test]
    fn gate_def_rejects_decision_threshold_outside_open_interval() {
        for bad in ["0.0", "1.0", "1.5", "-0.1"] {
            let toml = format!(
                r#"
[[route]]
match = {{}}
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]

[[gate]]
id = "verify"
decision = {{ provider = "typesafe", threshold = {bad} }}
"#
            );
            assert!(
                matches!(Config::parse(&toml), Err(Error::InvalidConfig(_))),
                "threshold {bad} outside (0,1) must be rejected"
            );
        }
    }

    #[test]
    fn gate_def_rejects_decision_zero_timeout() {
        let toml = r#"
[[route]]
match = {}
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]

[[gate]]
id = "verify"
decision = { provider = "typesafe", timeout_ms = 0 }
"#;
        assert!(matches!(Config::parse(toml), Err(Error::InvalidConfig(_))));
    }

    #[test]
    fn keys_that_could_never_act_are_rejected_with_the_reason() {
        let route = |m: &str, extra: &str| {
            format!(
                "[[route]]\nmatch = {{ {m} }}\nmode = \"enforce\"\n\
                 ladder = [\"anthropic/claude-haiku-4-5\"]\n{extra}"
            )
        };
        let err = |toml: String| Config::parse(&toml).unwrap_err().to_string();
        for lang in ["\"rust\"", "[\"rust\", \"go\"]"] {
            let e = err(route(&format!("language = {lang}"), ""));
            assert!(e.contains("can never match"), "{e}");
        }
        let session =
            |on: &str| format!("[route.session]\npolicy = \"pin\"\nupgrade_on = [{on}]\n");
        let e = err(route("", &session("\"gate_fail\", \"repeat_tool_errors\"")));
        assert!(e.contains("not implemented"), "{e}");
        assert!(Config::parse(&route("", &session("\"gate_fail\""))).is_ok());
    }

    #[test]
    fn cache_ttl_and_write_multiplier_parse_and_are_validated() {
        let price = "[[price]]\nmodel = \"x/y\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n";
        let c = Config::parse(&format!(
            "{price}cache_write_multiplier = 1.0\ncache_write_1h_multiplier = 1.5\n\
             [cache_ttl_secs]\nopenai = 600\n"
        ))
        .expect("valid");
        assert_eq!(c.cache_ttl_secs.get("openai"), Some(&600));
        let p = c.price_table().get("x/y").expect("priced");
        assert!((p.cache_write_multiplier - 1.0).abs() < 1e-12);
        assert!((p.cache_write_1h_multiplier - 1.5).abs() < 1e-12);
        assert!(Config::parse(&format!("{price}cache_write_1h_multiplier = -1.0\n")).is_err());
        assert!(Config::parse(&format!("{price}cache_write_multiplier = -1.0\n")).is_err());
        assert!(Config::parse("[cache_ttl_secs]\nopenai = 0\n").is_err());
        assert!(Config::parse("[cache_ttl_secs]\nopenai = 86401\n").is_err());
    }

    #[test]
    fn price_cache_read_multiplier_is_optional_and_validated() {
        let block = "[[price]]\nmodel = \"a/b\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n";
        let none = Config::parse(block).expect("no window");
        assert_eq!(none.price_table().context_window("a/b"), None);
        let set = Config::parse(&format!("{block}context_window = 1000\n")).expect("window");
        assert_eq!(
            set.price_table().context_window("a/b@low@batch"),
            Some(1000)
        );
        assert!(Config::parse(&format!("{block}context_window = 0\n")).is_err());
        let toml = r#"
[[route]]
match = {}
mode = "observe"
ladder = ["anthropic/claude-haiku-4-5"]

[[price]]
model = "anthropic/claude-haiku-4-5"
input_per_mtok = 1.0
output_per_mtok = 5.0
"#;
        let c = Config::parse(toml).expect("omitted field parses");
        let m = |c: &Config| c.price_table().get("anthropic/claude-haiku-4-5").unwrap();
        assert!((m(&c).cache_read_multiplier - 0.1).abs() < 1e-12);
        let c = Config::parse(&format!("{toml}cache_read_multiplier = 0.25\n")).expect("set");
        assert!((m(&c).cache_read_multiplier - 0.25).abs() < 1e-12);
        assert!(Config::parse(&format!("{toml}cache_read_multiplier = -0.1\n")).is_err());
    }

    #[test]
    fn price_overrides_parse_and_validate() {
        let toml = r#"
[[route]]
match = {}
mode = "observe"
ladder = ["anthropic/claude-haiku-4-5"]

[[price]]
model = "anthropic/claude-haiku-4-5"
input_per_mtok = 0.8
output_per_mtok = 4.0
"#;
        let config = Config::parse(toml).expect("price override must parse");
        assert_eq!(config.price_defs[0].model, "anthropic/claude-haiku-4-5");
        assert!((config.price_defs[0].input_per_mtok - 0.8).abs() < 1e-12);

        let bad = toml.replace("input_per_mtok = 0.8", "input_per_mtok = -1.0");
        assert!(Config::parse(&bad).is_err(), "negative price rejected");
    }

    // ── RoutingMode / ModePreset ──────────────────────────────────────────────

    /// The Balanced preset must be a strict no-op: all overrides None/false.
    /// This is the invariant that guarantees byte-identical behaviour when no mode is set.
    #[test]
    fn balanced_preset_is_strict_noop() {
        let p = RoutingMode::Balanced.preset();
        assert!(
            p.speculation.is_none(),
            "Balanced must not override speculation"
        );
        assert!(
            p.max_rungs_delta.is_none(),
            "Balanced must not override max_rungs"
        );
        assert!(!p.start_at_top, "Balanced must not set start_at_top");
    }

    #[test]
    fn cost_preset_disables_speculation() {
        let p = RoutingMode::Cost.preset();
        assert_eq!(p.speculation, Some(0));
        assert!(p.max_rungs_delta.is_none());
        assert!(!p.start_at_top);
    }

    #[test]
    fn quality_preset_bumps_max_rungs_and_disables_speculation() {
        let p = RoutingMode::Quality.preset();
        assert_eq!(p.max_rungs_delta, Some(1));
        assert_eq!(p.speculation, Some(0));
        assert!(!p.start_at_top);
    }

    #[test]
    fn latency_preset_enables_speculation() {
        let p = RoutingMode::Latency.preset();
        assert_eq!(p.speculation, Some(1));
        assert!(p.max_rungs_delta.is_none());
        assert!(!p.start_at_top);
    }

    #[test]
    fn max_preset_sets_start_at_top_and_disables_speculation() {
        let p = RoutingMode::Max.preset();
        assert!(p.start_at_top);
        assert_eq!(p.speculation, Some(0));
        assert!(p.max_rungs_delta.is_none());
    }

    #[test]
    fn routing_mode_as_str_roundtrips() {
        for mode in RoutingMode::ALL {
            let s = mode.as_str();
            let back: RoutingMode = serde_json::from_str(&format!("\"{s}\"")).unwrap();
            assert_eq!(*mode, back, "as_str/serde roundtrip for {s}");
        }
    }

    #[test]
    fn routing_mode_defaults_to_balanced() {
        assert_eq!(RoutingMode::default(), RoutingMode::Balanced);
    }

    #[test]
    fn route_routing_mode_parses_and_defaults_to_none() {
        // Absent → None (byte-identical, no behavioral change).
        let no_mode = Config::parse(
            "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n",
        )
        .unwrap();
        assert_eq!(no_mode.routes[0].routing_mode, None);

        // Explicit cost mode.
        let with_mode = Config::parse(
            "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\nrouting_mode = \"cost\"\n",
        )
        .unwrap();
        assert_eq!(with_mode.routes[0].routing_mode, Some(RoutingMode::Cost));
    }

    #[test]
    fn all_routing_modes_have_non_empty_description_and_tradeoff() {
        for mode in RoutingMode::ALL {
            let p = mode.preset();
            assert!(
                !p.description.is_empty(),
                "mode {} has empty description",
                mode.as_str()
            );
            assert!(
                !p.tradeoff.is_empty(),
                "mode {} has empty tradeoff",
                mode.as_str()
            );
        }
    }

    #[test]
    fn bandit_thompson_and_band_parse_and_validate() {
        let toml = r#"
[[route]]
match = {}
mode = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]

[escalation]
speculation = 1
speculation_band = [0.3, 0.7]

[escalation.bandit]
algorithm = "thompson"
discount = 0.98
"#;
        let config = Config::parse(toml).expect("thompson + band must parse");
        let b = config.escalation.bandit.as_ref().unwrap();
        assert_eq!(b.algorithm, BanditAlgorithm::Thompson);
        assert!((b.discount - 0.98).abs() < 1e-12);
        assert_eq!(config.escalation.speculation_band, Some([0.3, 0.7]));

        // Defaults: ucb1, discount 1.0, no band.
        let plain = Config::parse(
            "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n[escalation.bandit]\n",
        )
        .unwrap();
        let b = plain.escalation.bandit.as_ref().unwrap();
        assert_eq!(b.algorithm, BanditAlgorithm::Ucb1);
        assert!((b.discount - 1.0).abs() < 1e-12);

        // Bad discount and bad band are rejected.
        assert!(Config::parse(&toml.replace("discount = 0.98", "discount = 0.0")).is_err());
        assert!(
            Config::parse(&toml.replace(
                "speculation_band = [0.3, 0.7]",
                "speculation_band = [0.9, 0.2]"
            ))
            .is_err()
        );
    }

    // ── ProbeConfig parse / validation ───────────────────────────────────────

    #[test]
    fn probe_absent_defaults_to_none() {
        // Default off = byte-identical to today.
        let c = Config::parse("").unwrap();
        assert!(c.escalation.probe.is_none());
    }

    #[test]
    fn parses_valid_probe_config() {
        let c = Config::parse("[escalation.probe]\nk = 5\nsample_rate = 0.1\n").unwrap();
        let p = c.escalation.probe.expect("[escalation.probe] should parse");
        assert_eq!(p.k, 5);
        assert!((p.sample_rate - 0.1).abs() < 1e-12);
    }

    #[test]
    fn probe_sample_rate_boundaries_accepted() {
        // 0.0 (never probe) and 1.0 (always probe) are both valid.
        let c0 = Config::parse("[escalation.probe]\nk = 2\nsample_rate = 0.0\n").unwrap();
        assert!((c0.escalation.probe.unwrap().sample_rate - 0.0).abs() < 1e-12);
        let c1 = Config::parse("[escalation.probe]\nk = 8\nsample_rate = 1.0\n").unwrap();
        assert!((c1.escalation.probe.unwrap().sample_rate - 1.0).abs() < 1e-12);
    }

    #[test]
    fn probe_rejects_k_below_2() {
        let bad = "[escalation.probe]\nk = 1\nsample_rate = 0.5\n";
        assert!(
            matches!(Config::parse(bad), Err(Error::InvalidConfig(_))),
            "k=1 must be rejected"
        );
    }

    #[test]
    fn probe_rejects_k_above_8() {
        let bad = "[escalation.probe]\nk = 9\nsample_rate = 0.5\n";
        assert!(
            matches!(Config::parse(bad), Err(Error::InvalidConfig(_))),
            "k=9 must be rejected"
        );
    }

    #[test]
    fn probe_rejects_sample_rate_above_1() {
        let bad = "[escalation.probe]\nk = 5\nsample_rate = 1.5\n";
        assert!(
            matches!(Config::parse(bad), Err(Error::InvalidConfig(_))),
            "sample_rate=1.5 must be rejected"
        );
    }

    #[test]
    fn probe_rejects_negative_sample_rate() {
        let bad = "[escalation.probe]\nk = 5\nsample_rate = -0.1\n";
        assert!(
            matches!(Config::parse(bad), Err(Error::InvalidConfig(_))),
            "negative sample_rate must be rejected"
        );
    }

    #[test]
    fn predictor_config_parses_and_validates() {
        let base = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n[escalation.predictor]\nlr = 0.05\nl2 = 0.001\n";
        let cfg = Config::parse(base).expect("valid predictor must parse");
        let pred = cfg.escalation.predictor.unwrap();
        assert!((pred.lr - 0.05).abs() < 1e-12 && (pred.l2 - 0.001).abs() < 1e-12);
        // defaults when omitted
        let d = Config::parse("[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n[escalation.predictor]\n").unwrap();
        assert!(d.escalation.predictor.is_some());
        // bad lr / l2 rejected
        assert!(Config::parse(&base.replace("lr = 0.05", "lr = 0.0")).is_err());
        assert!(Config::parse(&base.replace("lr = 0.05", "lr = 1.5")).is_err());
        assert!(Config::parse(&base.replace("l2 = 0.001", "l2 = -1.0")).is_err());
    }

    #[test]
    fn prior_config_parses_and_validates() {
        let base = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\", \"anthropic/claude-sonnet-5\"]\n[escalation.prior]\nprovider = \"typesafe\"\nrungs = [\"cheap\", \"strong\"]\n";
        let cfg = Config::parse(base).expect("valid prior must parse");
        let prior = cfg.escalation.prior.unwrap();
        assert_eq!(prior.model, "jev-latest");
        assert_eq!(prior.api_key_env, "TYPESAFE_API_KEY");
        assert_eq!(prior.base_url, "https://api.typesafe.ai");
        assert_eq!(prior.timeout_ms, 150);
        assert!((prior.strength - 10.0).abs() < 1e-12);
        assert_eq!(prior.rungs, vec!["cheap".to_owned(), "strong".to_owned()]);
    }

    #[test]
    fn prior_config_overrides_all_defaults() {
        let cfg = Config::parse(
            "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n\
             [escalation.prior]\nprovider = \"typesafe\"\nmodel = \"jev-2\"\n\
             api_key_env = \"MY_KEY\"\nbase_url = \"https://example.test\"\ntimeout_ms = 500\n\
             strength = 5.0\nrungs = [\"cheap\"]\n",
        )
        .unwrap();
        let prior = cfg.escalation.prior.unwrap();
        assert_eq!(prior.model, "jev-2");
        assert_eq!(prior.api_key_env, "MY_KEY");
        assert_eq!(prior.base_url, "https://example.test");
        assert_eq!(prior.timeout_ms, 500);
        assert!((prior.strength - 5.0).abs() < 1e-12);
    }

    #[test]
    fn prior_rejects_unsupported_provider() {
        let bad = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n[escalation.prior]\nprovider = \"openai\"\nrungs = [\"cheap\"]\n";
        assert!(
            matches!(Config::parse(bad), Err(Error::InvalidConfig(_))),
            "unsupported provider must be rejected"
        );
    }

    #[test]
    fn prior_rejects_non_positive_strength() {
        let base = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n[escalation.prior]\nprovider = \"typesafe\"\nrungs = [\"cheap\"]\nstrength = ";
        assert!(matches!(
            Config::parse(&format!("{base}0.0\n")),
            Err(Error::InvalidConfig(_))
        ));
        assert!(matches!(
            Config::parse(&format!("{base}-1.0\n")),
            Err(Error::InvalidConfig(_))
        ));
    }

    #[test]
    fn prior_rejects_zero_timeout() {
        let bad = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n[escalation.prior]\nprovider = \"typesafe\"\nrungs = [\"cheap\"]\ntimeout_ms = 0\n";
        assert!(matches!(Config::parse(bad), Err(Error::InvalidConfig(_))));
    }

    #[test]
    fn prior_rejects_empty_rungs() {
        let bad = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n[escalation.prior]\nprovider = \"typesafe\"\nrungs = []\n";
        assert!(matches!(Config::parse(bad), Err(Error::InvalidConfig(_))));
    }

    #[test]
    fn prior_rejects_rung_count_mismatch_with_enforce_ladder() {
        // Ladder has 2 rungs, prior names only 1 -> reject.
        let bad = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\", \"anthropic/claude-sonnet-5\"]\n[escalation.prior]\nprovider = \"typesafe\"\nrungs = [\"only-one\"]\n";
        let err = Config::parse(bad).expect_err("rung count mismatch must be rejected");
        assert!(matches!(err, Error::InvalidConfig(_)));
    }

    #[test]
    fn prior_ignores_rung_count_mismatch_on_observe_only_routes() {
        // An observe-mode route's ladder isn't enforced, so a mismatched prior there is harmless.
        let cfg = Config::parse(
            "[[route]]\nmatch = {}\nmode = \"observe\"\nladder = [\"anthropic/claude-haiku-4-5\", \"anthropic/claude-sonnet-5\"]\n\
             [escalation.prior]\nprovider = \"typesafe\"\nrungs = [\"only-one\"]\n",
        )
        .expect("observe-only ladder mismatch must not be rejected");
        assert_eq!(cfg.escalation.prior.unwrap().rungs.len(), 1);
    }

    #[test]
    fn prior_absent_by_default() {
        let cfg = Config::parse(
            "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n",
        )
        .unwrap();
        assert!(cfg.escalation.prior.is_none());
    }

    /// An unpriced ladder rung must be rejected at parse. The router prices a call with
    /// `cost_usd(..).unwrap_or(0.0)`, so accepting one would put a spend nobody measured into a
    /// tamper-evident receipt and leave every `[budget]` cap permanently un-trippable — the two
    /// failures this product can least afford.
    #[test]
    fn unpriced_ladder_rung_is_rejected_and_an_explicit_price_fixes_it() {
        let unpriced =
            "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"ollama/qwen2.5-coder:7b\"]\n";
        let err = Config::parse(unpriced).expect_err("an unpriced rung must not parse");
        let msg = err.to_string();
        assert!(
            msg.contains("ollama/qwen2.5-coder:7b") && msg.contains("[[price]]"),
            "the error must name the rung and the fix, got: {msg}"
        );

        // A self-hosted model really is free — but it has to SAY so.
        let declared = format!(
            "[[price]]\nmodel = \"ollama/qwen2.5-coder:7b\"\ninput_per_mtok = 0.0\noutput_per_mtok = 0.0\n{unpriced}"
        );
        let cfg = Config::parse(&declared).expect("an explicit zero price is legal");
        assert_eq!(
            cfg.price_table()
                .get("ollama/qwen2.5-coder:7b")
                .unwrap()
                .input_per_mtok,
            0.0
        );

        // The built-in first-party models still need no ceremony.
        assert!(
            Config::parse("[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n").is_ok()
        );
    }

    /// ADR 0024: naming a catalog model is enough. The dollar amounts are worked by hand from the
    /// vendors' pages (each entry's `source`), read 2026-12-23.
    #[test]
    fn a_catalog_model_needs_no_price_block_and_bills_the_published_rate() {
        const GPT: &str = "openai/gpt-5.4";
        const HAIKU: &str = "anthropic/claude-haiku-4-5";
        let route = format!(
            "[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"{HAIKU}\", \"{GPT}@high\"]\n"
        );
        let prices = Config::parse(&route).unwrap().price_table();
        let usd = |m: &str, input, cache_read, output| {
            let usage = crate::TokenUse {
                input,
                cache_read,
                output,
                ..Default::default()
            };
            prices.cost_usd_with_cache(m, usage).unwrap()
        };
        for (got, by_hand) in [
            // $1 in, $5 out: 0.10 + 0.05.
            (usd(HAIKU, 100_000, 0, 10_000), 0.15),
            // $2.50 in, $0.25 cached, $15 out: 0.50 + 0.01 + 0.15.
            (usd(GPT, 200_000, 40_000, 10_000), 0.66),
            // Over 272K tokens, $5 in and $22.50 out: 2.00 + 0.225.
            (usd(GPT, 400_000, 0, 10_000), 2.225),
        ] {
            assert!((got - by_hand).abs() < 1e-9, "{got} is not {by_hand}");
        }

        // An operator's block replaces it; a name the catalog does not have is still refused.
        let own = format!(
            "[[price]]\nmodel = \"{HAIKU}\"\ninput_per_mtok = 0.8\noutput_per_mtok = 4.0\n{route}"
        );
        let own = Config::parse(&own).unwrap().price_table();
        assert_eq!(own.get(HAIKU).unwrap().input_per_mtok, 0.8);
        assert_eq!(own.source(HAIKU), Some(crate::PriceSource::Operator));
        let unknown = route.replace(HAIKU, "anthropic/claude-haiku-4-55");
        let err = Config::parse(&unknown).unwrap_err().to_string();
        assert!(
            err.contains("claude-haiku-4-55") && err.contains("[[price]]"),
            "{err}"
        );
    }

    /// Shadow is off unless asked for, and a nonsensical setting must fail loudly at parse rather
    /// than being clamped — a silently-corrected ceiling would spend a different amount than the
    /// operator authorised.
    #[test]
    fn shadow_config_parses_and_validates() {
        let base = "[[route]]\nmatch = {}\nmode = \"observe\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n";
        let none = Config::parse(base).unwrap();
        assert!(
            none.routes[0].shadow.is_none(),
            "shadow must be off by default"
        );

        let ok = Config::parse(&format!(
            "{base}[route.shadow]\nsample_rate = 0.25\nmax_usd_per_day = 5.0\n"
        ))
        .unwrap();
        let sh = ok.routes[0].shadow.expect("shadow parsed");
        assert!((sh.sample_rate - 0.25).abs() < f64::EPSILON);
        assert!((sh.max_usd_per_day - 5.0).abs() < f64::EPSILON);

        for bad in [
            "sample_rate = 1.5\nmax_usd_per_day = 5.0",
            "sample_rate = -0.1\nmax_usd_per_day = 5.0",
            "sample_rate = 0.1\nmax_usd_per_day = -1.0",
        ] {
            assert!(
                Config::parse(&format!("{base}[route.shadow]\n{bad}\n")).is_err(),
                "invalid shadow config accepted: {bad}"
            );
        }
    }

    /// Same for rollout: absent by default, invalid percent rejected at parse.
    #[test]
    fn rollout_config_parses_and_validates() {
        let base = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n";
        assert!(Config::parse(base).unwrap().routes[0].rollout.is_none());
        let ok = Config::parse(&format!(
            "{base}[route.rollout]\npercent = 5.0\nkey = \"session\"\n"
        ))
        .unwrap();
        assert!((ok.routes[0].rollout.unwrap().percent - 5.0).abs() < f64::EPSILON);
        assert!(Config::parse(&format!("{base}[route.rollout]\npercent = 140.0\n")).is_err());
    }

    /// Several `[[route.challenger]]` tables (ADR 0019 §A).
    #[test]
    fn several_challengers_parse_and_incoherent_families_are_rejected() {
        let route = "[[route]]\nmatch = {}\nmode = \"enforce\"\n\
                     ladder = [\"anthropic/claude-sonnet-5\"]\ngates = [\"json-valid\"]\n";
        let ch = |ladder: &str, rest: &str| {
            format!("[[route.challenger]]\nladder = [\"{ladder}\"]\n{rest}\n")
        };
        let paired = "mode = \"paired\"\nmax_usd_per_day = 1.0";
        let (haiku, gpt) = ("anthropic/claude-haiku-4-5", "openai/gpt-4.1-mini");
        let ok = Config::parse(&format!("{route}{}{}", ch(haiku, paired), ch(gpt, paired)));
        let ok = ok.expect("two paired challengers");
        assert_eq!(ok.routes[0].challenger.len(), 2);
        assert_eq!(ok.routes[0].challenger[1].ladder, [gpt]);

        // One table and a one-element array are the same config, with the original fingerprint.
        let table = format!(
            "{route}{}",
            ch(haiku, paired).replace("[[", "[").replace("]]", "]")
        );
        let one = Config::parse(&table).expect("table");
        let arr = Config::parse(&format!("{route}{}", ch(haiku, paired))).expect("array of one");
        assert_eq!(one.routes[0].challenger, arr.routes[0].challenger);
        let r = &one.routes[0];
        let fp = crate::rollout::Challenger::family_fingerprint(&r.challenger, 0, &r.ladder);
        assert_eq!(fp, Some(r.challenger[0].fingerprint(&r.ladder)));

        let err = |body: String| {
            Config::parse(&format!("{route}{body}"))
                .unwrap_err()
                .to_string()
        };
        assert!(err(ch(haiku, "percent = 5.0") + &ch(gpt, "percent = 5.0")).contains("paired"));
        assert!(
            err(ch(haiku, paired) + &ch(gpt, &format!("{paired}\nalpha = 0.1")))
                .contains("same alpha")
        );
        assert!(err(ch(haiku, paired) + &ch(haiku, paired)).contains("same ladder"));
        // The second table gets every check the first one does.
        assert!(err(ch(haiku, paired) + &ch("groq/unpriced", paired)).contains("no price"));
        assert!(err(ch(haiku, paired) + &ch(gpt, "mode = \"paired\"")).contains("max_usd_per_day"));
        for shape in ["[route.challenger]", "[[route.challenger]]"] {
            let e = err(format!("{shape}\nladder = [\"{haiku}\"]\nbogus = 1\n"));
            assert!(e.contains("bogus"), "{shape}: {e}");
        }
    }

    /// Evidence belongs to a fixed family: membership changes start over, order does not matter.
    #[test]
    fn family_fingerprints_cover_every_member() {
        use crate::rollout::Challenger;
        let parse = |ladders: &[&str]| -> Vec<Challenger> {
            ladders
                .iter()
                .map(|l| {
                    toml::from_str(&format!(
                        "ladder = [\"{l}\"]\nmode = \"paired\"\nmax_usd_per_day = 1.0"
                    ))
                    .unwrap()
                })
                .collect()
        };
        let inc = ["p/top".to_owned()];
        let fp = |f: &[Challenger], ix| Challenger::family_fingerprint(f, ix, &inc).unwrap();
        let ab = parse(&["p/a", "p/b"]);
        let ba = parse(&["p/b", "p/a"]);
        assert_ne!(fp(&ab, 0), fp(&ab, 1));
        assert_eq!(fp(&ab, 0), fp(&ba, 1));
        assert_ne!(fp(&ab, 0), fp(&parse(&["p/a"]), 0));
        assert_ne!(fp(&ab, 0), fp(&parse(&["p/a", "p/b", "p/c"]), 0));
        assert_eq!(Challenger::family_fingerprint(&ab, 2, &inc), None);
    }

    #[test]
    fn audit_slice_is_off_by_default_and_validated() {
        assert!(Config::parse("").unwrap().escalation.audit.is_none());
        let audit = |rate: &str| Config::parse(&format!("[escalation.audit]\nrate = {rate}\n"));
        assert!(audit("0.01").unwrap().escalation.audit.is_some());
        for bad in ["-0.1", "1.1", "nan", "0.00001"] {
            assert!(
                audit(bad).unwrap_err().to_string().contains("rate"),
                "{bad}"
            );
        }
        assert!(Config::parse("[escalation.audit]\nrate = 0.1\narm = \"top\"\n").is_err());
    }

    /// The TOML in ADR 0019, and the guide pages that repeat it, parses.
    #[test]
    fn adr_0019_examples_parse() {
        let doc = include_str!("../../../docs/adr/0019-certificate-v2.md");
        let blocks: Vec<&str> = doc
            .split("```toml\n")
            .skip(1)
            .filter_map(|b| b.split("```").next())
            .collect();
        assert!(!blocks.is_empty());
        for b in blocks {
            Config::parse(b).unwrap_or_else(|e| panic!("{e}\n{b}"));
        }
        // The guide's copies: one continues a route, the other stands alone.
        let html = |doc: &'static str, start: &str| {
            let at = doc.find(start).unwrap_or_else(|| panic!("{start} is gone"));
            doc[at..].split("</code>").next().unwrap_or_default()
        };
        let guide = html(
            include_str!("../../../docs/guide/experiments.html"),
            "[[route.challenger]]\nladder",
        );
        let route = "[[route]]\nmode = \"enforce\"\nladder = [\"anthropic/claude-sonnet-5\"]\n\
                     gates = [\"json-valid\"]\n";
        let c = Config::parse(&format!("{route}{guide}")).expect("experiments.html");
        assert_eq!(c.routes[0].challenger.len(), 2);
        let guide = html(
            include_str!("../../../docs/guide/guarantee.html"),
            "[escalation.audit]\n",
        );
        let c = Config::parse(guide).expect("guarantee.html");
        assert!(c.escalation.audit.is_some());
    }

    /// `[route.challenger]` (ADR 0014): one accept and every rejection the brief names.
    #[test]
    fn challenger_config_parses_and_rejects_incoherent_setups() {
        let route =
            "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-sonnet-5\"]\n";
        let obs =
            "[[route]]\nmatch = {}\nmode = \"observe\"\nladder = [\"anthropic/claude-sonnet-5\"]\n";
        let ch = |body: &str| format!("{route}[route.challenger]\n{body}\n");

        assert!(
            Config::parse(route).unwrap().routes[0]
                .challenger
                .is_empty()
        );
        let ok = Config::parse(&ch(
            "ladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 10.0",
        ))
        .unwrap();
        let c = ok.routes[0].challenger.first().expect("parsed");
        assert!((c.margin - crate::select::DEFAULT_MARGIN).abs() < f64::EPSILON);
        assert!((c.alpha - crate::select::DEFAULT_ALPHA).abs() < f64::EPSILON);

        // A built-in OpenAI-compatible provider resolves without a `[[provider]]` block, exactly as
        // it does on the serving path; it still needs its price declared.
        let groq = Config::parse(&format!(
            "{route}[route.challenger]\nladder = [\"groq/llama\"]\npercent = 10.0\n\
             [[price]]\nmodel = \"groq/llama\"\ninput_per_mtok = 0.1\noutput_per_mtok = 0.1\n"
        ));
        assert!(groq.is_ok(), "built-in groq challenger: {groq:?}");

        let bad: &[(&str, String)] = &[
            ("empty ladder", ch("ladder = []\npercent = 10.0")),
            (
                "percent 0",
                ch("ladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 0.0"),
            ),
            (
                "percent 100 (no control arm)",
                ch("ladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 100.0"),
            ),
            (
                "percent > 100",
                ch("ladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 101.0"),
            ),
            (
                "margin 0",
                ch("ladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 10.0\nmargin = 0.0"),
            ),
            (
                "alpha 0.5",
                ch("ladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 10.0\nalpha = 0.5"),
            ),
            (
                "unknown key",
                ch(
                    "ladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 10.0\nmax_escalations = 3",
                ),
            ),
            (
                "same ladder as the route",
                ch("ladder = [\"anthropic/claude-sonnet-5\"]\npercent = 10.0"),
            ),
            (
                "unpriced rung",
                ch("ladder = [\"anthropic/not-a-priced-model\"]\npercent = 10.0"),
            ),
            (
                "unresolvable provider",
                format!(
                    "{route}[route.challenger]\nladder = [\"nope/llama\"]\npercent = 10.0\n\
                     [[price]]\nmodel = \"nope/llama\"\ninput_per_mtok = 0.1\noutput_per_mtok = 0.1\n"
                ),
            ),
            ("malformed rung", ch("ladder = [\"haiku\"]\npercent = 10.0")),
            (
                "observe route",
                format!(
                    "{obs}[route.challenger]\nladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 10.0\n"
                ),
            ),
        ];
        for (why, toml) in bad {
            assert!(Config::parse(toml).is_err(), "accepted: {why}");
        }

        // A declared provider + price makes a custom rung acceptable. The id must not be a built-in,
        // or this would pass without the `[[provider]]` lookup at all.
        assert!(
            !BUILTIN_OPENAI_COMPATIBLE
                .iter()
                .any(|(id, ..)| *id == "myhost")
        );
        assert!(
            Config::parse(&format!(
                "{route}[route.challenger]\nladder = [\"myhost/llama\"]\npercent = 10.0\n\
                 [[provider]]\nid = \"myhost\"\ndialect = \"openai\"\nbase_url = \"http://127.0.0.1:11434\"\n\
                 [[price]]\nmodel = \"myhost/llama\"\ninput_per_mtok = 0.0\noutput_per_mtok = 0.0\n"
            ))
            .is_ok()
        );

        // Paired mode: valid when the route has a meaningful gate, invalid without one.
        let gated = "[[route]]\nmatch = {}\nmode = \"enforce\"\n\
                     ladder = [\"anthropic/claude-sonnet-5\"]\ngates = [\"json-valid\"]\n";
        let paired_ok = format!(
            "{gated}[route.challenger]\nladder = [\"anthropic/claude-haiku-4-5\"]\n\
             mode = \"paired\"\nmax_usd_per_day = 5.0\n"
        );
        assert!(
            Config::parse(&paired_ok).is_ok(),
            "paired with json-valid gate"
        );

        // Paired mode rejected on non-empty-only route.
        let no_gate = "[[route]]\nmatch = {}\nmode = \"enforce\"\n\
                       ladder = [\"anthropic/claude-sonnet-5\"]\n";
        let paired_no_gate = format!(
            "{no_gate}[route.challenger]\nladder = [\"anthropic/claude-haiku-4-5\"]\n\
             mode = \"paired\"\nmax_usd_per_day = 5.0\n"
        );
        assert!(
            Config::parse(&paired_no_gate).is_err(),
            "paired requires meaningful gate"
        );

        // Paired mode with only non-empty gate also rejected.
        let only_nonempty = "[[route]]\nmatch = {}\nmode = \"enforce\"\n\
                             ladder = [\"anthropic/claude-sonnet-5\"]\ngates = [\"non-empty\"]\n";
        let paired_nonempty = format!(
            "{only_nonempty}[route.challenger]\nladder = [\"anthropic/claude-haiku-4-5\"]\n\
             mode = \"paired\"\nmax_usd_per_day = 5.0\n"
        );
        assert!(
            Config::parse(&paired_nonempty).is_err(),
            "paired with only non-empty gate rejected"
        );

        // Paired mode missing max_usd_per_day.
        let paired_no_ceiling = format!(
            "{gated}[route.challenger]\nladder = [\"anthropic/claude-haiku-4-5\"]\n\
             mode = \"paired\"\n"
        );
        assert!(
            Config::parse(&paired_no_ceiling).is_err(),
            "paired without max_usd_per_day"
        );
    }

    // ---- [[mcp_server]] (ADR 0018 D7) -------------------------------------------------------

    fn mcp(extra: &str) -> String {
        format!(
            "[[mcp_server]]\nid = \"gh\"\nurl = \"https://mcp.example.com/mcp\"\ntenants = [\"acme\"]\n{extra}"
        )
    }

    fn mcp_err(toml: &str) -> String {
        Config::parse(toml)
            .expect_err("must be rejected")
            .to_string()
    }

    #[test]
    fn no_mcp_server_table_parses_to_an_empty_list_and_changes_nothing_else() {
        let base = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n";
        let c = Config::parse(base).unwrap();
        assert!(c.mcp_servers.is_empty());
        assert_eq!(c.routes.len(), 1);
        assert_eq!(c.routes[0].ladder, ["anthropic/claude-haiku-4-5"]);
        assert!(Config::parse("").unwrap().mcp_servers.is_empty());
        assert!(Config::default().mcp_servers.is_empty());
        // Adding a server leaves everything else untouched.
        let with = Config::parse(&format!("{base}{}", mcp(""))).unwrap();
        assert_eq!(with.routes.len(), 1);
        assert_eq!(with.mcp_servers.len(), 1);
    }

    #[test]
    fn mcp_defaults_match_d7() {
        let c = Config::parse(&mcp("")).unwrap();
        let s = &c.mcp_servers[0];
        assert_eq!(s.auth_header, "authorization");
        assert_eq!(s.auth_env, None);
        assert_eq!(s.allow_tools, None);
        assert!(s.deny_tools.is_empty() && s.input_requests.is_empty());
        assert_eq!(s.on_tool_change, McpOnToolChange::Warn);
        assert_eq!(s.on_unsupported_schema, McpOnUnsupportedSchema::Allow);
        assert!(!s.allow_private_network);
        assert_eq!(
            (
                s.max_request_bytes,
                s.max_response_bytes,
                s.response_timeout_secs,
                s.idle_timeout_secs,
                s.max_streams_per_tenant
            ),
            (1_048_576, 8_388_608, 60, 300, 4)
        );
    }

    #[test]
    fn mcp_unknown_key_and_missing_required_keys_are_hard_errors() {
        assert!(Config::parse(&mcp("bogus = 1\n")).is_err());
        // tenants has no default (OQ4); id and url are required too.
        assert!(
            Config::parse("[[mcp_server]]\nid = \"a\"\nurl = \"https://x.example\"\n").is_err()
        );
        assert!(
            Config::parse("[[mcp_server]]\nurl = \"https://x.example\"\ntenants = [\"a\"]\n")
                .is_err()
        );
        assert!(Config::parse("[[mcp_server]]\nid = \"a\"\ntenants = [\"a\"]\n").is_err());
    }

    #[test]
    fn mcp_id_charset_length_and_uniqueness() {
        let id = |i: &str| {
            format!(
                "[[mcp_server]]\nid = \"{i}\"\nurl = \"https://x.example\"\ntenants = [\"a\"]\n"
            )
        };
        assert!(Config::parse(&id("a-b_9")).is_ok());
        assert!(Config::parse(&id(&"a".repeat(64))).is_ok());
        for bad in ["", "Upper", "has space", "a/b", "dot.s"] {
            assert!(mcp_err(&id(bad)).contains("id"), "{bad}");
        }
        assert!(mcp_err(&id(&"a".repeat(65))).contains("id"));
        let dup = format!("{}{}", id("same"), id("same"));
        assert!(mcp_err(&dup).contains("duplicate id"));
        assert!(Config::parse(&format!("{}{}", id("one"), id("two"))).is_ok());
    }

    #[test]
    fn mcp_tenants_must_be_non_empty() {
        let t = |v: &str| {
            format!("[[mcp_server]]\nid = \"a\"\nurl = \"https://x.example\"\ntenants = {v}\n")
        };
        assert!(Config::parse(&t("[\"*\"]")).is_ok());
        assert!(mcp_err(&t("[]")).contains("tenants"));
        assert!(mcp_err(&t("[\"\"]")).contains("tenants"));
    }

    #[test]
    fn mcp_tool_patterns_non_empty_star_only_at_end() {
        for ok in [
            "allow_tools = [\"search_*\", \"get_issue\", \"*\"]",
            "deny_tools = [\"delete_*\"]",
        ] {
            assert!(Config::parse(&mcp(&format!("{ok}\n"))).is_ok(), "{ok}");
        }
        for bad in [
            "allow_tools = [\"\"]",
            "allow_tools = [\"a*b\"]",
            "allow_tools = [\"*a\"]",
            "deny_tools = [\"\"]",
            "deny_tools = [\"a**\"]",
            "deny_tools = [\"é*x\"]",
        ] {
            assert!(
                mcp_err(&mcp(&format!("{bad}\n"))).contains("pattern"),
                "{bad}"
            );
        }
    }

    #[test]
    fn mcp_enums_accept_listed_values_only() {
        assert!(Config::parse(&mcp("on_tool_change = \"deny\"\non_unsupported_schema = \"deny\"\ninput_requests = [\"elicitation\", \"sampling\", \"roots\"]\n")).is_ok());
        assert!(Config::parse(&mcp("on_tool_change = \"block\"\n")).is_err());
        assert!(Config::parse(&mcp("on_unsupported_schema = \"warn\"\n")).is_err());
        assert!(Config::parse(&mcp("input_requests = [\"filesystem\"]\n")).is_err());
    }

    #[test]
    fn mcp_numeric_ranges() {
        let ok = |k: &str, v: u64| Config::parse(&mcp(&format!("{k} = {v}\n"))).is_ok();
        for (k, lo, hi) in [
            ("max_request_bytes", 1, 16 * 1024 * 1024),
            ("response_timeout_secs", 1, 600),
            ("idle_timeout_secs", 1, 86_400),
        ] {
            assert!(ok(k, lo) && ok(k, hi), "{k} bounds accepted");
            assert!(
                !ok(k, lo - 1) && !ok(k, hi + 1),
                "{k} outside bounds rejected"
            );
        }
        assert!(ok("max_response_bytes", 1) && !ok("max_response_bytes", 0));
        assert!(ok("max_streams_per_tenant", 1) && !ok("max_streams_per_tenant", 0));
    }

    fn url_err(url: &str, extra: &str) -> Option<String> {
        Config::parse(&format!(
            "[[mcp_server]]\nid = \"a\"\nurl = \"{url}\"\ntenants = [\"a\"]\n{extra}"
        ))
        .err()
        .map(|e| e.to_string())
    }

    #[test]
    fn mcp_url_accepts_public_https_and_gated_loopback_private() {
        for u in [
            "https://mcp.example.com/mcp",
            "HTTPS://Mcp.Example.com:8443/a?b=c#d",
            "https://93.184.216.34/mcp",
            "https://[2606:2800:220:1::1]/mcp",
        ] {
            assert_eq!(url_err(u, ""), None, "{u}");
        }
        let priv_ok = "allow_private_network = true\n";
        for u in [
            "http://localhost:3000/mcp",
            "http://127.0.0.1:3000/mcp",
            "http://[::1]:3000/mcp",
            "https://10.1.2.3/mcp",
            "https://192.168.1.5/mcp",
            "https://172.16.0.9/mcp",
            "https://100.100.100.200/mcp",
            "http://app.localhost/mcp",
            "https://[fd00::1]/mcp",
        ] {
            assert_eq!(url_err(u, priv_ok), None, "{u}");
        }
    }

    #[test]
    fn mcp_url_rejections() {
        // Loopback/private without the opt-in.
        for u in [
            "http://localhost/mcp",
            "http://127.0.0.1/mcp",
            "https://10.0.0.1/",
            "https://[::1]/",
            "https://[fc00::1]/",
            "https://0.0.0.0/",
        ] {
            assert!(
                url_err(u, "").unwrap().contains("allow_private_network"),
                "{u}"
            );
        }
        // http to a non-loopback host.
        assert!(
            url_err("http://mcp.example.com/mcp", "")
                .unwrap()
                .contains("https")
        );
        assert!(
            url_err("http://10.0.0.1/", "allow_private_network = true\n")
                .unwrap()
                .contains("https")
        );
        // Link-local / metadata: rejected even WITH the opt-in, in every spelling.
        let opt = "allow_private_network = true\n";
        for u in [
            "http://169.254.169.254/latest",
            "https://169.254.0.1/",
            "https://[fe80::1]/",
            "https://[febf::1]/",
            "https://[::ffff:169.254.169.254]/",
            "https://[::FFFF:A9FE:A9FE]/",
        ] {
            assert!(url_err(u, opt).unwrap().contains("link-local"), "{u}");
        }
        // Spellings a URL parser would normalise to 169.254.169.254 are rejected outright.
        for u in [
            "https://2852039166/",
            "https://0xa9fea9fe/",
            "https://0251.0376.0251.0376/",
            "https://169.254.43518/",
            "https://0xa9.0xfe.0xa9.0xfe/",
        ] {
            assert!(url_err(u, opt).is_some(), "{u}");
        }
        assert!(
            url_err("https://user:pw@mcp.example.com/", "")
                .unwrap()
                .contains("userinfo")
        );
        assert!(url_err("ftp://localhost/", opt).unwrap().contains("scheme"));
        assert!(
            url_err("https://100.100.100.200/", "")
                .unwrap()
                .contains("allow_private_network")
        );
        // Malformed / smuggling shapes.
        for u in [
            "mcp.example.com/mcp",
            "ftp://mcp.example.com/",
            "https://",
            "https:///mcp",
            "https://user:pw@mcp.example.com/",
            "https://a@169.254.169.254/",
            "https://mcp.example.com:0/",
            "https://mcp.example.com:99999/",
            "https://mcp.example.com:80x/",
            "https://mcp.example.com%2f.evil/",
            "https://mcp.example.com\\@evil/",
            "https://mcp .example.com/",
            "https://[::1/",
            "https://[::1]x/",
            "https://exa..mple.com/",
            "https://ex*ample.com/",
            "https://mcp.exämple.com/",
        ] {
            assert!(url_err(u, opt).is_some(), "{u}");
        }
    }

    #[test]
    fn example_config_mcp_server_block_parses_when_uncommented() {
        let ex = include_str!("../../../firstpass.example.toml");
        let block = &ex[ex
            .find("# [[mcp_server]]")
            .expect("example documents [[mcp_server]]")..];
        let toml: String = block
            .lines()
            .map(|l| {
                l.strip_prefix("# ")
                    .or_else(|| l.strip_prefix('#'))
                    .unwrap_or(l)
            })
            .map(|l| l.split(" #").next().unwrap_or(l).to_owned() + "\n")
            .collect();
        let c = Config::parse(&toml).unwrap();
        assert_eq!(c.mcp_servers.len(), 1);
        assert_eq!(c.mcp_servers[0].id, "github");
    }

    #[test]
    fn rate_limit_retry_keys_default_on_and_parse() {
        let d = Escalation::default();
        assert_eq!((d.rate_limit_retries, d.rate_limit_max_wait_ms), (2, 3_000));
        let e: Escalation = toml::from_str("").unwrap();
        assert_eq!((e.rate_limit_retries, e.rate_limit_max_wait_ms), (2, 3_000));
        let e: Escalation =
            toml::from_str("rate_limit_retries = 0\nrate_limit_max_wait_ms = 10").unwrap();
        assert_eq!((e.rate_limit_retries, e.rate_limit_max_wait_ms), (0, 10));
    }

    fn stream_toml(key: &str) -> String {
        format!(
            "[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\ngates = [\"non-empty\", \"no-secrets\"]\n{key}\n"
        )
    }

    #[test]
    fn stream_mode_defaults_to_buffer_and_window_has_a_bounded_tail() {
        let route = |key: &str| Config::parse(&stream_toml(key)).map(|c| c.routes[0].clone());
        for key in ["", "stream = \"buffer\""] {
            let r = route(key).unwrap();
            assert_eq!(
                (r.stream, r.window_chars()),
                (StreamMode::Buffer, None),
                "{key}"
            );
        }
        let window = |n: &str| route(&format!("stream = \"window\"\n{n}"));
        assert_eq!(
            window("").unwrap().window_chars(),
            Some(DEFAULT_STREAM_WINDOW_CHARS)
        );
        for (n, ok) in [(0, false), (1, true), (100_000, true), (100_001, false)] {
            let r = window(&format!("stream_window_chars = {n}"));
            assert_eq!(
                r.as_ref().ok().and_then(Route::window_chars),
                ok.then_some(n),
                "{n}"
            );
            if let Err(e) = r {
                assert!(e.to_string().contains("stream_window_chars"), "{e}");
            }
        }
        let err = route("stream_window_chars = 10").unwrap_err().to_string();
        assert!(err.contains("does nothing"), "{err}");
        assert!(route("stream = \"tail\"").is_err());
    }

    /// Review B3: `block_on_fail` promises text that fails never leaves.
    #[test]
    fn b3_window_on_a_route_with_a_blocking_guard_gate_is_rejected() {
        let guard = |g: &str, key: &str| {
            Config::parse(&format!(
                "[guard]\nblock_on_fail = [\"{g}\"]\n{}",
                stream_toml(key)
            ))
        };
        let err = guard("no-secrets", "stream = \"window\"")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no-secrets") && err.contains("buffer"),
            "{err}"
        );
        assert!(guard("no-secrets", "").is_ok());
        // Blocking somewhere else is no business of this route's.
        assert!(guard("json-valid", "stream = \"window\"").is_ok());
    }

    const ALIASED: &str = r#"
[[model_alias]]
alias = "fast"
target = "cheap"
[[model_alias]]
alias = "cheap"
target = "anthropic/claude-haiku-4-5"
[[price]]
model = "anthropic/claude-haiku-4-5"
input_per_mtok = 1.0
output_per_mtok = 5.0
sunset = "2027-03-01"
[[gate]]
id = "grader"
judge = { model = "fast" }
[[route]]
match = {}
mode = "enforce"
ladder = ["fast", "anthropic/claude-sonnet-5"]
gates = ["grader"]
"#;

    #[test]
    fn aliases_resolve_to_concrete_models_everywhere() {
        let c = Config::parse(ALIASED).unwrap();
        assert_eq!(c.routes[0].ladder[0], "anthropic/claude-haiku-4-5");
        assert_eq!(
            c.gate_defs[0].judge.as_ref().unwrap().model,
            "anthropic/claude-haiku-4-5"
        );
        assert_eq!(c.sunset_horizon_days, 30);
        let date: jiff::civil::Date = "2027-03-01".parse().unwrap();
        assert_eq!(c.sunset_of("anthropic/claude-haiku-4-5@low"), Some(date));
        assert_eq!(c.sunset_of("anthropic/claude-sonnet-5"), None);
        assert_eq!(
            c.configured_sunsets().into_iter().collect::<Vec<_>>(),
            [("anthropic/claude-haiku-4-5".to_owned(), date)]
        );
    }

    #[test]
    fn bad_aliases_are_rejected_at_parse() {
        let with = |name: &str, target: &str| {
            format!("[[model_alias]]\nalias = {name:?}\ntarget = {target:?}\n")
        };
        let haiku = "anthropic/claude-haiku-4-5";
        for (toml, needle) in [
            (with("a", "a"), "cycle"),
            (with("a", "b") + &with("b", "a"), "cycle"),
            (with("a", "b") + &with("b", "c") + &with("c", "b"), "cycle"),
            (with("anthropic/claude-sonnet-5", haiku), "shadow"),
            (with("a b", haiku), "shadow"),
            (with("a", haiku) + &with("a", haiku), "duplicate"),
            (with("a", "nothing"), "neither"),
            (with("a", "groq/unpriced"), "no price"),
        ] {
            let err = Config::parse(&toml).unwrap_err().to_string();
            assert!(err.contains(needle), "{toml}: {err}");
        }
        assert!(
            Config::parse("[[price]]\nmodel = \"a/b\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\nsunset = \"2027-13-01\"\n")
                .is_err()
        );
    }
}

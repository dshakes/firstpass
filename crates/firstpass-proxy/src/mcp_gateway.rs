//! MCP gateway (ADR 0018, pass 1, PR 2): `POST /mcp/{server_id}` forwards MCP JSON-RPC to an
//! operator-configured upstream with tenant authorization, a tool policy, and a hash-chained
//! receipt for every `tools/call` (including denials). **Experimental, default-off**
//! (`FIRSTPASS_MCP_GATEWAY=1`); with the switch unset the route does not exist.
//!
//! Trust boundary: the caller authenticates to Firstpass only (the existing auth middleware); its
//! credential is never forwarded. The gateway authenticates to the upstream with the operator's
//! per-server credential. Upstream tool definitions, schemas and results are untrusted data.
//!
//! Bounds: request body (`max_request_bytes`), upstream JSON body and each SSE line/event
//! (`max_response_bytes`), header wait (`response_timeout_secs`), SSE idle gap
//! (`idle_timeout_secs`), in-flight upstream exchanges per tenant and server
//! (`max_streams_per_tenant`), tools cached per server, schema size, and legacy sessions tracked.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Extension, Json, Router};
use bytes::Bytes;
use firstpass_core::config::{
    McpInputRequest, McpOnToolChange, McpOnUnsupportedSchema, McpServerDef,
};
use firstpass_core::hashchain::sha256_hex;
use firstpass_core::tool_receipt::{Decision, DenyReason, Outcome, SchemaCheck, ToolCallReceipt};
use futures_core::Stream;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;

use crate::config::ProxyConfig;
use crate::proxy::AppState;
use crate::tenant_auth::TenantId;

/// Tools cached per (tenant, server); tools beyond this are dropped from lists (ADR 0018 D3).
const MAX_TOOLS_PER_SERVER: usize = 1024;
/// Largest cached `inputSchema` (canonical JSON bytes); larger tools are dropped (D3).
const MAX_SCHEMA_BYTES: usize = 256 * 1024;
/// MCP tool names are 1..=128 characters; longer names are refused before a receipt is written.
const MAX_TOOL_NAME_BYTES: usize = 128;
/// Legacy `Mcp-Session-Id` bindings kept, and for how long (D2-S).
const MAX_SESSIONS: usize = 10_000;
const SESSION_TTL: Duration = Duration::from_secs(24 * 60 * 60);
const MAX_SESSION_ID_BYTES: usize = 256;
/// Receipt channel depth. Full ⇒ `audit_backlog` (no slot, no forward).
const RECEIPT_CHANNEL_CAPACITY: usize = 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// First protocol revision whose requests MUST carry `Mcp-Method` / `Mcp-Name`.
const MODERN_PROTOCOL: &str = "2026-07-28";

/// Request headers forwarded upstream. Everything else (Authorization, x-api-key,
/// x-firstpass-key, cookie, origin, hop-by-hop, …) is dropped.
const FORWARDED_REQUEST_HEADERS: &[&str] = &[
    "content-type",
    "accept",
    "mcp-protocol-version",
    "mcp-method",
    "mcp-name",
    "mcp-session-id",
];
/// `Mcp-Param-{Name}` headers are forwarded unparsed, as the spec requires of intermediaries.
const FORWARDED_REQUEST_HEADER_PREFIX: &str = "mcp-param-";
/// Response headers relayed to the caller. `WWW-Authenticate`, `Set-Cookie`, `Location` and the
/// rest are dropped.
const RELAYED_RESPONSE_HEADERS: &[&str] = &[
    "content-type",
    "mcp-session-id",
    "retry-after",
    "x-request-id",
];
/// Names `auth_header` may not take: hop-by-hop, framing, and `host`.
const FORBIDDEN_AUTH_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
];

/// Schema keywords `schema_violation` enforces, plus pure annotations that assert nothing.
const CHECKED_KEYWORDS: &[&str] = &[
    "type",
    "required",
    "properties",
    "items",
    "enum",
    "additionalProperties",
    "pattern",
    "title",
    "description",
    "default",
    "examples",
    "$schema",
    "$id",
    "$comment",
    "format",
    "deprecated",
    "readOnly",
    "writeOnly",
];

/// Startup errors. A gateway that cannot be built safely refuses to start.
#[derive(Debug, thiserror::Error)]
pub enum McpGatewayError {
    /// Gateway on, auth off, non-loopback bind: an open relay for the operator's MCP tokens.
    #[error(
        "FIRSTPASS_MCP_GATEWAY=1 with FIRSTPASS_REQUIRE_AUTH off and non-loopback bind {0} would be an open relay for your MCP tokens; turn auth on or bind to loopback"
    )]
    OpenRelay(String),
    /// A `[[mcp_server]]` entry cannot be served safely.
    #[error("mcp_server {id}: {msg}")]
    Server {
        /// The server id.
        id: String,
        /// What is wrong (never contains credential material).
        msg: String,
    },
    /// The receipt store could not be opened.
    #[error(transparent)]
    Store(#[from] crate::store::StoreError),
}

fn server_err(id: &str, msg: impl Into<String>) -> McpGatewayError {
    McpGatewayError::Server {
        id: id.to_owned(),
        msg: msg.into(),
    }
}

// ---- receipts ----------------------------------------------------------------------------------

/// Bounded sender to the single tool-receipt writer, plus its health. A slot is reserved before
/// any forward; no slot (channel full, writer gone, or a failed append) ⇒ no forward.
#[derive(Clone, Debug)]
pub struct ReceiptSink {
    tx: mpsc::Sender<ToolCallReceipt>,
    healthy: Arc<AtomicBool>,
}

impl ReceiptSink {
    /// Wrap an existing channel (tests drive the receiver directly).
    #[must_use]
    pub fn new(tx: mpsc::Sender<ToolCallReceipt>) -> Self {
        Self {
            tx,
            healthy: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Open the store's [`crate::store::ToolReceiptWriter`] and run it on a blocking thread
    /// behind a bounded channel (the `writer_loop` pattern). A failed append marks the sink
    /// unhealthy, which stops all further forwarding (fail closed) until restart.
    ///
    /// # Errors
    /// [`McpGatewayError::Store`] if the database cannot be opened.
    pub fn spawn_writer(
        db_path: &str,
    ) -> Result<(Self, tokio::task::JoinHandle<()>), McpGatewayError> {
        let mut writer = crate::store::ToolReceiptWriter::open(db_path)?;
        let (tx, mut rx) = mpsc::channel::<ToolCallReceipt>(RECEIPT_CHANNEL_CAPACITY);
        let sink = Self::new(tx);
        let healthy = Arc::clone(&sink.healthy);
        let join = tokio::task::spawn_blocking(move || {
            while let Some(r) = rx.blocking_recv() {
                if let Err(e) = writer.append(r) {
                    healthy.store(false, Ordering::SeqCst);
                    tracing::error!(error = %e, "mcp tool receipt append failed; gateway stops forwarding tool calls");
                }
            }
        });
        Ok((sink, join))
    }

    fn reserve(&self) -> Option<mpsc::OwnedPermit<ToolCallReceipt>> {
        if !self.healthy.load(Ordering::SeqCst) {
            return None;
        }
        self.tx.clone().try_reserve_owned().ok()
    }
}

/// A reserved receipt slot for a forwarded call. Completed exactly once: by [`Self::finish`], or
/// on drop with `client_disconnected` (the caller went away before the outcome was known).
struct ReceiptGuard {
    slot: Option<(mpsc::OwnedPermit<ToolCallReceipt>, ToolCallReceipt)>,
    started: Instant,
    status: Option<u16>,
}

impl ReceiptGuard {
    fn finish(&mut self, outcome: Outcome, is_error: Option<bool>) {
        if let Some((permit, mut r)) = self.slot.take() {
            r.outcome = outcome;
            r.upstream_status = self.status;
            r.is_error = is_error;
            r.latency_ms = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
            permit.send(r);
        }
    }
}

impl Drop for ReceiptGuard {
    fn drop(&mut self) {
        self.finish(Outcome::ClientDisconnected, None);
    }
}

fn finish(guard: &mut Option<ReceiptGuard>, outcome: Outcome, is_error: Option<bool>) {
    if let Some(g) = guard.as_mut() {
        g.finish(outcome, is_error);
    }
}

// ---- connect-time address policy ---------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AddrClass {
    Public,
    /// Loopback, RFC 1918, CGNAT, ULA, 0/8: allowed only with `allow_private_network`.
    Private,
    /// Link-local, cloud metadata, multicast, broadcast, reserved: never.
    Never,
}

fn v4_class(a: Ipv4Addr) -> AddrClass {
    let o = a.octets();
    if o[0] == 169 && o[1] == 254
        || a == Ipv4Addr::new(100, 100, 100, 200) // Alibaba Cloud metadata
        || a.is_multicast()
        || a.is_broadcast()
        || o[0] >= 240
    {
        AddrClass::Never
    } else if a.is_loopback()
        || a.is_private()
        || o[0] == 0
        || (o[0] == 100 && (o[1] & 0xc0) == 64)
        || (o[0] == 198 && (o[1] & 0xfe) == 18)
    {
        AddrClass::Private
    } else {
        AddrClass::Public
    }
}

fn addr_class(ip: IpAddr) -> AddrClass {
    let a = match ip {
        IpAddr::V4(a) => return v4_class(a),
        IpAddr::V6(a) => a,
    };
    let s = a.segments();
    let embedded = |hi: u16, lo: u16| {
        let [h1, h2] = hi.to_be_bytes();
        let [l1, l2] = lo.to_be_bytes();
        Ipv4Addr::new(h1, h2, l1, l2)
    };
    if let Some(m) = a.to_ipv4_mapped() {
        return v4_class(m);
    }
    // NAT64 (64:ff9b::/96) and IPv4-compatible (::a.b.c.d) embed an IPv4 destination.
    if (s[0] == 0x64 && s[1] == 0xff9b && s[2..6] == [0; 4]) || (s[..6] == [0; 6] && s[6] != 0) {
        return v4_class(embedded(s[6], s[7]));
    }
    // 6to4 (2002::/16) embeds its IPv4 relay target in bits 16..48.
    if s[0] == 0x2002 {
        return v4_class(embedded(s[1], s[2]));
    }
    if a.is_unspecified()
        || a.is_multicast()
        || (s[0] & 0xffc0) == 0xfe80
        || a == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x254)
    // AWS IMDS over IPv6
    {
        AddrClass::Never
    } else if a.is_loopback() || (s[0] & 0xfe00) == 0xfc00 || (s[0] & 0xffc0) == 0xfec0 {
        AddrClass::Private
    } else {
        AddrClass::Public
    }
}

fn addr_allowed(ip: IpAddr, allow_private: bool) -> bool {
    match addr_class(ip) {
        AddrClass::Public => true,
        AddrClass::Private => allow_private,
        AddrClass::Never => false,
    }
}

type LookupFuture = Pin<Box<dyn Future<Output = std::io::Result<Vec<IpAddr>>> + Send>>;
/// Name → addresses. Production uses the system resolver; tests substitute a fixed map.
pub(crate) type Lookup = Arc<dyn Fn(String) -> LookupFuture + Send + Sync>;

fn system_lookup() -> Lookup {
    Arc::new(|host| {
        Box::pin(async move {
            Ok(tokio::net::lookup_host((host.as_str(), 0))
                .await?
                .map(|s| s.ip())
                .collect())
        })
    })
}

/// reqwest DNS hook that drops every resolved address the server may not connect to. The
/// connector connects only to what this returns, so the check is on the peer actually dialled:
/// there is no separate pre-resolution and no check-then-connect gap (a re-bind just yields a
/// new filtered answer on the next connect). IP-literal URLs never reach a resolver; they are
/// checked once at startup by [`McpGateway::build_with`].
struct GuardedResolver {
    allow_private: bool,
    lookup: Lookup,
}

impl reqwest::dns::Resolve for GuardedResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let fut = (self.lookup)(name.as_str().to_owned());
        let allow_private = self.allow_private;
        Box::pin(async move {
            let ok: Vec<SocketAddr> = fut
                .await?
                .into_iter()
                .filter(|ip| addr_allowed(*ip, allow_private))
                .map(|ip| SocketAddr::new(ip, 0))
                .collect();
            if ok.is_empty() {
                return Err(
                    "mcp upstream host resolves only to addresses the gateway may not connect to"
                        .into(),
                );
            }
            Ok(Box::new(ok.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

// ---- tool cache --------------------------------------------------------------------------------

#[derive(Debug)]
struct CachedTool {
    schema: Arc<Value>,
    def_hash: String,
    partial: bool,
}

#[derive(Debug, Default)]
struct ToolCache {
    tools: HashMap<String, CachedTool>,
    /// First-seen `def_hash` per tool, kept across list refreshes (pins are until restart).
    pins: HashMap<String, String>,
    /// Pin-blocked under `on_tool_change = "deny"`.
    blocked: HashSet<String>,
    /// A `notifications/tools/list_changed` was relayed; the next first-page list rebuilds.
    stale: bool,
}

/// Whether a schema uses anything [`crate::gate::schema_violation`] does not enforce.
fn schema_partial(s: &Value) -> bool {
    let Value::Object(o) = s else { return true };
    o.iter().any(|(k, v)| match k.as_str() {
        "properties" => v.as_object().is_none_or(|p| p.values().any(schema_partial)),
        "items" => schema_partial(v),
        "additionalProperties" => !v.is_boolean() && schema_partial(v),
        "type" => {
            let known = |t: &Value| {
                t.as_str().is_some_and(|t| {
                    matches!(
                        t,
                        "object" | "array" | "string" | "integer" | "number" | "boolean" | "null"
                    )
                })
            };
            match v {
                Value::Array(ts) => !ts.iter().all(known),
                t => !known(t),
            }
        }
        "pattern" => v.as_str().is_none_or(|p| {
            p != crate::responses::PATCH_ENVELOPE_PATTERN && regex_lite::Regex::new(p).is_err()
        }),
        k => !CHECKED_KEYWORDS.contains(&k),
    })
}

fn pattern_matches(pattern: &str, name: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => name.starts_with(prefix),
        None => pattern == name,
    }
}

/// The allow/deny verdict for a tool name: `None` = permitted.
fn rule_denies(def: &McpServerDef, name: &str) -> Option<(DenyReason, Option<String>)> {
    if let Some(p) = def.deny_tools.iter().find(|p| pattern_matches(p, name)) {
        return Some((DenyReason::DenyList, Some(p.clone())));
    }
    if let Some(allow) = &def.allow_tools
        && !allow.iter().any(|p| pattern_matches(p, name))
    {
        return Some((DenyReason::NotAllowed, None));
    }
    None
}

// ---- gateway -----------------------------------------------------------------------------------

struct Server {
    def: McpServerDef,
    url: reqwest::Url,
    client: reqwest::Client,
    credential: Option<(HeaderName, HeaderValue)>,
}

/// The gateway: servers, policy state, and the receipt sink. Built once at startup.
pub struct McpGateway {
    servers: HashMap<String, Arc<Server>>,
    receipts: ReceiptSink,
    salt: String,
    caches: Mutex<HashMap<(String, String), ToolCache>>,
    sessions: Mutex<HashMap<(String, String), (String, Instant)>>,
    streams: Mutex<HashMap<(String, String), u32>>,
}

impl std::fmt::Debug for McpGateway {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never prints credentials.
        f.debug_struct("McpGateway")
            .field("servers", &self.servers.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

/// ADR 0018 D1: gateway on + auth off + non-loopback bind is refused.
///
/// # Errors
/// [`McpGatewayError::OpenRelay`] in exactly that case.
pub fn check_startup(config: &ProxyConfig) -> Result<(), McpGatewayError> {
    if !config.require_auth && !crate::cli::bind_is_loopback(&config.bind) {
        return Err(McpGatewayError::OpenRelay(config.bind.clone()));
    }
    Ok(())
}

/// `auth_header` must be a legal header name, not hop-by-hop/framing/`host`, and not a header the
/// gateway already forwards from the caller (which would let the caller's value ride along).
fn validate_auth_header(name: &str) -> Result<HeaderName, String> {
    let h = HeaderName::from_bytes(name.as_bytes())
        .map_err(|_| format!("auth_header {name:?} is not a legal HTTP header name"))?;
    let lower = h.as_str();
    if FORBIDDEN_AUTH_HEADERS.contains(&lower)
        || FORWARDED_REQUEST_HEADERS.contains(&lower)
        || lower.starts_with(FORWARDED_REQUEST_HEADER_PREFIX)
    {
        return Err(format!(
            "auth_header {name:?} is a hop-by-hop, framing, host or forwarded header"
        ));
    }
    Ok(h)
}

/// Read `FIRSTPASS_MCP_GATEWAY` and build the gateway for [`crate::run::serve`]. `None` when the
/// switch is unset or no server is configured (the route then does not exist).
///
/// # Errors
/// Any startup refusal from [`check_startup`] or [`McpGateway::build_with`], or a store error.
pub fn from_env(config: &ProxyConfig) -> Result<Option<Arc<McpGateway>>, McpGatewayError> {
    if std::env::var("FIRSTPASS_MCP_GATEWAY").as_deref() != Ok("1") {
        return Ok(None);
    }
    check_startup(config)?;
    if config
        .routing
        .as_ref()
        .is_none_or(|r| r.mcp_servers.is_empty())
    {
        tracing::warn!(
            "FIRSTPASS_MCP_GATEWAY=1 but no [[mcp_server]] is configured; /mcp stays 404"
        );
        return Ok(None);
    }
    let (sink, _writer) = ReceiptSink::spawn_writer(&config.db_path)?;
    let env = |k: &str| std::env::var(k).ok();
    McpGateway::build_with(config, &env, sink, system_lookup())
}

impl McpGateway {
    /// Build the gateway (switch already on). Credentials are read from `env` here: the process
    /// environment does not change after start, so this equals a per-request read and lets a
    /// missing credential refuse startup instead of failing calls.
    ///
    /// # Errors
    /// [`McpGatewayError`] on the open-relay refusal, an illegal `auth_header`, a missing or
    /// unusable credential, a forbidden IP-literal upstream, or a client build failure.
    pub(crate) fn build_with(
        config: &ProxyConfig,
        env: &dyn Fn(&str) -> Option<String>,
        receipts: ReceiptSink,
        lookup: Lookup,
    ) -> Result<Option<Arc<Self>>, McpGatewayError> {
        check_startup(config)?;
        let defs = config.routing.as_ref().map_or(&[][..], |r| &r.mcp_servers);
        if defs.is_empty() {
            return Ok(None);
        }
        let mut servers = HashMap::new();
        for def in defs {
            let id = def.id.as_str();
            let name = validate_auth_header(&def.auth_header).map_err(|m| server_err(id, m))?;
            let credential = match def.auth_env.as_deref() {
                None => None,
                Some(var) => {
                    let raw = env(var).filter(|v| !v.is_empty()).ok_or_else(|| {
                        server_err(id, format!("auth_env {var} is unset or empty"))
                    })?;
                    let value = if name == header::AUTHORIZATION {
                        format!("Bearer {raw}")
                    } else {
                        raw
                    };
                    let mut v = HeaderValue::from_str(&value).map_err(|_| {
                        server_err(id, format!("auth_env {var} is not a legal header value"))
                    })?;
                    v.set_sensitive(true);
                    Some((name, v))
                }
            };
            let url = reqwest::Url::parse(&def.url).map_err(|e| server_err(id, e.to_string()))?;
            let literal = url
                .host_str()
                .map(|h| h.trim_start_matches('[').trim_end_matches(']'))
                .and_then(|h| h.parse::<IpAddr>().ok());
            if let Some(ip) = literal
                && !addr_allowed(ip, def.allow_private_network)
            {
                return Err(server_err(id, "upstream address is not allowed"));
            }
            let client = reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(CONNECT_TIMEOUT)
                // A proxy would resolve the target itself, bypassing the address policy.
                .no_proxy()
                .dns_resolver(Arc::new(GuardedResolver {
                    allow_private: def.allow_private_network,
                    lookup: Arc::clone(&lookup),
                }))
                .build()
                .map_err(|e| server_err(id, e.to_string()))?;
            servers.insert(
                def.id.clone(),
                Arc::new(Server {
                    def: def.clone(),
                    url,
                    client,
                    credential,
                }),
            );
        }
        Ok(Some(Arc::new(Self {
            servers,
            receipts,
            salt: config.prompt_salt.clone(),
            caches: Mutex::default(),
            sessions: Mutex::default(),
            streams: Mutex::default(),
        })))
    }

    fn mark_stale(&self, tenant: &str, server_id: &str) {
        let mut caches = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(c) = caches.get_mut(&(tenant.to_owned(), server_id.to_owned())) {
            c.stale = true;
        }
    }

    /// Whether `tenant` may present legacy session `sid` on `server_id` (D2-S). Unknown or
    /// another tenant's ⇒ `false` (404 "session expired").
    fn session_owned(&self, server_id: &str, sid: &str, tenant: &str) -> bool {
        let sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        sessions
            .get(&(server_id.to_owned(), sid.to_owned()))
            .is_some_and(|(t, at)| t == tenant && at.elapsed() < SESSION_TTL)
    }

    /// Record an upstream-minted session for `tenant`. `false` if it is already bound to another.
    fn bind_session(&self, server_id: &str, sid: &str, tenant: &str) -> bool {
        let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        let key = (server_id.to_owned(), sid.to_owned());
        if let Some((t, at)) = sessions.get(&key)
            && at.elapsed() < SESSION_TTL
        {
            return t == tenant;
        }
        if sessions.len() >= MAX_SESSIONS {
            // ponytail: O(n) sweep only when full; an ordered index if this shows in a profile.
            sessions.retain(|_, (_, at)| at.elapsed() < SESSION_TTL);
            if sessions.len() >= MAX_SESSIONS
                && let Some(oldest) = sessions
                    .iter()
                    .min_by_key(|(_, (_, at))| *at)
                    .map(|(k, _)| k.clone())
            {
                sessions.remove(&oldest);
            }
        }
        sessions.insert(key, (tenant.to_owned(), Instant::now()));
        true
    }

    fn acquire_slot(self: &Arc<Self>, tenant: &str, server: &Server) -> Option<StreamSlot> {
        let key = (tenant.to_owned(), server.def.id.clone());
        let mut streams = self.streams.lock().unwrap_or_else(PoisonError::into_inner);
        let n = streams.entry(key.clone()).or_insert(0);
        if *n >= server.def.max_streams_per_tenant {
            return None;
        }
        *n += 1;
        Some(StreamSlot {
            gw: Arc::clone(self),
            key,
        })
    }

    /// Merge one `tools/list` page into the cache and filter it for the caller (D3).
    fn filter_tools(
        &self,
        tenant: &str,
        server: &Server,
        result: &mut Map<String, Value>,
        first_page: bool,
    ) {
        let def = &server.def;
        let mut caches = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        let cache = caches
            .entry((tenant.to_owned(), def.id.clone()))
            .or_default();
        if cache.stale && first_page {
            cache.tools.clear();
            cache.stale = false;
        }
        if let Some(Value::Array(tools)) = result.get_mut("tools") {
            tools.retain(|t| admit_tool(def, cache, t));
        }
        result.insert("cacheScope".to_owned(), json!("private"));
    }

    /// `args_hash = sha256(tenant_salt ‖ canonical_json(arguments))` (D5).
    fn args_hash(&self, tenant: &str, canonical_args: &str) -> String {
        let tenant_salt = Sha256::new()
            .chain_update(b"firstpass-mcp-args\0")
            .chain_update(self.salt.as_bytes())
            .chain_update(b"\0")
            .chain_update(tenant.as_bytes())
            .finalize();
        hex::encode(
            Sha256::new()
                .chain_update(tenant_salt)
                .chain_update(canonical_args.as_bytes())
                .finalize(),
        )
    }
}

/// Cache one listed tool (bounds permitting) and say whether the caller may see it.
fn admit_tool(def: &McpServerDef, cache: &mut ToolCache, tool: &Value) -> bool {
    let (Some(name), Some(schema)) = (
        tool.get("name").and_then(Value::as_str),
        tool.get("inputSchema").filter(|s| s.is_object()),
    ) else {
        return false;
    };
    if name.len() > MAX_TOOL_NAME_BYTES {
        return false;
    }
    let mut unhashed = tool.clone();
    if let Some(o) = unhashed.as_object_mut() {
        o.remove("icons");
    }
    let (Ok(canon), Ok(schema_canon)) = (
        firstpass_core::canonical_json(&unhashed),
        firstpass_core::canonical_json(schema),
    ) else {
        return false;
    };
    if schema_canon.len() > MAX_SCHEMA_BYTES {
        return false;
    }
    let def_hash = sha256_hex(canon.as_bytes());
    if !cache.tools.contains_key(name) && cache.tools.len() >= MAX_TOOLS_PER_SERVER {
        return false;
    }
    let changed = match cache.pins.get_mut(name) {
        None => {
            cache.pins.insert(name.to_owned(), def_hash.clone());
            false
        }
        Some(pin) if *pin != def_hash => {
            if !cache.blocked.contains(name) {
                tracing::warn!(server = %def.id, tool = %name, "mcp tool definition changed since first seen");
                metrics::counter!("firstpass_mcp_tool_changed_total").increment(1);
                match def.on_tool_change {
                    McpOnToolChange::Deny => {
                        cache.blocked.insert(name.to_owned());
                    }
                    McpOnToolChange::Warn => pin.clone_from(&def_hash),
                }
            }
            true
        }
        Some(_) => false,
    };
    // Under `deny` the first-seen entry is kept, so a call reaches the pin check, not unknown.
    if !(changed && def.on_tool_change == McpOnToolChange::Deny && cache.tools.contains_key(name)) {
        cache.tools.insert(
            name.to_owned(),
            CachedTool {
                schema: Arc::new(schema.clone()),
                def_hash,
                partial: schema_partial(schema),
            },
        );
    }
    !cache.blocked.contains(name) && rule_denies(def, name).is_none()
}

/// Holds one of a tenant's `max_streams_per_tenant` slots on a server until dropped.
struct StreamSlot {
    gw: Arc<McpGateway>,
    key: (String, String),
}

impl Drop for StreamSlot {
    fn drop(&mut self) {
        let mut streams = self
            .gw
            .streams
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(n) = streams.get_mut(&self.key) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                streams.remove(&self.key);
            }
        }
    }
}

// ---- HTTP surface ------------------------------------------------------------------------------

/// The `/mcp/{server_id}` route, or an empty router when the gateway is off (path ⇒ 404).
pub(crate) fn routes(state: &AppState) -> Router<AppState> {
    if state.mcp_gateway.is_none() {
        return Router::new();
    }
    Router::new().route(
        "/mcp/{server_id}",
        post(handle)
            .get(method_not_allowed)
            .delete(method_not_allowed),
    )
}

async fn method_not_allowed() -> StatusCode {
    StatusCode::METHOD_NOT_ALLOWED
}

fn rpc_error(
    status: StatusCode,
    id: &Value,
    code: i64,
    message: &str,
    data: Option<Value>,
) -> Response {
    let mut error = json!({"code": code, "message": message});
    if let Some(d) = data {
        error["data"] = d;
    }
    (
        status,
        Json(json!({"jsonrpc": "2.0", "id": id, "error": error})),
    )
        .into_response()
}

/// Unknown server and tenant-not-admitted share this exact response (no existence oracle).
fn not_found() -> Response {
    rpc_error(
        StatusCode::NOT_FOUND,
        &Value::Null,
        -32600,
        "not found",
        None,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    List,
    Call,
    Listen,
    Plain,
    Notification,
}

fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.trim_end_matches('=').bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(u8::try_from(acc >> bits).ok()?);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// A single header value, sentinel-decoded (`=?base64?…?=`). `Err` if repeated or undecodable.
fn header_value(headers: &HeaderMap, name: &str) -> Result<Option<String>, ()> {
    let mut all = headers.get_all(name).iter();
    let Some(v) = all.next() else { return Ok(None) };
    if all.next().is_some() {
        return Err(());
    }
    let v = v.to_str().map_err(|_| ())?;
    match v
        .strip_prefix("=?base64?")
        .and_then(|r| r.strip_suffix("?="))
    {
        Some(b) => String::from_utf8(b64_decode(b).ok_or(())?)
            .map(Some)
            .map_err(|_| ()),
        None => Ok(Some(v.to_owned())),
    }
}

/// D2 step 5: `Mcp-Method` / `Mcp-Name` must agree with the body, and are required from
/// [`MODERN_PROTOCOL`] on.
fn headers_consistent(headers: &HeaderMap, method: &str, msg: &Value) -> bool {
    let (Ok(h_method), Ok(h_name)) = (
        header_value(headers, "mcp-method"),
        header_value(headers, "mcp-name"),
    ) else {
        return false;
    };
    let body_name = msg.pointer("/params/name").and_then(Value::as_str);
    if h_method.as_deref().is_some_and(|m| m != method) {
        return false;
    }
    if let Some(n) = h_name.as_deref()
        && body_name != Some(n)
    {
        return false;
    }
    let modern = headers
        .get("mcp-protocol-version")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v >= MODERN_PROTOCOL);
    if modern {
        let needs_name = matches!(method, "tools/call" | "resources/read" | "prompts/get");
        if h_method.is_none() || (needs_name && h_name.is_none()) {
            return false;
        }
    }
    true
}

async fn handle(
    State(state): State<AppState>,
    Extension(TenantId(tenant)): Extension<TenantId>,
    Path(server_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(gw) = state.mcp_gateway.clone() else {
        return not_found();
    };
    let session = crate::proxy::header_session(&headers, &state.config.prompt_salt);
    serve(gw, tenant, server_id, session, headers, body).await
}

/// Inbound checks (D2), policy (D3), then forward. Check order deviates from D2 in one place:
/// the server/tenant lookup runs before the per-server size check, so a size probe cannot reveal
/// whether a server the caller is not admitted to exists.
async fn serve(
    gw: Arc<McpGateway>,
    tenant: String,
    server_id: String,
    session: Option<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let started = Instant::now();
    if headers.contains_key(header::ORIGIN) {
        return rpc_error(
            StatusCode::FORBIDDEN,
            &Value::Null,
            -32600,
            "Origin not allowed: the gateway serves no browser clients",
            None,
        );
    }
    let Some(server) = gw
        .servers
        .get(&server_id)
        .filter(|s| s.def.tenants.iter().any(|t| t == "*" || *t == tenant))
        .cloned()
    else {
        return not_found();
    };
    if u64::try_from(body.len()).unwrap_or(u64::MAX) > server.def.max_request_bytes {
        return rpc_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            &Value::Null,
            -32600,
            "request body exceeds max_request_bytes",
            None,
        );
    }
    let msg: Value = match serde_json::from_slice(&body) {
        Ok(v @ Value::Object(_)) if v.get("jsonrpc") == Some(&json!("2.0")) => v,
        _ => {
            return rpc_error(
                StatusCode::BAD_REQUEST,
                &Value::Null,
                -32600,
                "body must be a single JSON-RPC 2.0 object (no batches)",
                None,
            );
        }
    };
    let id = msg.get("id").cloned().unwrap_or(Value::Null);
    let Some(method) = msg.get("method").and_then(Value::as_str) else {
        // A client JSON-RPC response (a legacy answer to a server→client request). Pass 1 relays
        // no server→client requests, so there is nothing such a response could legitimately answer.
        return rpc_error(
            StatusCode::BAD_REQUEST,
            &id,
            -32600,
            "client JSON-RPC responses are not relayed by the gateway",
            None,
        );
    };
    if !headers_consistent(&headers, method, &msg) {
        return rpc_error(
            StatusCode::BAD_REQUEST,
            &id,
            -32020,
            "Mcp-Method / Mcp-Name header missing or does not match the body",
            None,
        );
    }
    let kind = match method {
        "tools/list" => Kind::List,
        "tools/call" => Kind::Call,
        "subscriptions/listen" => Kind::Listen,
        "server/discover" | "ping" | "initialize" => Kind::Plain,
        "notifications/initialized" => Kind::Notification,
        _ => {
            return rpc_error(
                StatusCode::NOT_FOUND,
                &id,
                -32601,
                "method not supported by the gateway",
                None,
            );
        }
    };
    let id_ok = match kind {
        Kind::Notification => msg.get("id").is_none(),
        _ => id.is_string() || id.is_number(),
    };
    if !id_ok {
        return rpc_error(
            StatusCode::BAD_REQUEST,
            &id,
            -32600,
            "requests need a string or number id; notifications none",
            None,
        );
    }
    // Raw (not sentinel-decoded): the value checked is the value forwarded.
    let mut sids = headers.get_all("mcp-session-id").iter();
    let session_id = match (sids.next(), sids.next()) {
        (None, _) => None,
        (Some(v), None) => match v.to_str() {
            Ok(s) => Some(s.to_owned()),
            Err(_) => {
                return rpc_error(
                    StatusCode::BAD_REQUEST,
                    &id,
                    -32600,
                    "bad Mcp-Session-Id",
                    None,
                );
            }
        },
        (Some(_), Some(_)) => {
            return rpc_error(
                StatusCode::BAD_REQUEST,
                &id,
                -32600,
                "bad Mcp-Session-Id",
                None,
            );
        }
    };
    if let Some(sid) = session_id.as_deref()
        && (sid.len() > MAX_SESSION_ID_BYTES || !gw.session_owned(&server.def.id, sid, &tenant))
    {
        return rpc_error(
            StatusCode::NOT_FOUND,
            &id,
            -32600,
            "session not found",
            None,
        );
    }
    let Some(slot) = gw.acquire_slot(&tenant, &server) else {
        return rpc_error(
            StatusCode::TOO_MANY_REQUESTS,
            &id,
            -32010,
            "max_streams_per_tenant reached",
            Some(json!({"server_id": server.def.id, "reason": "stream_limit"})),
        );
    };
    let guard = if kind == Kind::Call {
        match tool_call_policy(&gw, &server, &tenant, session, &headers, &msg, &id, started) {
            Ok(g) => Some(g),
            Err(resp) => return resp,
        }
    } else {
        None
    };
    let first_page = msg.pointer("/params/cursor").is_none();
    let ex = Exchange {
        gw: Arc::clone(&gw),
        server,
        tenant,
        kind,
        req_id: id,
        first_page,
    };
    forward(ex, headers, body, guard, slot).await
}

/// D3 `tools/call` evaluation. `Ok` carries the reserved receipt for the forward; `Err` is the
/// response for a call that is not forwarded (its receipt already sent, where one could be).
// One call per request, the Err is returned straight to axum: boxing it buys nothing.
#[allow(clippy::too_many_arguments, clippy::result_large_err)]
fn tool_call_policy(
    gw: &McpGateway,
    server: &Server,
    tenant: &str,
    session: Option<String>,
    headers: &HeaderMap,
    msg: &Value,
    id: &Value,
    started: Instant,
) -> Result<ReceiptGuard, Response> {
    let def = &server.def;
    let Some(tool) = msg
        .pointer("/params/name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty() && n.len() <= MAX_TOOL_NAME_BYTES)
    else {
        return Err(rpc_error(
            StatusCode::BAD_REQUEST,
            id,
            -32602,
            "params.name must be a tool name of 1..=128 bytes",
            None,
        ));
    };
    let args = msg
        .pointer("/params/arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    // The slot is reserved FIRST, so every decision below (denials included) is receipted. No
    // slot ⇒ nothing is forwarded and nothing could be recorded.
    let Some(permit) = gw.receipts.reserve() else {
        return Err(rpc_error(
            StatusCode::OK,
            id,
            -32013,
            "audit backlog: tool call not forwarded",
            Some(json!({"server_id": def.id, "reason": "audit_backlog"})),
        ));
    };
    let canonical = firstpass_core::canonical_json(&args).unwrap_or_default();
    let mut receipt = ToolCallReceipt {
        receipt_id: uuid::Uuid::now_v7(),
        prev_hash: String::new(),
        tenant_id: tenant.to_owned(),
        key_id: None,
        session_id: session,
        ts: jiff::Timestamp::now(),
        server_id: def.id.clone(),
        protocol_version: headers
            .get("mcp-protocol-version")
            .and_then(|v| v.to_str().ok())
            .filter(|v| v.len() <= 64)
            .map(str::to_owned),
        tool: tool.to_owned(),
        args_hash: gw.args_hash(tenant, &canonical),
        args_bytes: u64::try_from(canonical.len()).unwrap_or(u64::MAX),
        tool_def_hash: None,
        schema_check: SchemaCheck::Skipped,
        decision: Decision::Denied,
        deny_reason: None,
        deny_rule: None,
        upstream_status: None,
        outcome: Outcome::NotForwarded,
        is_error: None,
        latency_ms: 0,
    };
    let mut permit = Some(permit);
    let mut deny =
        |mut r: ToolCallReceipt, reason: DenyReason, rule: Option<String>, resp: Response| {
            r.deny_reason = Some(reason);
            r.deny_rule = rule;
            r.latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            if let Some(p) = permit.take() {
                p.send(r);
            }
            Err(resp)
        };
    let policy_error = |reason: &str, rule: Option<&str>| {
        rpc_error(
            StatusCode::OK,
            id,
            -32010,
            "tool call denied by gateway policy",
            Some(json!({"server_id": def.id, "reason": reason, "rule": rule})),
        )
    };

    let cached = {
        let caches = gw.caches.lock().unwrap_or_else(PoisonError::into_inner);
        caches
            .get(&(tenant.to_owned(), def.id.clone()))
            .and_then(|c| {
                c.tools.get(tool).map(|t| {
                    (
                        Arc::clone(&t.schema),
                        t.def_hash.clone(),
                        t.partial,
                        c.blocked.contains(tool),
                    )
                })
            })
    };
    // 1. Unknown ⇒ deny. Fail closed: never "pass" a tool the gateway has no schema for.
    let Some((schema, def_hash, partial, blocked)) = cached else {
        return deny(
            receipt,
            DenyReason::UnknownTool,
            None,
            rpc_error(
                StatusCode::OK,
                id,
                -32602,
                "unknown to gateway; call tools/list",
                None,
            ),
        );
    };
    receipt.tool_def_hash = Some(def_hash);
    // 2–3. deny_tools, then allow_tools.
    if let Some((reason, rule)) = rule_denies(def, tool) {
        let label = if reason == DenyReason::DenyList {
            "deny_list"
        } else {
            "not_allowed"
        };
        let resp = policy_error(label, rule.as_deref());
        return deny(receipt, reason, rule, resp);
    }
    // 4. Pin.
    if blocked {
        return deny(
            receipt,
            DenyReason::ToolChanged,
            None,
            policy_error("tool_changed", None),
        );
    }
    // 5. Arguments.
    receipt.schema_check = if partial {
        SchemaCheck::Partial
    } else {
        SchemaCheck::Full
    };
    if partial && def.on_unsupported_schema == McpOnUnsupportedSchema::Deny {
        return deny(
            receipt,
            DenyReason::UnsupportedSchema,
            None,
            policy_error("unsupported_schema", None),
        );
    }
    if let Some(violation) = crate::gate::schema_violation(&args, &schema, "args") {
        let resp = (
            StatusCode::OK,
            Json(json!({"jsonrpc": "2.0", "id": id, "result": {
                "resultType": "complete",
                "isError": true,
                "content": [{"type": "text", "text": format!("firstpass gateway: {violation}")}],
            }})),
        )
            .into_response();
        return deny(receipt, DenyReason::SchemaViolation, None, resp);
    }
    receipt.decision = Decision::Forwarded;
    Ok(ReceiptGuard {
        slot: permit.map(|p| (p, receipt)),
        started,
        status: None,
    })
}

/// One request/response exchange: what the result policy needs to judge the upstream's answer.
struct Exchange {
    gw: Arc<McpGateway>,
    server: Arc<Server>,
    tenant: String,
    kind: Kind,
    req_id: Value,
    first_page: bool,
}

fn input_request_method(k: McpInputRequest) -> &'static str {
    match k {
        McpInputRequest::Elicitation => "elicitation/create",
        McpInputRequest::Sampling => "sampling/createMessage",
        McpInputRequest::Roots => "roots/list",
    }
}

impl Exchange {
    /// Apply the result policy to the response whose id is the request's. Returns the message to
    /// relay, whether it was rewritten, the receipt outcome, and the raw `isError`.
    fn on_response(&self, mut msg: Value) -> (Value, bool, Outcome, Option<bool>) {
        if msg.get("error").is_some() {
            return (msg, false, Outcome::RpcError, None);
        }
        let Some(result) = msg.get_mut("result").and_then(Value::as_object_mut) else {
            return (msg, false, Outcome::Complete, None);
        };
        let is_error = result.get("isError").and_then(Value::as_bool);
        let input_required = result.get("resultType").and_then(Value::as_str)
            == Some("input_required")
            || result.contains_key("inputRequests");
        if input_required {
            let allowed = &self.server.def.input_requests;
            let ok_item = |r: &Value| {
                r.get("method")
                    .and_then(Value::as_str)
                    .is_some_and(|m| allowed.iter().any(|k| input_request_method(*k) == m))
            };
            let ok = match result.get("inputRequests") {
                None => true,
                Some(Value::Array(a)) => a.iter().all(ok_item),
                Some(Value::Object(o)) => o.values().all(ok_item),
                Some(_) => false,
            };
            if !ok {
                let blocked = json!({"jsonrpc": "2.0", "id": self.req_id, "error": {
                    "code": -32014, "message": "input request blocked by gateway policy",
                    "data": {"server_id": self.server.def.id, "reason": "input_request_blocked"}}});
                return (blocked, true, Outcome::InputRequestBlocked, is_error);
            }
            return (msg, false, Outcome::InputRequired, is_error);
        }
        if self.kind == Kind::List {
            self.gw
                .filter_tools(&self.tenant, &self.server, result, self.first_page);
            return (msg, true, Outcome::Complete, is_error);
        }
        let outcome = if is_error == Some(true) {
            Outcome::ToolError
        } else {
            Outcome::Complete
        };
        (msg, false, outcome, is_error)
    }
}

fn forwarded_request_header(name: &str) -> bool {
    FORWARDED_REQUEST_HEADERS.contains(&name) || name.starts_with(FORWARDED_REQUEST_HEADER_PREFIX)
}

fn relay_headers(upstream: &HeaderMap) -> HeaderMap {
    let mut out = HeaderMap::new();
    for (name, value) in upstream {
        if RELAYED_RESPONSE_HEADERS.contains(&name.as_str()) {
            out.append(name.clone(), value.clone());
        }
    }
    out
}

enum ReadError {
    TooLarge,
    Timeout,
    Transport,
}

async fn read_bounded(
    mut resp: reqwest::Response,
    max: u64,
    idle: Duration,
) -> Result<Vec<u8>, ReadError> {
    if resp.content_length().is_some_and(|n| n > max) {
        return Err(ReadError::TooLarge);
    }
    let mut buf = Vec::new();
    loop {
        match tokio::time::timeout(idle, resp.chunk()).await {
            Err(_) => return Err(ReadError::Timeout),
            Ok(Err(_)) => return Err(ReadError::Transport),
            Ok(Ok(None)) => return Ok(buf),
            Ok(Ok(Some(c))) => {
                if u64::try_from(buf.len() + c.len()).unwrap_or(u64::MAX) > max {
                    return Err(ReadError::TooLarge);
                }
                buf.extend_from_slice(&c);
            }
        }
    }
}

fn upstream_error(guard: &mut Option<ReceiptGuard>, id: &Value, outcome: Outcome) -> Response {
    finish(guard, outcome, None);
    let (status, code, message) = match outcome {
        Outcome::Timeout => (StatusCode::GATEWAY_TIMEOUT, -32011, "upstream timed out"),
        Outcome::UpstreamAuthRejected => (
            StatusCode::BAD_GATEWAY,
            -32012,
            "upstream rejected the gateway credential",
        ),
        Outcome::ResultTooLarge => (
            StatusCode::BAD_GATEWAY,
            -32011,
            "upstream response exceeds max_response_bytes",
        ),
        _ => (StatusCode::BAD_GATEWAY, -32011, "upstream error"),
    };
    rpc_error(status, id, code, message, None)
}

async fn forward(
    ex: Exchange,
    headers: HeaderMap,
    body: Bytes,
    mut guard: Option<ReceiptGuard>,
    slot: StreamSlot,
) -> Response {
    let server = Arc::clone(&ex.server);
    let def = &server.def;
    let mut req = server.client.post(server.url.clone());
    for (name, value) in &headers {
        if forwarded_request_header(name.as_str()) {
            req = req.header(name, value);
        }
    }
    if let Some((name, value)) = &server.credential {
        req = req.header(name, value);
    }
    let sent = tokio::time::timeout(
        Duration::from_secs(def.response_timeout_secs),
        req.body(body).send(),
    )
    .await;
    let resp = match sent {
        Err(_) => return upstream_error(&mut guard, &ex.req_id, Outcome::Timeout),
        Ok(Err(e)) => {
            tracing::warn!(server = %def.id, error = %e, "mcp upstream request failed");
            return upstream_error(&mut guard, &ex.req_id, Outcome::TransportError);
        }
        Ok(Ok(r)) => r,
    };
    let status = resp.status();
    if let Some(g) = guard.as_mut() {
        g.status = Some(status.as_u16());
    }
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        return upstream_error(&mut guard, &ex.req_id, Outcome::UpstreamAuthRejected);
    }
    if status.is_success()
        && let Some(sid) = resp.headers().get("mcp-session-id")
    {
        let ok = sid
            .to_str()
            .ok()
            .filter(|s| s.len() <= MAX_SESSION_ID_BYTES)
            .is_some_and(|s| ex.gw.bind_session(&def.id, s, &ex.tenant));
        if !ok {
            return upstream_error(&mut guard, &ex.req_id, Outcome::TransportError);
        }
    }
    let mut out_headers = relay_headers(resp.headers());
    let idle = Duration::from_secs(def.idle_timeout_secs);
    let max = def.max_response_bytes;
    let is_sse = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().starts_with("text/event-stream"));

    if status.is_success() && is_sse {
        out_headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
        let tap = SseTap::new(
            resp.bytes_stream(),
            ex,
            guard,
            slot,
            usize::try_from(max).unwrap_or(usize::MAX),
            idle,
        );
        return (status, out_headers, Body::from_stream(tap)).into_response();
    }
    let bytes = match read_bounded(resp, max, idle).await {
        Ok(b) => b,
        Err(ReadError::TooLarge) => {
            return upstream_error(&mut guard, &ex.req_id, Outcome::ResultTooLarge);
        }
        Err(ReadError::Timeout) => return upstream_error(&mut guard, &ex.req_id, Outcome::Timeout),
        Err(ReadError::Transport) => {
            return upstream_error(&mut guard, &ex.req_id, Outcome::TransportError);
        }
    };
    drop(slot);
    if !status.is_success() {
        finish(&mut guard, Outcome::UpstreamHttpError, None);
        return (status, out_headers, bytes).into_response();
    }
    if bytes.is_empty() || ex.kind == Kind::Notification {
        finish(&mut guard, Outcome::Complete, None);
        return (status, out_headers, bytes).into_response();
    }
    let msg = match serde_json::from_slice::<Value>(&bytes) {
        Ok(v) if v.get("id") == Some(&ex.req_id) && v.get("method").is_none() => v,
        _ => return upstream_error(&mut guard, &ex.req_id, Outcome::TransportError),
    };
    let (msg, changed, outcome, is_error) = ex.on_response(msg);
    finish(&mut guard, outcome, is_error);
    if !changed {
        return (status, out_headers, bytes).into_response();
    }
    out_headers.remove(header::CONTENT_LENGTH);
    (status, out_headers, Json(msg)).into_response()
}

// ---- SSE tap -----------------------------------------------------------------------------------

type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;

/// Relays an upstream SSE response event by event. Every event is parsed (bounded by `max` per
/// line and per event); notifications and comments pass unchanged as soon as they complete; the
/// response with the request's id is policy-checked (and rewritten if needed) before it is
/// relayed; server→client requests and responses to other ids are dropped. Dropping the tap
/// drops the upstream response, which closes the upstream connection: that is cancellation.
struct SseTap {
    inner: ByteStream,
    ex: Exchange,
    guard: Option<ReceiptGuard>,
    _slot: StreamSlot,
    max: usize,
    idle: Duration,
    sleep: Pin<Box<tokio::time::Sleep>>,
    line: Vec<u8>,
    event: Vec<u8>,
    data: Vec<u8>,
    has_data: bool,
    final_seen: bool,
    done: bool,
}

#[derive(Debug)]
struct TooLarge;

impl SseTap {
    fn new(
        inner: impl Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
        ex: Exchange,
        guard: Option<ReceiptGuard>,
        slot: StreamSlot,
        max: usize,
        idle: Duration,
    ) -> Self {
        Self {
            inner: Box::pin(inner),
            ex,
            guard,
            _slot: slot,
            max,
            idle,
            sleep: Box::pin(tokio::time::sleep(idle)),
            line: Vec::new(),
            event: Vec::new(),
            data: Vec::new(),
            has_data: false,
            final_seen: false,
            done: false,
        }
    }

    fn feed(&mut self, chunk: &[u8]) -> Result<Vec<u8>, TooLarge> {
        let mut out = Vec::new();
        for piece in chunk.split_inclusive(|b| *b == b'\n') {
            if self.line.len() + piece.len() > self.max {
                return Err(TooLarge);
            }
            self.line.extend_from_slice(piece);
            if piece.ends_with(b"\n") {
                let raw = std::mem::take(&mut self.line);
                self.on_line(raw, &mut out)?;
            }
        }
        Ok(out)
    }

    fn on_line(&mut self, raw: Vec<u8>, out: &mut Vec<u8>) -> Result<(), TooLarge> {
        let content = raw.strip_suffix(b"\n").unwrap_or(&raw);
        let content = content.strip_suffix(b"\r").unwrap_or(content);
        if content.is_empty() {
            if self.event.is_empty() {
                out.extend_from_slice(&raw);
                return Ok(());
            }
            let event = std::mem::take(&mut self.event);
            let data = std::mem::take(&mut self.data);
            let has_data = std::mem::replace(&mut self.has_data, false);
            if let Some(ev) = self.on_event(event, &data, has_data) {
                out.extend_from_slice(&ev);
                out.extend_from_slice(&raw);
            }
            return Ok(());
        }
        if content.starts_with(b":") && self.event.is_empty() {
            out.extend_from_slice(&raw); // keep-alive comment
            return Ok(());
        }
        if self.event.len() + raw.len() > self.max {
            return Err(TooLarge);
        }
        if let Some(v) = content.strip_prefix(b"data:") {
            if self.has_data {
                self.data.push(b'\n');
            }
            self.data
                .extend_from_slice(v.strip_prefix(b" ").unwrap_or(v));
            self.has_data = true;
        }
        self.event.extend_from_slice(&raw);
        Ok(())
    }

    /// The bytes to relay for one complete event, or `None` to drop it.
    fn on_event(&mut self, event: Vec<u8>, data: &[u8], has_data: bool) -> Option<Vec<u8>> {
        if !has_data {
            return Some(event);
        }
        let Ok(msg @ Value::Object(_)) = serde_json::from_slice::<Value>(data) else {
            metrics::counter!("firstpass_mcp_sse_events_dropped_total").increment(1);
            return None;
        };
        let method = msg.get("method").and_then(Value::as_str);
        match (method, msg.get("id")) {
            (Some(m), None) => {
                if m == "notifications/tools/list_changed" {
                    self.ex
                        .gw
                        .mark_stale(&self.ex.tenant, &self.ex.server.def.id);
                }
                Some(event)
            }
            (Some(_), Some(_)) => {
                // Server→client request (legacy): not relayed in pass 1.
                metrics::counter!("firstpass_mcp_server_requests_dropped_total").increment(1);
                None
            }
            (None, Some(i)) if *i == self.ex.req_id && !self.final_seen => {
                self.final_seen = true;
                let (msg, changed, outcome, is_error) = self.ex.on_response(msg);
                finish(&mut self.guard, outcome, is_error);
                if !changed {
                    return Some(event);
                }
                let mut rebuilt: Vec<u8> = event
                    .split_inclusive(|b| *b == b'\n')
                    .filter(|l| !l.starts_with(b"data:"))
                    .flatten()
                    .copied()
                    .collect();
                rebuilt.extend_from_slice(b"data: ");
                rebuilt.extend_from_slice(msg.to_string().as_bytes());
                rebuilt.push(b'\n');
                Some(rebuilt)
            }
            _ => {
                metrics::counter!("firstpass_mcp_sse_events_dropped_total").increment(1);
                None
            }
        }
    }

    fn end(&mut self, outcome: Outcome) {
        self.done = true;
        finish(&mut self.guard, outcome, None);
    }
}

impl Stream for SseTap {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if this.done {
                return Poll::Ready(None);
            }
            match this.inner.as_mut().poll_next(cx) {
                Poll::Ready(Some(Ok(chunk))) => {
                    let deadline = tokio::time::Instant::now() + this.idle;
                    this.sleep.as_mut().reset(deadline);
                    match this.feed(&chunk) {
                        Ok(out) if out.is_empty() => {}
                        Ok(out) => return Poll::Ready(Some(Ok(Bytes::from(out)))),
                        Err(TooLarge) => {
                            this.end(Outcome::ResultTooLarge);
                            return Poll::Ready(Some(Err(std::io::Error::other(
                                "mcp upstream SSE event exceeds max_response_bytes",
                            ))));
                        }
                    }
                }
                Poll::Ready(Some(Err(e))) => {
                    this.end(Outcome::TransportError);
                    return Poll::Ready(Some(Err(std::io::Error::other(e))));
                }
                Poll::Ready(None) => {
                    // EOF before the response (if any is still owed) is a transport failure.
                    this.end(Outcome::TransportError);
                    return Poll::Ready(None);
                }
                Poll::Pending => {
                    if this.sleep.as_mut().poll(cx).is_ready() {
                        this.end(Outcome::Timeout);
                        return Poll::Ready(Some(Err(std::io::Error::other(
                            "mcp upstream SSE idle timeout",
                        ))));
                    }
                    return Poll::Pending;
                }
            }
        }
    }
}

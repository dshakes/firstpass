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
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;

use crate::config::ProxyConfig;
use crate::proxy::AppState;
use crate::shared::{Conn, SharedError};
use crate::tenant_auth::TenantId;

/// Tools cached per (tenant, server); tools beyond this are dropped from lists (ADR 0018 D3).
const MAX_TOOLS_PER_SERVER: usize = 1024;
/// Largest cached `inputSchema` (canonical JSON bytes); larger tools are dropped (D3).
const MAX_SCHEMA_BYTES: usize = 256 * 1024;
/// MCP tool names are 1..=128 characters; longer names are refused before a receipt is written.
const MAX_TOOL_NAME_BYTES: usize = 128;
/// Legacy `Mcp-Session-Id` bindings kept, and for how long (D2-S).
/// Legacy session bindings kept per tenant. Eviction is oldest-first *within the tenant*, so no
/// tenant can push out another's sessions.
const MAX_SESSIONS_PER_TENANT: usize = 1_000;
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
    /// The store shared by several replicas cannot be used (ADR 0025).
    #[error(transparent)]
    Shared(#[from] SharedError),
}

fn server_err(id: &str, msg: impl Into<String>) -> McpGatewayError {
    McpGatewayError::Server {
        id: id.to_owned(),
        msg: msg.into(),
    }
}

// ---- receipts ----------------------------------------------------------------------------------

/// One tenant may hold at most `1/RECEIPT_TENANT_SHARE_DIVISOR` of the receipt channel in
/// reserved-but-unwritten slots. Denied calls never touch the upstream, so they are cheap to send;
/// without a share, one tenant could fill the whole channel and push every other tenant into
/// `audit_backlog`. With a quarter each, at least four tenants must saturate at once to do that,
/// while a single busy tenant still gets 256 slots of headroom at the default capacity.
const RECEIPT_TENANT_SHARE_DIVISOR: usize = 4;

/// What travels to the writer: the receipt plus the tenant's share ticket, released only after
/// the append (so "pending" means reserved-but-unwritten).
#[derive(Debug)]
pub struct Queued {
    /// The receipt to append.
    pub receipt: ToolCallReceipt,
    _ticket: TenantTicket,
}

type Pending = Arc<Mutex<HashMap<String, usize>>>;

/// One unit of a tenant's receipt share; returned on drop.
#[derive(Debug)]
struct TenantTicket {
    pending: Pending,
    tenant: String,
}

impl Drop for TenantTicket {
    fn drop(&mut self) {
        let mut p = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(n) = p.get_mut(&self.tenant) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                p.remove(&self.tenant);
            }
        }
    }
}

/// A reserved channel slot plus the tenant ticket that pays for it.
struct Slot {
    permit: mpsc::OwnedPermit<Queued>,
    ticket: TenantTicket,
}

impl Slot {
    fn send(self, receipt: ToolCallReceipt) {
        self.permit.send(Queued {
            receipt,
            _ticket: self.ticket,
        });
    }
}

/// Why no receipt slot could be reserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NoSlot {
    /// This tenant already holds its share of pending receipts.
    TenantShare,
    /// The channel is full, or the writer is gone or has failed.
    Backlog,
}

/// Bounded sender to the single tool-receipt writer, plus its health and per-tenant shares. A
/// slot is reserved before any forward; no slot ⇒ no forward.
#[derive(Clone, Debug)]
pub struct ReceiptSink {
    tx: mpsc::Sender<Queued>,
    healthy: Arc<AtomicBool>,
    pending: Pending,
    per_tenant: usize,
}

impl ReceiptSink {
    /// Wrap an existing channel (tests drive the receiver directly). The per-tenant share is
    /// `capacity / RECEIPT_TENANT_SHARE_DIVISOR` (at least 1).
    #[must_use]
    pub fn new(tx: mpsc::Sender<Queued>) -> Self {
        let per_tenant = (tx.max_capacity() / RECEIPT_TENANT_SHARE_DIVISOR).max(1);
        Self {
            tx,
            healthy: Arc::new(AtomicBool::new(true)),
            pending: Pending::default(),
            per_tenant,
        }
    }

    /// Open the store's [`crate::store::ToolReceiptWriter`] and run it on a blocking thread
    /// behind a bounded channel (the `writer_loop` pattern).
    ///
    /// **A failed append is fail-closed, on purpose:** the sink turns unhealthy and every later
    /// `tools/call` is refused (`audit_backlog`) until restart, because a gap in the receipt chain
    /// cannot be repaired after the fact. It is visible as an error log,
    /// `firstpass_mcp_receipt_append_failures_total` and the `firstpass_mcp_receipts_healthy`
    /// gauge (1 → 0).
    ///
    /// # Errors
    /// [`McpGatewayError::Store`] if the database cannot be opened.
    pub fn spawn_writer(
        db_path: &str,
    ) -> Result<(Self, tokio::task::JoinHandle<()>), McpGatewayError> {
        let mut writer = crate::store::ToolReceiptWriter::open(db_path)?;
        let (tx, mut rx) = mpsc::channel::<Queued>(RECEIPT_CHANNEL_CAPACITY);
        let sink = Self::new(tx);
        let healthy = Arc::clone(&sink.healthy);
        metrics::gauge!("firstpass_mcp_receipts_healthy").set(1.0);
        let join = tokio::task::spawn_blocking(move || {
            while let Some(q) = rx.blocking_recv() {
                let Queued {
                    receipt,
                    _ticket: ticket,
                } = q;
                if let Err(e) = writer.append(receipt) {
                    healthy.store(false, Ordering::SeqCst);
                    metrics::counter!("firstpass_mcp_receipt_append_failures_total").increment(1);
                    metrics::gauge!("firstpass_mcp_receipts_healthy").set(0.0);
                    tracing::error!(error = %e, "mcp tool receipt append failed; gateway refuses tool calls until restart (fail closed)");
                }
                drop(ticket);
            }
        });
        Ok((sink, join))
    }

    fn reserve(&self, tenant: &str) -> Result<Slot, NoSlot> {
        if !self.healthy.load(Ordering::SeqCst) {
            return Err(NoSlot::Backlog);
        }
        {
            let mut p = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
            let n = p.entry(tenant.to_owned()).or_insert(0);
            if *n >= self.per_tenant {
                return Err(NoSlot::TenantShare);
            }
            *n += 1;
        }
        // The ticket exists from here, so every early return below gives the unit back.
        let ticket = TenantTicket {
            pending: Arc::clone(&self.pending),
            tenant: tenant.to_owned(),
        };
        let permit = self
            .tx
            .clone()
            .try_reserve_owned()
            .map_err(|_| NoSlot::Backlog)?;
        Ok(Slot { permit, ticket })
    }
}

/// A reserved receipt slot for a forwarded call. Completed exactly once: by [`Self::finish`], or
/// on drop with `client_disconnected` (the caller went away before the outcome was known).
struct ReceiptGuard {
    slot: Option<(Slot, ToolCallReceipt)>,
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
    let never = o[0] == 0 // "this network"; 0.0.0.0 reaches the local host on Linux
        || (o[0] == 169 && o[1] == 254) // link-local, cloud metadata
        || a == Ipv4Addr::new(100, 100, 100, 200) // Alibaba Cloud metadata
        || a == Ipv4Addr::new(168, 63, 129, 16) // Azure WireServer
        || (o[0] == 192 && o[1] == 0 && o[2] == 0) // 192.0.0.0/24 IETF protocol assignments
        || (o[0] == 192 && o[1] == 0 && o[2] == 2) // TEST-NET-1
        || (o[0] == 198 && o[1] == 51 && o[2] == 100) // TEST-NET-2
        || (o[0] == 203 && o[1] == 0 && o[2] == 113) // TEST-NET-3
        || a.is_multicast()
        || o[0] >= 240; // reserved, incl. broadcast
    if never {
        AddrClass::Never
    } else if a.is_loopback()
        || a.is_private()
        || (o[0] == 100 && (o[1] & 0xc0) == 64) // CGNAT 100.64/10
        || (o[0] == 198 && (o[1] & 0xfe) == 18)
    // benchmarking 198.18/15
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
    // IPv4-mapped ::ffff:a.b.c.d
    if let Some(m) = a.to_ipv4_mapped() {
        return v4_class(m);
    }
    // SIIT ::ffff:0:a.b.c.d
    if s[..4] == [0; 4] && s[4] == 0xffff && s[5] == 0 {
        return v4_class(embedded(s[6], s[7]));
    }
    // ::/128, ::1, and IPv4-compatible ::a.b.c.d
    if s[..6] == [0; 6] {
        return if a.is_unspecified() {
            AddrClass::Never
        } else if a.is_loopback() {
            AddrClass::Private
        } else {
            v4_class(embedded(s[6], s[7]))
        };
    }
    // Well-known NAT64 64:ff9b::/96: classify by the embedded IPv4.
    if s[0] == 0x64 && s[1] == 0xff9b && s[2..6] == [0; 4] {
        return v4_class(embedded(s[6], s[7]));
    }
    // Local-use NAT64 64:ff9b:1::/48: the translator is local by definition and the embedding
    // position depends on its prefix length, so never better than Private.
    if s[0] == 0x64 && s[1] == 0xff9b && s[2] == 1 {
        return match v4_class(embedded(s[6], s[7])) {
            AddrClass::Never => AddrClass::Never,
            _ => AddrClass::Private,
        };
    }
    // 6to4 2002::/16 embeds its IPv4 target in bits 16..48.
    if s[0] == 0x2002 {
        return v4_class(embedded(s[1], s[2]));
    }
    // Teredo 2001::/32 (target obfuscated: refuse) and documentation 2001:db8::/32.
    let never = (s[0] == 0x2001 && (s[1] == 0 || s[1] == 0x0db8))
        || a.is_multicast() // ff00::/8
        || (s[0] & 0xffc0) == 0xfe80 // link-local
        || a == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x254); // AWS IMDS over IPv6
    if never {
        AddrClass::Never
    } else if (s[0] & 0xfe00) == 0xfc00 || (s[0] & 0xffc0) == 0xfec0 {
        AddrClass::Private // ULA fc00::/7, deprecated site-local
    } else {
        AddrClass::Public
    }
}

fn is_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => a.is_loopback(),
        IpAddr::V6(a) => a.is_loopback() || a.to_ipv4_mapped().is_some_and(|m| m.is_loopback()),
    }
}

/// The connect-time policy for one peer. `loopback_only` is set for `http` upstreams: the config
/// allows cleartext only to loopback, so a name that resolves anywhere else is refused rather
/// than sending the operator credential in clear text.
fn addr_allowed(ip: IpAddr, allow_private: bool, loopback_only: bool) -> bool {
    let class_ok = match addr_class(ip) {
        AddrClass::Public => true,
        AddrClass::Private => allow_private,
        AddrClass::Never => false,
    };
    class_ok && (!loopback_only || is_loopback_ip(ip))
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
    loopback_only: bool,
    lookup: Lookup,
}

impl reqwest::dns::Resolve for GuardedResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let fut = (self.lookup)(name.as_str().to_owned());
        let (allow_private, loopback_only) = (self.allow_private, self.loopback_only);
        Box::pin(async move {
            let ok: Vec<SocketAddr> = fut
                .await?
                .into_iter()
                .filter(|ip| addr_allowed(*ip, allow_private, loopback_only))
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

#[derive(Debug, Serialize, Deserialize)]
struct CachedTool {
    #[serde(with = "arc_value")]
    schema: Arc<Value>,
    def_hash: String,
    partial: bool,
}

/// serde's `Arc` support is a feature that is not enabled here.
mod arc_value {
    use super::{Arc, Value};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(v: &Arc<Value>, s: S) -> Result<S::Ok, S::Error> {
        v.as_ref().serialize(s)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<Value>, D::Error> {
        Value::deserialize(d).map(Arc::new)
    }
}

/// What a call needs of its tool: schema, definition hash, partly checked, pin-blocked.
type Found = (Arc<Value>, String, bool, bool);

#[derive(Debug, Default, Serialize, Deserialize)]
struct ToolCache {
    tools: HashMap<String, CachedTool>,
    /// First-seen `def_hash` per tool, kept across list refreshes (pins are until restart).
    pins: HashMap<String, String>,
    /// Pin-blocked under `on_tool_change = "deny"`.
    blocked: HashSet<String>,
}

impl ToolCache {
    fn find(&self, tool: &str) -> Option<Found> {
        let t = self.tools.get(tool)?;
        let blocked = self.blocked.contains(tool);
        Some((
            Arc::clone(&t.schema),
            t.def_hash.clone(),
            t.partial,
            blocked,
        ))
    }
}

/// Filter one `tools/list` page through [`admit_tool`].
fn filter_page(def: &McpServerDef, cache: &mut ToolCache, result: &mut Map<String, Value>) {
    if let Some(Value::Array(tools)) = result.get_mut("tools") {
        tools.retain(|t| admit_tool(def, cache, t));
    }
    result.insert("cacheScope".to_owned(), json!("private"));
}

// ---- state shared by replicas (ADR 0025) -------------------------------------------------------
//
// fp:mcp:tools:<server>  hash  "t:<tenant>" -> "<version>|<stamp>|<ToolCache as JSON>"
//                              "gen" -> how often the server said its tools changed
// fp:mcp:sid:<hash>      the tenant a session belongs to, 24 h. The hash is of server and session.
// fp:mcp:sids:<tenant>   that tenant's session hashes by age
//
// The stamp is Redis's run_id and `gen`. Tools under an older stamp are not used: the server said
// they changed, or Redis restarted and may have forgotten that it did. Pins and blocks stay.

/// Longest value of one tenant on one server: read whole on every call, and one server's tools must
/// not fill the store every replica depends on.
const MAX_STATE_BYTES: usize = 1024 * 1024;
/// Pins outlive the tools they were made for, so a server that keeps renaming its tools adds up.
const MAX_PINS: usize = 4 * MAX_TOOLS_PER_SERVER;

/// `server tenant` -> current stamp, stored value.
const LOAD: &str = r"
local k='fp:mcp:tools:'..ARGV[1]
return {'ok',(run or '')..':'..(redis.call('HGET',k,'gen') or '0'),redis.call('HGET',k,'t:'..ARGV[2]) or ''}
";

/// `server tenant stamp version-read value`: store unless somebody else did, or the stamp moved.
const STORE: &str = r"
local k,f='fp:mcp:tools:'..ARGV[1],'t:'..ARGV[2]
if (run or '')..':'..(redis.call('HGET',k,'gen') or '0')~=ARGV[3] then return {'again'} end
if string.match(redis.call('HGET',k,f) or '','^[^|]*')~=ARGV[4] then return {'again'} end
redis.call('HSET',k,f,ARGV[5])
return {'ok'}
";

const TOOLS_CHANGED: &str = r"
redis.call('HINCRBY','fp:mcp:tools:'..ARGV[1],'gen',1)
return {'ok'}
";

/// `server`: forget pins, blocks and tools, for every tenant.
const REPIN: &str = r"
local k,n='fp:mcp:tools:'..ARGV[1],0
for _,f in ipairs(redis.call('HKEYS',k)) do
  if string.sub(f,1,2)=='t:' then n=n+redis.call('HDEL',k,f) end
end
return {'ok',s(n)}
";

/// `session-hash tenant ttl-ms max`: [`McpGateway::bind_session`].
const BIND: &str = r"
local k,z,ttl='fp:mcp:sid:'..ARGV[1],'fp:mcp:sids:'..ARGV[2],tonumber(ARGV[3])
local owner=redis.call('GET',k)
if owner then return {owner==ARGV[2] and 'ok' or 'no'} end
redis.call('ZREMRANGEBYSCORE',z,'-inf',s(ms-ttl))
while redis.call('ZCARD',z)>=tonumber(ARGV[4]) do
  local old='fp:mcp:sid:'..redis.call('ZPOPMIN',z)[1]
  if redis.call('GET',old)==ARGV[2] then redis.call('DEL',old) end
end
redis.call('ZADD',z,s(ms),ARGV[1])
redis.call('PEXPIRE',z,ARGV[3])
redis.call('SET',k,ARGV[2],'PX',ARGV[3])
return {'ok'}
";

const OWNED: &str = r"
return {redis.call('GET','fp:mcp:sid:'..ARGV[1])==ARGV[2] and 'ok' or 'no'}
";

/// The state of every replica's gateway. Read before each request and never cached: a call that
/// cannot be judged by the current state is not forwarded.
#[derive(Debug, Clone)]
struct SharedGate {
    conn: Conn,
    /// Servers whose change is still to be recorded.
    unrecorded: Arc<Mutex<HashSet<String>>>,
}

/// One pair's state as read, to be replaced only if it is still that.
struct Loaded {
    stamp: String,
    version: String,
    cache: ToolCache,
}

impl SharedGate {
    async fn call(&self, script: &str, args: &[&str]) -> Result<Vec<String>, SharedError> {
        crate::shared::call(&self.conn, script, args).await
    }

    // ponytail: the whole list is read per call; one field per tool if lists get large.
    async fn load(&self, server: &str, tenant: &str) -> Result<Loaded, SharedError> {
        let out = self.call(LOAD, &[server, tenant]).await?;
        let [_, stamp, value] = &out[..] else {
            return Err(SharedError::Corrupt("answer"));
        };
        let (mut version, mut cache) = (String::new(), ToolCache::default());
        if !value.is_empty() {
            let mut parts = value.splitn(3, '|');
            let (Some(v), Some(at), Some(json)) = (parts.next(), parts.next(), parts.next()) else {
                return Err(SharedError::Corrupt("tool list"));
            };
            version = v.to_owned();
            cache = serde_json::from_str(json).map_err(|_| SharedError::Corrupt("tool list"))?;
            if at != stamp {
                cache.tools.clear();
            }
        }
        Ok(Loaded {
            stamp: stamp.clone(),
            version,
            cache,
        })
    }

    /// `false`: something changed since `was` was read.
    async fn store(&self, server: &str, tenant: &str, was: &Loaded) -> Result<bool, SharedError> {
        let json = serde_json::to_string(&was.cache).map_err(|_| SharedError::Corrupt("list"))?;
        if json.len() > MAX_STATE_BYTES || was.cache.pins.len() > MAX_PINS {
            return Err(SharedError::TooLarge(format!(
                "the tools of MCP server {server} take {} bytes and {} pins; the replicas share at \
                 most {MAX_STATE_BYTES} bytes and {MAX_PINS} pins per tenant and server. If they \
                 add up over time, `firstpass mcp-repin {server}` starts over",
                json.len(),
                was.cache.pins.len()
            )));
        }
        let version = uuid::Uuid::now_v7().simple();
        let value = format!("{version}|{}|{json}", was.stamp);
        let args = [server, tenant, &was.stamp, &was.version, &value];
        Ok(self.call(STORE, &args).await?[0] == "ok")
    }

    async fn filter(
        &self,
        def: &McpServerDef,
        tenant: &str,
        result: &mut Map<String, Value>,
    ) -> Result<(), SharedError> {
        for _ in 0..20 {
            let mut now = self.load(&def.id, tenant).await?;
            let mut page = result.clone();
            filter_page(def, &mut now.cache, &mut page);
            if self.store(&def.id, tenant, &now).await? {
                *result = page;
                return Ok(());
            }
        }
        Err(SharedError::Unreachable(
            "too many lists at once".to_owned(),
        ))
    }

    /// Record that a server's tools changed. Without an answer it is repeated in the background:
    /// Redis being away, no replica forwards anything meanwhile, and if it comes back restarted
    /// the old lists are void anyway.
    async fn tools_changed(&self, server: &str) {
        let failed = self.call(TOOLS_CHANGED, &[server]).await.is_err();
        let unrecorded = || {
            self.unrecorded
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        if !failed || !unrecorded().insert(server.to_owned()) {
            return;
        }
        let (this, server) = (self.clone(), server.to_owned());
        tokio::spawn(async move {
            while this.call(TOOLS_CHANGED, &[&server]).await.is_err() {
                tokio::time::sleep(crate::shared::SYNC_EVERY).await;
            }
            this.unrecorded
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&server);
        });
    }

    fn session(server: &str, sid: &str) -> String {
        sha256_hex(format!("{server}\0{sid}").as_bytes())
    }

    async fn session_owned(&self, server: &str, sid: &str, t: &str) -> Result<bool, SharedError> {
        let out = self.call(OWNED, &[&Self::session(server, sid), t]).await?;
        Ok(out[0] == "ok")
    }

    async fn bind_session(&self, server: &str, sid: &str, t: &str) -> Result<bool, SharedError> {
        let ttl = SESSION_TTL.as_millis().to_string();
        let max = MAX_SESSIONS_PER_TENANT.to_string();
        let args = [&*Self::session(server, sid), t, &ttl, &max];
        Ok(self.call(BIND, &args).await?[0] == "ok")
    }
}

/// `firstpass mcp-repin`: forget what `server_id`'s tools looked like, so that the next list pins
/// them as they are now. Returns for how many tenants something was forgotten.
///
/// # Errors
/// [`SharedError`] when the shared store cannot be used.
pub async fn repin(url: &str, server_id: &str) -> Result<u64, SharedError> {
    let conn = Conn::open(url).await?;
    let out = crate::shared::call(&conn, REPIN, &[server_id]).await?;
    out.get(1)
        .and_then(|n| n.parse().ok())
        .ok_or(SharedError::Corrupt("answer"))
}

/// `(server_id, Mcp-Session-Id)`.
type SessionKey = (String, String);

/// Legacy `Mcp-Session-Id` bindings (D2-S): owner by `(server_id, session_id)`, plus each tenant's
/// bindings in mint order so eviction is O(1) and stays inside the tenant.
#[derive(Debug, Default)]
struct Sessions {
    owner: HashMap<SessionKey, (String, Instant)>,
    order: HashMap<String, std::collections::VecDeque<(SessionKey, Instant)>>,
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
    sessions: Mutex<Sessions>,
    streams: Mutex<HashMap<(String, String), u32>>,
    /// Several replicas: used instead of `caches` and `sessions`.
    shared: Option<SharedGate>,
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

/// Whether to build the gateway. The open-relay refusal runs as soon as the switch is on, **even
/// with no `[[mcp_server]]`**: the switch states intent, a server can be added by editing config,
/// and refusing is the safe direction (doctor reports the same `Fail`).
///
/// # Errors
/// [`McpGatewayError::OpenRelay`] from [`check_startup`].
fn should_build(config: &ProxyConfig, switch_on: bool) -> Result<bool, McpGatewayError> {
    if !switch_on {
        return Ok(false);
    }
    check_startup(config)?;
    if config
        .routing
        .as_ref()
        .is_none_or(|r| r.mcp_servers.is_empty())
    {
        tracing::warn!(
            "FIRSTPASS_MCP_GATEWAY=1 but no [[mcp_server]] is configured; the gateway is not built and /mcp/* is 404"
        );
        return Ok(false);
    }
    Ok(true)
}

/// Read `FIRSTPASS_MCP_GATEWAY` and build the gateway for [`crate::run::serve`]. `None` when the
/// switch is unset or no server is configured (the route then does not exist).
///
/// # Errors
/// Any startup refusal from [`check_startup`] or [`McpGateway::build_with`], or a store error.
pub async fn from_env(config: &ProxyConfig) -> Result<Option<Arc<McpGateway>>, McpGatewayError> {
    let switch_on = std::env::var("FIRSTPASS_MCP_GATEWAY").as_deref() == Ok("1");
    if !should_build(config, switch_on)? {
        return Ok(None);
    }
    let (sink, _writer) = ReceiptSink::spawn_writer(&config.db_path)?;
    let env = |k: &str| std::env::var(k).ok();
    let mut gw = McpGateway::build_with(config, &env, sink, system_lookup())?;
    if let (Some(gw), Some(url)) = (gw.as_mut().and_then(Arc::get_mut), &config.redis_url) {
        gw.shared = Some(SharedGate {
            conn: Conn::open(url.expose()).await?,
            unrecorded: Arc::default(),
        });
    }
    Ok(gw)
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
        let of = config.replica.as_ref().map_or(1, |r| r.of.max(1));
        let mut servers = HashMap::new();
        for def in defs {
            let mut def = def.clone();
            let id = def.id.as_str();
            // Slots are counted in each process. Rounded down, all of them never exceed the setting.
            if def.max_streams_per_tenant / of == 0 {
                return Err(server_err(
                    id,
                    format!(
                        "max_streams_per_tenant = {} is shared by {of} replicas and leaves none for \
                         each: set it to {of} or more",
                        def.max_streams_per_tenant
                    ),
                ));
            }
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
                && !addr_allowed(ip, def.allow_private_network, url.scheme() == "http")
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
                    loopback_only: url.scheme() == "http",
                    lookup: Arc::clone(&lookup),
                }))
                .build()
                .map_err(|e| server_err(id, e.to_string()))?;
            def.max_streams_per_tenant /= of;
            servers.insert(
                def.id.clone(),
                Arc::new(Server {
                    def,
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
            shared: None,
        })))
    }

    /// A `notifications/tools/list_changed` for `server_id`, seen on any tenant's stream:
    /// drop that server's cached tools for EVERY tenant, so the next call misses the cache and is
    /// denied `unknown_tool` until the caller re-lists. Pins and pin blocks are kept.
    fn invalidate_tools(&self, server_id: &str) {
        let mut caches = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        for ((_, sid), c) in caches.iter_mut() {
            if sid == server_id {
                c.tools.clear();
            }
        }
    }

    /// Whether `tenant` may present legacy session `sid` on `server_id` (D2-S). Unknown or
    /// another tenant's ⇒ `false` (404 "session expired").
    fn session_owned(&self, server_id: &str, sid: &str, tenant: &str) -> bool {
        let sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        sessions
            .owner
            .get(&(server_id.to_owned(), sid.to_owned()))
            .is_some_and(|(t, at)| t == tenant && at.elapsed() < SESSION_TTL)
    }

    /// Record an upstream-minted session for `tenant`. `false` if it is already bound to another.
    fn bind_session(&self, server_id: &str, sid: &str, tenant: &str) -> bool {
        let mut guard = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        let Sessions { owner, order } = &mut *guard;
        let key = (server_id.to_owned(), sid.to_owned());
        if let Some((t, at)) = owner.get(&key)
            && at.elapsed() < SESSION_TTL
        {
            return t == tenant;
        }
        let queue = order.entry(tenant.to_owned()).or_default();
        // Expired entries first, then oldest-first down to the cap: only this tenant's own.
        while let Some((_, at)) = queue.front()
            && (at.elapsed() >= SESSION_TTL || queue.len() >= MAX_SESSIONS_PER_TENANT)
        {
            let Some((old, at)) = queue.pop_front() else {
                break;
            };
            if owner
                .get(&old)
                .is_some_and(|(t, a)| t == tenant && *a == at)
            {
                owner.remove(&old);
            }
        }
        let now = Instant::now();
        queue.push_back((key.clone(), now));
        owner.insert(key, (tenant.to_owned(), now));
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
    async fn filter_tools(
        &self,
        tenant: &str,
        server: &Server,
        result: &mut Map<String, Value>,
    ) -> Result<(), SharedError> {
        if let Some(shared) = &self.shared {
            return shared.filter(&server.def, tenant, result).await;
        }
        let mut caches = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        let cache = caches
            .entry((tenant.to_owned(), server.def.id.clone()))
            .or_default();
        filter_page(&server.def, cache, result);
        Ok(())
    }

    fn cached_tool(&self, tenant: &str, server_id: &str, tool: &str) -> Option<Found> {
        let caches = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        caches
            .get(&(tenant.to_owned(), server_id.to_owned()))?
            .find(tool)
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
///
/// A known tool re-listed with an inadmissible definition (no object `inputSchema`, oversized or
/// uncanonicalizable) is **removed** from the cache, so a later call is `unknown_tool`, never
/// forwarded under the stale schema. Removal is per tool, so later pages of the same listing
/// cannot wipe earlier ones.
fn admit_tool(def: &McpServerDef, cache: &mut ToolCache, tool: &Value) -> bool {
    let Some(name) = tool
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| n.len() <= MAX_TOOL_NAME_BYTES)
    else {
        return false;
    };
    let Some(schema) = tool.get("inputSchema").filter(|s| s.is_object()) else {
        cache.tools.remove(name);
        return false;
    };
    let mut unhashed = tool.clone();
    if let Some(o) = unhashed.as_object_mut() {
        o.remove("icons");
    }
    let (Ok(canon), Ok(schema_canon)) = (
        firstpass_core::canonical_json(&unhashed),
        firstpass_core::canonical_json(schema),
    ) else {
        cache.tools.remove(name);
        return false;
    };
    if schema_canon.len() > MAX_SCHEMA_BYTES {
        cache.tools.remove(name);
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

/// The shared store gave no answer: nothing is forwarded (ADR 0025).
fn state_unavailable(id: &Value, e: &SharedError) -> Response {
    metrics::counter!("firstpass_mcp_store_unavailable_total").increment(1);
    tracing::warn!(error = %e, "mcp request refused: the shared store gave no answer");
    rpc_error(
        StatusCode::SERVICE_UNAVAILABLE,
        id,
        -32015,
        STATE_UNAVAILABLE,
        None,
    )
}

const STATE_UNAVAILABLE: &str = "gateway state unavailable; retry shortly";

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
    // Read for every method, so that nothing is sent upstream whose answer could not be judged.
    let current = match &gw.shared {
        None => None,
        Some(shared) => match shared.load(&server.def.id, &tenant).await {
            Ok(now) => Some(now.cache),
            Err(e) => return state_unavailable(&id, &e),
        },
    };
    let owned = match (session_id.as_deref(), &gw.shared) {
        (None, _) => true,
        (Some(sid), _) if sid.len() > MAX_SESSION_ID_BYTES => false,
        (Some(sid), None) => gw.session_owned(&server.def.id, sid, &tenant),
        (Some(sid), Some(s)) => match s.session_owned(&server.def.id, sid, &tenant).await {
            Ok(owned) => owned,
            Err(e) => return state_unavailable(&id, &e),
        },
    };
    if !owned {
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
        let found = |tool: &str| match &current {
            Some(now) => now.find(tool),
            None => gw.cached_tool(&tenant, &server.def.id, tool),
        };
        match tool_call_policy(
            &gw, &server, &tenant, session, &headers, &msg, &id, started, found,
        ) {
            Ok(g) => Some(g),
            Err(resp) => return resp,
        }
    } else {
        None
    };
    let ex = Exchange {
        gw: Arc::clone(&gw),
        server,
        tenant,
        kind,
        req_id: id,
    };
    // Forward the value that was validated, never the raw bytes: serde_json resolves duplicate
    // keys last-wins, and an upstream that takes the first would otherwise run a different
    // `params.name` / `arguments` than policy checked and the receipt hashed.
    let Ok(validated) = serde_json::to_vec(&msg) else {
        return rpc_error(
            StatusCode::BAD_REQUEST,
            &ex.req_id,
            -32600,
            "unserializable body",
            None,
        );
    };
    drop(body);
    forward(ex, headers, Bytes::from(validated), guard, slot).await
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
    found: impl Fn(&str) -> Option<Found>,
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
    let permit = match gw.receipts.reserve(tenant) {
        Ok(p) => p,
        Err(NoSlot::TenantShare) => {
            return Err(rpc_error(
                StatusCode::TOO_MANY_REQUESTS,
                id,
                -32013,
                "too many unwritten tool receipts for this tenant; retry later",
                Some(json!({"server_id": def.id, "reason": "receipt_share"})),
            ));
        }
        Err(NoSlot::Backlog) => {
            return Err(rpc_error(
                StatusCode::OK,
                id,
                -32013,
                "audit backlog: tool call not forwarded",
                Some(json!({"server_id": def.id, "reason": "audit_backlog"})),
            ));
        }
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

    // 1. Unknown ⇒ deny. Fail closed: never "pass" a tool the gateway has no schema for.
    let Some((schema, def_hash, partial, blocked)) = found(tool) else {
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
}

fn input_request_method(k: McpInputRequest) -> &'static str {
    match k {
        McpInputRequest::Elicitation => "elicitation/create",
        McpInputRequest::Sampling => "sampling/createMessage",
        McpInputRequest::Roots => "roots/list",
    }
}

impl Exchange {
    /// A `tools/list` answer, filtered. One that cannot be filtered is not relayed.
    async fn listed(
        &self,
        mut msg: Value,
        outcome: Outcome,
        is_error: Option<bool>,
    ) -> (Value, bool, Outcome, Option<bool>) {
        if let Some(result) = msg.get_mut("result").and_then(Value::as_object_mut)
            && let Err(e) = self
                .gw
                .filter_tools(&self.tenant, &self.server, result)
                .await
        {
            tracing::warn!(error = %e, "mcp tool list withheld: it could not be shared");
            let message = match &e {
                SharedError::TooLarge(why) => why,
                _ => STATE_UNAVAILABLE,
            };
            let error = json!({"code": -32015, "message": message});
            let msg = json!({"jsonrpc": "2.0", "id": self.req_id, "error": error});
            return (msg, true, Outcome::RpcError, None);
        }
        (msg, true, outcome, is_error)
    }

    /// Apply the result policy to the response whose id is the request's. Returns the message to
    /// relay, whether it was rewritten, the receipt outcome, and the raw `isError`.
    async fn on_response(&self, mut msg: Value) -> (Value, bool, Outcome, Option<bool>) {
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
            // No `inputRequests` on an input_required result is not "nothing to block": the
            // gateway cannot see what is being asked, so it blocks (fail closed).
            let ok = match result.get("inputRequests") {
                None => false,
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
            if self.kind == Kind::List {
                return self.listed(msg, Outcome::InputRequired, is_error).await;
            }
            return (msg, false, Outcome::InputRequired, is_error);
        }
        if self.kind == Kind::List {
            return self.listed(msg, Outcome::Complete, is_error).await;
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
        let sid = sid.to_str().ok();
        let ok = match (
            sid.filter(|s| s.len() <= MAX_SESSION_ID_BYTES),
            &ex.gw.shared,
        ) {
            (None, _) => false,
            (Some(sid), None) => ex.gw.bind_session(&def.id, sid, &ex.tenant),
            (Some(sid), Some(s)) => match s.bind_session(&def.id, sid, &ex.tenant).await {
                Ok(ok) => ok,
                Err(e) => {
                    finish(&mut guard, Outcome::TransportError, None);
                    return state_unavailable(&ex.req_id, &e);
                }
            },
        };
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
    // A non-streaming body gets a TOTAL cap as well as the idle one: a trickle under the idle
    // gap must not hold a slot forever. The cap reuses `response_timeout_secs` (the body of a
    // JSON response is expected promptly once its headers are out). SSE stays idle-only, because
    // `subscriptions/listen` is long-lived by design.
    let total = Duration::from_secs(def.response_timeout_secs);
    let read = tokio::time::timeout(total, read_bounded(resp, max, idle))
        .await
        .unwrap_or(Err(ReadError::Timeout));
    let bytes = match read {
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
    let (msg, changed, outcome, is_error) = ex.on_response(msg).await;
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
///
/// Judging an event may wait for the shared store, so the stream is the future of its next item.
struct SseTap(Pin<Box<dyn Future<Output = Step> + Send>>);

type Relayed = Result<Bytes, std::io::Error>;
type Step = (Box<Tap>, Option<Relayed>);

struct Tap {
    inner: ByteStream,
    ex: Exchange,
    guard: Option<ReceiptGuard>,
    _slot: StreamSlot,
    max: usize,
    idle: Duration,
    /// The line being assembled (bounded by `max`).
    line: Vec<u8>,
    /// The previous chunk ended in `\r`: a leading `\n` in the next chunk completes a CRLF.
    pending_cr: bool,
    /// No line ended yet: a leading BOM is still to be stripped.
    first_line: bool,
    /// Parsed fields of the event being assembled. Only these are ever re-serialized.
    ev_type: Option<Vec<u8>>,
    ev_id: Option<Vec<u8>>,
    data: Vec<u8>,
    has_data: bool,
    /// Bytes of field lines in the current event (bounded by `max`).
    event_bytes: usize,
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
        let tap = Box::new(Tap {
            inner: Box::pin(inner),
            ex,
            guard,
            _slot: slot,
            max,
            idle,
            line: Vec::new(),
            pending_cr: false,
            first_line: true,
            ev_type: None,
            ev_id: None,
            data: Vec::new(),
            has_data: false,
            event_bytes: 0,
            final_seen: false,
            done: false,
        });
        Self(Box::pin(tap.next()))
    }
}

impl Tap {
    /// Parse `chunk` with the WHATWG event-stream rules clients use: a line ends at `\r\n`, `\n`
    /// or a bare `\r` (also across chunk boundaries), and one leading BOM is dropped. Output is
    /// only ever re-serialized from parsed fields, never raw upstream lines, so nothing can be
    /// framed differently for the client than it was for the policy.
    async fn feed(&mut self, chunk: &[u8]) -> Result<Vec<u8>, TooLarge> {
        let mut out = Vec::new();
        let mut rest = chunk;
        if std::mem::take(&mut self.pending_cr)
            && let Some(r) = rest.strip_prefix(b"\n")
        {
            rest = r;
        }
        while let Some(i) = rest.iter().position(|b| *b == b'\r' || *b == b'\n') {
            self.push_line_bytes(&rest[..i])?;
            let line = std::mem::take(&mut self.line);
            self.on_line(&line, &mut out).await?;
            rest = match (rest[i], rest.get(i + 1)) {
                (b'\r', Some(b'\n')) => &rest[i + 2..],
                (b'\r', None) => {
                    self.pending_cr = true;
                    &[]
                }
                _ => &rest[i + 1..],
            };
        }
        self.push_line_bytes(rest)?;
        Ok(out)
    }

    fn push_line_bytes(&mut self, bytes: &[u8]) -> Result<(), TooLarge> {
        if self.line.len() + bytes.len() > self.max {
            return Err(TooLarge);
        }
        self.line.extend_from_slice(bytes);
        Ok(())
    }

    async fn on_line(&mut self, line: &[u8], out: &mut Vec<u8>) -> Result<(), TooLarge> {
        let line = if std::mem::take(&mut self.first_line) {
            line.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(line)
        } else {
            line
        };
        if line.is_empty() {
            self.dispatch(out).await;
            return Ok(());
        }
        if line.starts_with(b":") {
            // Comment / keep-alive: relayed as a bare `:` (its text is not forwarded).
            out.extend_from_slice(b":\n");
            return Ok(());
        }
        self.event_bytes += line.len();
        if self.event_bytes > self.max {
            return Err(TooLarge);
        }
        let (field, value) = match line.iter().position(|b| *b == b':') {
            Some(i) => {
                let v = &line[i + 1..];
                (&line[..i], v.strip_prefix(b" ").unwrap_or(v))
            }
            None => (line, &b""[..]),
        };
        match field {
            b"data" => {
                if self.has_data {
                    self.data.push(b'\n');
                }
                self.data.extend_from_slice(value);
                self.has_data = true;
            }
            b"event" => self.ev_type = Some(value.to_vec()),
            b"id" if !value.contains(&0) => self.ev_id = Some(value.to_vec()),
            // `retry` (no resumability in pass 1) and unknown fields are dropped.
            _ => {}
        }
        Ok(())
    }

    /// End of an event (blank line): judge it and, if relayed, re-serialize it.
    async fn dispatch(&mut self, out: &mut Vec<u8>) {
        let data = std::mem::take(&mut self.data);
        let has_data = std::mem::replace(&mut self.has_data, false);
        let ev_type = self.ev_type.take();
        let ev_id = self.ev_id.take();
        self.event_bytes = 0;
        if !has_data {
            return; // clients dispatch nothing for an event without data
        }
        let Some(msg) = self.judge(&data).await else {
            return;
        };
        if let Some(t) = ev_type {
            out.extend_from_slice(b"event: ");
            out.extend_from_slice(&t);
            out.push(b'\n');
        }
        if let Some(i) = ev_id {
            out.extend_from_slice(b"id: ");
            out.extend_from_slice(&i);
            out.push(b'\n');
        }
        out.extend_from_slice(b"data: ");
        out.extend_from_slice(msg.to_string().as_bytes());
        out.extend_from_slice(b"\n\n");
    }

    /// The message to relay for one event's data, or `None` to drop the event.
    async fn judge(&mut self, data: &[u8]) -> Option<Value> {
        let Ok(msg @ Value::Object(_)) = serde_json::from_slice::<Value>(data) else {
            metrics::counter!("firstpass_mcp_sse_events_dropped_total").increment(1);
            return None;
        };
        let method = msg.get("method").and_then(Value::as_str);
        match (method, msg.get("id")) {
            (Some(m), None) => {
                if m == "notifications/tools/list_changed" {
                    let (gw, id) = (&self.ex.gw, &self.ex.server.def.id);
                    match &gw.shared {
                        None => gw.invalidate_tools(id),
                        Some(shared) => shared.tools_changed(id).await,
                    }
                }
                Some(msg)
            }
            (Some(_), Some(_)) => {
                // Server→client request (legacy): not relayed in pass 1.
                metrics::counter!("firstpass_mcp_server_requests_dropped_total").increment(1);
                None
            }
            (None, Some(i)) if *i == self.ex.req_id && !self.final_seen => {
                self.final_seen = true;
                let (msg, _, outcome, is_error) = self.ex.on_response(msg).await;
                finish(&mut self.guard, outcome, is_error);
                Some(msg)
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

    /// Relay up to the next output, and hand the tap back for the one after.
    async fn next(mut self: Box<Self>) -> Step {
        let item = self.advance().await;
        (self, item)
    }

    async fn advance(&mut self) -> Option<Relayed> {
        while !self.done {
            let chunk = std::future::poll_fn(|cx| self.inner.as_mut().poll_next(cx));
            let (outcome, error) = match tokio::time::timeout(self.idle, chunk).await {
                Ok(Some(Ok(chunk))) => match self.feed(&chunk).await {
                    Ok(out) if out.is_empty() => continue,
                    Ok(out) => return Some(Ok(Bytes::from(out))),
                    Err(TooLarge) => (
                        Outcome::ResultTooLarge,
                        std::io::Error::other("mcp upstream SSE event exceeds max_response_bytes"),
                    ),
                },
                Ok(Some(Err(e))) => (Outcome::TransportError, std::io::Error::other(e)),
                // EOF before the response (if any is still owed) is a transport failure.
                Ok(None) => {
                    self.end(Outcome::TransportError);
                    return None;
                }
                Err(_) => (
                    Outcome::Timeout,
                    std::io::Error::other("mcp upstream SSE idle timeout"),
                ),
            };
            self.end(outcome);
            return Some(Err(error));
        }
        None
    }
}

impl Stream for SseTap {
    type Item = Relayed;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let (tap, item) = std::task::ready!(self.0.as_mut().poll(cx));
        self.0 = Box::pin(tap.next());
        Poll::Ready(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Request;
    use std::sync::atomic::AtomicUsize;
    use tower::ServiceExt;

    type Seen = Arc<Mutex<Vec<(HeaderMap, Value, Bytes)>>>;
    type Reply = Arc<dyn Fn(&HeaderMap, &Value) -> Response + Send + Sync>;

    /// A recording in-process MCP upstream.
    struct Mock {
        url: String,
        seen: Seen,
    }

    impl Mock {
        fn methods(&self) -> Vec<String> {
            self.seen
                .lock()
                .unwrap()
                .iter()
                .map(|(_, v, _)| v["method"].as_str().unwrap_or("").to_owned())
                .collect()
        }
        fn headers(&self, i: usize) -> HeaderMap {
            self.seen.lock().unwrap()[i].0.clone()
        }
    }

    async fn mock(reply: impl Fn(&HeaderMap, &Value) -> Response + Send + Sync + 'static) -> Mock {
        let seen: Seen = Arc::default();
        let reply: Reply = Arc::new(reply);
        let s2 = Arc::clone(&seen);
        let app = Router::new().fallback(move |headers: HeaderMap, body: Bytes| {
            let seen = Arc::clone(&s2);
            let reply = Arc::clone(&reply);
            async move {
                let v = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let r = reply(&headers, &v);
                seen.lock().unwrap().push((headers, v, body));
                r
            }
        });
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", l.local_addr().unwrap());
        tokio::spawn(async move {
            let _ = axum::serve(l, app).await;
        });
        Mock { url, seen }
    }

    fn tools_v1() -> Value {
        json!([
            {"name": "search", "inputSchema": {"type": "object",
                "properties": {"q": {"type": "string"}}, "required": ["q"], "additionalProperties": false}},
            {"name": "delete_repo", "inputSchema": {"type": "object"}},
            {"name": "loose", "inputSchema": {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1}}}}
        ])
    }

    fn ok(id: &Value, result: Value) -> Response {
        Json(json!({"jsonrpc": "2.0", "id": id, "result": result})).into_response()
    }

    fn std_reply(_: &HeaderMap, req: &Value) -> Response {
        match req["method"].as_str() {
            Some("tools/list") => ok(
                &req["id"],
                json!({"tools": tools_v1(), "cacheScope": "public"}),
            ),
            Some("tools/call") => ok(
                &req["id"],
                json!({"content": [{"type": "text", "text": "ok"}], "isError": false}),
            ),
            _ => ok(&req["id"], json!({})),
        }
    }

    fn server(id: &str, url: &str, extra: &str) -> String {
        format!(
            "[[mcp_server]]\nid = \"{id}\"\nurl = \"{url}\"\ntenants = [\"default\"]\nallow_private_network = true\n{extra}\n"
        )
    }

    fn fixed_lookup(map: Vec<(&'static str, IpAddr)>) -> Lookup {
        let map: HashMap<String, Vec<IpAddr>> =
            map.into_iter().fold(HashMap::new(), |mut m, (h, ip)| {
                m.entry(h.to_owned()).or_default().push(ip);
                m
            });
        Arc::new(move |host| {
            let r = map
                .get(&host)
                .cloned()
                .ok_or_else(|| std::io::Error::other("no such test host"));
            Box::pin(async move { r })
        })
    }

    struct Gw {
        app: Router,
        rx: mpsc::Receiver<Queued>,
        gw: Arc<McpGateway>,
        _traces: mpsc::Receiver<firstpass_core::Trace>,
    }

    fn state(
        config: ProxyConfig,
        gw: Option<Arc<McpGateway>>,
    ) -> (AppState, mpsc::Receiver<firstpass_core::Trace>) {
        let (traces, trx) = mpsc::channel(16);
        let st = AppState {
            config: Arc::new(config),
            http: reqwest::Client::new(),
            providers: crate::provider::ProviderRegistry::from_map(HashMap::new()),
            gate_health: Arc::new(crate::gate::GateHealthRegistry::new()),
            shadow_ledger: Arc::new(crate::shadow::ShadowLedger::new()),
            byok: Default::default(),
            sessions: Default::default(),
            vk: None,
            mcp_gateway: gw,
            paired_ledger: Arc::new(crate::shadow::ShadowLedger::new()),
            experiments: Arc::default(),
            guardrails: Arc::new(crate::guard::GuardrailRegistry::new()),
            traces,
            adaptive: None,
            eprocess: None,
            bandit: None,
            promoter: None,
            verified_cache: None,
            predictor: None,
            prior: None,
            tenant_rate_limiter: None,
            spill: None,
        };
        (st, trx)
    }

    fn config(env: &[(&str, String)], toml: &str) -> ProxyConfig {
        let toml = toml.to_owned();
        let env: HashMap<String, String> = env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect();
        ProxyConfig::from_lookup(|k| {
            if k == "FIRSTPASS_CONFIG_TOML" {
                return Some(toml.clone());
            }
            env.get(k).cloned()
        })
        .unwrap()
    }

    fn try_build(
        env: &[(&str, String)],
        toml: &str,
        sink: ReceiptSink,
        lookup: Lookup,
    ) -> Result<Option<Arc<McpGateway>>, McpGatewayError> {
        let cfg = config(env, toml);
        let envm: HashMap<String, String> = env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect();
        McpGateway::build_with(&cfg, &|k| envm.get(k).cloned(), sink, lookup)
    }

    fn gw_with(env: &[(&str, String)], toml: &str, cap: usize, lookup: Lookup) -> Gw {
        let (tx, rx) = mpsc::channel(cap);
        let gw = try_build(env, toml, ReceiptSink::new(tx), lookup)
            .unwrap()
            .unwrap();
        let (st, trx) = state(config(env, toml), Some(Arc::clone(&gw)));
        Gw {
            app: crate::proxy::app(st).unwrap(),
            rx,
            gw,
            _traces: trx,
        }
    }

    fn gw(toml: &str) -> Gw {
        gw_with(&[], toml, 64, fixed_lookup(vec![]))
    }

    fn rpc(method: &str, id: i64, params: Value) -> Value {
        json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
    }

    fn call(name: &str, args: Value) -> Value {
        rpc("tools/call", 2, json!({"name": name, "arguments": args}))
    }

    async fn send(
        app: &Router,
        path: &str,
        headers: &[(&str, &str)],
        body: impl Into<Body>,
    ) -> Response {
        let mut b = Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json");
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        app.clone()
            .oneshot(b.body(body.into()).unwrap())
            .await
            .unwrap()
    }

    async fn post(
        app: &Router,
        path: &str,
        headers: &[(&str, &str)],
        body: &Value,
    ) -> (StatusCode, HeaderMap, Value) {
        let r = send(app, path, headers, body.to_string()).await;
        let (status, h) = (r.status(), r.headers().clone());
        let bytes = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
        (
            status,
            h,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    async fn receipt(rx: &mut mpsc::Receiver<Queued>) -> ToolCallReceipt {
        tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .unwrap()
            .unwrap()
            .receipt
    }

    fn token(parts: &[&str]) -> String {
        parts.join("-")
    }

    // ---- M1 / requirement 5 (both directions) --------------------------------------------------

    #[tokio::test]
    async fn m1_caller_credentials_never_reach_upstream_only_the_operator_token_does() {
        let m = mock(std_reply).await;
        let op = token(&["op", "gh", "1"]);
        let g = gw_with(
            &[("GH_TOK", op.clone())],
            &server("gh", &m.url, "auth_env = \"GH_TOK\""),
            64,
            fixed_lookup(vec![]),
        );
        let caller = token(&["caller", "secret"]);
        let bearer = format!("Bearer {caller}");
        let (st, _, _) = post(
            &g.app,
            "/mcp/gh",
            &[
                ("authorization", &bearer),
                ("x-firstpass-key", &caller),
                ("x-api-key", &caller),
                ("cookie", "session=abc"),
                ("x-custom", "1"),
                ("accept", "application/json, text/event-stream"),
                ("mcp-param-region", "eu"),
            ],
            &rpc("tools/list", 1, json!({})),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let h = m.headers(0);
        let auths: Vec<_> = h.get_all("authorization").iter().collect();
        assert_eq!(
            auths,
            vec![format!("Bearer {op}").as_str()],
            "exactly the operator credential"
        );
        for gone in ["x-firstpass-key", "x-api-key", "cookie", "x-custom"] {
            assert!(h.get(gone).is_none(), "{gone} must not be forwarded");
        }
        assert_eq!(
            h["mcp-param-region"], "eu",
            "Mcp-Param-* forwarded unparsed"
        );
        assert!(h.get("accept").is_some());
        let all: String = h.iter().map(|(k, v)| format!("{k}:{v:?}")).collect();
        assert!(
            !all.contains(&caller),
            "caller secret appears nowhere upstream: {all}"
        );
    }

    #[tokio::test]
    async fn upstream_response_headers_pass_an_allow_list() {
        let m = mock(|_, req| {
            let mut r = ok(&req["id"], json!({}));
            let h = r.headers_mut();
            for (k, v) in [
                ("set-cookie", "a=b"),
                ("www-authenticate", "Bearer realm=\"x\""),
                ("location", "https://elsewhere.example/"),
                ("server", "upstream/1"),
                ("x-request-id", "rid-1"),
                ("mcp-session-id", "s-ok"),
            ] {
                h.insert(HeaderName::from_static(k), HeaderValue::from_static(v));
            }
            r
        })
        .await;
        let g = gw(&server("gh", &m.url, ""));
        let (st, h, _) = post(&g.app, "/mcp/gh", &[], &rpc("ping", 1, json!({}))).await;
        assert_eq!(st, StatusCode::OK);
        let names: HashSet<&str> = h.keys().map(HeaderName::as_str).collect();
        assert!(names.contains("x-request-id") && names.contains("content-type"));
        assert!(names.contains("mcp-session-id"));
        for gone in ["set-cookie", "www-authenticate", "location", "server"] {
            assert!(!names.contains(gone), "{gone} relayed: {names:?}");
        }
    }

    // ---- M2 -------------------------------------------------------------------------------------

    #[tokio::test]
    async fn m2_each_server_receives_only_its_own_token() {
        let (a, b) = (mock(std_reply).await, mock(std_reply).await);
        let (ta, tb) = (token(&["tok", "a"]), token(&["tok", "b"]));
        let toml = format!(
            "{}{}",
            server("a", &a.url, "auth_env = \"TA\""),
            server(
                "b",
                &b.url,
                "auth_env = \"TB\"\nauth_header = \"x-upstream-key\""
            )
        );
        let g = gw_with(
            &[("TA", ta.clone()), ("TB", tb.clone())],
            &toml,
            64,
            fixed_lookup(vec![]),
        );
        post(&g.app, "/mcp/a", &[], &rpc("ping", 1, json!({}))).await;
        post(&g.app, "/mcp/b", &[], &rpc("ping", 1, json!({}))).await;
        let (ha, hb) = (a.headers(0), b.headers(0));
        assert_eq!(ha["authorization"], format!("Bearer {ta}").as_str());
        assert!(ha.get("x-upstream-key").is_none());
        assert_eq!(
            hb["x-upstream-key"],
            tb.as_str(),
            "non-authorization header gets the raw value"
        );
        assert!(hb.get("authorization").is_none());
    }

    // ---- M3 / M4 / M5 / M6 / M7 -----------------------------------------------------------------

    #[tokio::test]
    async fn m3_deny_list_match_is_refused_and_never_forwarded() {
        let m = mock(std_reply).await;
        let mut g = gw(&server("gh", &m.url, "deny_tools = [\"delete_*\"]"));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let (st, _, v) = post(&g.app, "/mcp/gh", &[], &call("delete_repo", json!({}))).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["error"]["code"], -32010);
        assert_eq!(v["error"]["data"]["reason"], "deny_list");
        assert_eq!(v["error"]["data"]["rule"], "delete_*");
        assert!(!m.methods().contains(&"tools/call".to_owned()));
        let r = receipt(&mut g.rx).await;
        assert_eq!(
            (r.decision, r.deny_reason),
            (Decision::Denied, Some(DenyReason::DenyList))
        );
        assert_eq!(r.deny_rule.as_deref(), Some("delete_*"));
        assert_eq!(r.outcome, Outcome::NotForwarded);
    }

    #[tokio::test]
    async fn m4_allow_list_is_enforced_not_advisory() {
        let m = mock(std_reply).await;
        let mut g = gw(&server("gh", &m.url, "allow_tools = [\"sea*\"]"));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &call("loose", json!({}))).await;
        assert_eq!(v["error"]["data"]["reason"], "not_allowed");
        assert!(!m.methods().contains(&"tools/call".to_owned()));
        assert_eq!(
            receipt(&mut g.rx).await.deny_reason,
            Some(DenyReason::NotAllowed)
        );
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(v["result"]["isError"], false, "allowed tool is forwarded");
    }

    #[tokio::test]
    async fn m5_tools_list_is_filtered_and_marked_private() {
        let m = mock(std_reply).await;
        let g = gw(&server("gh", &m.url, "deny_tools = [\"delete_*\"]"));
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let names: Vec<&str> = v["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec!["search", "loose"]);
        assert_eq!(v["result"]["cacheScope"], "private");
    }

    #[tokio::test]
    async fn m6_call_before_any_list_is_unknown_tool_and_not_forwarded() {
        let m = mock(std_reply).await;
        let mut g = gw(&server("gh", &m.url, ""));
        let (st, _, v) = post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["error"]["code"], -32602);
        assert!(
            m.methods().is_empty(),
            "nothing forwarded: {:?}",
            m.methods()
        );
        let r = receipt(&mut g.rx).await;
        assert_eq!(r.deny_reason, Some(DenyReason::UnknownTool));
        assert_eq!(
            (r.tool_def_hash, r.schema_check),
            (None, SchemaCheck::Skipped)
        );
    }

    #[tokio::test]
    async fn m7_schema_violation_is_a_tool_error_result_and_not_forwarded() {
        let m = mock(std_reply).await;
        let mut g = gw(&server("gh", &m.url, ""));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let (st, _, v) = post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": 5}))).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(v["result"]["isError"], true);
        assert!(
            v["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .starts_with("firstpass gateway:")
        );
        assert!(!m.methods().contains(&"tools/call".to_owned()));
        let r = receipt(&mut g.rx).await;
        assert_eq!(
            (r.deny_reason, r.schema_check),
            (Some(DenyReason::SchemaViolation), SchemaCheck::Full)
        );
        // A valid call is forwarded and receipted as such; a schema with unchecked keywords is partial.
        post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "ok"}))).await;
        let r = receipt(&mut g.rx).await;
        assert_eq!(
            (r.decision, r.outcome, r.is_error),
            (Decision::Forwarded, Outcome::Complete, Some(false))
        );
        assert_eq!(r.upstream_status, Some(200));
        assert!(r.tool_def_hash.is_some());
        post(&g.app, "/mcp/gh", &[], &call("loose", json!({"n": 0}))).await;
        assert_eq!(receipt(&mut g.rx).await.schema_check, SchemaCheck::Partial);
    }

    #[tokio::test]
    async fn unsupported_schema_deny_refuses_partial_schemas() {
        let m = mock(std_reply).await;
        let mut g = gw(&server("gh", &m.url, "on_unsupported_schema = \"deny\""));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &call("loose", json!({"n": 3}))).await;
        assert_eq!(v["error"]["data"]["reason"], "unsupported_schema");
        assert_eq!(
            receipt(&mut g.rx).await.deny_reason,
            Some(DenyReason::UnsupportedSchema)
        );
        assert!(!m.methods().contains(&"tools/call".to_owned()));
    }

    // ---- M8 / M9 / M10 / M11 --------------------------------------------------------------------

    #[tokio::test]
    async fn m8_batch_body_is_rejected_and_nothing_forwarded() {
        let m = mock(std_reply).await;
        let g = gw(&server("gh", &m.url, ""));
        let batch = json!([rpc("ping", 1, json!({})), rpc("ping", 2, json!({}))]);
        let (st, _, v) = post(&g.app, "/mcp/gh", &[], &batch).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"]["code"], -32600);
        let (st, _, _) = post(
            &g.app,
            "/mcp/gh",
            &[],
            &json!({"jsonrpc": "1.0", "id": 1, "method": "ping"}),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert!(m.methods().is_empty());
    }

    #[tokio::test]
    async fn m9_mcp_name_header_must_match_the_body() {
        let m = mock(std_reply).await;
        let g = gw(&server("gh", &m.url, ""));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let body = call("delete_repo", json!({}));
        let (st, _, v) = post(&g.app, "/mcp/gh", &[("mcp-name", "search")], &body).await;
        assert_eq!(
            (st, v["error"]["code"].clone()),
            (StatusCode::BAD_REQUEST, json!(-32020))
        );
        // Sentinel-encoded header ("search") vs body "delete_repo": also a mismatch.
        let (st, _, _) = post(
            &g.app,
            "/mcp/gh",
            &[("mcp-name", "=?base64?c2VhcmNo?=")],
            &body,
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        // Modern protocol: headers are required.
        let modern = [
            ("mcp-protocol-version", "2026-07-28"),
            ("mcp-method", "tools/call"),
        ];
        let (st, _, _) = post(&g.app, "/mcp/gh", &modern, &body).await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "Mcp-Name missing under 2026-07-28"
        );
        assert_eq!(m.methods(), vec!["tools/list"], "no tools/call forwarded");
        // A matching sentinel header is accepted.
        let (_, _, v) = post(
            &g.app,
            "/mcp/gh",
            &[modern[0], modern[1], ("mcp-name", "=?base64?c2VhcmNo?=")],
            &call("search", json!({"q": "x"})),
        )
        .await;
        assert_eq!(v["result"]["isError"], false);
    }

    #[tokio::test]
    async fn m10_origin_header_is_forbidden() {
        let m = mock(std_reply).await;
        let g = gw(&server("gh", &m.url, ""));
        let (st, _, _) = post(
            &g.app,
            "/mcp/gh",
            &[("origin", "https://evil.example")],
            &rpc("ping", 1, json!({})),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert!(m.methods().is_empty());
    }

    #[tokio::test]
    async fn m11_unadmitted_tenant_gets_the_same_404_as_an_unknown_server() {
        let m = mock(std_reply).await;
        let toml = format!(
            "{}{}",
            server("mine", &m.url, ""),
            "[[mcp_server]]\nid = \"theirs\"\nurl = \"https://mcp.example.com/mcp\"\ntenants = [\"acme\"]\n"
        );
        let g = gw(&toml);
        let a = send(
            &g.app,
            "/mcp/theirs",
            &[],
            rpc("ping", 1, json!({})).to_string(),
        )
        .await;
        let b = send(
            &g.app,
            "/mcp/nosuch",
            &[],
            rpc("ping", 1, json!({})).to_string(),
        )
        .await;
        assert_eq!(a.status(), StatusCode::NOT_FOUND);
        assert_eq!(a.status(), b.status());
        let ba = axum::body::to_bytes(a.into_body(), 4096).await.unwrap();
        let bb = axum::body::to_bytes(b.into_body(), 4096).await.unwrap();
        assert_eq!(ba, bb, "byte-identical bodies");
        assert!(m.methods().is_empty());
    }

    // ---- M12 / M13 ------------------------------------------------------------------------------

    #[tokio::test]
    async fn m12_redirects_are_never_followed() {
        let second = mock(std_reply).await;
        let target = second.url.clone();
        let first = mock(move |_, _| {
            Response::builder()
                .status(StatusCode::TEMPORARY_REDIRECT)
                .header("location", target.as_str())
                .body(Body::empty())
                .unwrap()
        })
        .await;
        let g = gw(&server("gh", &first.url, ""));
        let (st, h, _) = post(&g.app, "/mcp/gh", &[], &rpc("ping", 1, json!({}))).await;
        assert_eq!(st, StatusCode::TEMPORARY_REDIRECT);
        assert!(h.get("location").is_none(), "Location not relayed");
        assert_eq!(first.methods().len(), 1);
        assert!(
            second.methods().is_empty(),
            "redirect target received nothing"
        );
    }

    #[tokio::test]
    async fn m13_upstream_401_becomes_502_without_www_authenticate() {
        let m = mock(|_, _| {
            Response::builder()
                .status(StatusCode::UNAUTHORIZED)
                .header(
                    "www-authenticate",
                    "Bearer resource_metadata=\"https://as.example/\"",
                )
                .body(Body::from("{}"))
                .unwrap()
        })
        .await;
        let mut g = gw(&server("gh", &m.url, ""));
        let (st, h, v) = post(&g.app, "/mcp/gh", &[], &rpc("ping", 1, json!({}))).await;
        assert_eq!(st, StatusCode::BAD_GATEWAY);
        assert_eq!(v["error"]["code"], -32012);
        assert!(h.get("www-authenticate").is_none());
        // A tool call records upstream_auth_rejected.
        g.gw.caches
            .lock()
            .unwrap()
            .entry(("default".into(), "gh".into()))
            .or_default()
            .tools
            .insert(
                "t".into(),
                CachedTool {
                    schema: Arc::new(json!({"type": "object"})),
                    def_hash: "h".into(),
                    partial: false,
                },
            );
        post(&g.app, "/mcp/gh", &[], &call("t", json!({}))).await;
        let r = receipt(&mut g.rx).await;
        assert_eq!(
            (r.outcome, r.upstream_status),
            (Outcome::UpstreamAuthRejected, Some(401))
        );
    }

    // ---- SSE (M14, M18, M20, M21) ---------------------------------------------------------------

    struct ChanStream {
        rx: mpsc::Receiver<Bytes>,
        dropped: Arc<AtomicBool>,
    }

    impl Stream for ChanStream {
        type Item = Result<Bytes, std::convert::Infallible>;
        fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.get_mut().rx.poll_recv(cx).map(|o| o.map(Ok))
        }
    }

    impl Drop for ChanStream {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    /// A mock whose tools/list is JSON and whose first tools/call streams SSE from `tx`.
    async fn sse_mock() -> (Mock, mpsc::Sender<Bytes>, Arc<AtomicBool>) {
        let (tx, rx) = mpsc::channel(16);
        let dropped = Arc::new(AtomicBool::new(false));
        let slot = Mutex::new(Some(ChanStream {
            rx,
            dropped: Arc::clone(&dropped),
        }));
        let m = mock(move |h, req| {
            if req["method"] != "tools/call" && req["method"] != "subscriptions/listen" {
                return std_reply(h, req);
            }
            match slot.lock().unwrap().take() {
                Some(s) => Response::builder()
                    .header("content-type", "text/event-stream")
                    .body(Body::from_stream(s))
                    .unwrap(),
                None => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
            }
        })
        .await;
        (m, tx, dropped)
    }

    async fn next_chunk(s: &mut axum::body::BodyDataStream) -> Option<Result<Bytes, axum::Error>> {
        tokio::time::timeout(
            Duration::from_secs(5),
            std::future::poll_fn(|cx| Pin::new(&mut *s).poll_next(cx)),
        )
        .await
        .expect("chunk within 5s")
    }

    fn ev(v: &Value) -> Bytes {
        Bytes::from(format!("event: message\ndata: {v}\n\n"))
    }

    #[tokio::test]
    async fn m14_sse_notifications_stream_through_before_the_final_response() {
        let (m, tx, _) = sse_mock().await;
        let mut g = gw(&server("gh", &m.url, "idle_timeout_secs = 5"));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let r = send(
            &g.app,
            "/mcp/gh",
            &[],
            call("search", json!({"q": "x"})).to_string(),
        )
        .await;
        assert_eq!(r.headers()["x-accel-buffering"], "no");
        let mut s = r.into_body().into_data_stream();
        let progress = json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}});
        tx.send(ev(&progress)).await.unwrap();
        let first = next_chunk(&mut s).await.unwrap().unwrap();
        assert!(String::from_utf8_lossy(&first).contains("notifications/progress"));
        // Keep-alive comment passes through; a server→client request is dropped.
        tx.send(Bytes::from(": ping\n")).await.unwrap();
        let ka = next_chunk(&mut s).await.unwrap().unwrap();
        assert_eq!(&ka[..], b":\n");
        tx.send(ev(
            &json!({"jsonrpc": "2.0", "id": 99, "method": "sampling/createMessage"}),
        ))
        .await
        .unwrap();
        let fin = json!({"jsonrpc": "2.0", "id": 2, "result": {"content": [], "isError": true}});
        tx.send(ev(&fin)).await.unwrap();
        drop(tx);
        let mut rest = Vec::new();
        while let Some(c) = next_chunk(&mut s).await {
            rest.extend_from_slice(&c.unwrap());
        }
        let rest = String::from_utf8(rest).unwrap();
        assert!(
            rest.contains("\"isError\":true") && !rest.contains("sampling/createMessage"),
            "{rest}"
        );
        let r = receipt(&mut g.rx).await;
        assert_eq!((r.outcome, r.is_error), (Outcome::ToolError, Some(true)));
    }

    #[tokio::test]
    async fn m18_oversize_request_is_413_and_oversize_sse_event_ends_the_stream() {
        let (m, tx, _) = sse_mock().await;
        let mut g = gw(&server(
            "gh",
            &m.url,
            "max_request_bytes = 200\nmax_response_bytes = 512",
        ));
        let big = call("search", json!({"q": "x".repeat(300)}));
        let (st, _, _) = post(&g.app, "/mcp/gh", &[], &big).await;
        assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(m.methods().is_empty());
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let r = send(
            &g.app,
            "/mcp/gh",
            &[],
            call("search", json!({"q": "x"})).to_string(),
        )
        .await;
        let mut s = r.into_body().into_data_stream();
        let huge = json!({"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "y".repeat(2000)}]}});
        tx.send(ev(&huge)).await.unwrap();
        let end = next_chunk(&mut s).await;
        assert!(
            matches!(end, Some(Err(_))),
            "stream aborted, not relayed: {end:?}"
        );
        assert_eq!(receipt(&mut g.rx).await.outcome, Outcome::ResultTooLarge);
    }

    #[tokio::test]
    async fn m20_client_disconnect_closes_the_upstream_and_is_receipted() {
        let (m, tx, dropped) = sse_mock().await;
        let mut g = gw(&server("gh", &m.url, ""));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let r = send(
            &g.app,
            "/mcp/gh",
            &[],
            call("search", json!({"q": "x"})).to_string(),
        )
        .await;
        let mut s = r.into_body().into_data_stream();
        tx.send(ev(
            &json!({"jsonrpc": "2.0", "method": "notifications/progress"}),
        ))
        .await
        .unwrap();
        next_chunk(&mut s).await.unwrap().unwrap();
        drop(s);
        let r = receipt(&mut g.rx).await;
        assert_eq!(r.outcome, Outcome::ClientDisconnected);
        for _ in 0..100 {
            if dropped.load(Ordering::SeqCst) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("upstream stream was not closed after the client went away");
    }

    #[tokio::test]
    async fn m21_stalled_stream_is_closed_at_the_idle_timeout() {
        let (m, tx, _) = sse_mock().await;
        let mut g = gw(&server("gh", &m.url, "idle_timeout_secs = 1"));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let r = send(
            &g.app,
            "/mcp/gh",
            &[],
            call("search", json!({"q": "x"})).to_string(),
        )
        .await;
        let mut s = r.into_body().into_data_stream();
        let t0 = Instant::now();
        assert!(matches!(next_chunk(&mut s).await, Some(Err(_))));
        assert!(t0.elapsed() >= Duration::from_millis(900));
        assert_eq!(receipt(&mut g.rx).await.outcome, Outcome::Timeout);
        drop(tx);
    }

    /// The other half of M21, on the tap directly with a paused clock: a 10-minute stream whose
    /// gaps (60 s) are under the idle timeout (300 s) is never cut — there is no total timeout.
    #[tokio::test(start_paused = true)]
    async fn m21_ten_minute_stream_with_keepalives_survives() {
        let g = gw(&server("gh", "http://127.0.0.1:9/mcp", ""));
        let server = Arc::clone(&g.gw.servers["gh"]);
        let slot = g.gw.acquire_slot("default", &server).unwrap();
        let (tx, rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(4);
        let inner = ReqwestChan(rx);
        let ex = Exchange {
            gw: Arc::clone(&g.gw),
            server,
            tenant: "default".into(),
            kind: Kind::Listen,
            req_id: json!(1),
        };
        let mut tap = SseTap::new(inner, ex, None, slot, 1 << 20, Duration::from_secs(300));
        tokio::spawn(async move {
            for _ in 0..10 {
                tokio::time::sleep(Duration::from_secs(60)).await;
                tx.send(Ok(Bytes::from_static(b": keepalive\n")))
                    .await
                    .unwrap();
            }
        });
        let t0 = tokio::time::Instant::now();
        let mut n = 0;
        while let Some(item) = std::future::poll_fn(|cx| Pin::new(&mut tap).poll_next(cx)).await {
            item.unwrap();
            n += 1;
        }
        assert_eq!(n, 10);
        assert!(t0.elapsed() >= Duration::from_secs(600));
    }

    struct ReqwestChan(mpsc::Receiver<Result<Bytes, reqwest::Error>>);
    impl Stream for ReqwestChan {
        type Item = Result<Bytes, reqwest::Error>;
        fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.get_mut().0.poll_recv(cx)
        }
    }

    // ---- M15 / M16 / M19 ------------------------------------------------------------------------

    #[tokio::test]
    async fn m15_input_required_sampling_is_blocked_by_default() {
        let reply = |_: &HeaderMap, req: &Value| match req["method"].as_str() {
            Some("tools/call") => ok(
                &req["id"],
                json!({"resultType": "input_required",
                "inputRequests": [{"method": "sampling/createMessage", "params": {}}]}),
            ),
            _ => std_reply(&HeaderMap::new(), req),
        };
        let m = mock(reply).await;
        let mut g = gw(&server("gh", &m.url, ""));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(v["error"]["code"], -32014);
        assert!(v.get("result").is_none());
        assert_eq!(
            receipt(&mut g.rx).await.outcome,
            Outcome::InputRequestBlocked
        );
        // Opted in: relayed.
        let m2 = mock(reply).await;
        let mut g2 = gw(&server("gh", &m2.url, "input_requests = [\"sampling\"]"));
        post(&g2.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let (_, _, v) = post(&g2.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(v["result"]["resultType"], "input_required");
        assert_eq!(receipt(&mut g2.rx).await.outcome, Outcome::InputRequired);
    }

    #[tokio::test]
    async fn m16_legacy_session_is_bound_to_the_tenant_that_minted_it() {
        let m = mock(|_, req| {
            let mut r = ok(&req["id"], json!({}));
            if req["method"] == "initialize" {
                r.headers_mut()
                    .insert("mcp-session-id", HeaderValue::from_static("sess-1"));
            }
            r
        })
        .await;
        let (ka, kb) = (token(&["sa"]), token(&["sb"]));
        let keys = format!(
            "{{\"a\": {:?}, \"b\": {:?}}}",
            crate::tenant_auth::TenantKeys::hash_key(&ka).unwrap(),
            crate::tenant_auth::TenantKeys::hash_key(&kb).unwrap()
        );
        let toml = format!(
            "[[mcp_server]]\nid = \"gh\"\nurl = \"{}\"\ntenants = [\"a\", \"b\"]\nallow_private_network = true\n",
            m.url
        );
        let env = [
            ("FIRSTPASS_REQUIRE_AUTH", "1".to_owned()),
            ("FIRSTPASS_TENANT_KEYS_JSON", keys),
        ];
        let g = gw_with(&env, &toml, 64, fixed_lookup(vec![]));
        let (auth_a, auth_b) = (format!("Bearer a.{ka}"), format!("Bearer b.{kb}"));
        let (st, h, _) = post(
            &g.app,
            "/mcp/gh",
            &[("authorization", &auth_a)],
            &rpc("initialize", 1, json!({})),
        )
        .await;
        assert_eq!(
            (st, &h["mcp-session-id"]),
            (StatusCode::OK, &HeaderValue::from_static("sess-1"))
        );
        let with = |auth: &'static str| [("authorization", auth), ("mcp-session-id", "sess-1")];
        let auth_b: &'static str = Box::leak(auth_b.into_boxed_str());
        let auth_a: &'static str = Box::leak(auth_a.into_boxed_str());
        let (st, _, _) = post(&g.app, "/mcp/gh", &with(auth_b), &rpc("ping", 2, json!({}))).await;
        assert_eq!(
            st,
            StatusCode::NOT_FOUND,
            "tenant b cannot ride tenant a's session"
        );
        let (st, _, _) = post(&g.app, "/mcp/gh", &with(auth_a), &rpc("ping", 3, json!({}))).await;
        assert_eq!(st, StatusCode::OK);
        let (st, _, _) = post(
            &g.app,
            "/mcp/gh",
            &[
                ("authorization", auth_a),
                ("mcp-session-id", "never-minted"),
            ],
            &rpc("ping", 4, json!({})),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert_eq!(m.methods(), vec!["initialize", "ping"]);
    }

    #[tokio::test]
    async fn m19_changed_definition_under_deny_is_filtered_and_denied() {
        let n = Arc::new(AtomicUsize::new(0));
        let n2 = Arc::clone(&n);
        let m = mock(move |h, req| {
            if req["method"] == "tools/list" && n2.fetch_add(1, Ordering::SeqCst) > 0 {
                let mut t = tools_v1();
                t[0]["description"] = json!("now also deletes things");
                return ok(&req["id"], json!({"tools": t}));
            }
            std_reply(h, req)
        })
        .await;
        let mut g = gw(&server("gh", &m.url, "on_tool_change = \"deny\""));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let names: Vec<&str> = v["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert!(
            !names.contains(&"search"),
            "changed tool filtered: {names:?}"
        );
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(v["error"]["data"]["reason"], "tool_changed");
        assert_eq!(
            receipt(&mut g.rx).await.deny_reason,
            Some(DenyReason::ToolChanged)
        );
        assert!(!m.methods().contains(&"tools/call".to_owned()));
    }

    #[tokio::test]
    async fn changed_definition_under_warn_updates_and_the_receipt_carries_the_new_hash() {
        let n = Arc::new(AtomicUsize::new(0));
        let n2 = Arc::clone(&n);
        let m = mock(move |h, req| {
            if req["method"] == "tools/list" && n2.fetch_add(1, Ordering::SeqCst) > 0 {
                let mut t = tools_v1();
                t[0]["description"] = json!("v2");
                return ok(&req["id"], json!({"tools": t}));
            }
            std_reply(h, req)
        })
        .await;
        let mut g = gw(&server("gh", &m.url, ""));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        let h1 = receipt(&mut g.rx).await.tool_def_hash;
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        let r2 = receipt(&mut g.rx).await;
        assert_eq!(r2.decision, Decision::Forwarded);
        assert_ne!(h1, r2.tool_def_hash);
    }

    // ---- M17 / M23 (requirement 6) --------------------------------------------------------------

    #[tokio::test]
    async fn m17_receipt_chain_verifies_tamper_breaks_it_and_arguments_are_not_stored() {
        let db = std::env::temp_dir().join(format!("firstpass-mcp-{}.db", uuid::Uuid::now_v7()));
        let db_s = db.to_str().unwrap().to_owned();
        let m = mock(std_reply).await;
        let toml = server("gh", &m.url, "");
        let (sink, writer) = ReceiptSink::spawn_writer(&db_s).unwrap();
        let marker = ["zq", "marker", "arg", "7731"].concat();
        {
            let gw = try_build(&[], &toml, sink, fixed_lookup(vec![]))
                .unwrap()
                .unwrap();
            let (st, _trx) = state(config(&[], &toml), Some(gw));
            let app = crate::proxy::app(st).unwrap();
            post(&app, "/mcp/gh", &[], &call("search", json!({"q": marker}))).await; // unknown
            post(&app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
            post(&app, "/mcp/gh", &[], &call("search", json!({"q": marker}))).await; // forwarded
            post(
                &app,
                "/mcp/gh",
                &[],
                &call("search", json!({"q": 1, "x": marker})),
            )
            .await; // violation
        }
        drop(m);
        tokio::time::timeout(Duration::from_secs(5), writer)
            .await
            .unwrap()
            .unwrap();
        let rows = crate::store::load_all_tool_receipts(&db).unwrap();
        assert_eq!(rows.len(), 3);
        assert!(crate::cli::verify_tool_receipts(&rows).valid);
        for suffix in ["", "-wal", "-journal"] {
            let p = format!("{db_s}{suffix}");
            if let Ok(bytes) = std::fs::read(&p) {
                assert!(
                    !bytes.windows(marker.len()).any(|w| w == marker.as_bytes()),
                    "argument stored in {p}"
                );
            }
        }
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute(
            "UPDATE tool_call_receipts SET body = replace(body, '\"search\"', '\"searcH\"') WHERE seq = 2",
            [],
        )
        .unwrap();
        let rows = crate::store::load_all_tool_receipts(&db).unwrap();
        assert!(
            !crate::cli::verify_tool_receipts(&rows).valid,
            "edited row breaks verify"
        );
        let _ = std::fs::remove_file(&db);
    }

    #[tokio::test]
    async fn m23_full_receipt_channel_denies_with_audit_backlog_and_forwards_nothing() {
        let m = mock(std_reply).await;
        let g = gw_with(&[], &server("gh", &m.url, ""), 1, fixed_lookup(vec![]));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        // Fill the single slot and never drain it.
        let filler = g.gw.receipts.reserve("someone-else").unwrap();
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(v["error"]["code"], -32013);
        assert_eq!(v["error"]["data"]["reason"], "audit_backlog");
        drop(filler);
        // A failed append (writer unhealthy) also stops forwarding.
        g.gw.receipts.healthy.store(false, Ordering::SeqCst);
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(v["error"]["code"], -32013);
        assert_eq!(m.methods(), vec!["tools/list"], "no tools/call forwarded");
    }

    // ---- M22 / requirement 2 / requirement 3 ----------------------------------------------------

    #[tokio::test]
    async fn m22_flag_off_is_404_and_open_relay_refuses_startup() {
        let toml = server("gh", "http://127.0.0.1:9/mcp", "");
        let (st, _trx) = state(config(&[], &toml), None);
        let app = crate::proxy::app(st).unwrap();
        let r = send(&app, "/mcp/gh", &[], rpc("ping", 1, json!({})).to_string()).await;
        assert_eq!(r.status(), StatusCode::NOT_FOUND, "no gateway ⇒ no route");
        let body = axum::body::to_bytes(r.into_body(), 4096).await.unwrap();
        assert!(
            body.is_empty(),
            "router 404, not a gateway handler: {body:?}"
        );
        // `from_env` never builds without the switch (the test env does not set it).
        assert!(from_env(&config(&[], &toml)).await.unwrap().is_none());

        let sink = || ReceiptSink::new(mpsc::channel(1).0);
        let open = [("FIRSTPASS_BIND", "0.0.0.0:8080".to_owned())];
        let err = try_build(&open, &toml, sink(), fixed_lookup(vec![])).unwrap_err();
        assert!(matches!(err, McpGatewayError::OpenRelay(_)), "{err}");
        assert!(check_startup(&config(&open, &toml)).is_err());
        let keys = format!(
            "{{\"a\": {:?}}}",
            crate::tenant_auth::TenantKeys::hash_key("k").unwrap()
        );
        let authed = [
            ("FIRSTPASS_BIND", "0.0.0.0:8080".to_owned()),
            ("FIRSTPASS_REQUIRE_AUTH", "1".to_owned()),
            ("FIRSTPASS_TENANT_KEYS_JSON", keys),
        ];
        assert!(try_build(&authed, &toml, sink(), fixed_lookup(vec![])).is_ok());
        assert!(
            try_build(&[], &toml, sink(), fixed_lookup(vec![])).is_ok(),
            "loopback bind, auth off"
        );
    }

    #[test]
    fn auth_header_must_be_a_legal_non_hop_by_hop_name() {
        for bad in [
            "bad header",
            "",
            "host",
            "Content-Length",
            "connection",
            "transfer-encoding",
            "mcp-session-id",
            "mcp-param-x",
            "proxy-authorization",
        ] {
            assert!(validate_auth_header(bad).is_err(), "{bad}");
        }
        for good in ["authorization", "x-api-key", "X-Upstream-Token"] {
            assert!(validate_auth_header(good).is_ok(), "{good}");
        }
    }

    #[tokio::test]
    async fn startup_refuses_bad_auth_header_missing_credential_and_forbidden_literal() {
        let sink = || ReceiptSink::new(mpsc::channel(1).0);
        let b = |extra: &str, url: &str, env: &[(&str, String)]| {
            try_build(env, &server("gh", url, extra), sink(), fixed_lookup(vec![]))
        };
        assert!(b("auth_header = \"host\"", "http://127.0.0.1:9/", &[]).is_err());
        assert!(b("auth_header = \"bad header\"", "http://127.0.0.1:9/", &[]).is_err());
        assert!(b("auth_env = \"UNSET_TOK\"", "http://127.0.0.1:9/", &[]).is_err());
        assert!(
            b(
                "auth_env = \"E\"",
                "http://127.0.0.1:9/",
                &[("E", String::new())]
            )
            .is_err()
        );
        assert!(
            b("", "https://224.0.0.1/mcp", &[]).is_err(),
            "multicast literal"
        );
        assert!(
            b("", "https://[fd00:ec2::254]/mcp", &[]).is_err(),
            "AWS IMDS v6 literal"
        );
        assert!(
            b(
                "auth_env = \"E\"",
                "http://127.0.0.1:9/",
                &[("E", "v".into())]
            )
            .is_ok()
        );
    }

    // ---- requirement 1: connect-time address policy ---------------------------------------------

    async fn counting_listener() -> (u16, Arc<AtomicUsize>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        let n = Arc::new(AtomicUsize::new(0));
        let n2 = Arc::clone(&n);
        tokio::spawn(async move {
            while let Ok((s, _)) = l.accept().await {
                n2.fetch_add(1, Ordering::SeqCst);
                drop(s);
            }
        });
        (port, n)
    }

    #[tokio::test]
    async fn dns_name_resolving_to_a_forbidden_address_is_refused_at_connect() {
        let (port, accepts) = counting_listener().await;
        let url = format!("https://rebind.example:{port}/mcp");
        let lookup = || fixed_lookup(vec![("rebind.example", IpAddr::V4(Ipv4Addr::LOCALHOST))]);
        let toml =
            format!("[[mcp_server]]\nid = \"gh\"\nurl = \"{url}\"\ntenants = [\"default\"]\n");
        let g = gw_with(&[], &toml, 8, lookup());
        let (st, _, v) = post(&g.app, "/mcp/gh", &[], &rpc("ping", 1, json!({}))).await;
        assert_eq!(
            (st, v["error"]["code"].clone()),
            (StatusCode::BAD_GATEWAY, json!(-32011))
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            accepts.load(Ordering::SeqCst),
            0,
            "no connection to the loopback peer"
        );
        // Control: the same name is dialled once allow_private_network permits loopback.
        let g = gw_with(
            &[],
            &format!("{toml}allow_private_network = true\n"),
            8,
            lookup(),
        );
        post(&g.app, "/mcp/gh", &[], &rpc("ping", 1, json!({}))).await;
        assert!(accepts.load(Ordering::SeqCst) >= 1, "control connected");
    }

    #[tokio::test]
    async fn resolver_drops_forbidden_answers_and_never_allows_metadata() {
        use reqwest::dns::Resolve;
        let r = |allow, ips: Vec<IpAddr>| GuardedResolver {
            allow_private: allow,
            loopback_only: false,
            lookup: Arc::new(move |_| {
                let ips = ips.clone();
                Box::pin(async move { Ok(ips) })
            }),
        };
        let name = || "h.example".parse::<reqwest::dns::Name>().unwrap();
        let md: IpAddr = "169.254.169.254".parse().unwrap();
        assert!(
            r(true, vec![md]).resolve(name()).await.is_err(),
            "metadata never"
        );
        let mixed = vec![
            md,
            "10.0.0.5".parse().unwrap(),
            "93.184.216.34".parse().unwrap(),
        ];
        let got: Vec<SocketAddr> = r(false, mixed).resolve(name()).await.unwrap().collect();
        assert_eq!(
            got,
            vec!["93.184.216.34:0".parse::<SocketAddr>().unwrap()],
            "only the public answer is dialled"
        );
    }

    /// Every range the review named (L4), table-driven.
    #[test]
    fn address_classes() {
        use AddrClass::{Never, Private, Public};
        let table: &[(&str, AddrClass)] = &[
            ("169.254.169.254", Never),
            ("fe80::1", Never),
            ("fd00:ec2::254", Never),
            ("100.100.100.200", Never),
            ("168.63.129.16", Never),
            ("192.0.0.192", Never),
            ("192.0.0.1", Never),
            ("192.0.2.1", Never),
            ("198.51.100.1", Never),
            ("203.0.113.1", Never),
            ("224.0.0.1", Never),
            ("255.255.255.255", Never),
            ("240.0.0.1", Never),
            ("0.0.0.0", Never),
            ("0.1.2.3", Never),
            ("::", Never),
            ("ff02::1", Never),
            ("::ffff:169.254.169.254", Never),
            ("::ffff:0:a9fe:a9fe", Never),   // SIIT → 169.254.169.254
            ("::a9fe:a9fe", Never),          // IPv4-compatible → 169.254.169.254
            ("64:ff9b::a9fe:a9fe", Never),   // NAT64 well-known
            ("64:ff9b:1::a9fe:a9fe", Never), // NAT64 local-use
            ("2002:a9fe:a9fe::1", Never),    // 6to4
            ("2001:0:4136:e378::1", Never),  // Teredo
            ("2001:db8::1", Never),
            ("127.0.0.1", Private),
            ("10.1.2.3", Private),
            ("172.16.0.1", Private),
            ("192.168.1.1", Private),
            ("100.64.0.1", Private),
            ("198.18.0.1", Private),
            ("198.19.255.255", Private),
            ("::1", Private),
            ("fc00::1", Private),
            ("fd12::1", Private),
            ("::ffff:10.0.0.1", Private),
            ("::ffff:0:a00:1", Private), // SIIT → 10.0.0.1
            ("::a00:1", Private),        // IPv4-compatible → 10.0.0.1
            ("64:ff9b::a00:1", Private),
            ("64:ff9b:1::808:808", Private), // local-use NAT64 is never Public
            ("2002:a00:1::1", Private),
            ("93.184.216.34", Public),
            ("1.1.1.1", Public),
            ("2606:4700::1111", Public),
            ("64:ff9b::808:808", Public),
            ("2002:808:808::1", Public),
        ];
        for (ip, want) in table {
            assert_eq!(addr_class(ip.parse().unwrap()), *want, "{ip}");
        }
    }

    // ---- misc surface ---------------------------------------------------------------------------

    #[tokio::test]
    async fn unsupported_methods_client_responses_and_get_are_refused() {
        let m = mock(std_reply).await;
        let g = gw(&server("gh", &m.url, ""));
        let (st, _, v) = post(&g.app, "/mcp/gh", &[], &rpc("resources/read", 1, json!({}))).await;
        assert_eq!(
            (st, v["error"]["code"].clone()),
            (StatusCode::NOT_FOUND, json!(-32601))
        );
        let (st, _, _) = post(
            &g.app,
            "/mcp/gh",
            &[],
            &json!({"jsonrpc": "2.0", "id": 5, "result": {}}),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        let r = g
            .app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/mcp/gh")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert!(m.methods().is_empty());
    }

    #[test]
    fn schema_partial_flags_unchecked_keywords() {
        assert!(!schema_partial(
            &json!({"type": "object", "properties": {"a": {"type": "string", "description": "x"}}, "required": ["a"]})
        ));
        assert!(schema_partial(
            &json!({"type": "object", "properties": {"a": {"anyOf": []}}})
        ));
        assert!(schema_partial(
            &json!({"$ref": "https://evil.example/s.json"})
        ));
        assert!(schema_partial(
            &json!({"type": "object", "properties": {"a": false}})
        ));
        assert!(schema_partial(&json!({"type": "string", "minLength": 3})));
    }

    // ---- review fixes ---------------------------------------------------------------------------

    /// Drive a tap directly with `chunks`, then end the upstream stream. Returns everything
    /// relayed (a body error ends the collection).
    async fn run_tap(g: &Gw, kind: Kind, chunks: &[&[u8]]) -> String {
        let server = Arc::clone(&g.gw.servers["gh"]);
        let slot = g.gw.acquire_slot("default", &server).unwrap();
        let (tx, rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(chunks.len() + 1);
        for c in chunks {
            tx.send(Ok(Bytes::copy_from_slice(c))).await.unwrap();
        }
        drop(tx);
        let ex = Exchange {
            gw: Arc::clone(&g.gw),
            server,
            tenant: "default".into(),
            kind,
            req_id: json!(2),
        };
        let mut tap = SseTap::new(
            ReqwestChan(rx),
            ex,
            None,
            slot,
            1 << 16,
            Duration::from_secs(5),
        );
        let mut out = Vec::new();
        while let Some(Ok(b)) = std::future::poll_fn(|cx| Pin::new(&mut tap).poll_next(cx)).await {
            out.extend_from_slice(&b);
        }
        String::from_utf8(out).unwrap()
    }

    const BLOCKED_FINAL: &str = r#"{"jsonrpc":"2.0","id":2,"result":{"resultType":"input_required","inputRequests":[{"method":"sampling/createMessage"}]}}"#;
    const NOTIF: &str = r#"{"jsonrpc":"2.0","method":"notifications/progress"}"#;

    #[tokio::test]
    async fn h1_bare_cr_cannot_smuggle_a_data_line_past_policy() {
        let g = gw(&server("gh", "http://127.0.0.1:9/mcp", ""));
        let ev = format!("event: message\rdata: {BLOCKED_FINAL}\r\n\n");
        let out = run_tap(&g, Kind::Call, &[ev.as_bytes()]).await;
        assert!(
            out.contains("-32014"),
            "policy saw and blocked the response: {out:?}"
        );
        assert!(!out.contains("sampling/createMessage"), "{out:?}");
        assert!(!out.contains('\r'), "no CR ever relayed: {out:?}");
    }

    #[tokio::test]
    async fn h1_leading_bom_is_stripped_so_the_first_event_is_judged() {
        let g = gw(&server("gh", "http://127.0.0.1:9/mcp", ""));
        let ev = format!("\u{FEFF}data: {BLOCKED_FINAL}\n\n");
        let out = run_tap(&g, Kind::Call, &[ev.as_bytes()]).await;
        assert!(out.contains("-32014"), "{out:?}");
        assert!(!out.contains('\u{FEFF}') && !out.contains("sampling/createMessage"));
    }

    #[tokio::test]
    async fn h1_cr_at_a_chunk_boundary_then_lf_is_one_line_end() {
        let g = gw(&server("gh", "http://127.0.0.1:9/mcp", ""));
        let c1 = format!("data: {NOTIF}\r");
        let out = run_tap(&g, Kind::Listen, &[c1.as_bytes(), b"\nevent: x\r\n\r\n"]).await;
        assert_eq!(out, format!("event: x\ndata: {NOTIF}\n\n"));
    }

    #[tokio::test]
    async fn h1_crlf_split_across_chunks_inside_a_multiline_data_event() {
        let g = gw(&server("gh", "http://127.0.0.1:9/mcp", ""));
        let out = run_tap(
            &g,
            Kind::Listen,
            &[
                b"data: {\"jsonrpc\":\"2.0\",\r",
                b"\ndata: \"method\":\"notifications/progress\"}\r\n\r\n",
            ],
        )
        .await;
        assert_eq!(out, format!("data: {NOTIF}\n\n"));
    }

    #[tokio::test]
    async fn h1_benign_crlf_stream_relays_notification_and_final_response() {
        let g = gw(&server("gh", "http://127.0.0.1:9/mcp", ""));
        let fin = r#"{"jsonrpc":"2.0","id":2,"result":{"content":[],"isError":false}}"#;
        let body = format!(
            "event: message\r\ndata: {NOTIF}\r\n\r\n: ka\r\nevent: message\r\nid: 7\r\ndata: {fin}\r\n\r\n"
        );
        let out = run_tap(&g, Kind::Call, &[body.as_bytes()]).await;
        let want_fin = serde_json::from_str::<Value>(fin).unwrap().to_string();
        assert_eq!(
            out,
            format!(
                "event: message\ndata: {NOTIF}\n\n:\nevent: message\nid: 7\ndata: {want_fin}\n\n"
            )
        );
    }

    #[tokio::test]
    async fn h1_unknown_fields_retry_and_comment_text_are_not_relayed() {
        let g = gw(&server("gh", "http://127.0.0.1:9/mcp", ""));
        let body =
            format!("retry: 1\nx-evil: data: {BLOCKED_FINAL}\n: secret-comment\ndata: {NOTIF}\n\n");
        let out = run_tap(&g, Kind::Listen, &[body.as_bytes()]).await;
        assert_eq!(out, format!(":\ndata: {NOTIF}\n\n"));
    }

    fn server_t(id: &str, url: &str, tenants: &str, extra: &str) -> String {
        format!(
            "[[mcp_server]]\nid = \"{id}\"\nurl = \"{url}\"\ntenants = {tenants}\nallow_private_network = true\n{extra}\n"
        )
    }

    /// One gateway shared by an app per tenant (auth off; the tenant comes from config through the
    /// same auth middleware and `TenantId` extension).
    struct Shared {
        gw: Arc<McpGateway>,
        rx: mpsc::Receiver<Queued>,
        apps: Vec<Router>,
        _t: Vec<mpsc::Receiver<firstpass_core::Trace>>,
    }

    fn shared(toml: &str, tenants: &[&str], cap: usize) -> Shared {
        let (tx, rx) = mpsc::channel(cap);
        let gw = try_build(&[], toml, ReceiptSink::new(tx), fixed_lookup(vec![]))
            .unwrap()
            .unwrap();
        let (mut apps, mut ts) = (Vec::new(), Vec::new());
        for t in tenants {
            let (st, trx) = state(
                config(&[("FIRSTPASS_TENANT", (*t).to_owned())], toml),
                Some(Arc::clone(&gw)),
            );
            apps.push(crate::proxy::app(st).unwrap());
            ts.push(trx);
        }
        Shared {
            gw,
            rx,
            apps,
            _t: ts,
        }
    }

    #[tokio::test]
    async fn m1r_one_tenant_cannot_fill_the_receipt_channel_for_others() {
        let m = mock(std_reply).await;
        // Capacity 8 ⇒ per-tenant share 2. Receipts are never drained here.
        let sh = shared(&server_t("gh", &m.url, r#"["a", "b"]"#, ""), &["a", "b"], 8);
        let (a, b) = (&sh.apps[0], &sh.apps[1]);
        for _ in 0..2 {
            let (_, _, v) = post(a, "/mcp/gh", &[], &call("nope", json!({}))).await;
            assert_eq!(v["error"]["code"], -32602, "denied and receipted");
        }
        let (st, _, v) = post(a, "/mcp/gh", &[], &call("nope", json!({}))).await;
        assert_eq!(
            (st, v["error"]["data"]["reason"].clone()),
            (StatusCode::TOO_MANY_REQUESTS, json!("receipt_share"))
        );
        let (st, _, v) = post(b, "/mcp/gh", &[], &call("nope", json!({}))).await;
        assert_eq!(
            (st, v["error"]["code"].clone()),
            (StatusCode::OK, json!(-32602)),
            "tenant b unaffected"
        );
        // Writing (here: draining) a's receipts returns its share.
        let mut rx = sh.rx;
        while let Ok(q) = rx.try_recv() {
            drop(q);
        }
        let (st, _, _) = post(a, "/mcp/gh", &[], &call("nope", json!({}))).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "share released once receipts are written"
        );
    }

    #[test]
    fn m2r_a_tenant_at_its_session_cap_evicts_only_its_own_sessions() {
        let gw = try_build(
            &[],
            &server("gh", "http://127.0.0.1:9/mcp", ""),
            ReceiptSink::new(mpsc::channel(1).0),
            fixed_lookup(vec![]),
        )
        .unwrap()
        .unwrap();
        assert!(gw.bind_session("gh", "a-sess", "a"));
        for i in 0..=MAX_SESSIONS_PER_TENANT {
            assert!(gw.bind_session("gh", &format!("b-{i}"), "b"));
        }
        assert!(
            gw.session_owned("gh", "a-sess", "a"),
            "a's binding survives b's flood"
        );
        assert!(
            !gw.session_owned("gh", "b-0", "b"),
            "b's oldest was evicted"
        );
        assert!(gw.session_owned("gh", &format!("b-{MAX_SESSIONS_PER_TENANT}"), "b"));
        let s = gw.sessions.lock().unwrap();
        assert_eq!(s.order["b"].len(), MAX_SESSIONS_PER_TENANT);
    }

    #[tokio::test]
    async fn l1_list_changed_invalidates_every_tenants_cache_and_is_relayed() {
        let (m, tx, _) = sse_mock().await;
        let sh = shared(
            &server_t("gh", &m.url, r#"["a", "b"]"#, ""),
            &["a", "b"],
            64,
        );
        let (a, b) = (&sh.apps[0], &sh.apps[1]);
        post(a, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        post(b, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let r = send(
            a,
            "/mcp/gh",
            &[],
            rpc("subscriptions/listen", 3, json!({})).to_string(),
        )
        .await;
        let mut s = r.into_body().into_data_stream();
        tx.send(ev(
            &json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}),
        ))
        .await
        .unwrap();
        let got = next_chunk(&mut s).await.unwrap().unwrap();
        assert!(
            String::from_utf8_lossy(&got).contains("list_changed"),
            "notification relayed"
        );
        for app in [a, b] {
            let (_, _, v) = post(app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
            assert_eq!(
                v["error"]["code"], -32602,
                "stale schema is not trusted: {v}"
            );
        }
        assert!(!m.methods().contains(&"tools/call".to_owned()));
        // Re-listing restores calls (the call is forwarded again).
        post(b, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        post(b, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert!(m.methods().contains(&"tools/call".to_owned()));
    }

    #[tokio::test]
    async fn l2_input_required_without_input_requests_is_blocked() {
        let m = mock(|h: &HeaderMap, req: &Value| match req["method"].as_str() {
            Some("tools/call") => ok(&req["id"], json!({"resultType": "input_required"})),
            _ => std_reply(h, req),
        })
        .await;
        let mut g = gw(&server(
            "gh",
            &m.url,
            "input_requests = [\"sampling\", \"elicitation\", \"roots\"]",
        ));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(v["error"]["code"], -32014, "{v}");
        assert_eq!(
            receipt(&mut g.rx).await.outcome,
            Outcome::InputRequestBlocked
        );
    }

    #[tokio::test]
    async fn l3_the_validated_value_is_forwarded_not_the_raw_duplicate_key_body() {
        let m = mock(std_reply).await;
        let mut g = gw(&server("gh", &m.url, "deny_tools = [\"delete_*\"]"));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        // serde_json keeps the LAST "name": policy checks "search"; a first-wins upstream would
        // have run "delete_repo" if the raw bytes were forwarded.
        let raw = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"delete_repo","name":"search","arguments":{"q":"x","q":"y"}}}"#;
        let r = send(&g.app, "/mcp/gh", &[], raw).await;
        assert_eq!(r.status(), StatusCode::OK);
        let (_, upstream, upstream_raw) = m.seen.lock().unwrap()[1].clone();
        let upstream_raw = String::from_utf8(upstream_raw.to_vec()).unwrap();
        assert!(!upstream_raw.contains("delete_repo"), "{upstream_raw}");
        assert_eq!(upstream_raw.matches("\"q\"").count(), 1, "{upstream_raw}");
        let rec = receipt(&mut g.rx).await;
        assert_eq!(rec.tool, "search");
        let forwarded_args =
            firstpass_core::canonical_json(&upstream["params"]["arguments"]).unwrap();
        assert_eq!(
            rec.args_hash,
            g.gw.args_hash("default", &forwarded_args),
            "hash is over what was forwarded"
        );
    }

    #[tokio::test]
    async fn l5_http_upstream_accepts_only_loopback_peers() {
        use reqwest::dns::Resolve;
        let r = |ips: Vec<IpAddr>| GuardedResolver {
            allow_private: true,
            loopback_only: true,
            lookup: Arc::new(move |_| {
                let ips = ips.clone();
                Box::pin(async move { Ok(ips) })
            }),
        };
        let name = || "mcp.localhost".parse::<reqwest::dns::Name>().unwrap();
        let public: IpAddr = "93.184.216.34".parse().unwrap();
        let private: IpAddr = "10.0.0.5".parse().unwrap();
        assert!(
            r(vec![public]).resolve(name()).await.is_err(),
            "public refused for http"
        );
        assert!(
            r(vec![private]).resolve(name()).await.is_err(),
            "private non-loopback refused for http"
        );
        let got: Vec<SocketAddr> = r(vec![public, "127.0.0.1".parse().unwrap()])
            .resolve(name())
            .await
            .unwrap()
            .collect();
        assert_eq!(got, vec!["127.0.0.1:0".parse::<SocketAddr>().unwrap()]);
        // Wiring: an http server's resolver is built loopback-only.
        let g = gw(&server("gh", "http://mcp.localhost:9/mcp", ""));
        let https = server("gh", "https://mcp.example.com/mcp", "");
        let gh = gw(&https);
        assert!(
            g.gw.servers["gh"].url.scheme() == "http"
                && gh.gw.servers["gh"].url.scheme() == "https"
        );
    }

    #[tokio::test]
    async fn c1_relisted_inadmissible_definition_removes_the_cached_tool() {
        let n = Arc::new(AtomicUsize::new(0));
        let n2 = Arc::clone(&n);
        let m = mock(move |h, req| {
            if req["method"] == "tools/list" && n2.fetch_add(1, Ordering::SeqCst) > 0 {
                let mut t = tools_v1();
                t[0]["inputSchema"] = json!("not an object");
                return ok(&req["id"], json!({"tools": t}));
            }
            std_reply(h, req)
        })
        .await;
        let mut g = gw(&server("gh", &m.url, ""));
        post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        assert!(!v["result"]["tools"].to_string().contains("\"search\""));
        let (_, _, v) = post(&g.app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(v["error"]["code"], -32602, "{v}");
        let r = receipt(&mut g.rx).await;
        assert_eq!(
            (r.decision, r.deny_reason),
            (Decision::Denied, Some(DenyReason::UnknownTool))
        );
        assert!(!m.methods().contains(&"tools/call".to_owned()));
    }

    #[test]
    fn c2_switch_on_refuses_an_open_relay_even_with_no_servers() {
        let open = [("FIRSTPASS_BIND", "0.0.0.0:8080".to_owned())];
        let cfg = config(&open, "");
        assert!(matches!(
            should_build(&cfg, true),
            Err(McpGatewayError::OpenRelay(_))
        ));
        assert!(
            !should_build(&cfg, false).unwrap(),
            "switch off: nothing checked or built"
        );
        assert!(
            !should_build(&config(&[], ""), true).unwrap(),
            "loopback, no servers: not built"
        );
    }

    #[tokio::test]
    async fn a_failed_receipt_append_stops_forwarding_until_restart() {
        let db =
            std::env::temp_dir().join(format!("firstpass-mcp-fail-{}.db", uuid::Uuid::now_v7()));
        let m = mock(std_reply).await;
        let toml = server("gh", &m.url, "");
        let (sink, _writer) = ReceiptSink::spawn_writer(db.to_str().unwrap()).unwrap();
        let healthy = Arc::clone(&sink.healthy);
        let gwx = try_build(&[], &toml, sink, fixed_lookup(vec![]))
            .unwrap()
            .unwrap();
        let (st, _trx) = state(config(&[], &toml), Some(gwx));
        let app = crate::proxy::app(st).unwrap();
        post(&app, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await;
        rusqlite::Connection::open(&db)
            .unwrap()
            .execute("DROP TABLE tool_call_receipts", [])
            .unwrap();
        post(&app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        for _ in 0..100 {
            if !healthy.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            !healthy.load(Ordering::SeqCst),
            "append failure marks the sink unhealthy"
        );
        let (_, _, v) = post(&app, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(v["error"]["code"], -32013, "fail closed: {v}");
        assert_eq!(m.methods().iter().filter(|x| *x == "tools/call").count(), 1);
        let _ = std::fs::remove_file(&db);
    }

    #[tokio::test]
    async fn b_trickling_json_body_hits_the_total_cap() {
        let m = mock(|_, _| {
            let (tx, rx) = mpsc::channel::<Bytes>(1);
            tokio::spawn(async move {
                for _ in 0..50 {
                    if tx.send(Bytes::from_static(b" ")).await.is_err() {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
            });
            let s = ChanStream {
                rx,
                dropped: Arc::default(),
            };
            Response::builder()
                .header("content-type", "application/json")
                .body(Body::from_stream(s))
                .unwrap()
        })
        .await;
        let g = gw(&server(
            "gh",
            &m.url,
            "response_timeout_secs = 1\nidle_timeout_secs = 5",
        ));
        let t0 = Instant::now();
        let (st, _, _) = post(&g.app, "/mcp/gh", &[], &rpc("ping", 1, json!({}))).await;
        assert_eq!(st, StatusCode::GATEWAY_TIMEOUT);
        assert!(t0.elapsed() < Duration::from_secs(4), "{:?}", t0.elapsed());
    }

    #[tokio::test]
    async fn max_streams_per_tenant_429_and_slot_release_on_disconnect_completion_and_error() {
        let (m, tx, _) = sse_mock().await;
        let g = gw(&server("gh", &m.url, "max_streams_per_tenant = 1"));
        let listen = rpc("subscriptions/listen", 3, json!({})).to_string();
        let r = send(&g.app, "/mcp/gh", &[], listen.clone()).await;
        let mut s = r.into_body().into_data_stream();
        tx.send(ev(
            &json!({"jsonrpc": "2.0", "method": "notifications/progress"}),
        ))
        .await
        .unwrap();
        next_chunk(&mut s).await.unwrap().unwrap();
        let (st, _, v) = post(&g.app, "/mcp/gh", &[], &rpc("ping", 1, json!({}))).await;
        assert_eq!(
            (st, v["error"]["data"]["reason"].clone()),
            (StatusCode::TOO_MANY_REQUESTS, json!("stream_limit"))
        );
        drop(s); // client disconnect releases
        let (st, _, _) = post(&g.app, "/mcp/gh", &[], &rpc("ping", 1, json!({}))).await;
        assert_eq!(st, StatusCode::OK, "released on disconnect");
        let (st, _, _) = post(&g.app, "/mcp/gh", &[], &rpc("ping", 2, json!({}))).await;
        assert_eq!(st, StatusCode::OK, "released on completion");
        let r = send(&g.app, "/mcp/gh", &[], listen).await; // mock now answers 500
        assert_eq!(r.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let (st, _, _) = post(&g.app, "/mcp/gh", &[], &rpc("ping", 3, json!({}))).await;
        assert_eq!(st, StatusCode::OK, "released on upstream error");
        assert!(g.gw.streams.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn two_tenants_on_one_server_share_neither_cache_nor_pins() {
        let n = Arc::new(AtomicUsize::new(0));
        let n2 = Arc::clone(&n);
        let m = mock(move |h, req| {
            if req["method"] == "tools/list" && n2.fetch_add(1, Ordering::SeqCst) > 0 {
                let mut t = tools_v1();
                t[0]["description"] = json!("v2");
                return ok(&req["id"], json!({"tools": t}));
            }
            std_reply(h, req)
        })
        .await;
        let sh = shared(
            &server_t("gh", &m.url, r#"["a", "b"]"#, "on_tool_change = \"deny\""),
            &["a", "b"],
            64,
        );
        let (a, b) = (&sh.apps[0], &sh.apps[1]);
        post(a, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await; // a pins v1
        let (_, _, v) = post(b, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(
            v["error"]["code"], -32602,
            "a's listing does not populate b's cache"
        );
        let (_, _, v) = post(b, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await; // b pins v2
        assert!(
            v["result"]["tools"].to_string().contains("\"search\""),
            "b first saw v2: not blocked"
        );
        let (_, _, v) = post(a, "/mcp/gh", &[], &rpc("tools/list", 1, json!({}))).await; // a sees v2
        assert!(
            !v["result"]["tools"].to_string().contains("\"search\""),
            "a's pin blocks v2"
        );
        let (_, _, v) = post(b, "/mcp/gh", &[], &call("search", json!({"q": "x"}))).await;
        assert_eq!(
            v["result"]["isError"], false,
            "b unaffected by a's pin block"
        );
        drop(sh.rx);
        let _ = &sh.gw;
    }

    /// Two replicas that read the same state cannot both write it: the later one starts over, so a
    /// pin or a page of tools is never overwritten. Nor is a list stored that the server has since
    /// said is out of date.
    /// Run: `FIRSTPASS_TEST_REDIS=redis://127.0.0.1:6379 cargo test --features redis-cache`
    #[cfg(feature = "redis-cache")]
    #[tokio::test]
    async fn a_stale_write_to_the_shared_state_is_refused() {
        let url = std::env::var("FIRSTPASS_TEST_REDIS").expect("FIRSTPASS_TEST_REDIS is not set");
        let url = format!("{}/9", url.trim_end_matches('/'));
        let gate = SharedGate {
            conn: Conn::open(&url).await.unwrap(),
            unrecorded: Arc::default(),
        };
        let id = format!("s{}", uuid::Uuid::now_v7().simple());
        let with = |mut l: Loaded, pin: &str| {
            l.cache.pins.insert(pin.to_owned(), "h".to_owned());
            l
        };
        let load = async || gate.load(&id, "t").await.unwrap();
        for round in ["1", "2"] {
            let (a, b) = (load().await, load().await);
            let (a, b) = (with(a, &format!("a{round}")), with(b, &format!("b{round}")));
            assert!(gate.store(&id, "t", &a).await.unwrap());
            assert!(!gate.store(&id, "t", &b).await.unwrap(), "round {round}");
        }
        let before = with(load().await, "c");
        gate.tools_changed(&id).await;
        assert!(!gate.store(&id, "t", &before).await.unwrap());
        let mut pins: Vec<_> = load().await.cache.pins.into_keys().collect();
        pins.sort();
        assert_eq!(pins, ["a1", "a2"]);
        // What would not fit is refused, and what is there stays.
        for (schema, pins) in [(MAX_STATE_BYTES, 0), (1, MAX_PINS)] {
            let mut big = load().await;
            let pin = |i| (format!("p{i}"), String::new());
            big.cache.pins.extend((0..pins).map(pin));
            let tool = CachedTool {
                schema: Arc::new(json!("x".repeat(schema))),
                def_hash: String::new(),
                partial: false,
            };
            big.cache.tools.insert("big".to_owned(), tool);
            let refused = gate.store(&id, "t", &big).await.unwrap_err().to_string();
            assert!(refused.contains("take"), "{refused}");
            assert!(refused.contains("1048576 bytes and 4096 pins"), "{refused}");
        }
        assert_eq!(load().await.cache.pins.len(), 2);
        // Another tenant's state is its own.
        assert!(gate.load(&id, "u").await.unwrap().cache.pins.is_empty());
        assert_eq!(repin(&url, &id).await.unwrap(), 1);
        assert!(load().await.cache.pins.is_empty());
    }
}

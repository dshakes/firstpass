//! The state several replicas share through Redis (ADR 0025): virtual keys, their spend, rate and
//! in-flight counts. The MCP gateway keeps its own scripts and uses [`Conn`] from here.
//!
//! Redis decides; nothing here answers from a cache. A key is looked up in Redis on every request,
//! and a request's worst case is reserved there, by one script, before any upstream call. If Redis
//! does not answer within [`CALL_TIMEOUT`], the request is refused.
//!
//! Redis is not trusted to keep what it was told. Every script compares who the server is (`run_id`,
//! which a restart changes, and `master_replid`, which a promotion changes) with who it was when the
//! state was last confirmed. After a restart, failover or flush they differ, and virtual keys are refused until **every** replica has written back what it knows: its own spend
//! (kept in memory, and in its receipts), its open reservations, and its copy of the keys and
//! revocations (kept in its SQLite store).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use jiff::Timestamp;
use tokio::sync::Notify;

use crate::vk::{
    CreatedKey, Defs, KeyRecord, NewKey, Revoked, StoredKey, Verification, VkError, VkStore,
};

/// How long a request waits for Redis before it is refused.
pub const CALL_TIMEOUT: Duration = Duration::from_secs(1);

/// How often a replica reports to Redis and copies key changes into its own store.
pub const SYNC_EVERY: Duration = Duration::from_secs(1);

/// How often a replica dials its address again, to see whether it leads to another server now.
// ponytail: one connection every few seconds for each replica. A Sentinel client would be told
// instead of asking; use one if a failover has to be followed sooner than this.
pub const FOLLOW_EVERY: Duration = Duration::from_secs(3);

/// A replica silent for this long no longer holds in-flight slots. What it had reserved stays
/// charged.
const SILENT_MS: u64 = 15_000;
/// How long a replica that joined after this process is still counted once it no longer counts
/// as reporting (`Local::later`): up to [`SILENT_MS`] more than this after its last report. Long enough for a new replica that hangs or is cut off during a rollout;
/// and the longest that keys are refused for one that is gone without having said so.
const KEPT: Duration = Duration::from_secs(120);

/// Finished requests reported to Redis in one call.
const BATCH: usize = 200;

/// Why the shared store could not answer. Every one of them is a refusal.
#[derive(Debug, thiserror::Error)]
pub enum SharedError {
    /// It cannot be used at all: reported at startup and by the CLI.
    #[error("{0}")]
    Connect(String),
    /// No answer in time, or a broken connection. Whether the call took effect is not known.
    #[error("redis did not answer: {0}")]
    Unreachable(String),
    /// Redis restarted, failed over or was flushed, and not every replica has reported yet.
    #[error("redis lost its state and is waiting for every replica to restore it")]
    Restoring,
    /// Another process has taken this replica's place.
    #[error(
        "another process registered as this replica in the same redis database: two processes have \
         one FIRSTPASS_REPLICA_ID, or two deployments share one database"
    )]
    Fenced,
    /// A server's tools need more room than one entry may take.
    #[error("{0}")]
    TooLarge(String),
    /// A stored value cannot be read.
    #[error("unreadable value in redis: {0}")]
    Corrupt(&'static str),
}

// ---- connection --------------------------------------------------------------------------------

#[cfg(feature = "redis-cache")]
type Inner = Arc<link::Link>;
#[cfg(not(feature = "redis-cache"))]
type Inner = std::convert::Infallible;

/// A connection that is replaced when it fails. Without the `redis-cache` feature it cannot be
/// opened.
#[derive(Clone)]
pub struct Conn(Inner);

impl std::fmt::Debug for Conn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Conn")
    }
}

#[cfg(not(feature = "redis-cache"))]
impl Conn {
    /// Without the feature there is nothing to connect with.
    ///
    /// # Errors
    /// Always [`SharedError::Connect`].
    pub async fn open(_url: &str) -> Result<Self, SharedError> {
        Err(SharedError::Connect(NO_FEATURE.to_owned()))
    }

    /// Run one script. Every script here returns an array of strings.
    pub(crate) async fn eval(&self, _: &str, _: &[&str]) -> Result<Vec<String>, SharedError> {
        match self.0 {}
    }

    pub(crate) async fn follow(&self) -> bool {
        false
    }
}

#[cfg(feature = "redis-cache")]
impl Conn {
    /// Connect, and refuse a Redis that may delete spend to free memory. `rediss://` is TLS,
    /// checked against the system's CA certificates (`SSL_CERT_FILE` names others).
    ///
    /// # Errors
    /// [`SharedError::Connect`], naming the server but never its credentials.
    pub async fn open(url: &str) -> Result<Self, SharedError> {
        let safe = crate::verified_cache::redact_redis_url(url);
        let bad =
            |what: String| SharedError::Connect(format!("FIRSTPASS_REDIS_URL {safe}: {what}"));
        let link = Arc::new(link::Link::new(url).map_err(bad)?);
        tokio::time::timeout(5 * CALL_TIMEOUT, link.live())
            .await
            .map_err(|_| bad("no answer".to_owned()))?
            .map_err(bad)?;
        if link.in_clear() {
            tracing::warn!(
                redis = %safe,
                "the shared store is not on this machine and its connection is not encrypted: anyone \
                 on the network path can take over virtual keys. Use rediss://"
            );
        }
        Ok(Self(link))
    }

    /// Run one script. Every script here returns an array of strings.
    // ponytail: EVAL sends the source each time (about 2 KB); EVALSHA if that ever shows up.
    pub(crate) async fn eval(
        &self,
        script: &str,
        args: &[&str],
    ) -> Result<Vec<String>, SharedError> {
        self.0.eval(script, args).await
    }

    /// Dial the address again. When another primary answers there than the one this connection
    /// leads to, leave this one: a failover moved the address, and a server that was left behind
    /// may go on answering for as long as it likes. `true` when it was left.
    pub(crate) async fn follow(&self) -> bool {
        self.0.follow().await
    }
}

/// The connection itself. redis's `ConnectionManager` keeps one that times out or whose server was
/// demoted, so a server that is gone without a word would be asked for as long as the kernel takes
/// to notice.
#[cfg(feature = "redis-cache")]
mod link {
    use super::{Arc, CALL_TIMEOUT, Mutex, PoisonError, SharedError, check_info};
    use redis::aio::MultiplexedConnection;
    use redis::{ConnectionAddr, ErrorKind, IntoConnectionInfo, RedisConnectionInfo};
    use tokio::io::{AsyncRead, AsyncWrite};
    use tokio_rustls::{TlsConnector, rustls};

    #[derive(Clone)]
    pub(super) struct Live {
        conn: MultiplexedConnection,
        task: tokio::task::AbortHandle,
    }

    pub(super) struct Link {
        host: String,
        port: u16,
        login: RedisConnectionInfo,
        tls: Option<TlsConnector>,
        live: Mutex<Option<Live>>,
        /// Held while connecting, so that everyone waits for one attempt.
        dial: tokio::sync::Mutex<()>,
    }

    impl Drop for Link {
        fn drop(&mut self) {
            if let Some(live) = self.slot().take() {
                live.task.abort();
            }
        }
    }

    impl Link {
        pub(super) fn new(url: &str) -> Result<Self, String> {
            let (tls, plain) = match url.strip_prefix("rediss://") {
                Some(_) if url.ends_with("#insecure") => {
                    return Err("#insecure is not supported: name your CA in SSL_CERT_FILE".into());
                }
                Some(rest) => (Some(connector()?), format!("redis://{rest}")),
                None => (None, url.to_owned()),
            };
            let info = plain.into_connection_info().map_err(|e| e.to_string())?;
            let ConnectionAddr::Tcp(host, port) = info.addr else {
                return Err("must start with rediss:// or redis://".to_owned());
            };
            Ok(Self {
                host,
                port,
                login: info.redis,
                tls,
                live: Mutex::default(),
                dial: tokio::sync::Mutex::default(),
            })
        }

        /// Whether the password and the state cross a network unencrypted.
        pub(super) fn in_clear(&self) -> bool {
            let ip = self.host.parse::<std::net::IpAddr>();
            self.tls.is_none() && self.host != "localhost" && !ip.is_ok_and(|ip| ip.is_loopback())
        }

        fn slot(&self) -> std::sync::MutexGuard<'_, Option<Live>> {
            self.live.lock().unwrap_or_else(PoisonError::into_inner)
        }

        /// The connection, or a new one if the last one failed.
        pub(super) async fn live(&self) -> Result<Live, String> {
            if let Some(live) = self.slot().clone() {
                return Ok(live);
            }
            let _dial = self.dial.lock().await;
            if let Some(live) = self.slot().clone() {
                return Ok(live);
            }
            let mut live = self.connect().await?;
            // On every connection: the server behind the address may be another one by now.
            let info = "return {redis.call('INFO','server')..redis.call('INFO','memory')}";
            let info = query(&mut live, info, &[]).await.map_err(|e| e.to_string());
            let checked = info.and_then(|i| check_info(i.first().map_or("", String::as_str)));
            if let Err(e) = checked {
                live.task.abort();
                return Err(e);
            }
            *self.slot() = Some(live.clone());
            Ok(live)
        }

        async fn connect(&self) -> Result<Live, String> {
            let tcp = tokio::net::TcpStream::connect((self.host.as_str(), self.port)).await;
            let tcp = tcp.map_err(|e| e.to_string())?;
            tcp.set_nodelay(true).map_err(|e| e.to_string())?;
            let Some(tls) = &self.tls else {
                return self.start(tcp).await;
            };
            let name = rustls::pki_types::ServerName::try_from(self.host.clone());
            let name = name.map_err(|e| e.to_string())?;
            let stream = tls.connect(name, tcp).await;
            self.start(stream.map_err(|e| format!("TLS: {e}"))?).await
        }

        async fn start<S>(&self, stream: S) -> Result<Live, String>
        where
            S: Unpin + AsyncRead + AsyncWrite + Send + 'static,
        {
            let started = MultiplexedConnection::new(&self.login, stream).await;
            let (conn, driver) = started.map_err(|e| e.to_string())?;
            let task = tokio::spawn(driver).abort_handle();
            Ok(Live { conn, task })
        }

        /// Stop using `failed`. What is still queued on it is not sent.
        fn discard(&self, failed: &Live) {
            failed.task.abort();
            let mut slot = self.slot();
            if slot
                .as_ref()
                .is_some_and(|l| l.task.id() == failed.task.id())
            {
                *slot = None;
            }
        }

        pub(super) async fn follow(&self) -> bool {
            let Some(mut old) = self.slot().clone() else {
                return false;
            };
            // Who answers, and whether it takes writes: a copy behind the address is not followed.
            let who = "local r=redis.call('INFO','replication') \
                return {string.match(redis.call('INFO','server'),'run_id:(%w+)') or '', \
                string.find(r,'role:master',1,true) and '1' or '0'}";
            let ask = async {
                let mut new = self.connect().await.ok()?;
                let there = query(&mut new, who, &[]).await;
                new.task.abort();
                Some((there.ok()?, query(&mut old, who, &[]).await.ok()?))
            };
            let Ok(Some((there, here))) = tokio::time::timeout(CALL_TIMEOUT, ask).await else {
                return false;
            };
            let moved = there.first() != here.first()
                && there.first().is_some_and(|id| !id.is_empty())
                && there.get(1).map(String::as_str) == Some("1");
            if moved {
                self.discard(&old);
            }
            moved
        }

        pub(super) async fn eval(
            &self,
            script: &str,
            args: &[&str],
        ) -> Result<Vec<String>, SharedError> {
            let mut used = None;
            let run = async {
                let live = self.live().await.map_err(SharedError::Unreachable)?;
                Ok(query(used.insert(live), script, args).await)
            };
            let (error, broken) = match tokio::time::timeout(CALL_TIMEOUT, run).await {
                Ok(Ok(Ok(out))) => return Ok(out),
                Ok(Err(e)) => return Err(e),
                Err(_) => ("timed out".to_owned(), true),
                // An answer about this one script says nothing against the connection. READONLY (a
                // demoted server), LOADING and I/O errors do.
                Ok(Ok(Err(e))) => {
                    let about_script = [ErrorKind::ResponseError, ErrorKind::TypeError];
                    (e.to_string(), !about_script.contains(&e.kind()))
                }
            };
            if let (true, Some(live)) = (broken, &used) {
                self.discard(live);
            }
            Err(SharedError::Unreachable(error))
        }
    }

    async fn query(
        live: &mut Live,
        script: &str,
        args: &[&str],
    ) -> Result<Vec<String>, redis::RedisError> {
        let mut cmd = redis::cmd("EVAL");
        cmd.arg(script).arg(0).arg(args);
        cmd.query_async(&mut live.conn).await
    }

    fn connector() -> Result<TlsConnector, String> {
        let mut roots = rustls::RootCertStore::empty();
        roots.add_parsable_certificates(rustls_native_certs::load_native_certs().certs);
        if roots.is_empty() {
            return Err("no CA certificates found: name a file in SSL_CERT_FILE".to_owned());
        }
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let config = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| e.to_string())?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok(TlsConnector::from(Arc::new(config)))
    }
}

/// Said when Redis is configured in a build that cannot use it.
pub(crate) const NO_FEATURE: &str = "FIRSTPASS_REDIS_URL is set, but this binary was built without \
     the redis-cache feature. Use the container image, or build with --features redis-cache";

/// What `INFO` must say: a `run_id` to detect restarts by, and no policy that evicts any key.
#[cfg_attr(not(feature = "redis-cache"), allow(dead_code))]
fn check_info(info: &str) -> Result<(), String> {
    let field = |name: &str| {
        info.lines()
            .find_map(|l| l.trim().strip_prefix(name)?.strip_prefix(':'))
    };
    if field("run_id").is_none_or(str::is_empty) {
        return Err("INFO reports no run_id, so a restart could not be detected".to_owned());
    }
    let policy = field("maxmemory_policy").unwrap_or_default();
    if field("maxmemory") != Some("0") && policy.starts_with("allkeys") {
        return Err(format!(
            "maxmemory-policy is {policy}, which lets redis delete spend and keys to free memory. \
             Set it to noeviction"
        ));
    }
    Ok(())
}

// ---- money -------------------------------------------------------------------------------------

/// The most one amount or counter can be, about $9 million: Lua counts in doubles, which are exact up
/// to here. A request that could cost this much is refused, and a higher cap means this one.
const MAX_NANO: i64 = (1 << 53) - 1;

/// Whole nano-dollars, rounded up: what is reserved or charged is never less than the amount, and an
/// amount that is no number is the most there is. The tolerance keeps `0.1` from becoming one more
/// than 100,000,000.
fn nano_up(usd: f64) -> i64 {
    if !usd.is_finite() {
        return MAX_NANO;
    }
    (usd * 1e9 - 1e-3).ceil().clamp(0.0, MAX_NANO as f64) as i64
}

/// A cap in whole nano-dollars, rounded down. One that is no number allows nothing.
fn nano_down(usd: f64) -> i64 {
    let nano = (crate::byok::billable(usd) * 1e9 + 1e-3).floor();
    nano.min(MAX_NANO as f64) as i64
}

// ---- scripts -----------------------------------------------------------------------------------
//
// fp:vk:keys      hash  key id -> the key's settings and the SHA-256 of its secret (JSON)
// fp:vk:revoked   hash  key id -> when it was revoked. Only ever added to.
// fp:vk:teams     hash  team -> daily cap in USD
// fp:vk:use:<day> hash  "k:<key>" and "t:<team>" -> nano-USD spent and reserved by all replicas,
//                       "<replica>|k:<key>" ... -> the part of it one replica wrote;
//                       "c:<key>" -> what the key's last finished request cost, on any replica
// fp:vk:open:<r>  hash  reservation id -> "<day>|<nano>|<key>|<team>", replica r's open ones.
//                       With a "-" in front, its in-flight slot was given back while r was silent.
// fp:vk:inflight  hash  key id -> open reservations of all replicas
// fp:vk:rate      hash  key id -> when its next request is due (microseconds)
// fp:vk:run       the server (run_id and master_replid) every replica has confirmed the state under
// fp:vk:ready, fp:vk:owner, fp:vk:beat   hashes by replica: server confirmed, "<server>|<process>",
//                       last report. A process is named by when it joined, so names have an order.
//                       An owner from another server is out of date and claims nothing.
// fp:vk:gen       the highest generation any caller has brought here. A replica remembers the highest it
//                 has committed to.
// fp:vk:round     "<server>|<generation>": the round of write-backs that is open or confirmed here. A
//                 generation is made by one replica for one write-back, so no two servers have the
//                 same round. fp:vk:ready names the round each replica has written back in.
// fp:vk:ver       changes when keys, revocations or teams do

/// Shared by every script below. The clock is Redis's, so replicas cannot disagree about the day. A
/// server that was demoted refuses, also what only reads: its state is on the way to being old. So
/// does one that was told to evict: from then on nothing in it can be relied on.
///
/// `SEEN` is set in front of it ([`call_as`]): the generation the caller has committed to. A server
/// that holds an earlier one was left behind: another took its place, the caller wrote its state
/// back there, and this one was never demoted. Its state is unconfirmed from then on, and nobody's
/// earlier write-back counts, until every replica has written back in a new round here.
const PRELUDE: &str = r"
local repl,mem=redis.call('INFO','replication'),redis.call('INFO','memory')
if not string.find(repl,'role:master',1,true) then
  return redis.error_reply('READONLY this redis is a replica')
end
if string.find(mem,'maxmemory_policy:allkeys',1,true) and not string.find(mem,'maxmemory:0\r',1,true) then
  return redis.error_reply('EVICTS maxmemory-policy lets this redis delete spend and keys. Set it to noeviction')
end
local U,OPEN,MAX='fp:vk:use:','fp:vk:open:',9007199254740991
local run=string.match(redis.call('INFO','server'),'run_id:(%w+)')
if run then run=run..(string.match(repl,'master_replid:(%w+)') or '') end
local t=redis.call('TIME')
local ms=t[1]*1000+math.floor(t[2]/1000)
local day=math.floor(t[1]/86400)
local function s(n) return string.format('%.0f',n) end
local gen=tonumber(redis.call('GET','fp:vk:gen') or '0')
if not gen or gen~=gen or gen<0 or gen>MAX or gen~=math.floor(gen) then gen=0 end
if gen<SEEN then
  gen=SEEN
  redis.call('SET','fp:vk:gen',s(gen))
  redis.call('DEL','fp:vk:run','fp:vk:ready','fp:vk:owner','fp:vk:round')
end
-- The round, if it was opened on this server as it is now.
local tok=redis.call('GET','fp:vk:round')
if not (run and tok and string.sub(tok,1,#run+1)==run..'|') then tok=nil end
local function ready() return run and redis.call('GET','fp:vk:run')==run end
local function wrote(o) return tok~=nil and redis.call('HGET','fp:vk:ready',o)==tok end
local function who(o,i)
  local w=redis.call('HGET','fp:vk:owner',o)
  if not w or string.sub(w,1,#run+1)~=run..'|' then return 'restoring' end
  if w~=run..'|'..i then return 'fenced' end
end
-- A number of replicas someone wrote here: none if it is no such number.
local function count(v)
  local n=tonumber(v)
  if not n or n~=n or n<1 then return 0 end
  return math.min(math.floor(n),1024)
end
local function amount(v)
  local n=tonumber(v)
  if not n or n<0 or n>MAX or n~=math.floor(n) then error('amount out of range') end
  return n
end
-- Never below 0, nor above MAX: a counter that got there stays there for the day. The total moves by
-- what the replica's part moved, so it stays the sum of the parts.
local function bump(h,f,n)
  local was=tonumber(redis.call('HGET',h,f) or '0')
  if was>=MAX then return 0 end
  local now=math.max(0,math.min(MAX,was+n))
  if now~=was then redis.call('HSET',h,f,s(now)) end
  return now-was
end
local function add(d,o,p,n) bump(U..s(d),p,bump(U..s(d),o..'|'..p,n)) end
local function charge(d,o,key,team,n) add(d,o,'k:'..key,n) add(d,o,'t:'..team,n) end
local function slot(key,n)
  if redis.call('HINCRBY','fp:vk:inflight',key,n)<=0 then redis.call('HDEL','fp:vk:inflight',key) end
end
local function parse(v)
  local free=string.sub(v,1,1)=='-'
  local d,n,k,te=string.match(v,'^-?(%d+)|(%d+)|([^|]+)|(.*)$')
  return tonumber(d),tonumber(n),k,te,free
end
local function clear(o)
  for _,v in ipairs(redis.call('HVALS',OPEN..o)) do
    local _,_,k,_,free=parse(v)
    if not free then slot(k,-1) end
  end
  redis.call('DEL',OPEN..o)
end
local function all(name)
  local out,h={},redis.call('HGETALL',name)
  for i=1,#h,2 do out[h[i]]=h[i+1] end
  return out
end
";

/// `id` -> state, clock, record, revoked at, team cap.
const LOOKUP: &str = r"
if not ready() then return {'restoring',s(ms)} end
local rec=redis.call('HGET','fp:vk:keys',ARGV[1])
if not rec then return {'ok',s(ms),'','',''} end
return {'ok',s(ms),rec,redis.call('HGET','fp:vk:revoked',ARGV[1]) or '',
  redis.call('HGET','fp:vk:teams',cjson.decode(rec).tenant) or ''}
";

/// `id rps` -> may it. The same rule as the in-process limiter: `rps` a second, burst `rps`.
const RATE: &str = r"
local now=t[1]*1000000+t[2]
local step=1000000/tonumber(ARGV[2])
local due=tonumber(redis.call('HGET','fp:vk:rate',ARGV[1]) or '0')
due=math.max(math.min(due,now+1000000),now)
if due-now>1000000-step+0.5 then return {'no'} end
redis.call('HSET','fp:vk:rate',ARGV[1],s(due+step))
return {'ok'}
";

/// `replica process deadline-ms reservation nano key team key-cap team-cap max-inflight`.
///
/// A request that gave up waiting must not be reserved later, so one that arrives after its
/// deadline does nothing, nor does one that a write-back has already counted. Revocation is read
/// again: nothing is reserved after a revoke returned. So is the team's cap: one lowered since the
/// key was looked up binds this request, and a team that is gone allows nothing. If the key's last request cost more than
/// `nano`, that is reserved instead; the amount held is the last value of the answer.
const RESERVE: &str = r"
if not ready() then return {'restoring',s(ms),s(day)} end
local o,id,n,key,team=ARGV[1],ARGV[4],amount(ARGV[5]),ARGV[6],ARGV[7]
local w=who(o,ARGV[2])
if w then return {w,s(ms),s(day)} end
if ms>tonumber(ARGV[3]) or redis.call('HEXISTS',OPEN..o,id)==1 then return {'late',s(ms),s(day)} end
if redis.call('HEXISTS','fp:vk:revoked',key)==1 then return {'revoked',s(ms),s(day)} end
if tonumber(redis.call('HGET','fp:vk:inflight',key) or '0')>=tonumber(ARGV[10]) then
  return {'full',s(ms),s(day)}
end
n=math.max(n,tonumber(redis.call('HGET',U..s(day),'c:'..key) or '0'))
local tc,team_cap=tonumber(redis.call('HGET','fp:vk:teams',team) or ''),0
if tc and tc>0 then team_cap=math.min(amount(ARGV[9]),math.floor(tc*1e9+1e-3)) end
for p,cap in pairs({['k:'..key]=amount(ARGV[8]),['t:'..team]=team_cap}) do
  local used=tonumber(redis.call('HGET',U..s(day),p) or '0')
  if used>=cap or used+n>cap then return {'full',s(ms),s(day)} end
end
charge(day,o,key,team,n)
redis.call('HSET',OPEN..o,id,s(day)..'|'..s(n)..'|'..key..'|'..team)
slot(key,1)
return {'ok',s(ms),s(day),s(n)}
";

/// `replica process` then `reservation cost` pairs. A reservation that is not open is skipped, so
/// a repeat changes nothing.
const SETTLE: &str = r"
local o=ARGV[1]
if not wrote(o) then return {'restoring',s(ms),s(day)} end
local w=who(o,ARGV[2])
if w then return {w,s(ms),s(day)} end
for i=4,#ARGV,2 do amount(ARGV[i]) end
for i=3,#ARGV,2 do
  local v=redis.call('HGET',OPEN..o,ARGV[i])
  if v then
    local d,n,key,team,free=parse(v)
    local cost=amount(ARGV[i+1])
    redis.call('HDEL',OPEN..o,ARGV[i])
    if not free then slot(key,-1) end
    if cost>0 then redis.call('HSET',U..s(day),'c:'..key,s(cost)) end
    if d==day then cost=cost-n end
    charge(day,o,key,team,cost)
  end
end
return {'ok',s(ms),s(day)}
";

/// `replica process silent-ms version-copied replicas`: report, and take back the slots of silent
/// replicas. Answers with the replicas that have not confirmed the state.
///
/// Only slots are taken back. The reservations stay open, so that a replica that was cut off and not
/// killed can still settle them at what they cost. It takes its slots again when it reports. After an
/// outage of Redis everyone looks silent, so a replica that was itself silent judges nobody.
const BEAT: &str = r"
local o,silent=ARGV[1],tonumber(ARGV[3])
local w=who(o,ARGV[2])
if w then return {w,s(ms),s(day)} end
if not wrote(o) then return {'restoring',s(ms),s(day)} end
local function age(v) return ms-tonumber(string.match(v,'^(%d+)|')) end
local last=redis.call('HGET','fp:vk:beat',o)
redis.call('HSET','fp:vk:beat',o,s(ms)..'|'..ARGV[4])
if not last then
  for id,v in pairs(all(OPEN..o)) do
    local _,_,k,_,free=parse(v)
    if free then slot(k,1) redis.call('HSET',OPEN..o,id,string.sub(v,2)) end
  end
elseif age(last)<=silent then
  for r,v in pairs(all('fp:vk:beat')) do
    if r~=o and age(v)>silent then
      for id,e in pairs(all(OPEN..r)) do
        local _,_,k,_,free=parse(e)
        if not free then slot(k,-1) redis.call('HSET',OPEN..r,id,'-'..e) end
      end
      redis.call('HDEL','fp:vk:beat',r)
    end
  end
end
for i=2,4 do redis.call('DEL',U..s(day-i)) end
-- How many replicas this one counts now, and how many it was told. `most`: the largest number that
-- one in this round counts, which is how many confirm the state. `told`: the largest that one which
-- still reports here was told. `seen`: each of those as `replica=process=number`, and `bye`: the
-- processes that said they were stopping, as `replica=process`. The caller keeps the number of a
-- process that joined after it for longer (`Local::later`).
redis.call('HSET','fp:vk:ready','of:'..o,s(count(ARGV[5])),'own:'..o,s(count(ARGV[6])))
local most,told,seen,bye=0,0,{},{}
for f,v in pairs(all('fp:vk:ready')) do
  local w=string.match(f,'^of:(%d+)$')
  if w and wrote(w) then most=math.max(most,count(v)) end
  w=string.match(f,'^own:(%d+)$')
  local b=w and wrote(w) and redis.call('HGET','fp:vk:beat',w)
  if b and age(b)<=silent then
    told=math.max(told,count(v))
    local p=redis.call('HGET','fp:vk:owner',w)
    if p then seen[#seen+1]=w..'='..string.sub(p,#run+2)..'='..s(count(v)) end
  end
end
for r,p in pairs(all('fp:vk:bye')) do bye[#bye+1]=r..'='..p end
local missing={}
if not ready() then
  for i=0,most-1 do
    if not wrote(s(i)) then missing[#missing+1]=s(i) end
  end
  -- A replica that counted more when it wrote back counts fewer now: that can complete the round.
  if most>0 and #missing==0 then
    redis.call('SET','fp:vk:run',run)
    redis.call('INCR','fp:vk:ver')
  end
end
return {'ok',s(ms),s(day),redis.call('GET','fp:vk:ver') or '0',ready() and '1' or '0',
  table.concat(missing,', '),s(told),table.concat(seen,';'),table.concat(bye,';')}
";

/// `replica process`: this process is stopping. The others then stop counting a larger number they
/// keep because of it ([`Local::later`]). Said by the process that holds the replica's identity.
const BYE: &str = r"
if not who(ARGV[1],ARGV[2]) then redis.call('HSET','fp:vk:bye',ARGV[1],ARGV[2]) end
return {'ok'}
";

/// `replica process replicas boot|live state deadline-ms join|open|fresh`: write back what this
/// replica knows.
///
/// A write-back counts in one round. `join` counts in the round that is open here, if `SEEN` is its
/// generation; `open` starts a round at `SEEN`, if nobody has brought a later generation and no round
/// is open. Otherwise the answer is `behind`, the open round's generation (or none) and the latest
/// generation, and nothing was written. `fresh` is always answered so, with no round: its caller
/// comes back with a later generation, which ends the round that was open. (Letting it join a round
/// in which it sees another replica report was tried and let two servers serve at once: the others
/// have to commit to a later generation than any its lost predecessor wrote back with elsewhere.)
///
/// The state is confirmed when every replica has written back in the round, of as many as the
/// largest number that any of those that wrote in it counts (`replicas`; the number it was told
/// itself is the eighth argument). A replica that counts more and has not written yet is not
/// known here: Redis may have lost everything. So each replica counts what it has heard of.
///
/// `live` replaces what Redis says this replica spent; it knows better. `boot` (a new process) keeps
/// the larger of what Redis says and what the receipts say plus the old process's open reservations,
/// whose cost nobody knows: they stay charged. Keys,
/// revocations and team caps are merged only while the state is unconfirmed: any revocation holds,
/// and the lowest team cap.
///
/// One that arrives after its deadline does nothing: it would undo what was reserved since. Nor does
/// a second `live` one, or a `boot` of a process that a later one has replaced.
const PUBLISH: &str = r"
if ms>tonumber(ARGV[6]) then return {'late',s(ms),s(day)} end
local o,boot=ARGV[1],ARGV[4]=='boot'
local of=amount(ARGV[3])
local own=ARGV[8] and amount(ARGV[8]) or of
if of<1 or of>1024 or own<1 or own>1024 then error('replicas out of range') end
local p=cjson.decode(ARGV[5])
for _,v in pairs(p.used) do amount(v) end
for _,v in pairs(p.last) do amount(v) end
for _,v in pairs(p.open) do local _,n=parse(v) amount(n) end
if who(o,ARGV[2])=='fenced'
  and (not boot or string.sub(redis.call('HGET','fp:vk:owner',o),#run+2)>ARGV[2]) then
  return {'fenced',s(ms),s(day)}
end
-- A process that remembers no generation cannot tell whether this server was left behind: it
-- asks for a round of its own, which every replica has to come and write back in.
if ARGV[7]=='fresh' then return {'behind',s(ms),s(day),'',s(gen)} end
if not boot and wrote(o) then return {'ok',s(ms),s(day)} end
if not tok then
  if ARGV[7]~='open' or SEEN<gen then return {'behind',s(ms),s(day),'',s(gen)} end
  tok=run..'|'..s(gen)
  redis.call('SET','fp:vk:round',tok)
  redis.call('DEL','fp:vk:run','fp:vk:ready')
elseif string.sub(tok,#run+2)~=s(SEEN) then
  return {'behind',s(ms),s(day),string.sub(tok,#run+2),s(gen)}
end
redis.call('HSET','fp:vk:owner',o,run..'|'..ARGV[2])
local lost={}
for _,v in ipairs(redis.call('HVALS',OPEN..o)) do
  local d,n,k,te=parse(v)
  if d==day then
    lost['k:'..k]=(lost['k:'..k] or 0)+n
    lost['t:'..te]=(lost['t:'..te] or 0)+n
  end
end
clear(o)
local was,pre={},o..'|'
for f,v in pairs(all(U..s(day))) do
  if string.sub(f,1,#pre)==pre then was[string.sub(f,#pre+1)]=tonumber(v) end
end
if tonumber(p.day)==day then
  if boot then for f in pairs(lost) do p.used[f]=p.used[f] or '0' end end
  for f,v in pairs(p.used) do
    local new,old=tonumber(v),was[f] or 0
    if boot then new=math.max(old,math.min(MAX,new+(lost[f] or 0))) end
    add(day,o,f,new-old)
    was[f]=new
  end
  for k,v in pairs(p.last) do
    if tonumber(v)>tonumber(redis.call('HGET',U..s(day),'c:'..k) or '0') then
      redis.call('HSET',U..s(day),'c:'..k,v)
    end
  end
end
for id,v in pairs(p.open) do
  redis.call('HSET',OPEN..o,id,v)
  local _,_,k=parse(v)
  slot(k,1)
end
if not ready() then
  for id,v in pairs(p.keys) do redis.call('HSETNX','fp:vk:keys',id,v) end
  for id,v in pairs(p.revoked) do redis.call('HSETNX','fp:vk:revoked',id,v) end
  for te,v in pairs(p.teams) do
    local now=redis.call('HGET','fp:vk:teams',te)
    if not now or tonumber(v)<tonumber(now) then redis.call('HSET','fp:vk:teams',te,v) end
  end
end
redis.call('HSET','fp:vk:ready',o,tok,'of:'..o,s(of),'own:'..o,s(own))
local everyone,most=true,0
for f,v in pairs(all('fp:vk:ready')) do
  local w=string.match(f,'^of:(%d+)$')
  if w and wrote(w) then most=math.max(most,count(v)) end
end
for i=0,most-1 do
  if not wrote(s(i)) then everyone=false end
end
if everyone then redis.call('SET','fp:vk:run',run) end
redis.call('INCR','fp:vk:ver')
redis.call('HSET','fp:vk:beat',o,s(ms)..'|0')
local out={'ok',s(ms),s(day)}
for f,v in pairs(was) do out[#out+1]=f out[#out+1]=s(v) end
return out
";

/// Every key, revocation, team and today's total per key, for the copies and for `key list`.
const READ_ALL: &str = r"
local used={}
for f,v in pairs(all(U..s(day))) do if string.sub(f,1,2)=='k:' then used[string.sub(f,3)]=v end end
return {'ok',s(ms),s(day),redis.call('GET','fp:vk:ver') or '0',ready() and '1' or '0',
  cjson.encode({keys=all('fp:vk:keys'),revoked=all('fp:vk:revoked'),teams=all('fp:vk:teams'),used=used})}
";

/// `replica...`: take replicas that are gone out of the round, so that they are not waited for and
/// the number they counted no longer holds the round open. What they had spent today is not
/// restored. All or none: refused, naming it, if one of them reports, since that one is running.
/// The heartbeat stays: it is how the others free the slots of calls it had open.
const FORGET: &str = r"
for _,o in ipairs(ARGV) do
  local b=redis.call('HGET','fp:vk:beat',o)
  local at=b and tonumber(string.match(b,'^(%d+)|'))
  if at and ms-at<=SILENT then return {'reports',o} end
end
for _,o in ipairs(ARGV) do
  redis.call('HDEL','fp:vk:ready',o,'of:'..o,'own:'..o)
  redis.call('HDEL','fp:vk:owner',o)
end
return {'ok'}
";

const SET_TEAM: &str = r"
redis.call('HSET','fp:vk:teams',ARGV[1],ARGV[2])
return {'ok',tostring(redis.call('INCR','fp:vk:ver'))}
";

const CREATE: &str = r"
if redis.call('HEXISTS','fp:vk:teams',ARGV[1])==0 then return {'noteam'} end
if redis.call('HSETNX','fp:vk:keys',ARGV[2],ARGV[3])==0 then return {'exists'} end
return {'ok',tostring(redis.call('INCR','fp:vk:ver'))}
";

const REVOKE: &str = r"
if redis.call('HEXISTS','fp:vk:keys',ARGV[1])==0 then return {ready() and 'none' or 'restoring'} end
if redis.call('HSETNX','fp:vk:revoked',ARGV[1],ARGV[2])==0 then
  return {'already',redis.call('GET','fp:vk:ver') or '0'}
end
return {'now',tostring(redis.call('INCR','fp:vk:ver'))}
";

/// Settings from a store that ran alone. What Redis already has stays.
const IMPORT: &str = r"
local p,n=cjson.decode(ARGV[1]),0
for id,v in pairs(p.keys) do n=n+redis.call('HSETNX','fp:vk:keys',id,v) end
for id,v in pairs(p.revoked) do redis.call('HSETNX','fp:vk:revoked',id,v) end
for te,v in pairs(p.teams) do redis.call('HSETNX','fp:vk:teams',te,v) end
redis.call('INCR','fp:vk:ver')
return {'ok',s(n)}
";

/// Clock, whether every replica has confirmed the state, and every replica's last report.
const BEATS: &str = r"
local out={s(ms),ready() and '1' or '0'}
for _,v in pairs(all('fp:vk:beat')) do out[#out+1]=v end
return out
";

/// Run a script that starts with [`PRELUDE`]. The first element of its answer is the state.
pub(crate) async fn call(
    conn: &Conn,
    script: &str,
    args: &[&str],
) -> Result<Vec<String>, SharedError> {
    call_as(conn, 0, script, args).await
}

/// [`call`] by a replica whose latest confirmed state of the shared store was generation `seen`.
async fn call_as(
    conn: &Conn,
    seen: u64,
    script: &str,
    args: &[&str],
) -> Result<Vec<String>, SharedError> {
    let script = format!("local SEEN,SILENT={seen},{SILENT_MS}\n{PRELUDE}{script}");
    let out = conn.eval(&script, args).await?;
    match out.first().map(String::as_str) {
        Some("restoring") => Err(SharedError::Restoring),
        Some("fenced") => Err(SharedError::Fenced),
        Some(_) => Ok(out),
        None => Err(SharedError::Corrupt("empty answer")),
    }
}

fn at<T: std::str::FromStr>(out: &[String], i: usize) -> Result<T, SharedError> {
    out.get(i)
        .and_then(|v| v.parse().ok())
        .ok_or(SharedError::Corrupt("answer"))
}

// ---- one replica's side ------------------------------------------------------------------------

/// Replicas a generation can tell apart.
const MOST_REPLICAS: u64 = 1024;

/// The next generation after `above` that only replica `ordinal` makes: no two replicas open a
/// round with the same one. The caller keeps `above` over the server's clock in milliseconds times
/// [`MOST_REPLICAS`] (enough until the year 2248), so one replica does not make a number twice
/// even with its store gone. `None` when the numbers Lua can count have run out.
fn next_generation(ordinal: u64, above: u64) -> Option<u64> {
    let next = (above / MOST_REPLICAS + 1)
        .checked_mul(MOST_REPLICAS)?
        .checked_add(ordinal)?;
    (ordinal < MOST_REPLICAS && next < MAX_NANO as u64).then_some(next)
}

#[derive(Debug)]
struct Open {
    day: i64,
    nano: i64,
    key: String,
    team: String,
    /// Do not release before this: the reservation may still be on its way to Redis.
    not_before: Option<Instant>,
}

/// What this replica has written to Redis, so it can write it again.
#[derive(Debug, Default)]
struct Local {
    day: i64,
    /// `k:<key>` / `t:<team>` -> nano-USD of `day` that finished requests cost. Only ever added to:
    /// what is reserved is in `open`, so no end of a reservation can take away spend.
    spent: HashMap<String, i64>,
    open: HashMap<String, Open>,
    /// Finished requests Redis has not acknowledged: reservation and cost.
    done: Vec<(String, i64)>,
    /// Key -> what its last finished request of `day` cost.
    last_cost: HashMap<String, i64>,
    /// Redis's clock at a local instant.
    clock: Option<(u64, Instant)>,
    /// Why no virtual key can be served, for `/readyz`.
    not_ready: Option<&'static str>,
    /// A larger number of replicas than this one was told, and when one that was told it last
    /// reported.
    heard: Option<(u64, Instant)>,
    /// Replica -> its process and the larger number it was told, for each that joined after this
    /// process. It was started when this one already ran, so its number is the newer one: the
    /// number is being raised, and that replica is new, not one that was scaled away. So it is
    /// kept for [`KEPT`] after that process last reported, not for 30 seconds, unless it says it
    /// is stopping or another process reports as that replica.
    later: HashMap<String, (String, u64, Instant)>,
}

impl Local {
    fn roll(&mut self, day: i64) {
        if day > self.day {
            self.day = day;
            self.spent.clear();
            self.last_cost.clear();
        }
    }

    fn charge(&mut self, day: i64, key: &str, team: &str, nano: i64) {
        self.roll(day);
        if day == self.day {
            for part in [format!("k:{key}"), format!("t:{team}")] {
                let n = self.spent.entry(part).or_default();
                *n = n.saturating_add(nano);
            }
        }
    }

    /// Spent and reserved of `day`, as Redis should have it.
    fn used(&self) -> HashMap<String, i64> {
        let mut used = self.spent.clone();
        for o in self.open.values().filter(|o| o.day == self.day) {
            for part in [format!("k:{}", o.key), format!("t:{}", o.team)] {
                let n = used.entry(part).or_default();
                *n = n.saturating_add(o.nano);
            }
        }
        for n in used.values_mut() {
            *n = (*n).clamp(0, MAX_NANO);
        }
        used
    }

    /// A [`CALL_TIMEOUT`] from now by Redis's clock. That was read before its answer came, so this is
    /// never later.
    fn deadline(&self) -> Result<u64, SharedError> {
        let (ms, seen) = self.clock.ok_or(SharedError::Corrupt("clock"))?;
        let wait = seen.elapsed() + CALL_TIMEOUT;
        Ok(ms.saturating_add(u64::try_from(wait.as_millis()).unwrap_or(0)))
    }

    /// Redis applied (or will never apply) the end of a reservation on `day`.
    fn close(&mut self, id: &str, cost: i64, day: i64) {
        if let Some(o) = self.open.remove(id) {
            self.charge(day, &o.key, &o.team, cost);
            if cost > 0 {
                self.last_cost.insert(o.key, cost);
            }
        }
    }
}

/// Outcome of [`Cluster::reserve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reserved {
    /// The worst case is held against both caps, on every replica.
    Yes,
    /// It does not fit a cap, or the key is at its in-flight bound.
    Full,
    /// The key was revoked after it was looked up.
    Revoked,
}

/// This replica's membership: what `vk.rs` asks instead of the in-process ledger.
#[derive(Debug)]
pub struct Cluster {
    conn: Conn,
    ordinal: String,
    of: u32,
    /// Tells this process from an earlier or a second one with the same ordinal.
    process: String,
    db_path: String,
    local: Mutex<Local>,
    /// The latest generation of the state this replica has seen confirmed, also kept in its store.
    seen: AtomicU64,
    /// How many replicas there are, as far as this one knows: `of`, or the larger number that
    /// another replica was told, for [`SILENT_MS`] after that one last reported. While
    /// `FIRSTPASS_REPLICAS` is being raised, the ones still told the smaller number then wait that
    /// long for the new one after Redis lost its data. While it is being lowered they wait that
    /// long for one that is gone, and no longer.
    ///
    /// A number heard from a replica that joined after this process is kept for longer
    /// ([`Local::later`]): two minutes after it last reported, unless it says it is stopping or
    /// another process reports as that replica.
    // ponytail: in memory. A process that restarts forgets it, and hears it again only from a
    // process that joined after its restart.
    counted: AtomicU64,
    /// What of `seen` the store holds: less after a write that failed, which is tried again.
    saved: AtomicU64,
    wake: Notify,
}

impl Cluster {
    /// Connect, take this replica's place, write back what its store knows, and keep in touch from
    /// then on.
    ///
    /// # Errors
    /// [`SharedError`] when Redis cannot be used, [`VkError`] when the local store cannot be read.
    pub async fn join(
        url: &str,
        ordinal: u32,
        of: u32,
        db_path: &str,
    ) -> Result<Arc<Self>, Box<dyn std::error::Error + Send + Sync>> {
        if u64::from(ordinal) >= MOST_REPLICAS {
            let what =
                format!("replica {ordinal}: at most {MOST_REPLICAS} replicas can share a store");
            return Err(SharedError::Connect(what).into());
        }
        let conn = Conn::open(url).await?;
        // Today is Redis's day, not this machine's.
        let ms: i64 = at(&call(&conn, BEATS, &[]).await?, 0)?;
        let now = Timestamp::from_millisecond(ms)?;
        let path = db_path.to_owned();
        let (seeds, defs, seen) = tokio::task::spawn_blocking(move || {
            let store = VkStore::open(&path)?;
            let spent = crate::vk::spent_today(&store, &path, now)?;
            Ok::<_, VkError>((spent, store.defs()?, store.seen_generation()?))
        })
        .await??;
        let this = Arc::new(Self {
            conn,
            ordinal: ordinal.to_string(),
            of,
            process: format!("{ms:013}-{}", uuid::Uuid::now_v7().simple()),
            db_path: db_path.to_owned(),
            local: Mutex::default(),
            seen: AtomicU64::new(seen),
            counted: AtomicU64::new(of.into()),
            saved: AtomicU64::new(seen),
            wake: Notify::new(),
        });
        {
            let mut l = this.lock();
            for (key, team, usd) in seeds {
                l.charge(crate::shadow::day_of(now), &key, &team, nano_up(usd));
            }
        }
        this.publish(true, defs).await?;
        tokio::spawn(Arc::clone(&this).keep_in_touch());
        tokio::spawn(Arc::clone(&this).follow_the_address());
        Ok(this)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Local> {
        // Nothing panics while holding it; a poisoned one still holds whole values.
        self.local.lock().unwrap_or_else(PoisonError::into_inner)
    }

    async fn call(&self, script: &str, args: &[&str]) -> Result<Vec<String>, SharedError> {
        let seen = self.seen.load(Ordering::Acquire);
        let out = call_as(&self.conn, seen, script, args).await?;
        if let Ok(ms) = at(&out, 1) {
            self.lock().clock = Some((ms, Instant::now()));
        }
        Ok(out)
    }

    /// Check a presented key against Redis: the record, its revocation and expiry, and its team's
    /// cap. Compares one hash on every path, as [`VkStore::verify`] does.
    ///
    /// # Errors
    /// [`SharedError`]: nothing is known about the key, so the caller refuses it.
    pub async fn verify(
        &self,
        presented: &str,
    ) -> Result<Option<(KeyRecord, Option<f64>)>, SharedError> {
        // A malformed credential still makes the call, so its answer takes as long as any other.
        let id = presented
            .split_once('.')
            .map(|(id, _)| id)
            .filter(|id| crate::vk::is_valid_key_id(id))
            .unwrap_or_default();
        let out = self.call(LOOKUP, &[id]).await?;
        let now =
            Timestamp::from_millisecond(at(&out, 1)?).map_err(|_| SharedError::Corrupt("clock"))?;
        let [_, _, record, revoked, cap] = &out[..] else {
            return Err(SharedError::Corrupt("answer"));
        };
        let row = if record.is_empty() {
            None
        } else {
            let mut stored: StoredKey =
                serde_json::from_str(record).map_err(|_| SharedError::Corrupt("key record"))?;
            stored.record.revoked_at = (!revoked.is_empty()).then(|| revoked.clone());
            Some((stored.record, stored.secret_hash))
        };
        Ok(match crate::vk::check(presented, row, now) {
            Verification::Valid(rec) if rec.key_id == id => Some((rec, cap.parse().ok())),
            _ => None,
        })
    }

    /// Whether one more request of `key` fits `rps`, counted over every replica.
    ///
    /// # Errors
    /// [`SharedError`]: the caller refuses.
    pub async fn rate_ok(&self, key: &str, rps: u32) -> Result<bool, SharedError> {
        let out = call(&self.conn, RATE, &[key, &rps.max(1).to_string()]).await?;
        Ok(out[0] == "ok")
    }

    /// Hold `usd` (or what this key's last request cost, if more) against the key's and the
    /// team's caps, in one step for all replicas. Whatever the answer, end it with
    /// [`Cluster::settle`].
    ///
    /// # Errors
    /// [`SharedError`]: not reserved as far as anyone knows, so the caller must not send.
    pub(crate) async fn reserve(
        &self,
        id: &str,
        key: &str,
        team: &str,
        usd: f64,
        (key_cap, team_cap, max_inflight): (f64, f64, u32),
    ) -> Result<Reserved, SharedError> {
        let nano = nano_up(usd);
        let (key_cap, team_cap) = (nano_down(key_cap), nano_down(team_cap));
        // Refused here, and also while Redis is away: what can never fit must not get into what this
        // replica writes back.
        if nano >= MAX_NANO || nano > key_cap.min(team_cap) {
            return Ok(Reserved::Full);
        }
        let deadline = {
            let mut l = self.lock();
            let deadline = l.deadline()?;
            let give_up = Instant::now() + CALL_TIMEOUT + Duration::from_millis(20);
            // Counted before the call: a write-back in between must not miss it.
            let open = Open {
                day: l.day,
                nano,
                key: key.to_owned(),
                team: team.to_owned(),
                not_before: Some(give_up),
            };
            l.open.insert(id.to_owned(), open);
            deadline
        };
        let out = self
            .call(
                RESERVE,
                &[
                    &self.ordinal,
                    &self.process,
                    &deadline.to_string(),
                    id,
                    &nano.to_string(),
                    key,
                    team,
                    &key_cap.to_string(),
                    &team_cap.to_string(),
                    &max_inflight.to_string(),
                ],
            )
            .await;
        let mut l = self.lock();
        // An answer means nothing of this call is still on its way.
        if !matches!(out, Err(SharedError::Unreachable(_)))
            && let Some(o) = l.open.get_mut(id)
        {
            o.not_before = None;
        }
        let out = out?;
        match out[0].as_str() {
            "ok" => {
                let (day, nano) = (at(&out, 2)?, at(&out, 3)?);
                l.roll(day);
                if let Some(o) = l.open.get_mut(id) {
                    (o.day, o.nano) = (day, nano);
                }
                Ok(Reserved::Yes)
            }
            "full" => Ok(Reserved::Full),
            "revoked" => Ok(Reserved::Revoked),
            _ => Err(SharedError::Unreachable(
                "the answer came too late".to_owned(),
            )),
        }
    }

    /// The request holding reservation `id` is over and cost `usd`. Returns at once; Redis is told
    /// in the background, as often as it takes. Does nothing if `id` was never reserved.
    pub(crate) fn settle(&self, id: String, usd: f64) {
        let mut l = self.lock();
        let cost = nano_up(usd);
        let Some(open) = l.open.get_mut(&id) else {
            return;
        };
        // Known now, so a write-back before Redis acknowledges it need not count the worst case.
        open.nano = cost;
        l.done.push((id, cost));
        drop(l);
        self.wake.notify_one();
    }

    /// Wait up to `limit` for Redis to acknowledge every finished request. What is left stays
    /// charged at its reservation.
    pub async fn drain(&self, limit: Duration) {
        let until = Instant::now() + limit;
        while !self.lock().done.is_empty() && Instant::now() < until {
            self.wake.notify_one();
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // Stopping on purpose: nobody has to keep waiting for this process.
        let _ = self.call(BYE, &[&self.ordinal, &self.process]).await;
    }

    /// On its own, so that an address that takes its time holds up no report and no settlement.
    async fn follow_the_address(self: Arc<Self>) {
        loop {
            tokio::time::sleep(FOLLOW_EVERY).await;
            if self.conn.follow().await {
                tracing::warn!(
                    "shared store: the address leads to another redis now; leaving the one this \
                     replica was connected to"
                );
                self.wake.notify_one();
            }
        }
    }

    async fn keep_in_touch(self: Arc<Self>) {
        let mut copied = "0".to_owned();
        // What was last logged as wrong, if something is.
        let mut failing = String::new();
        // Whether this process has seen the state confirmed by every replica.
        let mut confirmed = false;
        // Replicas that keep every key refused because they have not confirmed the state.
        let mut waiting_for = String::new();
        let mut next = tokio::time::Instant::now();
        loop {
            tokio::select! {
                () = self.wake.notified() => {}
                () = tokio::time::sleep_until(next) => {}
            }
            let beat = tokio::time::Instant::now() >= next;
            if beat {
                self.saw(0).await;
            }
            let mut result = self.tell_settled().await;
            let was = waiting_for.clone();
            if beat && result.is_ok() {
                result = self.report(&mut copied, &mut waiting_for).await;
            }
            if matches!(result, Err(SharedError::Restoring)) {
                copied = "0".to_owned();
                // The 15 seconds count from here: while the server was away nobody could report.
                if let Some(heard) = &mut self.lock().heard {
                    heard.1 = Instant::now();
                }
                result = self.restore().await;
                if result.is_ok() {
                    result = self.report(&mut copied, &mut waiting_for).await;
                }
            }
            if result.is_ok() && waiting_for != was {
                if waiting_for.is_empty() {
                    tracing::info!("shared store: every replica has restored its part");
                } else {
                    tracing::error!(
                        replicas = %waiting_for,
                        "shared store: every virtual key is refused until these replicas have \
                         restored their part. If one is gone for good, see \
                         docs/runbooks/shared-redis.md"
                    );
                }
            }
            if beat || result.is_err() {
                next = tokio::time::Instant::now() + SYNC_EVERY;
            }
            confirmed |= result.is_ok() && waiting_for.is_empty();
            self.lock().not_ready = match &result {
                Ok(()) if waiting_for.is_empty() => None,
                // Before that it says ready: a rolling update replaces the replicas one by one and
                // waits for each, so the ones it still waits for would never get to report.
                Ok(()) => confirmed.then_some("the shared store waits for another replica"),
                Err(SharedError::Fenced) => Some("another process took this replica's identity"),
                Err(_) => Some("the shared store does not answer or is not restored"),
            };
            match result {
                Ok(()) => {
                    let serving = if waiting_for.is_empty() { 1.0 } else { 0.0 };
                    metrics::gauge!("firstpass_shared_store_up").set(serving);
                    if !failing.is_empty() {
                        tracing::info!("shared store: in touch again");
                    }
                    failing.clear();
                }
                Err(e) => {
                    metrics::gauge!("firstpass_shared_store_up").set(0.0);
                    let now = e.to_string();
                    if now != failing {
                        tracing::error!(error = %e, "shared store: virtual keys are refused");
                    }
                    failing = now;
                    if matches!(e, SharedError::Fenced) {
                        return;
                    }
                    // Not a busy loop when requests keep finishing while Redis is away.
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }
    }

    /// Why this replica can serve no virtual key, if so. A process whose identity was taken over
    /// goes on answering that until it is stopped: were it to exit, whatever restarts it would have
    /// it take the identity back, and the two would shut each other out in turn.
    pub(crate) fn not_ready(&self) -> Option<&'static str> {
        self.lock().not_ready
    }

    /// Tell Redis about at most [`BATCH`] finished requests. When there may be more it asks to be
    /// called again, so that the report is not held up by requests that keep finishing.
    async fn tell_settled(&self) -> Result<(), SharedError> {
        let batch: Vec<(String, i64)> = {
            let l = self.lock();
            let now = Instant::now();
            let due = |id: &String| {
                let open = l.open.get(id);
                open.is_none_or(|o| o.not_before.is_none_or(|t| t <= now))
            };
            let due = l.done.iter().filter(|(id, _)| due(id));
            due.take(BATCH).cloned().collect()
        };
        if batch.is_empty() {
            return Ok(());
        }
        let costs: Vec<String> = batch.iter().map(|(_, c)| c.to_string()).collect();
        let mut args: Vec<&str> = vec![&self.ordinal, &self.process];
        for ((id, _), cost) in batch.iter().zip(&costs) {
            args.extend([id.as_str(), cost.as_str()]);
        }
        let out = self.call(SETTLE, &args).await?;
        let day = at(&out, 2)?;
        let mut l = self.lock();
        for (id, cost) in &batch {
            l.close(id, *cost, day);
        }
        l.done.retain(|d| !batch.contains(d));
        if batch.len() == BATCH {
            self.wake.notify_one();
        }
        Ok(())
    }

    async fn report(
        &self,
        copied: &mut String,
        waiting_for: &mut String,
    ) -> Result<(), SharedError> {
        let silent = SILENT_MS.to_string();
        let own = self.of.to_string();
        let beat = async |copied: &str| {
            let counted = self.counted.load(Ordering::Acquire).to_string();
            let args = [
                &*self.ordinal,
                &self.process,
                &silent,
                copied,
                &counted,
                &own,
            ];
            self.call(BEAT, &args).await
        };
        let out = beat(copied).await?;
        let told: u64 = out.get(6).and_then(|n| n.parse().ok()).unwrap_or(0);
        let list = |i: usize| out.get(i).map_or("", String::as_str).split(';');
        let counted = {
            let mut l = self.lock();
            for one in list(7) {
                let mut part = one.split('=');
                let (Some(replica), Some(process), Some(n)) =
                    (part.next(), part.next(), part.next())
                else {
                    continue;
                };
                let n: u64 = n.parse().unwrap_or(0);
                if replica == self.ordinal {
                    continue;
                }
                if process > self.process.as_str() && n > u64::from(self.of) {
                    let kept = (process.to_owned(), n.min(MOST_REPLICAS), Instant::now());
                    l.later.insert(replica.to_owned(), kept);
                } else if l.later.get(replica).is_some_and(|(p, ..)| p != process) {
                    // Another process is that replica now, with a number that is not kept.
                    l.later.remove(replica);
                }
            }
            for one in list(8) {
                if let Some((replica, process)) = one.split_once('=')
                    && l.later.get(replica).is_some_and(|(p, ..)| p == process)
                {
                    l.later.remove(replica);
                }
            }
            // A goodbye can be lost (a process killed, Redis away): nobody is waited for for ever.
            l.later.retain(|_, (.., at)| at.elapsed() <= KEPT);
            if told > u64::from(self.of) {
                l.heard = Some((told.min(MOST_REPLICAS), Instant::now()));
            }
            let lasts = Duration::from_millis(SILENT_MS);
            l.heard = l.heard.filter(|(_, at)| at.elapsed() <= lasts);
            let later = l.later.values().map(|(_, n, _)| *n).max().unwrap_or(0);
            l.heard.map_or(self.of.into(), |(n, _)| n).max(later)
        };
        self.counted.store(counted, Ordering::Release);
        *waiting_for = out.get(5).cloned().unwrap_or_default();
        let confirmed = out.get(4).map(String::as_str) == Some("1");
        // A copy taken before every replica has reported could lack a revocation one of them has.
        if !confirmed || out.get(3) == Some(copied) {
            return Ok(());
        }
        // As this replica, so that a server it has left behind is not copied from; and only what
        // is still confirmed, should the server behind the address have changed since the report.
        let all = read_all(&self.conn, self.seen.load(Ordering::Acquire)).await?;
        if !all.confirmed {
            return Ok(());
        }
        let (version, defs) = (all.version, all.defs);
        let path = self.db_path.clone();
        let wrote = tokio::task::spawn_blocking(move || VkStore::open(&path)?.mirror(&defs)).await;
        match wrote {
            Ok(Ok(())) => {
                *copied = version;
                beat(copied).await.map(|_| ())
            }
            Ok(Err(e)) => {
                tracing::error!(error = %e, "could not copy virtual keys into this replica's store");
                Ok(())
            }
            Err(_) => Ok(()),
        }
    }

    /// Commit to `generation`, here and in this replica's store, before writing back in its round:
    /// a server that holds an earlier one is not believed again, by this process or the next.
    ///
    /// A write to the store that failed is tried again on every report (`saw(0)`). Until it
    /// succeeds a new process in this one's place remembers an earlier generation or none; with
    /// none it asks for a round of its own, and believes nothing it finds.
    async fn saw(&self, generation: u64) {
        if generation < MAX_NANO as u64 {
            self.seen.fetch_max(generation, Ordering::AcqRel);
        }
        let seen = self.seen.load(Ordering::Acquire);
        if self.saved.load(Ordering::Acquire) >= seen {
            return;
        }
        let path = self.db_path.clone();
        let save = move || VkStore::open(&path)?.saw_generation(seen);
        if matches!(tokio::task::spawn_blocking(save).await, Ok(Ok(()))) {
            self.saved.fetch_max(seen, Ordering::AcqRel);
        } else {
            tracing::error!(
                "could not note the shared store's generation in this replica's store: after a \
                 restart it may believe a redis that was left behind"
            );
        }
    }

    /// Redis has lost its state, or part of it: write back this replica's.
    async fn restore(&self) -> Result<(), SharedError> {
        tracing::warn!(
            "redis restarted, failed over, was flushed or was left behind: restoring this replica's part. Virtual \
             keys are refused until every replica has done so"
        );
        let path = self.db_path.clone();
        let defs = tokio::task::spawn_blocking(move || VkStore::open(&path)?.defs())
            .await
            .map_err(|_| SharedError::Corrupt("local store"))?
            .map_err(|e| {
                tracing::error!(error = %e, "could not read this replica's copy of the keys");
                SharedError::Corrupt("local store")
            })?;
        self.publish(false, defs).await
    }

    /// Write back in the round that is open on this server, or open one. Either way this replica
    /// has committed to the round's generation before its write-back counts there.
    async fn publish(&self, boot: bool, defs: Defs) -> Result<(), SharedError> {
        let ordinal: u64 = self.ordinal.parse().unwrap_or(u64::MAX);
        // A new process whose store remembers no generation (a lost volume, a first start, or
        // `persistence` off) believes no round it finds: the server may have been left behind.
        let fresh = boot && self.seen.load(Ordering::Acquire) == 0;
        let mut how = if fresh { "fresh" } else { "join" };
        // Another replica may open a later round in between; each of those is one more turn.
        for _ in 0..8 {
            let out = self.write_back(boot, &defs, how).await?;
            match out[0].as_str() {
                "ok" => {
                    if boot {
                        let mut l = self.lock();
                        l.day = at(&out, 2)?;
                        l.spent.clear();
                        for pair in out[3..].chunks_exact(2) {
                            let nano =
                                pair[1].parse().map_err(|_| SharedError::Corrupt("spend"))?;
                            l.spent.insert(pair[0].clone(), nano);
                        }
                    }
                    return Ok(());
                }
                "behind" => {
                    let latest: u64 = at(&out, 4)?;
                    let generation = match out.get(3).and_then(|round| round.parse().ok()) {
                        Some(round) => {
                            how = "join";
                            round
                        }
                        None => {
                            how = "open";
                            // Above the server's clock too: a replica that lost its store
                            // must not make a number it has made before, on another server.
                            let ms: u64 = at(&out, 1)?;
                            let above = latest
                                .max(self.seen.load(Ordering::Acquire))
                                .max(ms.saturating_mul(MOST_REPLICAS));
                            next_generation(ordinal, above)
                                .ok_or(SharedError::Corrupt("generation"))?
                        }
                    };
                    if generation >= MAX_NANO as u64 {
                        return Err(SharedError::Corrupt("generation"));
                    }
                    self.saw(generation).await;
                }
                _ => break,
            }
        }
        Err(SharedError::Unreachable(
            "the answer came too late".to_owned(),
        ))
    }

    async fn write_back(
        &self,
        boot: bool,
        defs: &Defs,
        how: &str,
    ) -> Result<Vec<String>, SharedError> {
        // The clock for the deadline: this may be another server than the last one heard from.
        let ms = at(&call(&self.conn, BEATS, &[]).await?, 0)?;
        self.lock().clock = Some((ms, Instant::now()));
        let state = {
            let l = self.lock();
            let text = |m: &HashMap<String, i64>| -> HashMap<String, String> {
                m.iter().map(|(k, n)| (k.clone(), n.to_string())).collect()
            };
            let (used, last) = (text(&l.used()), text(&l.last_cost));
            let open: HashMap<&str, String> = l
                .open
                .iter()
                .map(|(id, o)| {
                    let v = format!("{}|{}|{}|{}", o.day, o.nano, o.key, o.team);
                    (id.as_str(), v)
                })
                .collect();
            serde_json::json!({ "day": l.day.to_string(), "used": used, "last": last, "open": open,
                "keys": defs.keys, "revoked": defs.revoked, "teams": defs.teams })
            .to_string()
        };
        let mode = if boot { "boot" } else { "live" };
        let (of, own) = (
            self.counted.load(Ordering::Acquire).to_string(),
            self.of.to_string(),
        );
        let deadline = self.lock().deadline()?.to_string();
        let args = [
            &*self.ordinal,
            &self.process,
            &of,
            mode,
            &state,
            &deadline,
            how,
            &own,
        ];
        self.call(PUBLISH, &args).await
    }
}

struct All {
    version: String,
    defs: Defs,
    used: Vec<(String, f64)>,
    confirmed: bool,
}

async fn read_all(conn: &Conn, seen: u64) -> Result<All, SharedError> {
    #[derive(serde::Deserialize)]
    struct Body {
        #[serde(flatten)]
        defs: Defs,
        used: HashMap<String, String>,
    }
    let out = call_as(conn, seen, READ_ALL, &[]).await?;
    let body = out.get(5).ok_or(SharedError::Corrupt("answer"))?;
    let body: Body = serde_json::from_str(body).map_err(|_| SharedError::Corrupt("keys"))?;
    let used = body.used.into_iter();
    Ok(All {
        version: out[3].clone(),
        confirmed: out[4] == "1",
        defs: body.defs,
        used: used
            .map(|(k, n)| (k, n.parse::<f64>().unwrap_or(0.0) / 1e9))
            .collect(),
    })
}

// ---- `firstpass key` ---------------------------------------------------------------------------

/// `firstpass key` against the shared store. Works from any replica or any machine that can reach
/// Redis.
#[derive(Debug)]
pub struct Admin(Conn);

/// How long `key revoke` waits for the replicas to copy the revocation: long enough for every one
/// of them to follow its address to this server first.
const REVOKE_WAIT: Duration = Duration::from_secs(8);

impl Admin {
    /// Connect to the store at `url`.
    ///
    /// # Errors
    /// [`SharedError::Connect`].
    pub async fn open(url: &str) -> Result<Self, SharedError> {
        Conn::open(url).await.map(Self)
    }

    /// Set a team's daily cap.
    ///
    /// # Errors
    /// [`VkError`] for a bad name or cap, or when Redis does not answer.
    pub async fn set_team_budget(&self, team: &str, usd: f64) -> Result<(), VkError> {
        crate::vk::check_team_budget(team, usd)?;
        call(&self.0, SET_TEAM, &[team, &usd.to_string()]).await?;
        Ok(())
    }

    /// Take replicas that are gone for good out of the round that restores the state after Redis
    /// lost it. `Some(ordinal)`: that one has reported in the last 15 seconds, so nothing was
    /// done for any of them.
    ///
    /// # Errors
    /// When Redis does not answer.
    pub async fn forget_replicas(&self, ordinals: &[u32]) -> Result<Option<String>, SharedError> {
        let names: Vec<String> = ordinals.iter().map(u32::to_string).collect();
        let args: Vec<&str> = names.iter().map(String::as_str).collect();
        let out = call(&self.0, FORGET, &args).await?;
        Ok((out[0] != "ok").then(|| out.get(1).cloned().unwrap_or_default()))
    }

    /// Create a key.
    ///
    /// # Errors
    /// As [`VkStore::create`], or when Redis does not answer.
    pub async fn create(&self, new: &NewKey, now: Timestamp) -> Result<CreatedKey, VkError> {
        let (stored, created) = crate::vk::mint(new, now)?;
        let record = serde_json::to_string(&stored).map_err(crate::store::StoreError::from)?;
        let out = call(&self.0, CREATE, &[&new.tenant, &created.key_id, &record]).await?;
        match out[0].as_str() {
            "ok" => Ok(created),
            "noteam" => Err(VkError::NoTeamBudget(new.tenant.clone())),
            _ => Err(SharedError::Corrupt("key id already in use; run it again").into()),
        }
    }

    /// Revoke a key. From the moment this returns no replica admits it. The second value says how
    /// many replicas have copied the revocation, which is what survives Redis losing its data.
    ///
    /// # Errors
    /// [`VkError::InvalidKeyId`], or when Redis does not answer: then assume it still works.
    pub async fn revoke(
        &self,
        key_id: &str,
        now: Timestamp,
    ) -> Result<(Revoked, Option<String>, bool), VkError> {
        if !crate::vk::is_valid_key_id(key_id) {
            return Err(VkError::InvalidKeyId(key_id.to_owned()));
        }
        let out = call(&self.0, REVOKE, &[key_id, &now.to_string()]).await?;
        let revoked = match out[0].as_str() {
            "now" => Revoked::Now,
            "already" => Revoked::Already,
            _ => return Ok((Revoked::NotFound, None, true)),
        };
        let version: u64 = at(&out, 1)?;
        let until = Instant::now() + REVOKE_WAIT;
        loop {
            let (saved, live, confirmed) = self.copied(version).await?;
            let in_force = confirmed && live > 0 && saved == live;
            if in_force || Instant::now() > until {
                // A server that every replica has left still calls its state confirmed. So only
                // replicas that report here, and have the revocation, say that it holds.
                let note = match (confirmed, saved, live) {
                    (false, ..) => "NOT known to be in force: this redis has the revocation, but \
                                    not every replica has written back to it. Until all have, it \
                                    refuses every key; a replica that is still connected to \
                                    another redis serves this one. Start the missing replica, \
                                    or stop the other redis, then run this again"
                        .to_owned(),
                    (_, _, 0) => "NOT known to be in force: this redis has the revocation, but \
                                  no replica reports to it. Either none is running, or they are \
                                  connected to another redis and still serve the key"
                        .to_owned(),
                    (_, s, l) if s == l => format!("all {l} running replicas have saved it"),
                    (_, s, l) => format!(
                        "NOT known to be in force: only {s} of {l} replicas that reported to \
                         this redis have saved it. They are slow, or have moved to another redis \
                         and still serve the key. Run this again"
                    ),
                };
                return Ok((revoked, Some(note), in_force));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// How many running replicas have copied `version`, and how many are running, and
    /// whether every replica has confirmed the state.
    async fn copied(&self, version: u64) -> Result<(usize, usize, bool), SharedError> {
        let out = call(&self.0, BEATS, &[]).await?;
        let now: u64 = at(&out, 0)?;
        let live: Vec<u64> = out[2..]
            .iter()
            .filter_map(|v| {
                let (ms, ver) = v.split_once('|')?;
                let fresh = now.saturating_sub(ms.parse().ok()?) <= SILENT_MS;
                fresh.then(|| ver.parse().unwrap_or(0))
            })
            .collect();
        let saved = live.iter().filter(|v| **v >= version).count();
        Ok((saved, live.len(), out[1] == "1"))
    }

    /// Every key (of one team, if given), today's spend per key over all replicas, open
    /// reservations included, and whether every replica has confirmed the state.
    ///
    /// # Errors
    /// When Redis does not answer or holds something unreadable.
    pub async fn list(
        &self,
        team: Option<&str>,
    ) -> Result<(Vec<KeyRecord>, Vec<(String, f64)>, bool), VkError> {
        let all = read_all(&self.0, 0).await?;
        let mut keys = all.defs.records()?;
        keys.retain(|k| team.is_none_or(|t| t == k.tenant));
        Ok((keys, all.used, all.confirmed))
    }

    /// Copy the keys and teams of a store that ran alone. What Redis already has stays as it is.
    /// Returns how many keys were new.
    ///
    /// # Errors
    /// When Redis does not answer.
    pub async fn import(&self, defs: &Defs) -> Result<u64, VkError> {
        let body = serde_json::to_string(defs).map_err(crate::store::StoreError::from)?;
        Ok(at(&call(&self.0, IMPORT, &[&body]).await?, 1)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn money_rounds_against_the_spender() {
        assert_eq!(nano_up(0.1), 100_000_000);
        assert_eq!(nano_up(1e-10), 1);
        assert_eq!(nano_down(0.7), 700_000_000);
        assert_eq!(nano_down(1.999_999_999_9), 1_999_999_999);
        assert_eq!((nano_up(-1.0), nano_down(-1.0)), (0, 0));
        assert_eq!((nano_up(0.0), nano_down(0.0)), (0, 0));
        // More than can be counted: the most there is as a cost, and as a cap no more than that.
        for huge in [9e6 + 1e4, 9e18, f64::MAX] {
            assert_eq!((nano_up(huge), nano_down(huge)), (MAX_NANO, MAX_NANO));
        }
        for bad in [f64::NAN, f64::INFINITY] {
            assert_eq!((nano_up(bad), nano_down(bad)), (MAX_NANO, 0));
        }
    }

    #[test]
    fn a_redis_that_may_evict_or_hides_restarts_is_refused() {
        let info = |max: &str, policy: &str| {
            format!("run_id:abc\r\nmaxmemory:{max}\r\nmaxmemory_policy:{policy}\r\n")
        };
        assert!(check_info(&info("0", "allkeys-lru")).is_ok());
        assert!(check_info(&info("100", "noeviction")).is_ok());
        // `volatile-*` can only delete MCP sessions, which have a time to live: the client has to
        // start a new one. Keys, spend and pins have none.
        assert!(check_info(&info("100", "volatile-lru")).is_ok());
        assert!(check_info(&info("100", "allkeys-lru")).is_err());
        assert!(check_info("maxmemory:0\r\n").is_err());
    }

    /// However much is open, what is written back is never less than what was spent, and closing it
    /// gives back nothing that was spent.
    #[test]
    fn open_reservations_cannot_wrap_or_take_away_spend() {
        let mut l = Local::default();
        l.charge(1, "k", "t", 7);
        for id in ["a", "b"] {
            let open = Open {
                day: 1,
                nano: i64::MAX,
                key: "k".to_owned(),
                team: "t".to_owned(),
                not_before: None,
            };
            l.open.insert(id.to_owned(), open);
        }
        assert_eq!((l.used()["k:k"], l.used()["t:t"]), (MAX_NANO, MAX_NANO));
        l.close("a", 0, 1);
        l.close("b", 0, 1);
        assert_eq!((l.used()["k:k"], l.used()["t:t"]), (7, 7));
        for _ in 0..2 {
            l.charge(1, "k", "t", i64::MAX);
        }
        assert_eq!(l.used()["k:k"], MAX_NANO);
    }

    /// Midnight: a reservation of yesterday that ends today is charged to today in full.
    #[test]
    fn a_reservation_closed_after_midnight_charges_the_new_day() {
        let mut l = Local::default();
        l.charge(1, "k", "t", 50);
        let open = |day| Open {
            day,
            nano: 50,
            key: "k".to_owned(),
            team: "t".to_owned(),
            not_before: None,
        };
        l.open.insert("a".to_owned(), open(1));
        l.close("a", 30, 2);
        assert_eq!((l.day, l.used()["k:k"], l.used()["t:t"]), (2, 30, 30));
        assert_eq!(l.last_cost["k"], 30);
        l.open.insert("b".to_owned(), open(2));
        assert_eq!(l.used()["k:k"], 80);
        l.close("b", 10, 2);
        l.close("b", 10, 2);
        assert_eq!(l.used()["k:k"], 40);
    }

    /// What the process tests cannot time: a revocation between lookup and reservation, a call that
    /// arrives late, one a write-back has already counted, and settling twice.
    /// Run: `FIRSTPASS_TEST_REDIS=redis://127.0.0.1:6379 cargo test --features redis-cache`
    #[cfg(feature = "redis-cache")]
    #[tokio::test]
    async fn the_scripts_hold_at_the_edges() {
        let url = std::env::var("FIRSTPASS_TEST_REDIS").expect("FIRSTPASS_TEST_REDIS is not set");
        let url = format!("{}/9", url.trim_end_matches('/'));
        let conn = Conn::open(&url).await.unwrap();
        let clear = "for _,k in ipairs(redis.call('KEYS','fp:vk:*')) do redis.call('DEL',k) end \
                     return {'ok'}";
        conn.eval(clear, &[]).await.unwrap();
        let db = std::env::temp_dir().join(format!("fp-shared-{}.db", uuid::Uuid::now_v7()));
        let c = Cluster::join(&url, 0, 1, db.to_str().unwrap())
            .await
            .unwrap();
        let admin = Admin::open(&url).await.unwrap();
        let new = NewKey {
            tenant: "acme".to_owned(),
            daily_usd: 1.0,
            rps: None,
            max_inflight: 9,
            models: vec![],
            label: None,
            expires_at: None,
        };
        let now = Timestamp::now();
        assert!(matches!(
            admin.create(&new, now).await,
            Err(VkError::NoTeamBudget(_))
        ));
        admin.set_team_budget("acme", 5.0).await.unwrap();
        let key = admin.create(&new, now).await.unwrap();
        assert!(c.verify(key.plaintext()).await.unwrap().is_some());
        let id = key.key_id.as_str();
        let take = |r: &'static str| c.reserve(r, id, "acme", 0.4, (1.0, 5.0, 9));
        let spent = async || {
            let (_, spent, _) = admin.list(None).await.unwrap();
            spent.iter().find(|s| s.0 == id).map_or(0.0, |s| s.1)
        };

        assert_eq!(take("a").await.unwrap(), Reserved::Yes);
        assert_eq!(take("b").await.unwrap(), Reserved::Yes);
        assert_eq!(take("c").await.unwrap(), Reserved::Full);
        // Sent again, as by a retry or behind a write-back: held once.
        let far = u64::MAX.to_string();
        let again = ["0", &c.process, &far, "a", "400000000", id, "acme"];
        let again: Vec<&str> = again.into_iter().chain(["9e9", "9e9", "9"]).collect();
        assert_eq!(call(&conn, RESERVE, &again).await.unwrap()[0], "late");
        assert!((spent().await - 0.8).abs() < 1e-9);
        // More than either cap, and no number at all: refused here, and nothing is noted.
        for usd in [1.01, 9e18, f64::INFINITY, f64::NAN] {
            let huge = c.reserve("huge", id, "acme", usd, (1.0, 5.0, 9)).await;
            assert_eq!(huge.unwrap(), Reserved::Full);
            assert!(!c.lock().open.contains_key("huge"));
        }
        let most = c.reserve("huge", id, "acme", 9e9, (9e9, 9e9, 9)).await;
        assert_eq!(most.unwrap(), Reserved::Full);
        // Nor does Redis take an amount it cannot count.
        for n in [
            "-1",
            "0.5",
            "9007199254740993",
            "9223372036854775807",
            "nan",
        ] {
            let bad = [
                "0", &c.process, &far, "bad", n, id, "acme", "9e9", "9e9", "9",
            ];
            assert!(call(&conn, RESERVE, &bad).await.is_err(), "{n}");
            let bad = ["0", &c.process, "a", n];
            assert!(call(&conn, SETTLE, &bad).await.is_err(), "{n}");
        }
        assert!((spent().await - 0.8).abs() < 1e-9);
        // A team cap lowered after the key was looked up binds: the caps a request brings along
        // are only as new as its lookup. So does a team that is gone.
        admin.set_team_budget("acme", 0.85).await.unwrap();
        let stale = c.reserve("stale", id, "acme", 0.1, (1.0, 5.0, 9)).await;
        assert_eq!(stale.unwrap(), Reserved::Full);
        let gone = c.reserve("gone", id, "nobody", 0.1, (1.0, 5.0, 9)).await;
        assert_eq!(gone.unwrap(), Reserved::Full);
        admin.set_team_budget("acme", 5.0).await.unwrap();
        assert!((spent().await - 0.8).abs() < 1e-9);
        // Settled twice, charged once. The refused ones sent nothing.
        for (r, usd) in [
            ("a", 0.1),
            ("a", 0.1),
            ("c", 0.0),
            ("stale", 0.0),
            ("gone", 0.0),
        ] {
            c.settle(r.to_owned(), usd);
        }
        c.drain(CALL_TIMEOUT).await;
        assert!((spent().await - 0.5).abs() < 1e-9);
        // What this replica would write back is what Redis has. One that comes late, or twice,
        // changes nothing.
        let publish = async |process: &str, mode: &str, used: &str, deadline: &str| {
            let state = serde_json::json!({ "day": c.lock().day.to_string(), "keys": {},
                "used": { format!("k:{id}"): used }, "last": {}, "open": {}, "revoked": {}, "teams": {} });
            let args = [
                "0",
                process,
                "1",
                mode,
                &state.to_string(),
                deadline,
                "join",
            ];
            let seen = c.seen.load(Ordering::Acquire);
            let out = call_as(&conn, seen, PUBLISH, &args).await;
            out.map(|out| out[0].clone())
        };
        let unready = "return {tostring(redis.call('HDEL','fp:vk:ready','0'))}";
        let day = "local h='fp:vk:use:'..math.floor(redis.call('TIME')[1]/86400) ";
        let last = async |then: &str| {
            let script = format!(
                "{day} local v=redis.call('HGET',h,'c:'..ARGV[1]) {then} return {{v or ''}}"
            );
            conn.eval(&script, &[id]).await.unwrap()[0].clone()
        };
        let forget = "redis.call('HDEL',h,'c:'..ARGV[1])";
        assert_eq!(last(forget).await, "100000000");
        conn.eval(unready, &[]).await.unwrap();
        assert_eq!(publish(&c.process, "live", "0", "1").await.unwrap(), "late");
        c.restore().await.unwrap();
        assert!((spent().await - 0.5).abs() < 1e-9);
        assert_eq!(last("").await, "100000000");
        publish(&c.process, "live", "0", &far).await.unwrap();
        assert!((spent().await - 0.5).abs() < 1e-9);
        // An earlier process whose start arrives late does not shut out this one.
        assert_eq!(publish("9999", "boot", "0", "1").await.unwrap(), "late");
        let before = publish("0000000000001-x", "boot", "0", &far).await;
        assert!(matches!(before, Err(SharedError::Fenced)));
        assert!(
            c.report(&mut String::new(), &mut String::new())
                .await
                .is_ok()
        );

        // A call that arrives after its sender gave up.
        c.lock().clock = Some((1, Instant::now()));
        assert!(matches!(
            take("late").await,
            Err(SharedError::Unreachable(_))
        ));
        assert!((spent().await - 0.5).abs() < 1e-9);

        // Another replica finds this one silent. Its slot is free, its reservation is not, and the
        // cost is charged without giving the slot back a second time.
        let state =
            r#"{"day":"0","keys":{},"used":{},"last":{},"open":{},"revoked":{},"teams":{}}"#;
        let other = "9999999999999-x";
        let boot = ["1", other, "1", "boot", state, &far, "join"];
        let seen = c.seen.load(Ordering::Acquire);
        assert_eq!(call_as(&conn, seen, PUBLISH, &boot).await.unwrap()[0], "ok");
        let beat = ["1", other, "15000", "0", "1"];
        call(&conn, BEAT, &beat).await.unwrap();
        let silence = async |replicas: &str| {
            let script = "for o in string.gmatch(ARGV[1],'%d') do \
                          redis.call('HSET','fp:vk:beat',o,'1|0') end return {'ok'}";
            conn.eval(script, &[replicas]).await.unwrap();
            call(&conn, BEAT, &beat).await.unwrap();
        };
        let slots = async || {
            let script = "return {redis.call('HGET','fp:vk:inflight',ARGV[1]) or '0'}";
            conn.eval(script, &[id]).await.unwrap()[0].clone()
        };
        silence("0 1").await;
        assert_eq!(slots().await, "1", "after an outage nobody is judged");
        silence("0").await;
        assert_eq!(slots().await, "0");
        let theirs = [
            "1",
            other,
            &far,
            "x",
            "100000000",
            id,
            "acme",
            "9e9",
            "9e9",
            "9",
        ];
        assert_eq!(call(&conn, RESERVE, &theirs).await.unwrap()[0], "ok");
        c.settle("b".to_owned(), 0.6);
        c.drain(CALL_TIMEOUT).await;
        assert!((spent().await - 0.8).abs() < 1e-9);
        assert_eq!(slots().await, "1");

        // The other replica asks for less than the last request cost here: that is what it gets.
        let mut less = theirs;
        (less[3], less[4]) = ("y", "1");
        assert_eq!(call(&conn, RESERVE, &less).await.unwrap()[3], "600000000");
        assert!((spent().await - 1.4).abs() < 1e-9);
        let end = ["1", other, "y", "0"];
        call(&conn, SETTLE, &end).await.unwrap();
        assert!((spent().await - 0.8).abs() < 1e-9);
        // Nothing that ends takes a counter below zero.
        last("redis.call('HSET',h,'k:'..ARGV[1],'5','1|k:'..ARGV[1],'5')").await;
        call(&conn, SETTLE, &["1", other, "x", "0"]).await.unwrap();
        assert!(spent().await.abs() < 1e-12);

        // Requests that keep finishing do not hold up the report: one batch, then the caller is back.
        let busy = Cluster {
            conn: conn.clone(),
            ordinal: "1".to_owned(),
            of: 1,
            process: other.to_owned(),
            db_path: String::new(),
            local: Mutex::default(),
            seen: AtomicU64::new(0),
            counted: AtomicU64::new(1),
            saved: AtomicU64::new(0),
            wake: Notify::new(),
        };
        busy.lock().done = (0..=BATCH).map(|i| (i.to_string(), 0)).collect();
        busy.tell_settled().await.unwrap();
        assert_eq!(busy.lock().done.len(), 1);
        busy.wake.notified().await;
        busy.tell_settled().await.unwrap();
        assert!(busy.lock().done.is_empty());
        // Over, and Redis does not know it yet: a write-back has the cost, not the worst case.
        let open = Open {
            day: 0,
            nano: 1_000,
            key: "k".to_owned(),
            team: "t".to_owned(),
            not_before: None,
        };
        busy.lock().open.insert("z".to_owned(), open);
        busy.settle("z".to_owned(), 5e-9);
        assert_eq!(busy.lock().used()["k:k"], 5);

        // A caller that has committed to a later generation than this server holds: the server was
        // left behind. Nobody's write-back counts any more, and none does until it is made in a
        // round: one that the replica opens at a generation only it makes, or one it finds open
        // and has committed to first.
        let report = async || c.report(&mut String::new(), &mut String::new()).await;
        report().await.unwrap();
        let seen = c.seen.load(Ordering::Acquire);
        assert!(seen >= MOST_REPLICAS && call_as(&conn, seen, LOOKUP, &[id]).await.is_ok());
        let ahead = seen + 5 * MOST_REPLICAS + 7;
        let left = call_as(&conn, ahead, LOOKUP, &[id]).await;
        assert!(matches!(left, Err(SharedError::Restoring)));
        assert!(matches!(
            call(&conn, LOOKUP, &[id]).await,
            Err(SharedError::Restoring)
        ));
        let state =
            r#"{"day":"0","keys":{},"used":{},"last":{},"open":{},"revoked":{},"teams":{}}"#;
        let write = async |seen: u64, how: &str| {
            let args = ["0", &c.process, "1", "live", state, &far, how];
            call_as(&conn, seen, PUBLISH, &args).await.unwrap()
        };
        // No round to join, and none to open below what was brought here or at a round's number
        // that is not the caller's own commitment.
        assert_eq!(
            write(seen, "join").await[3..],
            [String::new(), ahead.to_string()]
        );
        assert_eq!(write(seen, "open").await[0], "behind");
        c.restore().await.unwrap();
        report().await.unwrap();
        let round = c.seen.load(Ordering::Acquire);
        assert!(round > ahead && round % MOST_REPLICAS == 0, "{round}");
        let kept = VkStore::open(db.to_str().unwrap()).unwrap();
        assert_eq!(kept.seen_generation().unwrap(), round);
        kept.saw_generation(1).unwrap();
        assert_eq!(kept.seen_generation().unwrap(), round);
        // In an open round, only a caller that has committed to it counts.
        assert_eq!(write(round, "join").await[0], "ok");
        let unready = "return {tostring(redis.call('HDEL','fp:vk:ready','0'))}";
        conn.eval(unready, &[]).await.unwrap();
        let late = write(seen, "join").await;
        assert_eq!((late[0].as_str(), &late[3]), ("behind", &round.to_string()));
        assert_eq!(write(round, "open").await[0], "ok");
        // A generation that is no number is none, so this server is behind every caller: nothing in
        // it is believed until it is written back.
        for bad in ["x", "inf", "nan", "-7", "2.5", "9007199254740992"] {
            let set = "redis.call('SET','fp:vk:gen',ARGV[1]) return {'ok'}";
            conn.eval(set, &[bad]).await.unwrap();
            let seen = c.seen.load(Ordering::Acquire);
            let found = call_as(&conn, seen, LOOKUP, &[id]).await;
            assert!(matches!(found, Err(SharedError::Restoring)), "{bad}");
            c.restore().await.unwrap();
            let seen = c.seen.load(Ordering::Acquire);
            assert!(call_as(&conn, seen, LOOKUP, &[id]).await.is_ok(), "{bad}");
        }
        // `fresh`, from a process that remembers nothing, counts in no round it finds.
        let seen = c.seen.load(Ordering::Acquire);
        let fresh = write(seen, "fresh").await;
        assert_eq!((fresh[0].as_str(), fresh[3].as_str()), ("behind", ""));
        // A generation the store could not take is written there on the next report.
        let next = next_generation(0, seen).unwrap();
        // (As after a failed write: committed to in memory, not in the store.)
        c.seen.store(next, Ordering::Release);
        assert_eq!(kept.seen_generation().unwrap(), seen);
        c.saw(0).await;
        assert_eq!(kept.seen_generation().unwrap(), next);
        // While `FIRSTPASS_REPLICAS` changes, the replicas were told different numbers: the state
        // is confirmed by as many as the largest of them, not by the first that counts fewer.
        let told = async |o: &str, of: &str| {
            let process = if o == "0" {
                c.process.clone()
            } else {
                format!("p{o}")
            };
            let args = [o, &process, of, "live", state, &far, "open"];
            call_as(&conn, next, PUBLISH, &args).await.unwrap()[0].clone()
        };
        let confirmed = async || call_as(&conn, next, LOOKUP, &[id]).await.is_ok();
        assert_eq!(told("1", "3").await, "ok");
        assert_eq!(told("0", "2").await, "ok");
        assert!(!confirmed().await, "without replica 2");
        // This replica hears of the larger number when it reports, and counts it for a while.
        report().await.unwrap();
        assert_eq!(c.counted.load(Ordering::Acquire), 3);
        assert!(!confirmed().await, "without replica 2");
        // A number that is none, written by hand, counts as none and stops nothing.
        for bad in ["x", "0", "-3", "1e9", "nan"] {
            let set =
                "redis.call('HSET','fp:vk:ready','of:7',ARGV[1],'own:7',ARGV[1]) return {'ok'}";
            conn.eval(set, &[bad]).await.unwrap();
            report().await.unwrap();
        }
        assert_eq!(told("2", "3").await, "ok");
        assert!(confirmed().await);
        let forget = "redis.call('HDEL','fp:vk:beat','1','2') return {'ok'}";
        conn.eval(forget, &[]).await.unwrap();
        assert_eq!(next_generation(3, 5), Some(MOST_REPLICAS + 3));
        assert_eq!(next_generation(0, MOST_REPLICAS), Some(2 * MOST_REPLICAS));
        assert_eq!(next_generation(MOST_REPLICAS, 0), None);
        assert_eq!(next_generation(1, MAX_NANO as u64), None);

        assert!(c.verify(key.plaintext()).await.unwrap().is_some());
        admin.revoke(id, now).await.unwrap();
        assert_eq!(take("d").await.unwrap(), Reserved::Revoked);
        assert!(c.verify(key.plaintext()).await.unwrap().is_none());
        conn.eval(clear, &[]).await.unwrap();
        let _ = std::fs::remove_file(db);
    }
}

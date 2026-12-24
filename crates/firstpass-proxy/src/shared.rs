//! The state several replicas share through Redis (ADR 0023): virtual keys, their spend, rate and
//! in-flight counts. The MCP gateway keeps its own scripts and uses [`Conn`] from here.
//!
//! Redis decides; nothing here answers from a cache. A key is looked up in Redis on every request,
//! and a request's worst case is reserved there, by one script, before any upstream call. If Redis
//! does not answer within [`CALL_TIMEOUT`], the request is refused.
//!
//! Redis is not trusted to keep what it was told. Every script compares the server's `run_id` with
//! the one the state was last confirmed under. After a restart, failover or flush they differ, and
//! virtual keys are refused until **every** replica has written back what it knows: its own spend
//! (kept in memory, and in its receipts), its open reservations, and its copy of the keys and
//! revocations (kept in its SQLite store).

use std::collections::HashMap;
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

/// A replica silent for this long no longer holds in-flight slots. What it had reserved stays
/// charged.
const SILENT_MS: u64 = 15_000;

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
    /// A stored value cannot be read.
    #[error("unreadable value in redis: {0}")]
    Corrupt(&'static str),
}

// ---- connection --------------------------------------------------------------------------------

#[cfg(feature = "redis-cache")]
type Inner = redis::aio::ConnectionManager;
#[cfg(not(feature = "redis-cache"))]
type Inner = std::convert::Infallible;

/// A connection that reconnects by itself. Without the `redis-cache` feature it cannot be opened.
#[derive(Clone)]
pub struct Conn(Inner);

impl std::fmt::Debug for Conn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Conn")
    }
}

impl Conn {
    /// Without the feature there is nothing to connect with.
    ///
    /// # Errors
    /// Always [`SharedError::Connect`].
    #[cfg(not(feature = "redis-cache"))]
    pub async fn open(_url: &str) -> Result<Self, SharedError> {
        Err(SharedError::Connect(NO_FEATURE.to_owned()))
    }

    /// Connect, and refuse a Redis that may delete spend to free memory.
    ///
    /// # Errors
    /// [`SharedError::Connect`], naming the server but never its credentials.
    #[cfg(feature = "redis-cache")]
    pub async fn open(url: &str) -> Result<Self, SharedError> {
        let safe = crate::verified_cache::redact_redis_url(url);
        let bad =
            |what: String| SharedError::Connect(format!("FIRSTPASS_REDIS_URL {safe}: {what}"));
        let client = redis::Client::open(url).map_err(|e| bad(e.to_string()))?;
        let config = redis::aio::ConnectionManagerConfig::new()
            .set_factor(1)
            .set_max_delay(500)
            .set_connection_timeout(CALL_TIMEOUT)
            .set_response_timeout(CALL_TIMEOUT);
        let opened = redis::aio::ConnectionManager::new_with_config(client, config);
        let conn = tokio::time::timeout(5 * CALL_TIMEOUT, opened)
            .await
            .map_err(|_| bad("no answer".to_owned()))?
            .map_err(|e| bad(e.to_string()))?;
        let conn = Self(conn);
        let info = conn
            .eval(
                "return {redis.call('INFO','server')..redis.call('INFO','memory')}",
                &[],
            )
            .await
            .map_err(|e| bad(e.to_string()))?;
        check_info(info.first().map_or("", String::as_str)).map_err(bad)?;
        Ok(conn)
    }

    /// Run one script. Every script here returns an array of strings.
    #[cfg(not(feature = "redis-cache"))]
    pub(crate) async fn eval(&self, _: &str, _: &[&str]) -> Result<Vec<String>, SharedError> {
        match self.0 {}
    }

    /// Run one script. Every script here returns an array of strings.
    // ponytail: EVAL sends the source each time (about 2 KB); EVALSHA if that ever shows up.
    #[cfg(feature = "redis-cache")]
    pub(crate) async fn eval(
        &self,
        script: &str,
        args: &[&str],
    ) -> Result<Vec<String>, SharedError> {
        let mut conn = self.0.clone();
        let mut cmd = redis::cmd("EVAL");
        cmd.arg(script).arg(0).arg(args);
        tokio::time::timeout(CALL_TIMEOUT, cmd.query_async(&mut conn))
            .await
            .map_err(|_| SharedError::Unreachable("timed out".to_owned()))?
            .map_err(|e: redis::RedisError| SharedError::Unreachable(e.to_string()))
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

/// Whole nano-dollars, rounded up: what is reserved or charged is never less than the amount. The
/// tolerance keeps `0.1` from becoming one more than 100,000,000.
fn nano_up(usd: f64) -> i64 {
    (crate::byok::billable(usd) * 1e9 - 1e-3).ceil().max(0.0) as i64
}

/// A cap in whole nano-dollars, rounded down.
fn nano_down(usd: f64) -> i64 {
    (crate::byok::billable(usd) * 1e9 + 1e-3).floor() as i64
}

// ---- scripts -----------------------------------------------------------------------------------
//
// fp:vk:keys      hash  key id -> the key's settings and the SHA-256 of its secret (JSON)
// fp:vk:revoked   hash  key id -> when it was revoked. Only ever added to.
// fp:vk:teams     hash  team -> daily cap in USD
// fp:vk:use:<day> hash  "k:<key>" and "t:<team>" -> nano-USD spent and reserved by all replicas,
//                       "<replica>|k:<key>" ... -> the part of it one replica wrote
// fp:vk:open:<r>  hash  reservation id -> "<day>|<nano>|<key>|<team>", replica r's open ones
// fp:vk:inflight  hash  key id -> open reservations of all replicas
// fp:vk:rate      hash  key id -> when its next request is due (microseconds)
// fp:vk:run       the run_id every replica has confirmed the state under
// fp:vk:ready, fp:vk:owner, fp:vk:beat   hashes by replica: run_id confirmed, "<run_id>|<process>",
//                       last report. An owner from another run_id is out of date and claims nothing.
// fp:vk:ver       changes when keys, revocations or teams do

/// Shared by every script below. The clock is Redis's, so replicas cannot disagree about the day.
const PRELUDE: &str = r"
local U,OPEN='fp:vk:use:','fp:vk:open:'
local run=string.match(redis.call('INFO','server'),'run_id:(%w+)')
local t=redis.call('TIME')
local ms=t[1]*1000+math.floor(t[2]/1000)
local day=math.floor(t[1]/86400)
local function s(n) return string.format('%.0f',n) end
local function ready() return run and redis.call('GET','fp:vk:run')==run end
local function who(o,i)
  local w=redis.call('HGET','fp:vk:owner',o)
  if not w or string.sub(w,1,#run+1)~=run..'|' then return 'restoring' end
  if w~=run..'|'..i then return 'fenced' end
end
local function add(d,o,p,n)
  if n~=0 then
    redis.call('HINCRBY',U..s(d),p,s(n))
    redis.call('HINCRBY',U..s(d),o..'|'..p,s(n))
  end
end
local function charge(d,o,key,team,n) add(d,o,'k:'..key,n) add(d,o,'t:'..team,n) end
local function slot(key,n)
  if redis.call('HINCRBY','fp:vk:inflight',key,n)<=0 then redis.call('HDEL','fp:vk:inflight',key) end
end
local function parse(v)
  local d,n,k,te=string.match(v,'^(%d+)|(%d+)|([^|]+)|(.*)$')
  return tonumber(d),tonumber(n),k,te
end
local function clear(o)
  for _,v in ipairs(redis.call('HVALS',OPEN..o)) do
    local _,_,k=parse(v)
    slot(k,-1)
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
/// deadline does nothing, nor does one that a write-back has already counted. Revocation is read again: nothing is reserved after a revoke returned.
const RESERVE: &str = r"
if not ready() then return {'restoring',s(ms),s(day)} end
local o,id,n,key,team=ARGV[1],ARGV[4],tonumber(ARGV[5]),ARGV[6],ARGV[7]
local w=who(o,ARGV[2])
if w then return {w,s(ms),s(day)} end
if ms>tonumber(ARGV[3]) or redis.call('HEXISTS',OPEN..o,id)==1 then return {'late',s(ms),s(day)} end
if redis.call('HEXISTS','fp:vk:revoked',key)==1 then return {'revoked',s(ms),s(day)} end
if tonumber(redis.call('HGET','fp:vk:inflight',key) or '0')>=tonumber(ARGV[10]) then
  return {'full',s(ms),s(day)}
end
for p,cap in pairs({['k:'..key]=tonumber(ARGV[8]),['t:'..team]=tonumber(ARGV[9])}) do
  local used=tonumber(redis.call('HGET',U..s(day),p) or '0')
  if used>=cap or used+n>cap then return {'full',s(ms),s(day)} end
end
charge(day,o,key,team,n)
redis.call('HSET',OPEN..o,id,s(day)..'|'..s(n)..'|'..key..'|'..team)
slot(key,1)
return {'ok',s(ms),s(day)}
";

/// `replica process` then `reservation cost` pairs. A reservation that is not open is skipped, so
/// a repeat changes nothing.
const SETTLE: &str = r"
local o=ARGV[1]
if redis.call('HGET','fp:vk:ready',o)~=run then return {'restoring',s(ms),s(day)} end
local w=who(o,ARGV[2])
if w then return {w,s(ms),s(day)} end
for i=3,#ARGV,2 do
  local v=redis.call('HGET',OPEN..o,ARGV[i])
  if v then
    local d,n,key,team=parse(v)
    local cost=tonumber(ARGV[i+1])
    redis.call('HDEL',OPEN..o,ARGV[i])
    slot(key,-1)
    if d==day then cost=cost-n end
    charge(day,o,key,team,cost)
  end
end
return {'ok',s(ms),s(day)}
";

/// `replica process silent-ms version-copied`: report, and take back the slots of silent replicas.
const BEAT: &str = r"
local o=ARGV[1]
local w=who(o,ARGV[2])
if w then return {w,s(ms),s(day)} end
if redis.call('HGET','fp:vk:ready',o)~=run then return {'restoring',s(ms),s(day)} end
redis.call('HSET','fp:vk:beat',o,s(ms)..'|'..ARGV[4])
for k,v in pairs(all('fp:vk:beat')) do
  if k~=o and ms-tonumber(string.match(v,'^(%d+)|'))>tonumber(ARGV[3]) then
    clear(k)
    redis.call('HDEL','fp:vk:beat',k)
  end
end
for i=2,4 do redis.call('DEL',U..s(day-i)) end
return {'ok',s(ms),s(day),redis.call('GET','fp:vk:ver') or '0',ready() and '1' or '0'}
";

/// `replica process replicas boot|live state`: write back what this replica knows.
///
/// `live` replaces what Redis says this replica spent; it knows better. `boot` (a new process) keeps
/// the larger of what Redis says and what the receipts say plus the old process's open reservations,
/// whose cost nobody knows: they stay charged. Keys,
/// revocations and team caps are merged only while the state is unconfirmed: any revocation holds,
/// and the lowest team cap.
const PUBLISH: &str = r"
if not run then return {'norun',s(ms),s(day)} end
local o,boot=ARGV[1],ARGV[4]=='boot'
local p=cjson.decode(ARGV[5])
if not boot and who(o,ARGV[2])=='fenced' then return {'fenced',s(ms),s(day)} end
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
    if boot then new=math.max(old,new+(lost[f] or 0)) end
    add(day,o,f,new-old)
    was[f]=new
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
redis.call('HSET','fp:vk:ready',o,run)
local everyone=true
for i=0,tonumber(ARGV[3])-1 do
  if redis.call('HGET','fp:vk:ready',s(i))~=run then everyone=false end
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
if redis.call('HSETNX','fp:vk:revoked',ARGV[1],ARGV[2])==0 then return {'already'} end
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

const BEATS: &str = r"
local out={s(ms)}
for _,v in pairs(all('fp:vk:beat')) do out[#out+1]=v end
return out
";

/// Run a script that starts with [`PRELUDE`]. The first element of its answer is the state.
pub(crate) async fn call(
    conn: &Conn,
    script: &str,
    args: &[&str],
) -> Result<Vec<String>, SharedError> {
    let out = conn.eval(&format!("{PRELUDE}{script}"), args).await?;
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
    /// `k:<key>` / `t:<team>` -> nano-USD of `day`, spent and reserved.
    used: HashMap<String, i64>,
    open: HashMap<String, Open>,
    /// Finished requests Redis has not acknowledged: reservation and cost.
    done: Vec<(String, i64)>,
    last_cost: HashMap<String, f64>,
    /// Redis's clock at a local instant.
    clock: Option<(u64, Instant)>,
}

impl Local {
    fn charge(&mut self, day: i64, key: &str, team: &str, nano: i64) {
        if day > self.day {
            self.day = day;
            self.used.clear();
        }
        if day == self.day {
            *self.used.entry(format!("k:{key}")).or_default() += nano;
            *self.used.entry(format!("t:{team}")).or_default() += nano;
        }
    }

    /// Redis applied (or will never apply) the end of a reservation on `day`.
    fn close(&mut self, id: &str, cost: i64, day: i64) {
        if let Some(o) = self.open.remove(id) {
            let nano = if o.day == day { cost - o.nano } else { cost };
            self.charge(day, &o.key, &o.team, nano);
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
        let conn = Conn::open(url).await?;
        let this = Arc::new(Self {
            conn,
            ordinal: ordinal.to_string(),
            of,
            process: uuid::Uuid::now_v7().to_string(),
            db_path: db_path.to_owned(),
            local: Mutex::default(),
            wake: Notify::new(),
        });
        // Today is Redis's day, not this machine's.
        let now = call(&this.conn, BEATS, &[]).await?;
        let ms: i64 = at(&now, 0)?;
        let now = Timestamp::from_millisecond(ms)?;
        let path = this.db_path.clone();
        let (seeds, defs) = tokio::task::spawn_blocking(move || {
            let store = VkStore::open(&path)?;
            Ok::<_, VkError>((crate::vk::spent_today(&store, &path, now)?, store.defs()?))
        })
        .await??;
        {
            let mut l = this.lock();
            for (key, team, usd) in seeds {
                l.charge(crate::shadow::day_of(now), &key, &team, nano_up(usd));
            }
        }
        this.publish(true, defs).await?;
        tokio::spawn(Arc::clone(&this).keep_in_touch());
        Ok(this)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Local> {
        // Nothing panics while holding it; a poisoned one still holds whole values.
        self.local.lock().unwrap_or_else(PoisonError::into_inner)
    }

    async fn call(&self, script: &str, args: &[&str]) -> Result<Vec<String>, SharedError> {
        let out = call(&self.conn, script, args).await?;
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

    /// Hold `usd` (or what this key's last request here cost, if more) against the key's and the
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
        let (nano, deadline) = {
            let mut l = self.lock();
            let usd = usd.max(l.last_cost.get(key).copied().unwrap_or(0.0));
            let nano = nano_up(usd);
            let (ms, seen) = l.clock.ok_or(SharedError::Corrupt("clock"))?;
            // `ms` was read before its answer came, so this is at most a timeout from now by Redis's clock.
            let since = u64::try_from(seen.elapsed().as_millis()).unwrap_or(u64::MAX);
            let wait = u64::try_from(CALL_TIMEOUT.as_millis()).unwrap_or(0);
            let give_up = Instant::now() + CALL_TIMEOUT + Duration::from_millis(20);
            let day = l.day;
            // Counted before the call: a write-back in between must not miss it.
            l.charge(day, key, team, nano);
            let open = Open {
                day,
                nano,
                key: key.to_owned(),
                team: team.to_owned(),
                not_before: Some(give_up),
            };
            l.open.insert(id.to_owned(), open);
            (nano, ms.saturating_add(since).saturating_add(wait))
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
                    &nano_down(key_cap).to_string(),
                    &nano_down(team_cap).to_string(),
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
                let day = at(&out, 2)?;
                if let Some(was) = l
                    .open
                    .get_mut(id)
                    .map(|o| std::mem::replace(&mut o.day, day))
                    && was != day
                {
                    l.charge(was, key, team, -nano);
                    l.charge(day, key, team, nano);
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
    pub(crate) fn settle(&self, id: String, key: &str, usd: f64) {
        let mut l = self.lock();
        if !l.open.contains_key(&id) {
            return;
        }
        if usd > 0.0 {
            l.last_cost.insert(key.to_owned(), usd);
        }
        l.done.push((id, nano_up(usd)));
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
    }

    async fn keep_in_touch(self: Arc<Self>) {
        let mut copied = "0".to_owned();
        let mut up = true;
        let mut next = tokio::time::Instant::now();
        loop {
            tokio::select! {
                () = self.wake.notified() => {}
                () = tokio::time::sleep_until(next) => {}
            }
            let beat = tokio::time::Instant::now() >= next;
            let mut result = self.tell_settled().await;
            if beat && result.is_ok() {
                result = self.report(&mut copied).await;
            }
            if matches!(result, Err(SharedError::Restoring)) {
                result = self.restore().await;
                copied = "0".to_owned();
            }
            if beat || result.is_err() {
                next = tokio::time::Instant::now() + SYNC_EVERY;
            }
            match result {
                Ok(()) => {
                    metrics::gauge!("firstpass_shared_store_up").set(1.0);
                    if !up {
                        tracing::info!("shared store: in touch again");
                    }
                    up = true;
                }
                Err(e) => {
                    metrics::gauge!("firstpass_shared_store_up").set(0.0);
                    if up {
                        tracing::error!(error = %e, "shared store: virtual keys are refused");
                    }
                    up = false;
                    if matches!(e, SharedError::Fenced) {
                        return;
                    }
                    // Not a busy loop when requests keep finishing while Redis is away.
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }
    }

    async fn tell_settled(&self) -> Result<(), SharedError> {
        loop {
            let batch: Vec<(String, i64)> = {
                let l = self.lock();
                let now = Instant::now();
                let due = |id: &String| {
                    let open = l.open.get(id);
                    open.is_none_or(|o| o.not_before.is_none_or(|t| t <= now))
                };
                let due = l.done.iter().filter(|(id, _)| due(id));
                due.take(200).cloned().collect()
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
        }
    }

    async fn report(&self, copied: &mut String) -> Result<(), SharedError> {
        let silent = SILENT_MS.to_string();
        let args = [&*self.ordinal, &self.process, &silent];
        let beat = async |copied: &str| {
            let args: Vec<&str> = args.iter().copied().chain([copied]).collect();
            self.call(BEAT, &args).await
        };
        let out = beat(copied).await?;
        let confirmed = out.get(4).map(String::as_str) == Some("1");
        // A copy taken before every replica has reported could lack a revocation one of them has.
        if !confirmed || out.get(3) == Some(copied) {
            return Ok(());
        }
        let (version, defs) = read_all(&self.conn).await.map(|a| (a.version, a.defs))?;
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

    /// Redis has lost its state, or part of it: write back this replica's.
    async fn restore(&self) -> Result<(), SharedError> {
        tracing::warn!(
            "redis restarted, failed over or was flushed: restoring this replica's part. Virtual \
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

    async fn publish(&self, boot: bool, defs: Defs) -> Result<(), SharedError> {
        let state = {
            let l = self.lock();
            let used: HashMap<&str, String> = l
                .used
                .iter()
                .map(|(p, n)| (p.as_str(), n.max(&0).to_string()))
                .collect();
            let open: HashMap<&str, String> = l
                .open
                .iter()
                .map(|(id, o)| {
                    let v = format!("{}|{}|{}|{}", o.day, o.nano, o.key, o.team);
                    (id.as_str(), v)
                })
                .collect();
            serde_json::json!({ "day": l.day.to_string(), "used": used, "open": open,
                "keys": defs.keys, "revoked": defs.revoked, "teams": defs.teams })
            .to_string()
        };
        let mode = if boot { "boot" } else { "live" };
        let of = self.of.to_string();
        let args = [&*self.ordinal, &self.process, &of, mode, &state];
        let out = self.call(PUBLISH, &args).await?;
        if out[0] != "ok" {
            return Err(SharedError::Connect("INFO reports no run_id".to_owned()));
        }
        if boot {
            let mut l = self.lock();
            l.day = at(&out, 2)?;
            l.used.clear();
            for pair in out[3..].chunks_exact(2) {
                let nano = pair[1].parse().map_err(|_| SharedError::Corrupt("spend"))?;
                l.used.insert(pair[0].clone(), nano);
            }
        }
        Ok(())
    }
}

struct All {
    version: String,
    defs: Defs,
    used: Vec<(String, f64)>,
}

async fn read_all(conn: &Conn) -> Result<All, SharedError> {
    #[derive(serde::Deserialize)]
    struct Body {
        #[serde(flatten)]
        defs: Defs,
        used: HashMap<String, String>,
    }
    let out = call(conn, READ_ALL, &[]).await?;
    let body = out.get(5).ok_or(SharedError::Corrupt("answer"))?;
    let body: Body = serde_json::from_str(body).map_err(|_| SharedError::Corrupt("keys"))?;
    let used = body.used.into_iter();
    Ok(All {
        version: out[3].clone(),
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

/// How long `key revoke` waits for the replicas to copy the revocation.
const REVOKE_WAIT: Duration = Duration::from_secs(4);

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
    ) -> Result<(Revoked, Option<String>), VkError> {
        if !crate::vk::is_valid_key_id(key_id) {
            return Err(VkError::InvalidKeyId(key_id.to_owned()));
        }
        let out = call(&self.0, REVOKE, &[key_id, &now.to_string()]).await?;
        match out[0].as_str() {
            "now" => {}
            "already" => return Ok((Revoked::Already, None)),
            _ => return Ok((Revoked::NotFound, None)),
        }
        let version: u64 = at(&out, 1)?;
        let until = Instant::now() + REVOKE_WAIT;
        loop {
            let (saved, live) = self.copied(version).await?;
            if (live > 0 && saved == live) || Instant::now() > until {
                let note = match (saved, live) {
                    (_, 0) => "no replica is running, so only redis has the revocation".to_owned(),
                    (s, l) if s == l => format!("all {l} running replicas have saved it"),
                    (s, l) => format!(
                        "refused everywhere, but only {s} of {l} running replicas have saved it: \
                         if redis loses its data now, revoke it again"
                    ),
                };
                return Ok((Revoked::Now, Some(note)));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// How many running replicas have copied `version`, and how many are running.
    async fn copied(&self, version: u64) -> Result<(usize, usize), SharedError> {
        let out = call(&self.0, BEATS, &[]).await?;
        let now: u64 = at(&out, 0)?;
        let live: Vec<u64> = out[1..]
            .iter()
            .filter_map(|v| {
                let (ms, ver) = v.split_once('|')?;
                let fresh = now.saturating_sub(ms.parse().ok()?) <= SILENT_MS;
                fresh.then(|| ver.parse().unwrap_or(0))
            })
            .collect();
        Ok((live.iter().filter(|v| **v >= version).count(), live.len()))
    }

    /// Every key (of one team, if given), and today's spend per key over all replicas, open
    /// reservations included.
    ///
    /// # Errors
    /// When Redis does not answer or holds something unreadable.
    pub async fn list(
        &self,
        team: Option<&str>,
    ) -> Result<(Vec<KeyRecord>, Vec<(String, f64)>), VkError> {
        let all = read_all(&self.0).await?;
        let mut keys = all.defs.records()?;
        keys.retain(|k| team.is_none_or(|t| t == k.tenant));
        Ok((keys, all.used))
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
        for bad in [f64::NAN, -1.0, 0.0, f64::INFINITY] {
            assert_eq!((nano_up(bad), nano_down(bad)), (0, 0));
        }
    }

    #[test]
    fn a_redis_that_may_evict_or_hides_restarts_is_refused() {
        let info = |max: &str, policy: &str| {
            format!("run_id:abc\r\nmaxmemory:{max}\r\nmaxmemory_policy:{policy}\r\n")
        };
        assert!(check_info(&info("0", "allkeys-lru")).is_ok());
        assert!(check_info(&info("100", "noeviction")).is_ok());
        // Nothing here has a time to live, so these cannot touch it.
        assert!(check_info(&info("100", "volatile-lru")).is_ok());
        assert!(check_info(&info("100", "allkeys-lru")).is_err());
        assert!(check_info("maxmemory:0\r\n").is_err());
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
        assert_eq!((l.day, l.used["k:k"], l.used["t:t"]), (2, 30, 30));
        l.charge(2, "k", "t", 50);
        l.open.insert("b".to_owned(), open(2));
        l.close("b", 10, 2);
        l.close("b", 10, 2);
        assert_eq!(l.used["k:k"], 40);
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
            let (_, spent) = admin.list(None).await.unwrap();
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
        // Settled twice, charged once. `c` was refused, so nothing was sent for it.
        for (r, usd) in [("a", 0.1), ("a", 0.1), ("c", 0.0)] {
            c.settle(r.to_owned(), id, usd);
        }
        c.drain(CALL_TIMEOUT).await;
        assert!((spent().await - 0.5).abs() < 1e-9);
        // What this replica would write back is what Redis has.
        c.restore().await.unwrap();
        assert!((spent().await - 0.5).abs() < 1e-9);

        // A call that arrives after its sender gave up.
        c.lock().clock = Some((1, Instant::now()));
        assert!(matches!(
            take("late").await,
            Err(SharedError::Unreachable(_))
        ));
        assert!((spent().await - 0.5).abs() < 1e-9);

        assert!(c.verify(key.plaintext()).await.unwrap().is_some());
        admin.revoke(id, now).await.unwrap();
        assert_eq!(take("d").await.unwrap(), Reserved::Revoked);
        assert!(c.verify(key.plaintext()).await.unwrap().is_none());
        conn.eval(clear, &[]).await.unwrap();
        let _ = std::fs::remove_file(db);
    }
}

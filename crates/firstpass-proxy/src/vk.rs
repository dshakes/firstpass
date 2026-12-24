//! Virtual keys: storage, generation, verification (ADR 0017 D1/D6) and serving (D2-D5).
//!
//! **EXPERIMENTAL / default-off** (`FIRSTPASS_VIRTUAL_KEYS=1`; ADR 0004 §D7 review pending). With
//! the flag unset `AppState.vk` is `None` and nothing on the request path reads this module.
//! Serving: [`route_class`] / [`presented_key`] / [`rewrite_credentials`] run in
//! `tenant_auth::auth_middleware`; [`SpendMeter`] admits (reserving) and [`Grant`] debits on the
//! receipt; [`validate_config`] and [`VkState::open`] are the startup checks and the boot re-seed.
//!
//! A key is `vk_<16 lowercase hex id>.<64 lowercase hex secret>`. The id is public. The secret is
//! 256 bits from the OS RNG, shown once at creation, and stored only as `hex(SHA-256(secret))`
//! (ADR 0017 OQ1: a high-entropy secret needs no slow hash). Hashes are compared with the
//! constant-time `Output` equality from the already-vendored `password-hash` crate, reached
//! through `argon2::password_hash` -- no new dependency.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use argon2::password_hash::Output;
use argon2::password_hash::rand_core::{OsRng, RngCore};
use jiff::Timestamp;
use rusqlite::{Connection, OptionalExtension as _};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use axum::extract::Request;
use axum::http::{HeaderMap, HeaderValue, Uri, header};
use firstpass_core::config::{AuthScheme, BUILTIN_OPENAI_COMPATIBLE, ProviderDef};
use firstpass_core::{Dialect, Trace};

use crate::byok::{Tally, billable};
use crate::config::{ConfigError, OperatorKeys, ProxyConfig, ReceiptsMode};
use crate::error::ProxyError;
use crate::store::{self, StoreError};

/// Prefix of every virtual key and key id.
pub const KEY_PREFIX: &str = "vk_";
/// Requests/sec for a key stored without `rps` (finding 7). Every key is rate limited, on every
/// route it can call (model and count-tokens alike); 20/s leaves room for an agent's parallel
/// tool turns and token counting while bounding a leaked key. No schema change: `NULL` means this.
pub const DEFAULT_RPS: u32 = 20;

/// Default `max_inflight` (ADR 0017 OQ4).
pub const DEFAULT_MAX_INFLIGHT: u32 = 8;

const ID_HEX_LEN: usize = 16;
const SECRET_HEX_LEN: usize = 64;

/// Errors from the virtual-key store.
#[derive(Debug, thiserror::Error)]
pub enum VkError {
    /// A budget was zero, negative, NaN or infinite.
    #[error("daily_usd must be a finite number greater than 0")]
    InvalidBudget,
    /// The tenant (team) name is empty, too long, or contains `.`, whitespace or control chars.
    #[error(
        "invalid tenant {0:?}: must be 1-128 chars with no '.', whitespace or control characters"
    )]
    InvalidTenant(String),
    /// A key cannot be created for a team that has no team budget (ADR 0017 D4: fail closed).
    #[error("tenant {0:?} has no team budget; run `firstpass key team-budget {0} <usd>` first")]
    NoTeamBudget(String),
    /// A key id is not exactly `vk_<16 lowercase hex>`.
    #[error("invalid key id {0:?}: expected vk_ followed by 16 lowercase hex characters")]
    InvalidKeyId(String),
    /// A setting was out of range (`rps`, `max_inflight`, a model pattern).
    #[error("invalid setting: {0}")]
    InvalidSetting(&'static str),
    /// The OS random source failed.
    #[error("random source failed: {0}")]
    Rng(String),
    /// The database failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// The store shared by several replicas refused or did not answer (ADR 0025).
    #[error(transparent)]
    Shared(#[from] crate::shared::SharedError),
    /// A lock was poisoned by a panicking holder (callers must treat this as a denial).
    #[error("virtual-key state lock poisoned")]
    Poisoned,
    /// A VK team has the name of a legacy `FIRSTPASS_TENANT_KEYS` tenant (finding 6): the two
    /// would share one tenant id in receipts and budgets.
    #[error(
        "team {0:?} is also a tenant in FIRSTPASS_TENANT_KEYS; a virtual-key team needs its own name"
    )]
    TenantCollision(String),
}

impl From<rusqlite::Error> for VkError {
    fn from(e: rusqlite::Error) -> Self {
        Self::Store(e.into())
    }
}

/// What the operator asks for when creating a key.
#[derive(Debug, Clone)]
pub struct NewKey {
    /// The team (a tenant) this key spends for.
    pub tenant: String,
    /// Per-key daily USD cap. Must be finite and > 0.
    pub daily_usd: f64,
    /// Per-key requests/sec limit; `None` = [`DEFAULT_RPS`].
    pub rps: Option<u32>,
    /// Concurrent in-flight request bound.
    pub max_inflight: u32,
    /// Allowed models (`provider/model`, optional trailing `*`); empty = any.
    pub models: Vec<String>,
    /// Free-text label.
    pub label: Option<String>,
    /// Expiry instant; `None` = never.
    pub expires_at: Option<Timestamp>,
}

/// A freshly created key. The plaintext exists only here.
pub struct CreatedKey {
    /// The public id (`vk_<16hex>`).
    pub key_id: String,
    plaintext: String,
}

impl CreatedKey {
    /// The full `vk_<id>.<secret>` credential. Show it once; never store or log it.
    #[must_use]
    pub fn plaintext(&self) -> &str {
        &self.plaintext
    }
}

impl std::fmt::Debug for CreatedKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CreatedKey")
            .field("key_id", &self.key_id)
            .field("plaintext", &"<redacted>")
            .finish()
    }
}

/// A stored key, WITHOUT its hash. This is the only shape the CLI and JSON output ever see.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyRecord {
    /// `vk_<16hex>`.
    pub key_id: String,
    /// Owning team.
    pub tenant: String,
    /// Per-key daily USD cap.
    pub daily_usd: f64,
    /// Per-key requests/sec limit; `None` (or 0) = [`DEFAULT_RPS`].
    pub rps: Option<u32>,
    /// In-flight bound.
    pub max_inflight: u32,
    /// Allowed models; empty = any.
    pub allowed_models: Vec<String>,
    /// Free-text label.
    pub label: Option<String>,
    /// Creation time (RFC 3339 UTC).
    pub created_at: String,
    /// Expiry (RFC 3339 UTC).
    pub expires_at: Option<String>,
    /// Revocation time (RFC 3339 UTC).
    pub revoked_at: Option<String>,
}

/// Outcome of [`VkStore::verify`]. Every way of failing is the one `Invalid` variant, so a caller
/// cannot tell unknown id from wrong secret from revoked from expired.
#[derive(Debug, Clone, PartialEq)]
pub enum Verification {
    /// The key is genuine, not revoked and not expired.
    Valid(KeyRecord),
    /// Anything else.
    Invalid,
}

/// Outcome of [`VkStore::revoke`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Revoked {
    /// The key was active and is now revoked.
    Now,
    /// The key was already revoked (original timestamp kept).
    Already,
    /// No such key.
    NotFound,
}

/// Is `id` exactly `vk_` + 16 lowercase hex characters?
#[must_use]
pub fn is_valid_key_id(id: &str) -> bool {
    id.strip_prefix(KEY_PREFIX)
        .is_some_and(|h| is_lower_hex(h, ID_HEX_LEN))
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Split a presented credential into `(key_id, secret)` iff both parts match the exact format.
fn parse_presented(presented: &str) -> Option<(&str, &str)> {
    let (id, secret) = presented.split_once('.')?;
    (is_valid_key_id(id) && is_lower_hex(secret, SECRET_HEX_LEN)).then_some((id, secret))
}

fn digest(secret: &str) -> [u8; 32] {
    Sha256::digest(secret.as_bytes()).into()
}

/// The fixed hash compared against when no real row applies, so every verify does one compare.
fn decoy_digest() -> [u8; 32] {
    Sha256::digest(b"firstpass-vk-decoy").into()
}

#[cfg(test)]
thread_local! {
    /// Number of hash comparisons on this thread (T3: exactly one per verify, on every path).
    static COMPARES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Constant-time equality of two SHA-256 digests.
fn digests_equal(a: &[u8; 32], b: &[u8; 32]) -> bool {
    #[cfg(test)]
    COMPARES.with(|c| c.set(c.get() + 1));
    match (Output::new(a), Output::new(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

fn random_hex(bytes: usize) -> Result<String, VkError> {
    let mut buf = vec![0u8; bytes];
    OsRng
        .try_fill_bytes(&mut buf)
        .map_err(|e| VkError::Rng(e.to_string()))?;
    Ok(hex::encode(buf))
}

fn check_budget(usd: f64) -> Result<(), VkError> {
    if usd.is_finite() && usd > 0.0 {
        Ok(())
    } else {
        Err(VkError::InvalidBudget)
    }
}

fn check_tenant(t: &str) -> Result<(), VkError> {
    let ok = !t.is_empty()
        && t.len() <= 128
        && !t
            .chars()
            .any(|c| c == '.' || c.is_whitespace() || c.is_control());
    if ok {
        Ok(())
    } else {
        Err(VkError::InvalidTenant(t.to_owned()))
    }
}

/// The rules for a team's name and daily cap.
///
/// # Errors
/// [`VkError::InvalidTenant`], [`VkError::InvalidBudget`].
pub(crate) fn check_team_budget(tenant: &str, usd: f64) -> Result<(), VkError> {
    check_tenant(tenant)?;
    check_budget(usd)
}

/// A key as it is stored: its settings and the hash of its secret.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct StoredKey {
    #[serde(flatten)]
    pub(crate) record: KeyRecord,
    pub(crate) secret_hash: String,
}

/// Check what the operator asked for and make the key: what to store, and the plaintext to show.
///
/// # Errors
/// As [`VkStore::create`], except for the team's budget, which the caller checks.
pub(crate) fn mint(new: &NewKey, now: Timestamp) -> Result<(StoredKey, CreatedKey), VkError> {
    check_tenant(&new.tenant)?;
    check_budget(new.daily_usd)?;
    if new.max_inflight == 0 {
        return Err(VkError::InvalidSetting("max_inflight must be > 0"));
    }
    if new.rps == Some(0) {
        return Err(VkError::InvalidSetting(
            "rps must be > 0 (omit for no limit)",
        ));
    }
    if !new.models.iter().all(|m| is_model_pattern(m)) {
        return Err(VkError::InvalidSetting(
            "model patterns must be provider/model, optionally ending in *",
        ));
    }
    let key_id = format!("{KEY_PREFIX}{}", random_hex(ID_HEX_LEN / 2)?);
    let secret = random_hex(SECRET_HEX_LEN / 2)?;
    let stored = StoredKey {
        secret_hash: hex::encode(digest(&secret)),
        record: KeyRecord {
            key_id: key_id.clone(),
            tenant: new.tenant.clone(),
            daily_usd: new.daily_usd,
            rps: new.rps,
            max_inflight: new.max_inflight,
            allowed_models: new.models.clone(),
            label: new.label.clone(),
            created_at: now.to_string(),
            expires_at: new.expires_at.map(|t| t.to_string()),
            revoked_at: None,
        },
    };
    let plaintext = format!("{key_id}.{secret}");
    Ok((stored, CreatedKey { key_id, plaintext }))
}

/// The one decision on a presented credential, given the row its id names (if any).
///
/// One code path for every outcome: a malformed credential or an unknown id has no row, and both
/// fall through to the same single constant-time comparison, against a fixed decoy. Revoked and
/// expired keys are rejected after that comparison, with the same result as a wrong secret.
pub(crate) fn check(
    presented: &str,
    row: Option<(KeyRecord, String)>,
    now: Timestamp,
) -> Verification {
    let parsed = parse_presented(presented);
    let presented_digest = digest(parsed.map_or(presented, |(_, s)| s));
    let stored = row
        .as_ref()
        .and_then(|(_, h)| hex::decode(h).ok())
        .and_then(|v| <[u8; 32]>::try_from(v).ok());
    let matched = digests_equal(&presented_digest, &stored.unwrap_or_else(decoy_digest));
    match row {
        Some((rec, _))
            if matched
                && parsed.is_some()
                && stored.is_some()
                && rec.revoked_at.is_none()
                && !is_expired(rec.expires_at.as_deref(), now) =>
        {
            Verification::Valid(rec)
        }
        _ => Verification::Invalid,
    }
}

/// Every key, revocation and team cap, as text: what replicas copy to and from the shared store.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Defs {
    /// Key id to [`StoredKey`] JSON.
    pub(crate) keys: HashMap<String, String>,
    /// Key id to the time it was revoked.
    pub(crate) revoked: HashMap<String, String>,
    /// Team to daily cap in USD.
    pub(crate) teams: HashMap<String, String>,
}

impl std::fmt::Debug for Defs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Defs")
            .field("keys", &self.keys.len())
            .field("teams", &self.teams.len())
            .finish_non_exhaustive()
    }
}

impl Defs {
    fn stored(&self) -> Result<Vec<StoredKey>, VkError> {
        self.keys
            .iter()
            .map(|(id, json)| {
                let mut k: StoredKey = serde_json::from_str(json).map_err(StoreError::from)?;
                k.record.revoked_at = self.revoked.get(id).cloned();
                Ok(k)
            })
            .collect()
    }

    /// The keys without their hashes, oldest first.
    ///
    /// # Errors
    /// [`VkError::Store`] if one cannot be read.
    pub(crate) fn records(&self) -> Result<Vec<KeyRecord>, VkError> {
        let mut keys: Vec<_> = self.stored()?.into_iter().map(|k| k.record).collect();
        keys.sort_by(|a, b| (&a.created_at, &a.key_id).cmp(&(&b.created_at, &b.key_id)));
        Ok(keys)
    }
}

/// What this store's receipts of `now`'s UTC day add up to, per key: the stored ones plus any
/// spilled and not yet drained. Call before the trace writer starts draining the spill file, so a
/// spilled receipt is counted exactly once.
///
/// # Errors
/// [`VkError::Store`] if the store or the spill file cannot be read.
pub(crate) fn spent_today(
    store: &VkStore,
    db_path: &str,
    now: Timestamp,
) -> Result<Vec<(String, String, f64)>, VkError> {
    let mut spent = store.spend_since(&utc_day(now))?;
    let lines = match std::fs::read_to_string(store::spill_path(Path::new(db_path))) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(VkError::Store(e.into())),
    };
    let today = crate::shadow::day_of(now);
    let spilled = lines
        .lines()
        .filter_map(|l| serde_json::from_str::<Trace>(l).ok())
        .filter(|t| crate::shadow::day_of(t.ts) == today);
    spent.extend(spilled.filter_map(|t| Some((t.key_id?, t.tenant_id, t.final_.total_cost_usd))));
    Ok(spent)
}

/// The key store. One SQLite connection; the serving phase wraps it in a `Mutex` behind
/// `spawn_blocking` (ADR 0017 D1).
#[derive(Debug)]
pub struct VkStore {
    conn: Connection,
}

impl VkStore {
    /// Open (creating and migrating if needed) the database at `db_path`.
    ///
    /// # Errors
    /// [`VkError::Store`] if the database cannot be opened or migrated.
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self, VkError> {
        Ok(Self {
            conn: store::open_migrated(db_path)?,
        })
    }

    /// Set (or replace) a team's daily USD cap.
    ///
    /// # Errors
    /// [`VkError::InvalidBudget`] unless `usd` is finite and > 0; [`VkError::InvalidTenant`].
    pub fn set_team_budget(&self, tenant: &str, usd: f64) -> Result<(), VkError> {
        check_team_budget(tenant, usd)?;
        self.conn.execute(
            "INSERT INTO virtual_key_teams (tenant, daily_usd) VALUES (?1, ?2)
             ON CONFLICT(tenant) DO UPDATE SET daily_usd = excluded.daily_usd",
            rusqlite::params![tenant, usd],
        )?;
        Ok(())
    }

    /// Every team the store knows: those with a budget and those with keys.
    ///
    /// # Errors
    /// [`VkError::Store`] on a database error.
    pub fn team_names(&self) -> Result<Vec<String>, VkError> {
        let mut st = self.conn.prepare(
            "SELECT tenant FROM virtual_key_teams UNION SELECT tenant FROM virtual_keys",
        )?;
        let rows = st.query_map([], |r| r.get(0))?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// The latest confirmed state of the shared store this replica has seen (ADR 0025), 0 for none.
    /// Kept here so that a process that restarts still refuses a server that was left behind.
    ///
    /// # Errors
    /// [`VkError::Store`].
    pub fn seen_generation(&self) -> Result<u64, VkError> {
        let sql = "SELECT generation FROM shared_store_seen WHERE id = 0";
        let n: Option<i64> = self.conn.query_row(sql, [], |r| r.get(0)).optional()?;
        Ok(n.and_then(|n| u64::try_from(n).ok()).unwrap_or(0))
    }

    /// Note that generation `n` was seen. An earlier one changes nothing.
    ///
    /// # Errors
    /// [`VkError::Store`].
    pub fn saw_generation(&self, n: u64) -> Result<(), VkError> {
        self.conn.execute(
            "INSERT INTO shared_store_seen (id, generation) VALUES (0, ?1)
             ON CONFLICT(id) DO UPDATE SET generation = max(generation, excluded.generation)",
            [i64::try_from(n).unwrap_or(i64::MAX)],
        )?;
        Ok(())
    }

    /// A team's daily USD cap, if one is set.
    ///
    /// # Errors
    /// [`VkError::Store`] on a database error.
    pub fn team_budget(&self, tenant: &str) -> Result<Option<f64>, VkError> {
        Ok(self
            .conn
            .query_row(
                "SELECT daily_usd FROM virtual_key_teams WHERE tenant = ?1",
                [tenant],
                |r| r.get(0),
            )
            .optional()?)
    }

    /// Create a key. The plaintext is returned once and never stored: only its hash is.
    ///
    /// # Errors
    /// [`VkError::InvalidBudget`] (0, negative, NaN, inf), [`VkError::NoTeamBudget`],
    /// [`VkError::InvalidTenant`], [`VkError::InvalidSetting`], [`VkError::Rng`], [`VkError::Store`].
    pub fn create(&self, new: &NewKey, now: Timestamp) -> Result<CreatedKey, VkError> {
        let (stored, created) = mint(new, now)?;
        if self.team_budget(&new.tenant)?.is_none() {
            return Err(VkError::NoTeamBudget(new.tenant.clone()));
        }
        insert_key(&self.conn, "INSERT", &stored)?;
        Ok(created)
    }

    /// Everything in this store that several replicas share (ADR 0025).
    ///
    /// # Errors
    /// [`VkError::Store`] on a database error.
    pub fn defs(&self) -> Result<Defs, VkError> {
        let mut defs = Defs::default();
        let mut st = self.conn.prepare(SELECT_KEY)?;
        for row in st.query_map([], read_row)? {
            let (mut record, secret_hash) = row?;
            let id = record.key_id.clone();
            if let Some(at) = record.revoked_at.take() {
                defs.revoked.insert(id.clone(), at);
            }
            let stored = StoredKey {
                record,
                secret_hash,
            };
            let json = serde_json::to_string(&stored).map_err(StoreError::from)?;
            defs.keys.insert(id, json);
        }
        let mut st = self
            .conn
            .prepare("SELECT tenant, daily_usd FROM virtual_key_teams")?;
        for row in st.query_map([], |r| Ok((r.get(0)?, r.get::<_, f64>(1)?)))? {
            let (team, usd): (String, f64) = row?;
            defs.teams.insert(team, usd.to_string());
        }
        Ok(defs)
    }

    /// Take over the shared store's keys, revocations and team caps. A key or a revocation this
    /// store has is never removed.
    ///
    /// # Errors
    /// [`VkError::Store`] on a database error or an unreadable value; then nothing is written.
    pub fn mirror(&self, defs: &Defs) -> Result<(), VkError> {
        let tx = self.conn.unchecked_transaction()?;
        for key in defs.stored()? {
            insert_key(&tx, "INSERT OR IGNORE", &key)?;
            tx.execute(
                "UPDATE virtual_keys SET revoked_at = ?2 WHERE key_id = ?1 AND revoked_at IS NULL",
                [Some(&key.record.key_id), key.record.revoked_at.as_ref()],
            )?;
        }
        for (team, usd) in &defs.teams {
            let usd: f64 = usd.parse().map_err(|_| VkError::InvalidBudget)?;
            tx.execute(
                "INSERT INTO virtual_key_teams (tenant, daily_usd) VALUES (?1, ?2)
                 ON CONFLICT(tenant) DO UPDATE SET daily_usd = excluded.daily_usd",
                rusqlite::params![team, usd],
            )?;
        }
        Ok(tx.commit()?)
    }

    /// Look a key up by id. The id format is checked first: a malformed id never reaches SQL.
    ///
    /// # Errors
    /// [`VkError::Store`] on a database error.
    pub fn lookup(&self, key_id: &str) -> Result<Option<KeyRecord>, VkError> {
        Ok(self.lookup_with_hash(key_id)?.map(|(rec, _)| rec))
    }

    fn lookup_with_hash(&self, key_id: &str) -> Result<Option<(KeyRecord, String)>, VkError> {
        if !is_valid_key_id(key_id) {
            return Ok(None);
        }
        Ok(self
            .conn
            .query_row(
                &format!("{SELECT_KEY} WHERE key_id = ?1"),
                [key_id],
                read_row,
            )
            .optional()?)
    }

    /// Verify a presented `vk_<id>.<secret>` at time `now`: one row read (none for a malformed
    /// credential), then one constant-time comparison whatever the outcome.
    ///
    /// # Errors
    /// [`VkError::Store`] on a database error (callers must treat that as a denial).
    pub fn verify(&self, presented: &str, now: Timestamp) -> Result<Verification, VkError> {
        let row = match parse_presented(presented) {
            Some((id, _)) => self.lookup_with_hash(id)?,
            None => None,
        };
        Ok(check(presented, row, now))
    }

    /// Revoke a key. Takes effect on the next [`verify`](Self::verify). Idempotent.
    ///
    /// # Errors
    /// [`VkError::InvalidKeyId`] if `key_id` is not exactly `vk_<16 lowercase hex>`.
    pub fn revoke(&self, key_id: &str, now: Timestamp) -> Result<Revoked, VkError> {
        if !is_valid_key_id(key_id) {
            return Err(VkError::InvalidKeyId(key_id.to_owned()));
        }
        let n = self.conn.execute(
            "UPDATE virtual_keys SET revoked_at = ?2 WHERE key_id = ?1 AND revoked_at IS NULL",
            rusqlite::params![key_id, now.to_string()],
        )?;
        if n > 0 {
            return Ok(Revoked::Now);
        }
        Ok(if self.lookup(key_id)?.is_some() {
            Revoked::Already
        } else {
            Revoked::NotFound
        })
    }

    /// All keys (optionally one team's), oldest first. Never includes a hash.
    ///
    /// # Errors
    /// [`VkError::Store`] on a database error.
    pub fn list(&self, tenant: Option<&str>) -> Result<Vec<KeyRecord>, VkError> {
        let mut stmt = self.conn.prepare(&format!(
            "{SELECT_KEY} WHERE (?1 IS NULL OR tenant = ?1) ORDER BY created_at, key_id"
        ))?;
        let rows = stmt.query_map([tenant], read_row)?;
        Ok(rows
            .map(|r| r.map(|(rec, _)| rec))
            .collect::<Result<Vec<_>, _>>()?)
    }

    /// Per-key spend on or after UTC day `day` (`YYYY-MM-DD`), keyed by key id (ADR 0017 D4 query).
    ///
    /// # Errors
    /// [`VkError::Store`] on a database error.
    pub fn spend_since(&self, day: &str) -> Result<Vec<(String, String, f64)>, VkError> {
        Ok(store::key_spend_since(&self.conn, day)?)
    }
}

fn insert_key(conn: &Connection, verb: &str, key: &StoredKey) -> Result<(), VkError> {
    let r = &key.record;
    conn.execute(
        &format!(
            "{verb} INTO virtual_keys
               (key_id, tenant, secret_hash, daily_usd, rps, max_inflight, allowed_models,
                label, created_at, expires_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)"
        ),
        rusqlite::params![
            r.key_id,
            r.tenant,
            key.secret_hash,
            r.daily_usd,
            r.rps,
            r.max_inflight,
            serde_json::to_string(&r.allowed_models).map_err(StoreError::from)?,
            r.label,
            r.created_at,
            r.expires_at,
        ],
    )?;
    Ok(())
}

const SELECT_KEY: &str = "SELECT key_id, tenant, daily_usd, rps, max_inflight, allowed_models,
    label, created_at, expires_at, revoked_at, secret_hash FROM virtual_keys";

fn read_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<(KeyRecord, String)> {
    let models: String = r.get(5)?;
    Ok((
        KeyRecord {
            key_id: r.get(0)?,
            tenant: r.get(1)?,
            daily_usd: r.get(2)?,
            rps: r.get(3)?,
            max_inflight: r.get(4)?,
            // An empty list means "any model", so an unreadable list must be an error, never
            // a default: that would turn a corrupt row into an unrestricted key.
            allowed_models: serde_json::from_str(&models).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    5,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?,
            label: r.get(6)?,
            created_at: r.get(7)?,
            expires_at: r.get(8)?,
            revoked_at: r.get(9)?,
        },
        r.get(10)?,
    ))
}

/// ADR 0017 D3: `provider/model`, optionally ending in one `*` (prefix glob). No whitespace.
fn is_model_pattern(m: &str) -> bool {
    let body = m.strip_suffix('*').unwrap_or(m);
    !body.contains('*')
        && !m.chars().any(|c| c.is_whitespace() || c.is_control())
        && body
            .split_once('/')
            .is_some_and(|(provider, _)| !provider.is_empty())
}

/// Expired at `now`? An unparseable stored expiry counts as expired (fail closed).
fn is_expired(expires_at: Option<&str>, now: Timestamp) -> bool {
    expires_at.is_some_and(|s| s.parse::<Timestamp>().map_or(true, |t| t <= now))
}

/// UTC calendar day (`YYYY-MM-DD`) of `ts`, the argument to [`VkStore::spend_since`].
#[must_use]
pub fn utc_day(ts: Timestamp) -> String {
    ts.strftime("%Y-%m-%d").to_string()
}

// ── Serving (ADR 0017 PR 2) ──────────────────────────────────────────────────────────────────

/// Every header that can carry a caller credential. Stripped from every VK request (D2).
pub const CREDENTIAL_HEADERS: [&str; 4] = [
    "authorization",
    "x-api-key",
    "x-goog-api-key",
    "x-firstpass-key",
];

/// What a path is, for VK purposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteClass {
    /// A model call: operator key injected, allow-list checked, budget admitted.
    Model(Dialect),
    /// A $0 model-route call (count tokens): operator key injected; not checked or budgeted (D3).
    Free(Dialect),
    /// Everything not listed here: a Gemini action other than generate / countTokens, an
    /// embeddings, batch or stored-response relay, and any route added later. Its spend is not
    /// metered against a key, so VK requests are refused (fail closed).
    Unmetered,
    /// The MCP gateway (`/mcp/*`): a virtual key is a model-spend credential only, so it is
    /// refused here with the opaque 401 a legacy key gets on a model route (third review).
    Mcp,
    /// Not a model route (`/v1/receipts`, `/v1/feedback`, ...): nothing injected.
    Other,
}

/// Classify a request path (the raw path, as routed). OQ2's model-call routes.
#[must_use]
pub fn route_class(path: &str) -> RouteClass {
    match path {
        "/v1/messages" => RouteClass::Model(Dialect::Anthropic),
        "/v1/messages/count_tokens" => RouteClass::Free(Dialect::Anthropic),
        "/v1/chat/completions" | "/v1/responses" => RouteClass::Model(Dialect::Openai),
        "/v1/feedback" | "/v1/capabilities" | "/v1/models" | "/v1/receipts" | "/v1/experiments"
        | "/v1/spend" => RouteClass::Other,
        p if p == "/mcp" || p.starts_with("/mcp/") => RouteClass::Mcp,
        p => match p.strip_prefix("/v1beta/models/") {
            // Classified on the DECODED segment, through the same validator the handler routes
            // and forwards with, so the raw and decoded readings cannot disagree.
            Some(rest) => {
                match crate::gemini::split_model_action(&crate::proxy::percent_decode_ascii(rest))
                    .map(|(_, a)| a)
                {
                    Some("generateContent" | "streamGenerateContent") => {
                        RouteClass::Model(Dialect::Gemini)
                    }
                    Some("countTokens") => RouteClass::Free(Dialect::Gemini),
                    _ => RouteClass::Unmetered,
                }
            }
            None => RouteClass::Unmetered,
        },
    }
}

/// The virtual key a request presents (D1).
#[derive(Debug, PartialEq, Eq)]
pub enum Presented {
    /// No `vk_` value anywhere.
    None,
    /// Exactly one distinct `vk_` value.
    One(String),
    /// Two different `vk_` values: refused (401).
    Conflict,
}

/// Find the VK in `x-firstpass-key`, `Authorization: Bearer`, `x-api-key`, `x-goog-api-key`, then
/// `?key=`: the first value starting with `vk_`. Every value is inspected, so two different VKs
/// in one request are a [`Presented::Conflict`].
#[must_use]
pub fn presented_key(headers: &HeaderMap, query: Option<&str>) -> Presented {
    let from_headers = [
        "x-firstpass-key",
        "authorization",
        "x-api-key",
        "x-goog-api-key",
    ]
    .into_iter()
    .flat_map(|h| headers.get_all(h).iter())
    .filter_map(|v| v.to_str().ok())
    .map(|v| {
        let v = v.trim();
        match v.split_once(char::is_whitespace) {
            Some((scheme, rest)) if scheme.eq_ignore_ascii_case("bearer") => rest.trim(),
            _ => v,
        }
    });
    let from_query = query
        .unwrap_or_default()
        .split('&')
        .filter_map(|pair| pair.strip_prefix("key="));
    let mut found: Option<&str> = None;
    for v in from_headers.chain(from_query) {
        if !v.starts_with(KEY_PREFIX) {
            continue;
        }
        match found {
            None => found = Some(v),
            Some(f) if f == v => {}
            Some(_) => return Presented::Conflict,
        }
    }
    found.map_or(Presented::None, |v| Presented::One(v.to_owned()))
}

/// The query a VK request may keep. On model routes only `alt` survives (Gemini streaming needs
/// `alt=sse`; nothing else is forwarded), so no spelling of `key=` (or `access_token=`) can carry
/// a caller credential upstream. Elsewhere only `key` is removed.
fn scrub_query(q: &str, model_route: bool) -> String {
    q.split('&')
        .filter(|pair| {
            let name = pair.split_once('=').map_or(*pair, |(n, _)| n);
            if model_route {
                name == "alt"
            } else {
                !pair.is_empty() && name != "key"
            }
        })
        .collect::<Vec<_>>()
        .join("&")
}

/// D2: strip every caller credential (all [`CREDENTIAL_HEADERS`] and the `key` query parameter),
/// then inject the operator key for this inbound path only.
///
/// # Errors
/// [`ProxyError::CredentialUnavailable`] when the path needs an operator key that is not set
/// (the request must not be forwarded); [`ProxyError::BadRequest`] if the URI cannot be rebuilt.
pub fn rewrite_credentials(req: &mut Request, keys: &OperatorKeys) -> Result<(), ProxyError> {
    let class = route_class(req.uri().path());
    for h in CREDENTIAL_HEADERS {
        req.headers_mut().remove(h);
    }
    if let Some(q) = req.uri().query() {
        let q = scrub_query(q, class != RouteClass::Other);
        let path = req.uri().path();
        let pq = if q.is_empty() {
            path.to_owned()
        } else {
            format!("{path}?{q}")
        };
        let mut parts = req.uri().clone().into_parts();
        parts.path_and_query = Some(
            pq.parse()
                .map_err(|_| ProxyError::BadRequest("malformed request uri".to_owned()))?,
        );
        *req.uri_mut() = Uri::from_parts(parts)
            .map_err(|_| ProxyError::BadRequest("malformed request uri".to_owned()))?;
    }
    let dialect = match class {
        RouteClass::Model(d) | RouteClass::Free(d) => d,
        RouteClass::Unmetered | RouteClass::Mcp | RouteClass::Other => return Ok(()),
    };
    let (name, value) = match dialect {
        Dialect::Anthropic => (
            header::HeaderName::from_static("x-api-key"),
            keys.anthropic.clone(),
        ),
        Dialect::Openai => (
            header::AUTHORIZATION,
            keys.openai.as_ref().map(|k| format!("Bearer {k}")),
        ),
        Dialect::Gemini => (
            header::HeaderName::from_static("x-goog-api-key"),
            keys.gemini.clone(),
        ),
    };
    let mut value = value
        .and_then(|v| HeaderValue::from_str(&v).ok())
        .ok_or(ProxyError::CredentialUnavailable)?;
    value.set_sensitive(true);
    req.headers_mut().insert(name, value);
    Ok(())
}

/// The inbound model API of a VK request, for the per-API checks in the handlers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Api {
    /// `POST /v1/messages`.
    Messages,
    /// `POST /v1/chat/completions`.
    Chat,
    /// `POST /v1/responses`.
    Responses,
    /// `POST /v1beta/models/{model}:generateContent` / `streamGenerateContent`.
    Gemini,
}

impl Api {
    /// The allow-list provider prefix of the inbound model.
    #[must_use]
    pub fn provider(self) -> &'static str {
        match self {
            Api::Messages => "anthropic",
            Api::Chat | Api::Responses => "openai",
            Api::Gemini => "gemini",
        }
    }

    /// The price-table provider prefix of the inbound model.
    #[must_use]
    pub fn price_prefix(self) -> &'static str {
        match self {
            Api::Gemini => "google",
            other => other.provider(),
        }
    }
}

/// `anthropic-beta` flags a VK request may send (finding 4). Each only changes wire format,
/// identification, or token accounting the receipt already prices; none enables a server-side
/// tool or a price tier the table lacks (excluded, e.g.: `context-1m-*`, `code-execution-*`,
/// `mcp-client-*`, `web-fetch-*`, `files-api-*`, `computer-use-*`).
pub const ALLOWED_ANTHROPIC_BETAS: &[&str] = &[
    "claude-code-20250219",
    "interleaved-thinking-2025-05-14",
    "fine-grained-tool-streaming-2025-05-14",
    "token-efficient-tools-2025-02-19",
    "prompt-caching-2024-07-31",
    "output-128k-2025-02-19",
];

/// Finding 4: keep only [`ALLOWED_ANTHROPIC_BETAS`] in `anthropic-beta`; drop the header when
/// none remain. A dropped flag disables a feature; the upstream refuses a body that needs it.
pub fn filter_anthropic_beta(headers: &mut HeaderMap) {
    let kept: Vec<&str> = headers
        .get_all("anthropic-beta")
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .map(str::trim)
        .filter(|b| ALLOWED_ANTHROPIC_BETAS.contains(b))
        .collect();
    let value = (!kept.is_empty())
        .then(|| HeaderValue::from_str(&kept.join(",")).ok())
        .flatten();
    headers.remove("anthropic-beta");
    if let Some(v) = value {
        headers.insert("anthropic-beta", v);
    }
}

/// A VK request is paid with the operator's OpenAI key, so the caller has no say in the
/// organization or project it bills or the betas it turns on.
pub fn strip_openai_scope(headers: &mut HeaderMap) {
    for name in crate::upstream::OPENAI_SCOPE_HEADERS {
        headers.remove(name);
    }
}

/// Finding B: a VK model request body must be ONE unambiguous JSON object. `Err` (400) for
/// invalid JSON, a non-object, or a duplicate key at any depth: serde keeps the last duplicate
/// while a typed parse fails on it, so the proxy and the upstream could read different bodies.
/// Keys are compared after unescaping (`"to\u006fls"` is `"tools"`).
///
/// # Errors
/// The reason, for the 400 body.
pub fn unambiguous_object(body: &[u8]) -> Result<(), &'static str> {
    use serde::de::{self, MapAccess, SeqAccess, Visitor};
    struct NoDup;
    impl<'de> serde::Deserialize<'de> for NoDup {
        fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            d.deserialize_any(NoDupVisitor)
        }
    }
    struct NoDupVisitor;
    impl<'de> Visitor<'de> for NoDupVisitor {
        type Value = NoDup;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("JSON")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<NoDup, A::Error> {
            let mut seen = std::collections::HashSet::new();
            while let Some(k) = map.next_key::<String>()? {
                if !seen.insert(k) {
                    return Err(de::Error::custom("duplicate key"));
                }
                map.next_value::<NoDup>()?;
            }
            Ok(NoDup)
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<NoDup, A::Error> {
            while seq.next_element::<NoDup>()?.is_some() {}
            Ok(NoDup)
        }
        fn visit_bool<E>(self, _: bool) -> Result<NoDup, E> {
            Ok(NoDup)
        }
        fn visit_i64<E>(self, _: i64) -> Result<NoDup, E> {
            Ok(NoDup)
        }
        fn visit_u64<E>(self, _: u64) -> Result<NoDup, E> {
            Ok(NoDup)
        }
        fn visit_f64<E>(self, _: f64) -> Result<NoDup, E> {
            Ok(NoDup)
        }
        fn visit_str<E>(self, _: &str) -> Result<NoDup, E> {
            Ok(NoDup)
        }
        fn visit_unit<E>(self) -> Result<NoDup, E> {
            Ok(NoDup)
        }
    }
    if !body.trim_ascii_start().starts_with(b"{") {
        return Err("the request body must be a JSON object");
    }
    let mut de = serde_json::Deserializer::from_slice(body);
    serde::Deserialize::deserialize(&mut de)
        .and_then(|NoDup| de.end())
        .map_err(|_| "the request body must be valid JSON with no duplicate keys")?;
    Ok(())
}

/// Top-level fields a VK request may carry, per API (third review, must-fix 1). An allow-list:
/// an upstream field this proxy has not reviewed (a new hosted feature, a by-reference input, an
/// output modality) is refused until it is, because the raw body is carried to the provider
/// (`openai_wire_body`, `anthropic_wire_body`) and the floor bounds only what it can see.
const MESSAGES_FIELDS: &[&str] = &[
    "model",
    "messages",
    "system",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "stream",
    "tools",
    "tool_choice",
    "metadata",
    "thinking",
    "service_tier",
];
const CHAT_FIELDS: &[&str] = &[
    "model",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "n",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "metadata",
    "user",
    "reasoning_effort",
    "service_tier",
    "store",
    "prompt_cache_key",
];
const RESPONSES_FIELDS: &[&str] = &[
    "model",
    "input",
    "instructions",
    "max_output_tokens",
    "temperature",
    "top_p",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "text",
    "reasoning",
    "metadata",
    "client_metadata",
    "user",
    "service_tier",
    "store",
    "include",
    "prompt_cache_key",
];
const GEMINI_FIELDS: &[&str] = &[
    "contents",
    "systemInstruction",
    "generationConfig",
    "tools",
    "toolConfig",
    "safetySettings",
];
/// One level down: `[parent, allowed keys]`, checked when the parent is present.
const NESTED_FIELDS: &[(&str, &[&str])] = &[
    (
        "stream_options",
        &[
            "include_usage",
            "include_obfuscation",
            "reasoning_summary_delivery",
        ],
    ),
    ("reasoning", &["effort", "summary", "generate_summary"]),
    ("thinking", &["type", "budget_tokens"]),
    ("text", &["format", "verbosity"]),
    (
        "generationConfig",
        &[
            "temperature",
            "topP",
            "topK",
            "maxOutputTokens",
            "stopSequences",
            "candidateCount",
            "seed",
            "presencePenalty",
            "frequencyPenalty",
            "responseMimeType",
            "responseSchema",
            "responseJsonSchema",
            "thinkingConfig",
        ],
    ),
];
const THINKING_CONFIG_FIELDS: &[&str] = &["thinkingBudget", "includeThoughts", "thinkingLevel"];
/// Gemini subtrees that hold caller data (call arguments, function results, JSON schemas), whose
/// key names mean nothing to the provider: exempt from the camelCase rule.
const GEMINI_OPAQUE: &[&str] = &[
    "args",
    "response",
    "parameters",
    "parametersJsonSchema",
    "responseSchema",
    "responseJsonSchema",
];
/// Input tokens added to the floor per inline image (third review, item 7). Chosen, not derived:
/// the repo has no image-token table. An image costs tokens by pixel count, not body bytes, so a
/// small base64 image can cost more tokens than bytes; 2,000 is above Anthropic's ~1,600-token
/// cap for a resized image and OpenAI's high-detail tiles for common sizes.
pub const IMAGE_INPUT_TOKENS: u64 = 2_000;

/// Refuse a VK request this proxy cannot price or bound. `Err` names what was refused (400);
/// `Ok` is the number of inline images, which [`floors`] surcharges. Allow-lists, so anything
/// new is refused until reviewed; fails closed on a body it cannot read.
///
/// - Third review: only the reviewed top-level fields per API ([`MESSAGES_FIELDS`] ...) and,
///   one level down, [`NESTED_FIELDS`]; `n` / `candidateCount` other than 1, `store: true`,
///   `include` other than encrypted reasoning, `service_tier` other than the standard one; for
///   Gemini, any snake_case key outside opaque subtrees (the API also accepts proto field names,
///   so `cached_content` / `file_data` would otherwise walk past the camelCase checks).
/// - Finding 4: only client-executed tools. A server-side tool (web search, code execution,
///   hosted file search, MCP connectors, Gemini grounding...) is billed outside token usage.
/// - Finding F and item 7: inputs that cost tokens without body bytes ([`by_reference`]).
///
/// # Errors
/// The first offending field, tool type or input.
pub fn inspect(api: Api, body: &[u8]) -> Result<u64, String> {
    use serde_json::Value;
    let v: Value =
        serde_json::from_slice(body).map_err(|_| "a body that is not valid JSON".to_owned())?;
    let Some(obj) = v.as_object() else {
        return Err("a body that is not a JSON object".to_owned());
    };
    let fields = match api {
        Api::Messages => MESSAGES_FIELDS,
        Api::Chat => CHAT_FIELDS,
        Api::Responses => RESPONSES_FIELDS,
        Api::Gemini => GEMINI_FIELDS,
    };
    only(obj, fields, "")?;
    for (parent, allowed) in NESTED_FIELDS {
        if let Some(sub) = present(obj, parent) {
            let sub = sub
                .as_object()
                .ok_or_else(|| format!("`{parent}` that is not an object"))?;
            only(sub, allowed, parent)?;
        }
    }
    let gen_cfg = present(obj, "generationConfig").and_then(Value::as_object);
    if let Some(t) = gen_cfg.and_then(|g| present(g, "thinkingConfig")) {
        let t = t
            .as_object()
            .ok_or_else(|| "`thinkingConfig` that is not an object".to_owned())?;
        only(t, THINKING_CONFIG_FIELDS, "generationConfig.thinkingConfig")?;
    }
    for (name, n) in [
        ("n", present(obj, "n")),
        (
            "generationConfig.candidateCount",
            gen_cfg.and_then(|g| present(g, "candidateCount")),
        ),
    ] {
        if n.is_some_and(|n| n.as_u64() != Some(1)) {
            return Err(format!("`{name}` other than 1"));
        }
    }
    if present(obj, "store").is_some_and(|s| s.as_bool() != Some(false)) {
        return Err("`store` other than false".to_owned());
    }
    if let Some(inc) = present(obj, "include")
        && !inc.as_array().is_some_and(|a| {
            a.iter()
                .all(|i| i.as_str() == Some("reasoning.encrypted_content"))
        })
    {
        return Err(format!("`include` {inc}"));
    }
    let standard = if api == Api::Messages {
        "standard_only"
    } else {
        "default"
    };
    if let Some(t) = present(obj, "service_tier")
        && t.as_str() != Some(standard)
    {
        return Err(format!("`service_tier` {t}"));
    }
    let tools = match present(obj, "tools") {
        None => &[][..],
        Some(Value::Array(a)) => a.as_slice(),
        Some(_) => return Err("`tools` that is not an array".to_owned()),
    };
    for tool in tools {
        let ty = tool.get("type").and_then(Value::as_str);
        let ok = match api {
            Api::Messages => match ty {
                None | Some("custom") => true,
                Some(t) => t.starts_with("bash_") || t.starts_with("text_editor_"),
            },
            Api::Chat => matches!(ty, Some("function" | "custom")),
            Api::Responses => matches!(
                ty,
                Some("function" | "custom" | "local_shell" | "shell" | "apply_patch")
            ),
            Api::Gemini => tool
                .as_object()
                .is_some_and(|o| o.keys().all(|k| k == "functionDeclarations")),
        };
        if !ok {
            let gemini_key = tool
                .as_object()
                .and_then(|o| o.keys().find(|k| *k != "functionDeclarations"));
            let name = match (api, ty) {
                (Api::Gemini, _) => gemini_key.map_or("tools", String::as_str),
                (_, Some(t)) => t,
                (_, None) => "untyped tool",
            };
            return Err(format!("server-side tool `{name}`"));
        }
    }
    if api == Api::Gemini {
        camel_case_only(&v)?;
    }
    let mut images = 0;
    by_reference(&v, &mut images)?;
    Ok(images)
}

/// `obj[key]`, treating JSON `null` as absent (as the providers do).
fn present<'a>(
    obj: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<&'a serde_json::Value> {
    obj.get(key).filter(|v| !v.is_null())
}

/// The first non-null key of `obj` not in `allowed`, named with its `parent` path.
fn only(
    obj: &serde_json::Map<String, serde_json::Value>,
    allowed: &[&str],
    parent: &str,
) -> Result<(), String> {
    match obj
        .iter()
        .find(|(k, v)| !v.is_null() && !allowed.contains(&k.as_str()))
    {
        Some((k, _)) if parent.is_empty() => Err(format!("`{k}`")),
        Some((k, _)) => Err(format!("`{parent}.{k}`")),
        None => Ok(()),
    }
}

/// Must-fix 2: a Gemini body spelled only in camelCase. The API also accepts proto (snake_case)
/// field names, so `cached_content`, `file_data.file_uri` or `generation_config` would carry the
/// same meaning past every camelCase check. Opaque subtrees ([`GEMINI_OPAQUE`]) are exempt.
fn camel_case_only(v: &serde_json::Value) -> Result<(), String> {
    use serde_json::Value;
    match v {
        Value::Array(a) => a.iter().try_for_each(camel_case_only),
        Value::Object(o) => o.iter().try_for_each(|(k, x)| {
            if k.contains('_') {
                Err(format!("`{k}` (a snake_case Gemini field name)"))
            } else if GEMINI_OPAQUE.contains(&k.as_str()) {
                Ok(())
            } else {
                camel_case_only(x)
            }
        }),
        _ => Ok(()),
    }
}

/// Finding F and item 7: inputs that cost tokens without (enough) body bytes, anywhere in the
/// body except inside schemas and tool arguments (caller data whose key names mean nothing to
/// the provider). Refused: by-reference inputs (file ids, remote URLs, Responses
/// `item_reference`), unpriced cache TTLs, inline audio and video. Inline images are counted into
/// `images` for the floor's per-image surcharge.
fn by_reference(v: &serde_json::Value, images: &mut u64) -> Result<(), String> {
    use serde_json::Value;
    let s = |v: &Value| v.as_str().map(str::to_owned);
    match v {
        Value::Array(a) => a.iter().try_for_each(|x| by_reference(x, images)),
        Value::Object(o) => {
            let ty = o.get("type").and_then(Value::as_str);
            match ty {
                Some("image" | "image_url" | "input_image") => *images += 1,
                Some(
                    t @ ("input_audio" | "audio" | "input_video" | "video" | "video_url"
                    | "item_reference"),
                ) => return Err(format!("input type `{t}`")),
                _ => {}
            }
            for (k, x) in o {
                match k.as_str() {
                    "input_schema"
                    | "parameters"
                    | "functionDeclarations"
                    | "response_format"
                    | "responseSchema"
                    | "responseJsonSchema"
                    | "arguments"
                    | "args" => {}
                    "input" if ty == Some("tool_use") => {}
                    "file_id" | "file_url" | "fileData" | "fileUri" => {
                        return Err(format!("by-reference input `{k}`"));
                    }
                    "source"
                        if matches!(
                            x.get("type").and_then(Value::as_str),
                            Some("url" | "file")
                        ) =>
                    {
                        return Err("by-reference `source`".to_owned());
                    }
                    "image_url"
                        if s(x)
                            .or_else(|| x.get("url").and_then(s))
                            .is_some_and(|u| !u.starts_with("data:")) =>
                    {
                        return Err("a remote `image_url`".to_owned());
                    }
                    "cache_control" if x.get("ttl").is_some_and(|t| t.as_str() != Some("5m")) => {
                        return Err("a prompt-cache ttl other than 5m".to_owned());
                    }
                    "inlineData" => {
                        let mime = x.get("mimeType").and_then(Value::as_str).unwrap_or("");
                        if mime.starts_with("image/") {
                            *images += 1;
                        } else if !(mime == "application/pdf" || mime.starts_with("text/")) {
                            return Err(format!("inline `{mime}` data"));
                        }
                    }
                    _ => by_reference(x, images)?,
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// D3: is `model` covered by `allowed`? Both sides drop `@effort`/`@batch`; a pattern ending in
/// `*` is a prefix glob. An empty list allows everything.
#[must_use]
pub fn model_allowed(allowed: &[String], model: &str) -> bool {
    let (m, _, _) = firstpass_core::cost::split_rung(model);
    allowed.is_empty()
        || allowed.iter().any(|p| {
            let (p, _, _) = firstpass_core::cost::split_rung(p);
            p.strip_suffix('*')
                .map_or(m == p, |prefix| m.starts_with(prefix))
        })
}

/// Where a rung's credential comes from in VK mode.
enum Cred<'a> {
    /// The operator key of this dialect (`config.operator_keys`).
    Injected(Dialect),
    /// The provider's own env vars; any one that is set will do.
    Env(Vec<&'a str>),
    /// Not an API key at all (Bedrock SigV4, Vertex OAuth).
    OwnChain,
    /// Nothing: an unknown provider id.
    Missing,
}

fn rung_cred<'a>(rung: &str, providers: &'a [ProviderDef]) -> Cred<'a> {
    let pid = rung.split('/').next().unwrap_or_default();
    // The last block with an id is the one requests use.
    if let Some(def) = providers.iter().rev().find(|p| p.id == pid) {
        return match def.auth {
            AuthScheme::ApiKey | AuthScheme::AzureApiKey => Cred::Env(def.key_envs().collect()),
            AuthScheme::AwsSigv4 | AuthScheme::GcpOauth => Cred::OwnChain,
        };
    }
    match pid {
        "anthropic" => Cred::Injected(Dialect::Anthropic),
        "openai" => Cred::Injected(Dialect::Openai),
        _ => BUILTIN_OPENAI_COMPATIBLE
            .iter()
            .find(|(id, _, _)| *id == pid)
            .map_or(Cred::Missing, |(_, _, env)| Cred::Env(vec![env])),
    }
}

/// D2 (c): the first rung of `route` (or its challenger) that would reach its upstream with no
/// credential in VK mode, if any. THE one predicate: startup ([`validate_config`]) and every
/// enforce request ([`crate::proxy`]'s `enforce_auth`) call it, so they cannot disagree. A
/// built-in `anthropic`/`openai` rung uses the operator key of ITS dialect on every inbound path
/// (the enforce `Auth` carries all of them; each provider client reads only its own field).
#[must_use]
pub fn uncredentialed_rung<'r>(
    route: &'r firstpass_core::config::Route,
    providers: &[ProviderDef],
    keys: &OperatorKeys,
    env: impl Fn(&str) -> Option<String>,
) -> Option<&'r str> {
    route
        .ladder
        .iter()
        .chain(route.challenger.iter().flat_map(|c| c.ladder.iter()))
        .map(String::as_str)
        .find(|rung| !match rung_cred(rung, providers) {
            Cred::Injected(Dialect::Anthropic) => keys.anthropic.is_some(),
            Cred::Injected(Dialect::Openai) => keys.openai.is_some(),
            Cred::Injected(Dialect::Gemini) => keys.gemini.is_some(),
            Cred::Env(names) => names
                .iter()
                .any(|e| env(e).is_some_and(|v| !v.trim().is_empty())),
            Cred::OwnChain => true,
            Cred::Missing => false,
        })
}

/// Startup rules for VK mode (D1, D2 (a)-(c), OQ3). Fail closed: any violation refuses to start.
/// `env` reads the env vars named by `api_key_env` (a seam so tests never touch process env).
///
/// # Errors
/// [`ConfigError::VirtualKeys`] naming the first violated rule.
pub fn validate_config(
    config: &ProxyConfig,
    env: impl Fn(&str) -> Option<String>,
) -> Result<(), ConfigError> {
    let fail = |m: String| Err(ConfigError::VirtualKeys(m));
    if !config.require_auth {
        return fail("FIRSTPASS_VIRTUAL_KEYS requires FIRSTPASS_REQUIRE_AUTH=1".to_owned());
    }
    if config.receipts_mode != ReceiptsMode::Durable {
        return fail(
            "FIRSTPASS_VIRTUAL_KEYS requires FIRSTPASS_RECEIPTS=durable (a dropped receipt is \
             spend a restart forgets)"
                .to_owned(),
        );
    }
    if let Some(t) = config
        .tenant_keys
        .tenant_ids()
        .find(|t| t.starts_with(KEY_PREFIX))
    {
        return fail(format!(
            "tenant id {t:?} in FIRSTPASS_TENANT_KEYS starts with {KEY_PREFIX:?}, which is reserved \
             for virtual keys"
        ));
    }
    let Some(routing) = config.routing.as_ref() else {
        return Ok(());
    };
    if let Some(p) = routing
        .providers
        .iter()
        .find(|p| p.auth == AuthScheme::ApiKey && p.key_envs().next().is_none())
    {
        return fail(format!(
            "[[provider]] {:?} has no api_key_env: with virtual keys every rung needs a key \
             of its own. Set api_key_env (or api_key_envs)",
            p.id
        ));
    }
    for (i, route) in routing.routes.iter().enumerate() {
        if let Some(rung) =
            uncredentialed_rung(route, &routing.providers, &config.operator_keys, &env)
        {
            return fail(format!(
                "route[{i}] rung {rung:?} has no credential: set its provider's API key env var"
            ));
        }
    }
    Ok(())
}

/// Output tokens assumed for a VK request that names no output cap (finding 2c). Fixed rather than
/// per model: there is no model-limit table, and an operator who needs a different bound can have
/// callers send `max_tokens`.
pub const DEFAULT_MAX_OUTPUT_TOKENS: u64 = 32_768;

/// The conservative worst-case USD cost of ONE call to each of `models` for this request
/// (finding 2c): every body byte counted as an input token (text tokenizes at well under one token
/// per byte) plus the request's output cap (`max_tokens` / `max_completion_tokens` /
/// `max_output_tokens` / `generationConfig.maxOutputTokens`, the largest present, else
/// [`DEFAULT_MAX_OUTPUT_TOKENS`]) at the output rate, plus [`IMAGE_INPUT_TOKENS`] per inline
/// image (`images`, from [`inspect`]). A thinking budget: Anthropic's `thinking.budget_tokens`
/// is billed inside `max_tokens` (the larger of the two is used, covering interleaved thinking
/// where the budget may exceed it); Gemini's `thinkingConfig.thinkingBudget` is added on top
/// (`-1`, dynamic, adds [`DEFAULT_MAX_OUTPUT_TOKENS`]), since the repo cannot show that Gemini
/// counts thoughts inside `maxOutputTokens`. All of it once per answer asked for (`n`,
/// `candidateCount`).
///
/// # Errors
/// Fails closed (finding B), naming the reason: an output cap that is not a non-negative integer,
/// or a body that is not a JSON object. A model with no price gets no entry; calling it is refused
/// at [`Grant::dispatch`] (finding F: an unpriced call would be recorded at $0).
pub fn floors<'a>(
    prices: &firstpass_core::cost::PriceTable,
    models: impl Iterator<Item = &'a str>,
    body: &[u8],
    images: u64,
) -> Result<HashMap<String, f64>, String> {
    Ok(floors_at(prices, models, body, images, output_cap(body)?))
}

/// Answers one request is taken to ask for at most, on a receipt that no cap stands behind.
// ponytail: an assumption, not a vendor's limit. It bounds an estimate nobody is charged by.
const MOST_ANSWERS: u64 = 128;

/// The output a receipt counts for a call whose usage was never read and that **no cap holds**:
/// [`output_cap`], with no answer longer than the largest window of any model in the bundled catalog
/// and no more than [`MOST_ANSWERS`] answers. A cap never uses this: there a request that asks for
/// more than fits is refused, not cut down, and is charged what it reserved.
///
/// # Errors
/// As [`floors`].
// ponytail: one bound for every model. Per model if such a receipt ever needs to be closer.
pub(crate) fn unread_output(body: &[u8]) -> Result<u64, String> {
    let longest = firstpass_core::catalog::entries()
        .iter()
        .filter_map(|e| e.context_window.max(e.max_output))
        .max()
        .unwrap_or(u64::MAX);
    output_cap_within(body, longest, MOST_ANSWERS)
}

/// What a receipt says one call to `model` may have cost when its usage was never read: its
/// [`floors`] entry, or with `capped` false (no cap holds the call) that entry at [`unread_output`].
/// `None` for a model with no price or a body [`floors`] cannot read.
pub(crate) fn unread_cost(
    prices: &firstpass_core::cost::PriceTable,
    model: &str,
    body: &[u8],
    capped: bool,
) -> Option<f64> {
    let out = if capped {
        output_cap(body)
    } else {
        unread_output(body)
    };
    let floors = floors_at(prices, std::iter::once(model), body, 0, out.ok()?);
    floors.get(model).copied()
}

/// [`floors`] for a request that may be billed `out` output tokens.
fn floors_at<'a>(
    prices: &firstpass_core::cost::PriceTable,
    models: impl Iterator<Item = &'a str>,
    body: &[u8],
    images: u64,
    out: u64,
) -> HashMap<String, f64> {
    // body.len() is bytes, but long_context_threshold is in tokens.  Bytes over-count tokens
    // (UTF-8 text tokenises at well under one token per byte), so the estimate is conservative:
    // the long-context tier activates earlier than it would on real token counts.  That is the
    // safe direction for a cap — the floor overestimates cost, never underestimates it.
    // Consequence: a request that is just under the threshold in tokens but over it in bytes will
    // be priced at the tiered (higher) rate.  VK max-cost checks that reject the floor refuse such
    // a request.  This is the chosen behaviour: a key with a max-cost limit below the tiered floor
    // cannot be used for requests whose body is large in bytes even if the token count would fit
    // the base tier.  Operators can raise the key's max_cost_per_request to admit it.
    let input = u64::try_from(body.len())
        .unwrap_or(u64::MAX)
        .saturating_add(images.saturating_mul(IMAGE_INPUT_TOKENS));
    // Use cost_with_cache (zero cache traffic) so the long-context tier is applied when
    // body bytes already exceed the threshold. A floor estimated at the base rate would
    // understate the worst case and allow a cap to be passed.
    models
        .filter_map(|m| {
            prices.get(m).map(|p| {
                (
                    m.to_owned(),
                    p.cost_with_cache(firstpass_core::cost::TokenUse {
                        input,
                        output: out,
                        ..firstpass_core::cost::TokenUse::default()
                    }),
                )
            })
        })
        .collect()
}

/// The most output tokens `body` lets a vendor bill, over every answer it asks for (see [`floors`]).
/// Gemini's fields are read in both spellings its API takes; a body with both is unreadable.
///
/// # Errors
/// As [`floors`].
pub(crate) fn output_cap(body: &[u8]) -> Result<u64, String> {
    output_cap_within(body, u64::MAX, u64::MAX)
}

/// [`output_cap`] with no answer longer than `longest` tokens and no more than `most` answers.
fn output_cap_within(body: &[u8], longest: u64, most: u64) -> Result<u64, String> {
    #[derive(serde::Deserialize)]
    struct Caps {
        max_tokens: Option<u64>,
        max_completion_tokens: Option<u64>,
        max_output_tokens: Option<u64>,
        n: Option<u64>,
        thinking: Option<Thinking>,
        #[serde(rename = "generationConfig", alias = "generation_config")]
        generation_config: Option<GenCfg>,
    }
    #[derive(serde::Deserialize)]
    struct Thinking {
        budget_tokens: Option<u64>,
    }
    #[derive(serde::Deserialize)]
    struct GenCfg {
        #[serde(rename = "maxOutputTokens", alias = "max_output_tokens")]
        max_output_tokens: Option<u64>,
        #[serde(rename = "candidateCount", alias = "candidate_count")]
        candidate_count: Option<u64>,
        #[serde(rename = "thinkingConfig", alias = "thinking_config")]
        thinking_config: Option<ThinkingCfg>,
    }
    #[derive(serde::Deserialize)]
    struct ThinkingCfg {
        #[serde(rename = "thinkingBudget", alias = "thinking_budget")]
        thinking_budget: Option<i64>,
    }
    let c: Caps = serde_json::from_slice(body)
        .map_err(|_| "an output or thinking token cap that is not an integer".to_owned())?;
    let gemini_cfg = c.generation_config.as_ref();
    let out = [
        c.max_tokens,
        c.max_completion_tokens,
        c.max_output_tokens,
        gemini_cfg.and_then(|g| g.max_output_tokens),
    ]
    .into_iter()
    .flatten()
    .max()
    .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS);
    let out = out.max(c.thinking.and_then(|t| t.budget_tokens).unwrap_or(0));
    let gemini_thinking = gemini_cfg
        .and_then(|g| g.thinking_config.as_ref())
        .and_then(|t| t.thinking_budget)
        .map_or(0, |b| u64::try_from(b).unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS));
    // Each of several answers may use the whole cap.
    let answers =
        c.n.max(gemini_cfg.and_then(|g| g.candidate_count))
            .unwrap_or(1)
            .max(1);
    let each = out.saturating_add(gemini_thinking).min(longest);
    Ok(each.saturating_mul(answers.min(most)))
}

/// Per-key and per-team spend for the current UTC day, plus per-key in-flight counts (D4).
/// One lock covers both ledgers, so admission checks and reserves them atomically.
#[derive(Debug, Default)]
pub struct SpendMeter {
    inner: Mutex<Ledger>,
}

#[derive(Debug, Default)]
struct Ledger {
    day: i64,
    keys: HashMap<String, Tally>,
    teams: HashMap<String, Tally>,
    // Not day-scoped: a request admitted before 00:00 UTC is still in flight after it.
    inflight: HashMap<String, u32>,
}

impl Ledger {
    /// Monotonic, as byok: a late trace from yesterday never rolls the ledger back.
    fn roll(&mut self, today: i64) {
        if today > self.day {
            self.day = today;
            self.keys.clear();
            self.teams.clear();
        }
    }

    fn settle(&mut self, key_id: &str, tenant: &str, reserved: f64, cost: f64) {
        self.keys
            .entry(key_id.to_owned())
            .or_default()
            .settle(reserved, cost);
        self.teams
            .entry(tenant.to_owned())
            .or_default()
            .settle(reserved, cost);
    }
}

impl SpendMeter {
    /// Admit one request on `key`, reserving an estimate on the key AND the team under one lock.
    /// `None` (refuse) when either cap is reached or the estimate does not fit, the key is at
    /// `max_inflight`, the team has no budget row (`team_cap` is `None`: fail closed), or the lock
    /// is poisoned. The estimate is this key's last cost (0 with no history); the handler then
    /// tops the reservation up to the request's worst case through [`Grant::reserve_floor`] once
    /// it has the body (findings 2d, C).
    #[must_use]
    pub fn admit(
        self: &Arc<Self>,
        key: &KeyRecord,
        team_cap: Option<f64>,
        now: Timestamp,
    ) -> Option<Grant> {
        let team_cap = team_cap?;
        let mut g = self.inner.lock().ok()?;
        let day = crate::shadow::day_of(now);
        g.roll(day);
        if g.inflight.get(&key.key_id).copied().unwrap_or(0) >= key.max_inflight {
            return None;
        }
        let k = g.keys.get(&key.key_id).copied().unwrap_or_default();
        let t = g.teams.get(&key.tenant).copied().unwrap_or_default();
        // Per key (finding C): another key's or team's history says nothing about this request.
        let est = k.last_cost;
        if overdraws(&k, key.daily_usd, est) || overdraws(&t, team_cap, est) {
            return None;
        }
        g.keys.entry(key.key_id.clone()).or_default().reserved += est;
        g.teams.entry(key.tenant.clone()).or_default().reserved += est;
        *g.inflight.entry(key.key_id.clone()).or_insert(0) += 1;
        Some(Grant {
            key_id: key.key_id.clone(),
            tenant: key.tenant.clone(),
            allowed_models: key.allowed_models.clone(),
            key_cap: key.daily_usd,
            team_cap,
            day,
            reserved: AtomicU64::new(est.to_bits()),
            floors: Mutex::default(),
            dispatched: Mutex::default(),
            partial: AtomicBool::new(false),
            settled: AtomicBool::new(false),
            meter: Arc::clone(self),
            shared: None,
        })
    }

    /// Boot re-seed: add `usd` already spent today by `key_id` (and so by `tenant`). Spend only:
    /// a day's total is not a per-request cost, so it never becomes an admission estimate.
    pub fn seed(&self, key_id: &str, tenant: &str, usd: f64, now: Timestamp) {
        if let Ok(mut g) = self.inner.lock() {
            g.roll(crate::shadow::day_of(now));
            let usd = billable(usd);
            g.keys.entry(key_id.to_owned()).or_default().spent += usd;
            g.teams.entry(tenant.to_owned()).or_default().spent += usd;
        }
    }

    /// `(spent, reserved, in_flight)` for a key today; for tests and diagnostics.
    #[must_use]
    pub fn key_usage(&self, key_id: &str) -> (f64, f64, u32) {
        self.inner.lock().map_or((0.0, 0.0, 0), |g| {
            let t = g.keys.get(key_id).copied().unwrap_or_default();
            (
                t.spent,
                t.reserved,
                g.inflight.get(key_id).copied().unwrap_or(0),
            )
        })
    }

    /// `(spent, reserved)` for a team today.
    #[must_use]
    pub fn team_usage(&self, tenant: &str) -> (f64, f64) {
        self.inner.lock().map_or((0.0, 0.0), |g| {
            let t = g.teams.get(tenant).copied().unwrap_or_default();
            (t.spent, t.reserved)
        })
    }
}

/// The VK admission rule (finding D): refuse when the cap is reached or `add` would overdraw it,
/// INCLUDING with nothing committed (unlike BYOK's [`Tally::refuses`]): a request whose worst case
/// exceeds the whole daily cap is never admitted.
fn overdraws(t: &Tally, cap: f64, add: f64) -> bool {
    let committed = t.spent + t.reserved;
    committed >= cap || committed + add > cap
}

/// Per-model worst cases of one request, set by the handler ([`Grant::reserve_floor`]).
#[derive(Debug, Default)]
struct Floors {
    by_model: HashMap<String, f64>,
    inbound: Option<String>,
}

/// An admitted VK request. Holds its reservation and one in-flight slot until the last `Arc` is
/// dropped; [`Grant::debit`] converts the reservation into the charge.
///
/// One rule (ADR 0017 notes, second review): every upstream call is recorded as it is sent
/// ([`Grant::dispatch`]) with its model's floor, and a call that real usage does not prove is
/// charged that floor. "Unknown" is never $0.
#[derive(Debug)]
pub struct Grant {
    key_id: String,
    tenant: String,
    allowed_models: Vec<String>,
    key_cap: f64,
    team_cap: f64,
    /// The UTC day the reservation was taken on (finding J).
    day: i64,
    /// f64 bits; written only under the ledger lock.
    reserved: AtomicU64,
    floors: Mutex<Floors>,
    /// The floor of every upstream call sent so far; drained by the first debit.
    dispatched: Mutex<Vec<f64>>,
    /// A stream ended without final usage (dropped, cut short, or never reported).
    partial: AtomicBool,
    settled: AtomicBool,
    meter: Arc<SpendMeter>,
    /// Several replicas: the ledger is the shared store and `meter` is not used.
    shared: Option<Held>,
}

/// A grant's side of the shared ledger (ADR 0025).
#[derive(Debug)]
struct Held {
    cluster: Arc<crate::shared::Cluster>,
    /// Names the reservation.
    id: String,
    max_inflight: u32,
    /// The shared store said yes. Without it nothing may be sent.
    admitted: AtomicBool,
    /// What the receipts written so far cost. Reported when the grant is dropped.
    charged: Mutex<f64>,
}

/// The ledger charged `surcharge` USD of floors above the receipt's `receipt`: the daily ledger
/// now exceeds the sum of receipts by this much. The metric is the reconciliation.
fn surcharged(key_id: &str, receipt: f64, surcharge: f64) {
    // A USD total, as `firstpass_gate_cost_usd_total`: counters are integers.
    metrics::gauge!("firstpass_vk_floor_surcharge_usd_total").increment(surcharge);
    tracing::warn!(
        key_id,
        receipt_usd = receipt,
        surcharge_usd = surcharge,
        "virtual key charged a floor surcharge above its receipt (usage unknown)"
    );
}

fn load(a: &AtomicU64) -> f64 {
    f64::from_bits(a.load(Ordering::Acquire))
}

impl Grant {
    /// The key this request spends for.
    #[must_use]
    pub fn key_id(&self) -> &str {
        &self.key_id
    }

    /// Does the key's allow-list cover every model in `models`? (`true` for an empty list.)
    #[must_use]
    pub fn allows<'a>(&self, mut models: impl Iterator<Item = &'a str>) -> bool {
        self.allowed_models.is_empty() || models.all(|m| model_allowed(&self.allowed_models, m))
    }

    /// Whether the allow-list is empty (any model).
    #[must_use]
    pub fn any_model(&self) -> bool {
        self.allowed_models.is_empty()
    }

    /// Record this request's per-model worst cases (`model -> floor`, `inbound` naming the
    /// observe model) and top the reservation up to `max(admission estimate, Σ floors)` against
    /// both caps (findings C, D). `false`: it does not fit, refuse with 402.
    #[must_use]
    pub fn reserve_floor(&self, by_model: HashMap<String, f64>, inbound: Option<String>) -> bool {
        self.reserve_floor_under(by_model, inbound, self.team_cap)
    }

    /// [`Grant::reserve_floor`] against `team_cap` where that is lower than the cap this grant was
    /// admitted under.
    fn reserve_floor_under(
        &self,
        by_model: HashMap<String, f64>,
        inbound: Option<String>,
        team_cap: f64,
    ) -> bool {
        let team_cap = billable(team_cap).min(self.team_cap);
        let total: f64 = by_model.values().sum();
        // A worst case that is no number is not $0: nothing can be reserved for it.
        if !total.is_finite() {
            return false;
        }
        let Ok(mut g) = self.meter.inner.lock() else {
            return false;
        };
        if let Ok(mut f) = self.floors.lock() {
            *f = Floors { by_model, inbound };
        } else {
            return false;
        }
        let add = (total - load(&self.reserved)).max(0.0);
        let k = g.keys.get(&self.key_id).copied().unwrap_or_default();
        let t = g.teams.get(&self.tenant).copied().unwrap_or_default();
        if overdraws(&k, self.key_cap, add) || overdraws(&t, team_cap, add) {
            return false;
        }
        g.keys.entry(self.key_id.clone()).or_default().reserved += add;
        g.teams.entry(self.tenant.clone()).or_default().reserved += add;
        self.reserved
            .store((load(&self.reserved) + add).to_bits(), Ordering::Release);
        true
    }

    /// [`Grant::reserve_floor`] against whichever ledger this grant spends from. `false`: refuse
    /// with 402.
    ///
    /// # Errors
    /// The shared store did not say yes or no: refuse, nothing may be sent.
    pub async fn reserve(
        &self,
        by_model: HashMap<String, f64>,
        inbound: Option<String>,
    ) -> Result<bool, ProxyError> {
        use crate::shared::Reserved;
        let Some(h) = &self.shared else {
            return Ok(self.reserve_floor(by_model, inbound));
        };
        let total: f64 = by_model.values().sum();
        match self.floors.lock() {
            Ok(mut f) => *f = Floors { by_model, inbound },
            Err(_) => return Ok(false),
        }
        let limits = (self.key_cap, self.team_cap, h.max_inflight);
        let reserve = h
            .cluster
            .reserve(&h.id, &self.key_id, &self.tenant, total, limits);
        match reserve.await {
            Ok(Reserved::Yes) => {
                h.admitted.store(true, Ordering::Release);
                Ok(true)
            }
            Ok(Reserved::Full) => Ok(false),
            Ok(Reserved::Revoked) => Err(ProxyError::Unauthorized),
            Err(e) => Err(unavailable(&e)),
        }
    }

    /// Record an upstream call to `model` (a ladder rung, or `None` for the observe call to the
    /// inbound model) just before it is sent. Its floor is charged unless the receipt proves its
    /// usage. A rung missing from the floors is charged the largest floor this request has.
    /// `false` (nothing recorded; the caller must not send): the observe call's model has no
    /// price (finding F), or the grant's state is poisoned.
    #[must_use]
    pub fn dispatch(&self, model: Option<&str>) -> bool {
        if let Some(h) = &self.shared
            && !h.admitted.load(Ordering::Acquire)
        {
            return false;
        }
        let Some(floor) = self.floor_of(model) else {
            return false;
        };
        self.dispatched.lock().map(|mut d| d.push(floor)).is_ok()
    }

    /// The floor a call to `model` is recorded at (see [`Grant::dispatch`]); `None` for an
    /// unpriced observe model or poisoned state.
    pub(crate) fn floor_of(&self, model: Option<&str>) -> Option<f64> {
        let f = self.floors.lock().ok()?;
        let floor = match model {
            Some(m) => f
                .by_model
                .get(m)
                .copied()
                .unwrap_or_else(|| f.by_model.values().copied().fold(0.0, f64::max)),
            None => *f.inbound.as_ref().and_then(|m| f.by_model.get(m))?,
        };
        Some(billable(floor))
    }

    /// A dispatched call to `model` got a complete HTTP 4xx answer: the provider rejected it and
    /// does not bill it, so it is proven at $0 and its floor is no longer charged. 5xx is not
    /// (generation may have run).
    pub fn rejected(&self, model: Option<&str>) {
        let Some(floor) = self.floor_of(model) else {
            return;
        };
        if let Ok(mut d) = self.dispatched.lock()
            && let Some(i) = d.iter().position(|x| x.to_bits() == floor.to_bits())
        {
            d.swap_remove(i);
        }
    }

    /// The response ended without usable final usage: [`Grant::debit`] charges the floor.
    pub fn mark_partial(&self) {
        self.partial.store(true, Ordering::Release);
    }

    /// The floors of dispatched calls the receipt does not prove: as many as there are dispatches
    /// beyond the attempts that report usage (none, if the stream was cut), largest first.
    fn unproven(&self, trace: Option<&Trace>) -> f64 {
        let mut d = self
            .dispatched
            .lock()
            .map(|mut d| std::mem::take(&mut *d))
            .unwrap_or_default();
        let proven = match trace {
            Some(t) if !self.partial.load(Ordering::Acquire) => t
                .attempts
                .iter()
                .filter(|a| {
                    // A cut window stream has no usage but is on the receipt at its worst case.
                    a.cost_usd > 0.0
                        || a.in_tokens + a.out_tokens + a.cache_read_tokens + a.cache_write_tokens
                            > 0
                })
                .count(),
            _ => 0,
        };
        // Which dispatch a proven attempt belongs to is not tracked, so the proven ones are
        // assumed to be the cheapest: the unproven charged are the largest floors.
        d.sort_by(|a, b| b.total_cmp(a));
        d.iter().take(d.len().saturating_sub(proven)).sum()
    }

    /// D4/D7: stamp `trace.key_id` and debit the receipt's cost plus the floor of every
    /// dispatched call it does not prove, releasing the reservation the first time (only if it
    /// was taken today: finding J). The day is the trace's UTC day (monotonic roll).
    pub fn debit(&self, trace: &mut Trace) {
        trace.key_id = Some(self.key_id.clone());
        let receipt = billable(trace.final_.total_cost_usd);
        let surcharge = self.unproven(Some(trace));
        if surcharge > 0.0 {
            surcharged(&self.key_id, receipt, surcharge);
        }
        let cost = receipt + surcharge;
        if let Some(h) = &self.shared {
            self.settled.store(true, Ordering::Release);
            *h.charged.lock().unwrap_or_else(PoisonError::into_inner) += cost;
            return;
        }
        let Ok(mut g) = self.meter.inner.lock() else {
            return;
        };
        g.roll(crate::shadow::day_of(trace.ts));
        let reserved = if self.settled.swap(true, Ordering::AcqRel) || g.day != self.day {
            0.0
        } else {
            load(&self.reserved)
        };
        g.settle(&self.key_id, &self.tenant, reserved, cost);
    }
}

impl Drop for Grant {
    /// Never debited (no receipt was written): every dispatched call is charged its floor, and a
    /// grant that never dispatched releases at $0.
    fn drop(&mut self) {
        let unproven = if *self.settled.get_mut() {
            0.0
        } else {
            self.unproven(None)
        };
        if unproven > 0.0 {
            surcharged(&self.key_id, 0.0, unproven);
        }
        if let Some(h) = self.shared.take() {
            let charged = h
                .charged
                .into_inner()
                .unwrap_or_else(PoisonError::into_inner);
            h.cluster.settle(h.id, charged + unproven);
            return;
        }
        let Ok(mut g) = self.meter.inner.lock() else {
            return;
        };
        if !*self.settled.get_mut() {
            let reserved = if g.day == self.day {
                f64::from_bits(*self.reserved.get_mut())
            } else {
                0.0
            };
            g.settle(&self.key_id, &self.tenant, reserved, unproven);
        }
        if let Some(n) = g.inflight.get_mut(&self.key_id) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                g.inflight.remove(&self.key_id);
            }
        }
    }
}

/// How a request's spend is metered when its trace is emitted (D4).
#[derive(Debug, Clone)]
pub enum Meter {
    /// Not metered.
    None,
    /// Observe-mode BYOK key (#284), with no cap on it.
    Byok(crate::byok::Admit),
    /// A virtual key.
    Vk(Arc<Grant>),
    /// Any of the above, also capped by `[budget] per_session_usd` or `per_day_usd`.
    Capped(Arc<crate::budget::Hold>, Box<Meter>),
}

impl Meter {
    /// Debit `trace` to whatever this request is metered against (stamping `key_id` for a VK).
    pub(crate) fn record(&self, byok: &crate::byok::ByokMeter, trace: &mut Trace) {
        match self {
            Meter::None => {}
            Meter::Byok(admit) => crate::byok::meter(byok, admit, trace),
            Meter::Vk(grant) => grant.debit(trace),
            Meter::Capped(hold, inner) => {
                inner.record(byok, trace);
                hold.settle(trace);
            }
        }
    }

    /// Whether a cap holds this request: a virtual key's, or a `[budget]` one.
    pub(crate) fn capped(&self) -> bool {
        matches!(self, Meter::Vk(_) | Meter::Capped(..))
    }

    /// The virtual-key grant, if this request has one.
    pub(crate) fn vk(&self) -> Option<&Arc<Grant>> {
        match self {
            Meter::Vk(grant) => Some(grant),
            Meter::Capped(_, inner) => inner.vk(),
            Meter::None | Meter::Byok(_) => None,
        }
    }

    /// The answer ended without usable final usage, so what it cost is not known: the caps are
    /// charged the call's worst case.
    pub(crate) fn mark_partial(&self) {
        if let Meter::Capped(hold, _) = self {
            hold.unproven();
        }
        if let Some(grant) = self.vk() {
            grant.mark_partial();
        }
    }

    /// The observe call's upstream answered `status` (a VK only): a complete 4xx proves it free.
    pub(crate) fn upstream_status(&self, status: axum::http::StatusCode) {
        if let Some(grant) = self.vk()
            && status.is_client_error()
        {
            grant.rejected(None);
        }
    }

    /// Record the observe upstream call just before it is sent.
    ///
    /// # Errors
    /// [`ProxyError::BadRequest`] for a VK whose inbound model has no price (finding F): the
    /// call must not be sent.
    pub(crate) fn dispatch(&self) -> Result<(), ProxyError> {
        if let Meter::Capped(hold, _) = self {
            hold.sent();
        }
        match self.vk() {
            Some(grant) if !grant.dispatch(None) => Err(ProxyError::BadRequest(
                "this model has no price: not available with virtual keys".to_owned(),
            )),
            _ => Ok(()),
        }
    }
}

type Limiter = governor::DefaultDirectRateLimiter;

/// Pooled SQLite connections for key verification (finding 5).
const VERIFY_CONNECTIONS: usize = 4;

/// Concurrent key verifications allowed before the middleware answers 429 (finding 5).
pub const MAX_CONCURRENT_VERIFICATIONS: usize = 64;

/// How long a request waits for a verification slot before 429 (finding H).
pub const VERIFY_SLOT_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

/// The serving-time VK state hung off `AppState.vk`.
pub struct VkState {
    /// A small connection pool (finding 5): a slow query on one connection never serialises
    /// every other verification behind a single mutex.
    stores: Vec<Mutex<VkStore>>,
    next: std::sync::atomic::AtomicUsize,
    /// Bounds concurrent verifications (and so blocking threads) under a flood of bad keys.
    verify_slots: Arc<tokio::sync::Semaphore>,
    meter: Arc<SpendMeter>,
    limiters: Mutex<HashMap<String, (u32, Arc<Limiter>)>>,
    /// Several replicas: keys, spend, rates and in-flight counts live in the shared store.
    shared: Option<Arc<crate::shared::Cluster>>,
}

impl std::fmt::Debug for VkState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VkState").finish_non_exhaustive()
    }
}

impl VkState {
    /// Open the key store and re-seed today's spend (D4) from stored receipts plus any spilled,
    /// not-yet-drained ones. Call before the trace writer starts draining the spill file, so a
    /// spilled receipt is counted exactly once.
    ///
    /// # Errors
    /// [`VkError::Store`] if the store or the spill file cannot be read.
    pub fn open(db_path: &str, now: Timestamp) -> Result<Self, VkError> {
        let store = VkStore::open(db_path)?;
        let meter = Arc::new(SpendMeter::default());
        for (key_id, tenant, usd) in spent_today(&store, db_path, now)? {
            meter.seed(&key_id, &tenant, usd, now);
        }
        let mut stores = vec![Mutex::new(store)];
        for _ in 1..VERIFY_CONNECTIONS {
            stores.push(Mutex::new(VkStore::open(db_path)?));
        }
        Ok(Self {
            stores,
            next: std::sync::atomic::AtomicUsize::new(0),
            verify_slots: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_VERIFICATIONS)),
            meter,
            limiters: Mutex::default(),
            shared: None,
        })
    }

    /// The spend ledger.
    #[must_use]
    pub fn meter(&self) -> &Arc<SpendMeter> {
        &self.meter
    }

    /// A verification slot, waiting up to [`VERIFY_SLOT_WAIT`] for one (finding H: a burst of fake
    /// keys delays real ones briefly instead of failing them at once), else `None` (the caller
    /// answers 429: excess load, not a statement about the key). Owned, so it moves into
    /// the blocking task and is held until the query ends even if the request is cancelled.
    #[must_use]
    pub async fn verify_slot(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        let slot = Arc::clone(&self.verify_slots).acquire_owned();
        tokio::time::timeout(VERIFY_SLOT_WAIT, slot)
            .await
            .ok()?
            .ok()
    }

    /// The store shared with the other replicas, when there is one.
    #[must_use]
    pub fn shared(&self) -> Option<&Arc<crate::shared::Cluster>> {
        self.shared.as_ref()
    }

    /// [`VkState::verify`] and [`VkState::rate_ok`] against whichever store decides. Holds one
    /// [`VkState::verify_slot`] while it asks.
    ///
    /// # Errors
    /// What to answer instead: 401, 429, or 503 when the shared store does not answer.
    pub(crate) async fn authenticate(
        self: &Arc<Self>,
        presented: String,
        now: Timestamp,
    ) -> Result<(KeyRecord, Option<f64>), ProxyError> {
        // Finding 5: bounded concurrent verifications; the excess is 429 (retryable load shedding,
        // the same answer for every key, so it says nothing about validity).
        let Some(slot) = self.verify_slot().await else {
            metrics::counter!("firstpass_vk_verify_shed_total").increment(1);
            return Err(ProxyError::RateLimited);
        };
        let (key, team_cap, rate_ok) = if let Some(cluster) = &self.shared {
            let found = cluster.verify(&presented).await;
            drop(slot);
            let Some((key, cap)) = found.map_err(|e| unavailable(&e))? else {
                return Err(ProxyError::Unauthorized);
            };
            let rps = key.rps.filter(|n| *n > 0).unwrap_or(DEFAULT_RPS);
            let ok = cluster.rate_ok(&key.key_id, rps).await;
            (key, cap, ok.map_err(|e| unavailable(&e))?)
        } else {
            let state = Arc::clone(self);
            let verified = tokio::task::spawn_blocking(move || {
                let _slot = slot;
                state.verify(&presented, now)
            })
            .await;
            let (key, cap) = match verified {
                Ok(Ok(Some(found))) => found,
                Ok(Ok(None)) => return Err(ProxyError::Unauthorized),
                Ok(Err(e)) => {
                    tracing::warn!(error = %e, "virtual key verification failed; denying");
                    return Err(ProxyError::Unauthorized);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "virtual key verification task failed; denying");
                    return Err(ProxyError::Unauthorized);
                }
            };
            let ok = self.rate_ok(&key);
            (key, cap, ok)
        };
        if rate_ok {
            Ok((key, team_cap))
        } else {
            Err(ProxyError::RateLimited)
        }
    }

    /// Admit one request of `key`: [`SpendMeter::admit`], or with a shared store a grant that holds
    /// nothing until [`Grant::reserve`], where both caps and the in-flight bound are checked.
    #[must_use]
    pub fn admit(&self, key: &KeyRecord, team_cap: Option<f64>, now: Timestamp) -> Option<Grant> {
        let Some(cluster) = &self.shared else {
            return self.meter.admit(key, team_cap, now);
        };
        Some(Grant {
            key_id: key.key_id.clone(),
            tenant: key.tenant.clone(),
            allowed_models: key.allowed_models.clone(),
            key_cap: key.daily_usd,
            team_cap: team_cap?,
            day: 0,
            reserved: AtomicU64::new(0),
            floors: Mutex::default(),
            dispatched: Mutex::default(),
            partial: AtomicBool::new(false),
            settled: AtomicBool::new(false),
            meter: Arc::clone(&self.meter),
            shared: Some(Held {
                cluster: Arc::clone(cluster),
                id: uuid::Uuid::now_v7().simple().to_string(),
                max_inflight: key.max_inflight,
                admitted: AtomicBool::new(false),
                charged: Mutex::new(0.0),
            }),
        })
    }

    /// The first free pooled connection, waiting for one only when all are busy.
    fn store(&self) -> Result<std::sync::MutexGuard<'_, VkStore>, VkError> {
        let n = self.stores.len();
        let start = self.next.fetch_add(1, Ordering::Relaxed) % n;
        let free = (0..n).find_map(|i| self.stores[(start + i) % n].try_lock().ok());
        match free {
            Some(g) => Ok(g),
            None => self.stores[start].lock().map_err(|_| VkError::Poisoned),
        }
    }

    /// Hold `grant`'s worst case ([`Grant::reserve`]) against the team's cap as it is now, not as
    /// it was when the key was looked up: the body was read in between, and a cap lowered meanwhile
    /// binds this request. The shared store reads the cap itself, in the script that reserves.
    /// `false`: refuse with 402. Reads the store as [`VkState::authenticate`] does: under a
    /// [`VkState::verify_slot`], and a cap that cannot be read refuses the request.
    ///
    /// # Errors
    /// As [`Grant::reserve`]; 429 when no slot is free, 401 when the store cannot be read.
    pub(crate) async fn reserve(
        self: &Arc<Self>,
        grant: &Grant,
        by_model: HashMap<String, f64>,
        inbound: Option<String>,
    ) -> Result<bool, ProxyError> {
        if self.shared.is_some() {
            return grant.reserve(by_model, inbound).await;
        }
        let Some(slot) = self.verify_slot().await else {
            metrics::counter!("firstpass_vk_verify_shed_total").increment(1);
            return Err(ProxyError::RateLimited);
        };
        let (state, tenant) = (Arc::clone(self), grant.tenant.clone());
        let read = move || {
            let _slot = slot;
            state.store()?.team_budget(&tenant)
        };
        let Ok(Ok(cap)) = tokio::task::spawn_blocking(read).await else {
            tracing::warn!("a team's cap could not be read; denying its request");
            return Err(ProxyError::Unauthorized);
        };
        Ok(grant.reserve_floor_under(by_model, inbound, cap.unwrap_or(0.0)))
    }

    /// Verify a presented key and read its team's cap. Blocking (SQLite): call it from
    /// `spawn_blocking`, holding a [`VkState::verify_slot`]. Uses the first free pooled
    /// connection (waiting on one only when all are busy). No caching: a revocation is seen by
    /// the next request. Every store error is returned, and callers deny on it (correction 5).
    ///
    /// # Errors
    /// [`VkError::Store`] / [`VkError::Poisoned`].
    pub fn verify(
        &self,
        presented: &str,
        now: Timestamp,
    ) -> Result<Option<(KeyRecord, Option<f64>)>, VkError> {
        let store = self.store()?;
        match store.verify(presented, now)? {
            Verification::Valid(rec) => {
                let cap = store.team_budget(&rec.tenant)?;
                Ok(Some((rec, cap)))
            }
            Verification::Invalid => Ok(None),
        }
    }

    /// D5: the key's own requests/sec limit, [`DEFAULT_RPS`] when it has none (`true` =
    /// allowed). The limiter is rebuilt when the row's `rps` changes; a poisoned lock refuses.
    #[must_use]
    pub fn rate_ok(&self, key: &KeyRecord) -> bool {
        let rps = key
            .rps
            .and_then(NonZeroU32::new)
            .or(NonZeroU32::new(DEFAULT_RPS));
        let Some(rps) = rps else {
            return false;
        };
        let Ok(mut m) = self.limiters.lock() else {
            return false;
        };
        let lim = match m.get(&key.key_id) {
            Some((r, l)) if *r == rps.get() => Arc::clone(l),
            _ => {
                let l = Arc::new(governor::RateLimiter::direct(governor::Quota::per_second(
                    rps,
                )));
                m.insert(key.key_id.clone(), (rps.get(), Arc::clone(&l)));
                l
            }
        };
        drop(m);
        lim.check().is_ok()
    }
}

/// The answer when the shared store gave none.
fn unavailable(e: &crate::shared::SharedError) -> ProxyError {
    metrics::counter!("firstpass_vk_store_unavailable_total").increment(1);
    tracing::warn!(error = %e, "virtual key refused: the shared store gave no answer");
    ProxyError::KeyStoreUnavailable
}

/// [`build`], then join the other replicas when `FIRSTPASS_REDIS_URL` is set (ADR 0025).
///
/// # Errors
/// As [`build`], or when the shared store cannot be used.
pub async fn build_shared(
    config: &ProxyConfig,
    env: impl Fn(&str) -> Option<String>,
    now: Timestamp,
) -> Result<Option<Arc<VkState>>, Box<dyn std::error::Error + Send + Sync>> {
    let mut vk = build(config, env, now)?;
    if let (Some(state), Some(url)) = (vk.as_mut().and_then(Arc::get_mut), &config.redis_url) {
        let (ordinal, of) = config.replica.as_ref().map_or((0, 1), |r| {
            let ordinal = firstpass_core::trace::split_replica_id(&r.id).map_or(0, |(_, n)| n);
            (ordinal, r.of)
        });
        let joined =
            crate::shared::Cluster::join(url.expose(), ordinal, of, &config.db_path).await?;
        state.shared = Some(joined);
    }
    Ok(vk)
}

/// Build `AppState.vk` exactly as `run::serve` does: `None` with the flag off; otherwise the
/// startup validations, then the store and the re-seed. `env` reads `api_key_env` vars.
///
/// # Errors
/// A [`ConfigError::VirtualKeys`] violation or a store error.
pub fn build(
    config: &ProxyConfig,
    env: impl Fn(&str) -> Option<String>,
    now: Timestamp,
) -> Result<Option<Arc<VkState>>, Box<dyn std::error::Error + Send + Sync>> {
    if !config.virtual_keys {
        return Ok(None);
    }
    validate_config(config, env)?;
    let state = VkState::open(&config.db_path, now)?;
    let teams = state
        .stores
        .first()
        .ok_or(VkError::Poisoned)?
        .lock()
        .map_err(|_| VkError::Poisoned)?
        .team_names()?;
    if let Some(t) = config
        .tenant_keys
        .tenant_ids()
        .find(|t| teams.iter().any(|x| x == t))
    {
        return Err(Box::new(VkError::TenantCollision(t.to_owned())));
    }
    Ok(Some(Arc::new(state)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> VkStore {
        let p = std::env::temp_dir().join(format!("firstpass-vk-{}.db", uuid::Uuid::now_v7()));
        VkStore::open(p).unwrap()
    }

    fn ts(s: &str) -> Timestamp {
        s.parse().unwrap()
    }

    fn new_key(tenant: &str) -> NewKey {
        NewKey {
            tenant: tenant.to_owned(),
            daily_usd: 5.0,
            rps: Some(10),
            max_inflight: DEFAULT_MAX_INFLIGHT,
            models: vec![
                "anthropic/claude-haiku-4-5".to_owned(),
                "openai/*".to_owned(),
            ],
            label: Some("ci".to_owned()),
            expires_at: None,
        }
    }

    const NOW: &str = "2026-12-16T12:00:00Z";

    fn with_team(s: &VkStore) -> CreatedKey {
        s.set_team_budget("acme", 100.0).unwrap();
        s.create(&new_key("acme"), ts(NOW)).unwrap()
    }

    #[test]
    fn id_and_secret_have_the_exact_format() {
        let s = store();
        let k = with_team(&s);
        let (id, secret) = k.plaintext().split_once('.').unwrap();
        assert!(is_valid_key_id(id) && id == k.key_id);
        assert!(is_lower_hex(secret, 64));
        let other = s.create(&new_key("acme"), ts(NOW)).unwrap();
        assert_ne!(other.plaintext(), k.plaintext());
    }

    #[test]
    fn key_id_format_is_exact() {
        for bad in [
            "",
            "vk_",
            "vk_0123456789abcde",
            "vk_0123456789abcdeff",
            "vk_0123456789ABCDEF",
            "VK_0123456789abcdef",
            "vk_0123456789abcdeg",
            " vk_0123456789abcdef",
            "vk_0123456789abcdef ",
            "vk_0123456789abcdef.",
            "vk_0123456789abcde'",
        ] {
            assert!(!is_valid_key_id(bad), "{bad:?}");
        }
        assert!(is_valid_key_id("vk_0123456789abcdef"));
    }

    #[test]
    fn stored_value_is_a_hash_never_the_secret() {
        let s = store();
        let k = with_team(&s);
        let secret = k.plaintext().split_once('.').unwrap().1.to_owned();
        let dump: Vec<String> = {
            let mut st = s.conn.prepare("SELECT * FROM virtual_keys").unwrap();
            let n = st.column_count();
            st.query_map([], |r| {
                (0..n)
                    .map(|i| r.get_ref(i).map(|v| format!("{v:?}")))
                    .collect::<Result<Vec<_>, _>>()
            })
            .unwrap()
            .flat_map(|r| r.unwrap())
            .collect()
        };
        let all = dump.join("|");
        assert!(!all.contains(&secret), "secret leaked into the row: {all}");
        assert!(!all.contains(k.plaintext()));
        let stored: String = s
            .conn
            .query_row("SELECT secret_hash FROM virtual_keys", [], |r| r.get(0))
            .unwrap();
        assert_eq!(stored, hex::encode(digest(&secret)));
        assert_ne!(stored, secret);
        // Neither the public record nor Debug of the created key carries it.
        let rec = s.lookup(&k.key_id).unwrap().unwrap();
        assert!(!serde_json::to_string(&rec).unwrap().contains(&secret));
        assert!(!format!("{k:?}").contains(&secret));
    }

    #[test]
    fn valid_key_verifies_and_returns_the_row() {
        let s = store();
        let k = with_team(&s);
        match s.verify(k.plaintext(), ts(NOW)).unwrap() {
            Verification::Valid(r) => {
                assert_eq!(r.key_id, k.key_id);
                assert_eq!(r.tenant, "acme");
                assert_eq!(r.daily_usd, 5.0);
                assert_eq!(r.rps, Some(10));
                assert_eq!(r.allowed_models.len(), 2);
            }
            Verification::Invalid => panic!("a fresh key must verify"),
        }
    }

    /// Unknown id, wrong secret, revoked, expired, malformed: one variant, and exactly one
    /// constant-time compare on every path (a decoy compare for unknown/malformed).
    #[test]
    fn every_failure_is_the_same_variant_with_one_compare() {
        let s = store();
        let k = with_team(&s);
        let (id, secret) = k.plaintext().split_once('.').unwrap();
        let wrong_secret = format!("{id}.{}", "0".repeat(64));
        let unknown = format!("vk_{}.{secret}", "f".repeat(16));
        let mut exp = new_key("acme");
        exp.expires_at = Some(ts("2026-12-16T11:00:00Z"));
        let expired = s.create(&exp, ts("2026-12-15T00:00:00Z")).unwrap();
        let revoked = s.create(&new_key("acme"), ts(NOW)).unwrap();
        assert_eq!(s.revoke(&revoked.key_id, ts(NOW)).unwrap(), Revoked::Now);

        let cases = [
            ("wrong secret", wrong_secret),
            ("unknown id", unknown),
            ("revoked", revoked.plaintext().to_owned()),
            ("expired", expired.plaintext().to_owned()),
            ("malformed", "vk_zz.nope".to_owned()),
            ("empty", String::new()),
            ("legacy tenant key", "acme.sekret".to_owned()),
        ];
        for (name, presented) in cases {
            COMPARES.with(|c| c.set(0));
            let got = s.verify(&presented, ts(NOW)).unwrap();
            assert_eq!(got, Verification::Invalid, "{name}");
            assert_eq!(COMPARES.with(std::cell::Cell::get), 1, "{name}: compares");
        }
        COMPARES.with(|c| c.set(0));
        assert!(matches!(
            s.verify(k.plaintext(), ts(NOW)).unwrap(),
            Verification::Valid(_)
        ));
        assert_eq!(COMPARES.with(std::cell::Cell::get), 1);
    }

    #[test]
    fn expiry_boundary_and_revocation_take_effect_next_call() {
        let s = store();
        s.set_team_budget("acme", 10.0).unwrap();
        let mut n = new_key("acme");
        n.expires_at = Some(ts("2026-12-16T12:00:00Z"));
        let k = s.create(&n, ts("2026-12-16T00:00:00Z")).unwrap();
        let just_before = ts("2026-12-16T11:59:59Z");
        assert!(matches!(
            s.verify(k.plaintext(), just_before).unwrap(),
            Verification::Valid(_)
        ));
        // expires_at == now is expired.
        assert_eq!(
            s.verify(k.plaintext(), ts(NOW)).unwrap(),
            Verification::Invalid
        );
        assert_eq!(s.revoke(&k.key_id, ts(NOW)).unwrap(), Revoked::Now);
        assert_eq!(
            s.verify(k.plaintext(), just_before).unwrap(),
            Verification::Invalid
        );
    }

    #[test]
    fn revoke_is_idempotent_and_validates_the_id() {
        let s = store();
        let k = with_team(&s);
        assert_eq!(s.revoke(&k.key_id, ts(NOW)).unwrap(), Revoked::Now);
        let first = s.lookup(&k.key_id).unwrap().unwrap().revoked_at;
        assert_eq!(
            s.revoke(&k.key_id, ts("2027-01-01T00:00:00Z")).unwrap(),
            Revoked::Already
        );
        assert_eq!(s.lookup(&k.key_id).unwrap().unwrap().revoked_at, first);
        assert_eq!(
            s.revoke("vk_0000000000000000", ts(NOW)).unwrap(),
            Revoked::NotFound
        );
        assert!(matches!(
            s.revoke("x' OR 1=1 --", ts(NOW)),
            Err(VkError::InvalidKeyId(_))
        ));
    }

    #[test]
    fn daily_usd_must_be_positive_and_finite() {
        let s = store();
        s.set_team_budget("acme", 100.0).unwrap();
        for bad in [0.0, -1.0, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut n = new_key("acme");
            n.daily_usd = bad;
            assert!(
                matches!(s.create(&n, ts(NOW)), Err(VkError::InvalidBudget)),
                "{bad}"
            );
            assert!(
                matches!(s.set_team_budget("acme", bad), Err(VkError::InvalidBudget)),
                "{bad}"
            );
        }
        assert_eq!(s.team_budget("acme").unwrap(), Some(100.0));
        assert!(s.list(None).unwrap().is_empty());
        let mut n = new_key("acme");
        n.daily_usd = f64::MIN_POSITIVE;
        assert!(s.create(&n, ts(NOW)).is_ok());
    }

    #[test]
    fn db_check_constraints_back_up_the_app_checks() {
        let s = store();
        let err = s.conn.execute(
            "INSERT INTO virtual_key_teams (tenant, daily_usd) VALUES ('t', 0)",
            [],
        );
        assert!(err.is_err());
    }

    #[test]
    fn key_requires_a_team_budget_and_valid_settings() {
        let s = store();
        assert!(matches!(
            s.create(&new_key("ghost"), ts(NOW)),
            Err(VkError::NoTeamBudget(t)) if t == "ghost"
        ));
        assert!(s.list(None).unwrap().is_empty());
        s.set_team_budget("acme", 1.0).unwrap();
        let mut n = new_key("acme");
        n.max_inflight = 0;
        assert!(matches!(
            s.create(&n, ts(NOW)),
            Err(VkError::InvalidSetting(_))
        ));
        n.max_inflight = 1;
        n.rps = Some(0);
        assert!(matches!(
            s.create(&n, ts(NOW)),
            Err(VkError::InvalidSetting(_))
        ));
        n.rps = None;
        for bad in [
            "",
            " ",
            "haiku",
            "/m",
            "anthropic/*-5",
            "a/b c",
            "*",
            "a/**",
        ] {
            n.models = vec![bad.to_owned()];
            assert!(
                matches!(s.create(&n, ts(NOW)), Err(VkError::InvalidSetting(_))),
                "{bad:?}"
            );
        }
        for ok in ["anthropic/claude-haiku-4-5", "openai/*", "openai/gpt-5*"] {
            n.models = vec![ok.to_owned()];
            assert!(s.create(&n, ts(NOW)).is_ok(), "{ok:?}");
        }
        for t in ["", "a.b", "a b", "a\nb"] {
            assert!(
                matches!(s.set_team_budget(t, 1.0), Err(VkError::InvalidTenant(_))),
                "{t:?}"
            );
        }
    }

    #[test]
    fn team_budget_upserts() {
        let s = store();
        s.set_team_budget("acme", 1.0).unwrap();
        s.set_team_budget("acme", 2.5).unwrap();
        assert_eq!(s.team_budget("acme").unwrap(), Some(2.5));
        assert_eq!(s.team_budget("other").unwrap(), None);
    }

    #[test]
    fn list_filters_by_tenant_and_omits_hashes() {
        let s = store();
        s.set_team_budget("a", 1.0).unwrap();
        s.set_team_budget("b", 1.0).unwrap();
        let ka = s.create(&new_key("a"), ts(NOW)).unwrap();
        s.create(&new_key("b"), ts(NOW)).unwrap();
        assert_eq!(s.list(None).unwrap().len(), 2);
        let only_a = s.list(Some("a")).unwrap();
        assert_eq!(only_a.len(), 1);
        assert_eq!(only_a[0].key_id, ka.key_id);
        let hash: String = s
            .conn
            .query_row("SELECT secret_hash FROM virtual_keys LIMIT 1", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert!(!format!("{only_a:?}").contains(&hash));
    }

    #[test]
    fn migration_is_idempotent_and_adds_key_id_column() {
        let p = std::env::temp_dir().join(format!("firstpass-vk-mig-{}.db", uuid::Uuid::now_v7()));
        // An "old" database: traces table without key_id.
        {
            let c = Connection::open(&p).unwrap();
            c.execute_batch(
                "CREATE TABLE traces (seq INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT NOT NULL,
                 ts TEXT NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL, tenant TEXT NOT NULL,
                 session TEXT NOT NULL, body TEXT NOT NULL);
                 INSERT INTO traces (trace_id, ts, prev_hash, hash, tenant, session, body)
                 VALUES ('t','2026-12-16T00:00:00Z','p','h','acme','s','{}');",
            )
            .unwrap();
        }
        for _ in 0..2 {
            let c = store::open_migrated(&p).unwrap();
            let has: i64 = c
                .query_row(
                    "SELECT count(*) FROM pragma_table_info('traces') WHERE name='key_id'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(has, 1);
            let idx: i64 = c
                .query_row(
                    "SELECT count(*) FROM sqlite_master WHERE name='traces_key_ts_idx'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(idx, 1);
        }
    }

    /// A malformed credential is rejected on format alone: with the table gone, it still gets
    /// a clean `Invalid` while a well-formed unknown id (which must query) surfaces the DB error.
    #[test]
    fn malformed_credentials_never_reach_the_database() {
        let s = store();
        s.conn.execute_batch("DROP TABLE virtual_keys").unwrap();
        let secret = "a".repeat(64);
        for bad in [
            "vk_zz.nope".to_owned(),
            format!("vk_0123456789ABCDEF.{secret}"),
            format!("vk_0123456789abcde.{secret}"),
            format!("vk_0123456789abcdef.{}", "a".repeat(63)),
            format!("vk_0123456789abcdef.{}", "A".repeat(64)),
            "vk_0123456789abcdef' OR '1'='1.x".to_owned(),
            String::new(),
        ] {
            assert_eq!(
                s.verify(&bad, ts(NOW)).unwrap(),
                Verification::Invalid,
                "{bad}"
            );
        }
        assert!(
            s.verify(&format!("vk_0123456789abcdef.{secret}"), ts(NOW))
                .is_err()
        );
        assert!(s.lookup("not-an-id").unwrap().is_none());
    }

    #[test]
    fn utc_day_formats() {
        assert_eq!(utc_day(ts("2026-12-16T23:59:59Z")), "2026-12-16");
    }

    /// An empty allow-list means "any model", so a corrupt stored list must never read as empty.
    #[test]
    fn corrupt_model_list_is_an_error_not_an_unrestricted_key() {
        let s = store();
        s.set_team_budget("acme", 1.0).unwrap();
        let k = s.create(&new_key("acme"), ts(NOW)).unwrap();
        s.conn
            .execute("UPDATE virtual_keys SET allowed_models = 'not json'", [])
            .unwrap();
        assert!(s.lookup(&k.key_id).is_err());
        assert!(s.verify(&k.plaintext, ts(NOW)).is_err());
        assert!(s.list(None).is_err());
    }
}
/// ADR 0017 serving tests (T1-T13, T16-T18), driven through `app(state)` against in-process mock
/// upstreams. `AppState.vk` is built by [`build`], the function `run::serve` uses.
#[cfg(test)]
mod serving_tests {
    use std::sync::atomic::AtomicU32;

    use axum::body::{Body, Bytes};
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};
    use serde_json::{Value, json};
    use tokio::sync::mpsc;
    use tower::ServiceExt as _;

    use super::*;
    use crate::proxy::{AppState, app};

    /// An operator credential, built at runtime (no key-shaped literal in source).
    fn op(provider: &str) -> String {
        format!("operator-{provider}-{}", "fixture")
    }

    /// The value the custom `op` provider reads through `api_key_env = "PATH"`: an env var every
    /// test environment has and that is not a credential, so no real key is ever read.
    fn path_env() -> String {
        std::env::var("PATH").unwrap_or_default()
    }

    const DECOY: &str = "caller-decoy";

    /// Every credential-bearing header, spelled out here rather than read from
    /// [`CREDENTIAL_HEADERS`], so shrinking that list cannot shrink what the tests send.
    const CALLER_CRED_HEADERS: [&str; 4] = [
        "authorization",
        "x-api-key",
        "x-goog-api-key",
        "x-firstpass-key",
    ];

    #[derive(Debug, Clone)]
    struct Hit {
        path: String,
        /// `(header, value)` for every credential header the upstream received.
        creds: Vec<(String, String)>,
        /// Request line + all headers, for "no decoy anywhere" assertions.
        dump: String,
    }

    #[derive(Clone, Default)]
    struct Mock {
        hits: Arc<Mutex<Vec<Hit>>>,
        delay_ms: u64,
        now: Arc<AtomicU32>,
        max: Arc<AtomicU32>,
        /// When set, a stream holds after its first event until notified.
        hold: Option<Arc<tokio::sync::Notify>>,
        /// Streams never report usage (as an upstream that ignores `include_usage`).
        no_usage: bool,
        /// Text deltas an Anthropic stream sends after its opening event.
        deltas: usize,
        /// Answer every request with `307` to this URL.
        redirect_to: Option<String>,
        /// Answer every request with this status and a complete JSON error body.
        status: Option<u16>,
        /// `retry-after` sent with that status.
        retry_after: Option<&'static str>,
    }

    impl Mock {
        fn hits(&self) -> Vec<Hit> {
            self.hits.lock().unwrap().clone()
        }
    }

    /// A body stream fed by a channel (no extra dependency).
    struct ChanBody(mpsc::Receiver<Bytes>);
    impl futures_core::Stream for ChanBody {
        type Item = Result<Bytes, std::convert::Infallible>;
        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            self.0.poll_recv(cx).map(|o| o.map(Ok))
        }
    }

    fn sse(event: &str, data: &Value) -> Bytes {
        Bytes::from(format!("event: {event}\ndata: {data}\n\n"))
    }

    fn data(d: &Value) -> Bytes {
        Bytes::from(format!("data: {d}\n\n"))
    }

    /// The OpenAI chat / Responses / Gemini stream events: `(first, rest)`. Usage (1000 in, 500
    /// out) only where that API reports it: chat only when `include_usage` was asked for; Gemini
    /// with a partial running count in the first chunk.
    fn other_stream(path: &str, v: &Value, no_usage: bool) -> (Bytes, Vec<Bytes>) {
        let model = v["model"].as_str().unwrap_or("gpt-4o-mini");
        let usage = !no_usage;
        if path == "/v1/chat/completions" {
            let chunk = |delta: Value, fr: Value| {
                data(
                    &json!({ "id": "c1", "object": "chat.completion.chunk", "model": model,
                              "choices": [{ "index": 0, "delta": delta, "finish_reason": fr }] }),
                )
            };
            let mut rest = vec![chunk(json!({}), json!("stop"))];
            if usage && v["stream_options"]["include_usage"] == true {
                rest.push(data(
                    &json!({ "id": "c1", "object": "chat.completion.chunk",
                    "model": model, "choices": [],
                    "usage": { "prompt_tokens": 1000, "completion_tokens": 500 } }),
                ));
            }
            rest.push(Bytes::from_static(b"data: [DONE]\n\n"));
            (chunk(json!({ "content": "hello" }), Value::Null), rest)
        } else if path == "/v1/responses" {
            let created = json!({ "type": "response.created",
                                  "response": { "id": "r1", "model": model } });
            let mut resp = json!({ "id": "r1", "model": model, "status": "completed" });
            if usage {
                resp["usage"] = json!({ "input_tokens": 1000, "output_tokens": 500 });
            }
            let done = json!({ "type": "response.completed", "response": resp });
            (
                sse("response.created", &created),
                vec![sse("response.completed", &done)],
            )
        } else {
            let part =
                |t: &str| json!([{ "content": { "role": "model", "parts": [{ "text": t }] } }]);
            let mut first = json!({ "candidates": part("hel") });
            let mut last = json!({ "candidates": part("lo") });
            last["candidates"][0]["finishReason"] = json!("STOP");
            if usage {
                first["usageMetadata"] =
                    json!({ "promptTokenCount": 1000, "candidatesTokenCount": 10 });
                last["usageMetadata"] =
                    json!({ "promptTokenCount": 1000, "candidatesTokenCount": 500 });
            }
            (data(&first), vec![data(&last)])
        }
    }

    async fn mock_handler(
        axum::extract::State(m): axum::extract::State<Mock>,
        req: Request,
    ) -> Response {
        let (parts, body) = req.into_parts();
        let body = axum::body::to_bytes(body, 1 << 20)
            .await
            .unwrap_or_default();
        let creds = CALLER_CRED_HEADERS
            .iter()
            .flat_map(|h| parts.headers.get_all(*h).iter().map(move |v| (h, v)))
            .map(|(h, v)| ((*h).to_owned(), v.to_str().unwrap_or("").to_owned()))
            .collect();
        let path = parts.uri.path().to_owned();
        m.hits.lock().unwrap().push(Hit {
            path: path.clone(),
            creds,
            dump: format!("{} {:?}", parts.uri, parts.headers),
        });
        let cur = m.now.fetch_add(1, Ordering::SeqCst) + 1;
        m.max.fetch_max(cur, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(m.delay_ms)).await;
        m.now.fetch_sub(1, Ordering::SeqCst);
        if let Some(code) = m.status {
            let code = StatusCode::from_u16(code).unwrap();
            let mut resp = (
                code,
                axum::Json(json!({ "type": "error", "error": { "type": "x" } })),
            )
                .into_response();
            if let Some(v) = m.retry_after {
                resp.headers_mut()
                    .insert("retry-after", axum::http::HeaderValue::from_static(v));
            }
            return resp;
        }
        if let Some(to) = &m.redirect_to {
            return (
                StatusCode::TEMPORARY_REDIRECT,
                [(axum::http::header::LOCATION, to.clone())],
            )
                .into_response();
        }
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let usage_a = json!({ "input_tokens": 1000, "output_tokens": 500 });
        let streams = v["stream"] == true || path.ends_with(":streamGenerateContent");
        if streams && path != "/v1/messages" {
            let (first, rest) = other_stream(&path, &v, m.no_usage);
            let (tx, rx) = mpsc::channel(8);
            let hold = m.hold.clone();
            tokio::spawn(async move {
                let _ = tx.send(first).await;
                if let Some(h) = hold {
                    h.notified().await;
                }
                for b in rest {
                    let _ = tx.send(b).await;
                }
            });
            return (
                [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                Body::from_stream(ChanBody(rx)),
            )
                .into_response();
        }
        if path == "/v1/messages" && v["stream"] == true {
            let (tx, rx) = mpsc::channel(4);
            let hold = m.hold.clone();
            let deltas = m.deltas;
            tokio::spawn(async move {
                let start = json!({ "type": "message_start", "message": {
                    "id": "m1", "type": "message", "role": "assistant",
                    "model": "claude-haiku-4-5", "content": [],
                    "usage": { "input_tokens": 1000, "output_tokens": 1 } } });
                let _ = tx.send(sse("message_start", &start)).await;
                if let Some(h) = hold {
                    h.notified().await;
                }
                if deltas > 0 {
                    let block = json!({ "type": "content_block_start", "index": 0,
                        "content_block": { "type": "text", "text": "" } });
                    let _ = tx.send(sse("content_block_start", &block)).await;
                }
                for _ in 0..deltas {
                    let text = json!({ "type": "content_block_delta", "index": 0,
                        "delta": { "type": "text_delta", "text": "ab" } });
                    let _ = tx.send(sse("content_block_delta", &text)).await;
                }
                let delta = json!({ "type": "message_delta",
                    "delta": { "stop_reason": "end_turn" }, "usage": { "output_tokens": 500 } });
                let _ = tx.send(sse("message_delta", &delta)).await;
                let _ = tx
                    .send(sse("message_stop", &json!({ "type": "message_stop" })))
                    .await;
            });
            return (
                [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                Body::from_stream(ChanBody(rx)),
            )
                .into_response();
        }
        let out = if path.starts_with("/v1/messages") {
            json!({ "id": "m1", "type": "message", "role": "assistant",
                    "model": "claude-haiku-4-5", "input_tokens": 3,
                    "content": [{ "type": "text", "text": "hello there" }],
                    "stop_reason": "end_turn", "usage": usage_a })
        } else if path == "/v1/chat/completions" {
            json!({ "id": "c1", "object": "chat.completion", "created": 1,
                    "model": v["model"].as_str().unwrap_or("gpt-4o-mini"),
                    "choices": [{ "index": 0, "finish_reason": "stop",
                                  "message": { "role": "assistant", "content": "hello there" } }],
                    "usage": { "prompt_tokens": 1000, "completion_tokens": 500,
                               "total_tokens": 1500 } })
        } else if path == "/v1/responses" {
            json!({ "id": "r1", "object": "response", "created_at": 1, "status": "completed",
                    "model": v["model"].as_str().unwrap_or("gpt-4o-mini"),
                    "output": [{ "type": "message", "id": "o1", "status": "completed",
                                 "role": "assistant",
                                 "content": [{ "type": "output_text", "text": "hello there",
                                               "annotations": [] }] }],
                    "usage": { "input_tokens": 1000, "output_tokens": 500,
                               "total_tokens": 1500 } })
        } else {
            json!({ "candidates": [{ "content": { "role": "model",
                                                   "parts": [{ "text": "hello there" }] },
                                     "finishReason": "STOP" }],
                    "usageMetadata": { "promptTokenCount": 1000,
                                       "candidatesTokenCount": 500, "totalTokens": 1500 } })
        };
        axum::Json(out).into_response()
    }

    async fn spawn_mock(m: Mock) -> String {
        let app = axum::Router::new().fallback(mock_handler).with_state(m);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    fn temp_db() -> String {
        std::env::temp_dir()
            .join(format!("firstpass-vk-serve-{}.db", uuid::Uuid::now_v7()))
            .to_string_lossy()
            .into_owned()
    }

    /// Prices for the OpenAI-side test models (the Anthropic one is built in).
    const PRICES: &str = "[[price]]\nmodel = \"anthropic/claude-opus-4-5\"\n\
        input_per_mtok = 5.0\noutput_per_mtok = 25.0\n[[price]]\n\
        model = \"anthropic/claude-sonnet-4-5\"\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\n\
        [[price]]\nmodel = \"openai/gpt-4o-mini\"\ninput_per_mtok = 0.15\n\
        output_per_mtok = 0.6\n[[price]]\nmodel = \"op/m1\"\ninput_per_mtok = 0.15\n\
        output_per_mtok = 0.6\n[[price]]\nmodel = \"gemini/gemini-2.0-flash\"\n\
        input_per_mtok = 0.1\noutput_per_mtok = 0.4\n[[price]]\n\
        model = \"google/gemini-2.0-flash\"\ninput_per_mtok = 0.1\noutput_per_mtok = 0.4\n";

    /// One enforce route matching everything with `ladder`, plus extra TOML.
    fn enforce_toml(ladder: &str, extra: &str) -> String {
        format!(
            "{PRICES}[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = {ladder}\n\
             gates = [\"non-empty\"]\n{extra}"
        )
    }

    /// Config for a VK-mode proxy. `ops` names which operator keys are set.
    fn vk_config(
        db: &str,
        upstream: &str,
        toml: Option<String>,
        ops: &[&str],
        extra: &[(&str, &str)],
    ) -> ProxyConfig {
        let ops: Vec<String> = ops.iter().map(|s| (*s).to_owned()).collect();
        let extra: Vec<(String, String)> = extra
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        ProxyConfig::from_lookup(|k| {
            if let Some((_, v)) = extra.iter().find(|(e, _)| e == k) {
                return Some(v.clone());
            }
            match k {
                "FIRSTPASS_VIRTUAL_KEYS" | "FIRSTPASS_REQUIRE_AUTH" => Some("1".to_owned()),
                "FIRSTPASS_RECEIPTS" => Some("durable".to_owned()),
                "FIRSTPASS_DB" => Some(db.to_owned()),
                "FIRSTPASS_UPSTREAM_ANTHROPIC"
                | "FIRSTPASS_UPSTREAM_OPENAI"
                | "FIRSTPASS_UPSTREAM_GEMINI" => Some(upstream.to_owned()),
                "FIRSTPASS_CONFIG_TOML" => toml.clone(),
                "ANTHROPIC_API_KEY" if ops.iter().any(|o| o == "anthropic") => {
                    Some(op("anthropic"))
                }
                "OPENAI_API_KEY" if ops.iter().any(|o| o == "openai") => Some(op("openai")),
                "GEMINI_API_KEY" if ops.iter().any(|o| o == "gemini") => Some(op("gemini")),
                _ => None,
            }
        })
        .unwrap()
    }

    /// The `api_key_env` lookup seam: only `PATH` exists.
    fn env_seam(k: &str) -> Option<String> {
        (k == "PATH").then(path_env)
    }

    struct Harness {
        state: AppState,
        rx: mpsc::Receiver<Trace>,
    }

    impl Harness {
        async fn send(&self, req: axum::http::Request<Body>) -> (StatusCode, String) {
            let resp = app(self.state.clone()).unwrap().oneshot(req).await.unwrap();
            let status = resp.status();
            let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
            (status, String::from_utf8_lossy(&body).into_owned())
        }

        fn grants(&self) -> &Arc<SpendMeter> {
            self.state.vk.as_ref().unwrap().meter()
        }

        async fn trace(&mut self) -> Trace {
            tokio::time::timeout(std::time::Duration::from_secs(5), self.rx.recv())
                .await
                .expect("a trace")
                .expect("channel open")
        }
    }

    async fn harness(config: ProxyConfig) -> Harness {
        let vk = build(&config, env_seam, Timestamp::now()).unwrap();
        assert!(vk.is_some());
        let defs = config
            .routing
            .as_ref()
            .map(|r| r.providers.clone())
            .unwrap_or_default();
        let providers = crate::provider::ProviderRegistry::from_config(
            &defs,
            &config.upstream_anthropic,
            &config.upstream_openai,
        );
        let verified_cache = crate::proxy::build_verified_cache(&config).await.unwrap();
        let (traces, rx) = mpsc::channel(256);
        let state = AppState {
            config: Arc::new(config),
            http: reqwest::Client::new(),
            providers,
            gate_health: Arc::new(crate::gate::GateHealthRegistry::new()),
            shadow_ledger: Arc::new(crate::shadow::ShadowLedger::new()),
            byok: Default::default(),
            sessions: Default::default(),
            paired_ledger: Arc::new(crate::shadow::ShadowLedger::new()),
            experiments: Arc::default(),
            guardrails: Arc::new(crate::guard::GuardrailRegistry::new()),
            traces,
            adaptive: None,
            eprocess: None,
            bandit: None,
            promoter: None,
            verified_cache,
            predictor: None,
            prior: None,
            tenant_rate_limiter: None,
            spill: None,
            vk,
            mcp_gateway: None,
        };
        Harness { state, rx }
    }

    struct KeySpec<'a> {
        tenant: &'a str,
        daily: f64,
        inflight: u32,
        models: &'a [&'a str],
        rps: Option<u32>,
    }

    impl Default for KeySpec<'_> {
        fn default() -> Self {
            Self {
                tenant: "acme",
                daily: 100.0,
                inflight: 8,
                models: &[],
                rps: None,
            }
        }
    }

    fn mk_key(db: &str, team_usd: f64, spec: &KeySpec<'_>) -> CreatedKey {
        let s = VkStore::open(db).unwrap();
        s.set_team_budget(spec.tenant, team_usd).unwrap();
        s.create(
            &NewKey {
                tenant: spec.tenant.to_owned(),
                daily_usd: spec.daily,
                rps: spec.rps,
                max_inflight: spec.inflight,
                models: spec.models.iter().map(|m| (*m).to_owned()).collect(),
                label: None,
                expires_at: None,
            },
            Timestamp::now(),
        )
        .unwrap()
    }

    const MSG: &str = r#"{"model":"claude-haiku-4-5","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#;

    fn post(uri: &str) -> axum::http::request::Builder {
        axum::http::Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
    }

    fn msg_req(vk: &str) -> axum::http::Request<Body> {
        post("/v1/messages")
            .header("x-api-key", vk)
            .body(Body::from(MSG))
            .unwrap()
    }

    /// `x-firstpass-model` cannot reach past a key's allow-list: a key that does not cover the
    /// route stays refused, pinned or not.
    #[tokio::test]
    async fn model_pin_does_not_bypass_the_key_allow_list() {
        let upstream = spawn_mock(Mock::default()).await;
        let toml = enforce_toml(
            r#"["anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-4-5"]"#,
            "",
        );
        let db = temp_db();
        let config = vk_config(&db, &upstream, Some(toml), &["anthropic"], &[]);
        let narrow = mk_key(
            &db,
            100.0,
            &KeySpec {
                models: &["anthropic/claude-haiku-4-5"],
                ..KeySpec::default()
            },
        );
        let wide = mk_key(
            &db,
            100.0,
            &KeySpec {
                models: &["anthropic/*"],
                ..KeySpec::default()
            },
        );
        let h = harness(config).await;
        let pinned = |vk: &str, model: &str| {
            post("/v1/messages")
                .header("x-api-key", vk)
                .header("x-firstpass-model", model)
                .body(Body::from(MSG))
                .unwrap()
        };
        for model in ["anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-4-5"] {
            let (status, body) = h.send(pinned(narrow.plaintext(), model)).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{model}: {body}");
        }
        let (status, body) = h
            .send(pinned(wide.plaintext(), "anthropic/claude-sonnet-4-5"))
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    // ── T1: credentials ────────────────────────────────────────────────────────────────────

    /// The request one T1 case sends: the VK in `x-firstpass-key`, a caller decoy in every other
    /// credential header and in `?key=` (plus encoded / alternate spellings for Gemini).
    fn decoyed(uri: &str, body: &str, vk: &str, observe: bool) -> axum::http::Request<Body> {
        let sep = if uri.contains('?') { '&' } else { '?' };
        let uri = format!("{uri}{sep}key={DECOY}-q&%6Bey={DECOY}-enc&access_token={DECOY}-tok");
        let mut b = post(&uri)
            .header("x-firstpass-key", vk)
            .header("authorization", format!("Bearer {DECOY}-auth"))
            .header("x-api-key", format!("{DECOY}-xapi"))
            .header("x-goog-api-key", format!("{DECOY}-goog"));
        if observe {
            b = b.header("x-firstpass-mode", "observe");
        }
        b.body(Body::from(body.to_owned())).unwrap()
    }

    fn assert_clean(hits: &[Hit], case: &str) {
        assert!(!hits.is_empty(), "{case}: nothing reached the upstream");
        for h in hits {
            assert!(
                !h.dump.contains(DECOY),
                "{case}: caller credential leaked: {}",
                h.dump
            );
            assert!(
                !h.dump.contains(KEY_PREFIX),
                "{case}: the virtual key leaked: {}",
                h.dump
            );
            let want: &[(&str, String)] = if h.path.starts_with("/v1/messages") {
                &[("x-api-key", op("anthropic"))]
            } else if h.path.starts_with("/v1beta/") {
                &[("x-goog-api-key", op("gemini"))]
            } else {
                &[]
            };
            if want.is_empty() {
                // OpenAI-wire: the injected OpenAI key, or the custom provider's own env key.
                assert_eq!(h.creds.len(), 1, "{case}: {:?}", h.creds);
                assert_eq!(h.creds[0].0, "authorization", "{case}");
                assert!(
                    h.creds[0].1 == format!("Bearer {}", op("openai"))
                        || h.creds[0].1 == format!("Bearer {}", path_env()),
                    "{case}: unexpected credential"
                );
            } else {
                let got: Vec<(&str, &str)> = h
                    .creds
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_str()))
                    .collect();
                let want: Vec<(&str, &str)> = want.iter().map(|(k, v)| (*k, v.as_str())).collect();
                assert_eq!(got, want, "{case}: credentials at the upstream");
            }
        }
    }

    /// T1 (correction 1, 4): on every model route, observe and enforce, the upstream sees only
    /// the operator key for that path, never a caller credential from any header or `?key=`.
    #[tokio::test]
    async fn t1_upstream_sees_only_the_operator_key_on_every_route() {
        let chat = r#"{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}"#;
        let chat_s =
            r#"{"model":"gpt-4o-mini","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let resp = r#"{"model":"gpt-4o-mini","input":"hi"}"#;
        let resp_s = r#"{"model":"gpt-4o-mini","input":"hi","stream":true}"#;
        let msg_s = r#"{"model":"claude-haiku-4-5","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let gem = r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        let g = "/v1beta/models/gemini-2.0-flash";
        let gen_ = format!("{g}:generateContent");
        let stream = format!("{g}:streamGenerateContent?alt=sse");
        let count = format!("{g}:countTokens");
        let provider = "[[provider]]\nid = \"op\"\ndialect = \"openai\"\nbase_url = \"{U}\"\n\
                        api_key_env = \"PATH\"\n";
        // (ladder for the enforce state, [(uri, body, observe?)]).
        type Case<'a> = (&'a str, &'a str, bool);
        let cases: Vec<(&str, Vec<Case<'_>>)> = vec![
            (
                r#"["anthropic/claude-haiku-4-5"]"#,
                vec![
                    ("/v1/messages", MSG, false),
                    ("/v1/messages", msg_s, false),
                    ("/v1/messages", MSG, true),
                    ("/v1/messages", msg_s, true),
                    ("/v1/messages/count_tokens", MSG, false),
                ],
            ),
            (
                r#"["openai/gpt-4o-mini"]"#,
                vec![
                    ("/v1/chat/completions", chat, false),
                    ("/v1/chat/completions", chat_s, false),
                    ("/v1/chat/completions", chat, true),
                    ("/v1/chat/completions", chat_s, true),
                    ("/v1/responses", resp, false),
                    ("/v1/responses", resp_s, false),
                    ("/v1/responses", resp, true),
                    ("/v1/responses", resp_s, true),
                ],
            ),
            (
                r#"["op/m1"]"#,
                vec![
                    (gen_.as_str(), gem, false),
                    (stream.as_str(), gem, false),
                    (gen_.as_str(), gem, true),
                    (stream.as_str(), gem, true),
                    (count.as_str(), gem, false),
                ],
            ),
        ];
        for (ladder, reqs) in cases {
            for (uri, body, observe) in reqs {
                let mock = Mock::default();
                let upstream = spawn_mock(mock.clone()).await;
                let db = temp_db();
                let extra = provider.replace("{U}", &upstream);
                let toml = enforce_toml(ladder, &extra);
                let mut h = harness(vk_config(
                    &db,
                    &upstream,
                    Some(toml),
                    &["anthropic", "openai", "gemini"],
                    &[],
                ))
                .await;
                let k = mk_key(&db, 100.0, &KeySpec::default());
                let case = format!("{uri} observe={observe} ladder={ladder}");
                let (status, out) = h.send(decoyed(uri, body, k.plaintext(), observe)).await;
                assert_eq!(status, StatusCode::OK, "{case}: {out}");
                assert_clean(&mock.hits(), &case);
                // Count-tokens writes no receipt; every other case must have taken the path it
                // claims (an enforce case silently served by observe would test nothing).
                if !uri.contains("count") {
                    let t = h.trace().await;
                    let want = if observe {
                        firstpass_core::Mode::Observe
                    } else {
                        firstpass_core::Mode::Enforce
                    };
                    assert_eq!(t.mode, want, "{case}");
                    assert_eq!(t.key_id.as_deref(), Some(k.key_id.as_str()), "{case}");
                }
            }
        }
    }

    /// T1, unit half: `rewrite_credentials` itself leaves no caller credential in any header or
    /// the URI, on every route class. This catches a header dropped from the strip list even
    /// where the injected header would mask it at the upstream.
    #[test]
    fn t1_rewrite_strips_every_credential_header_and_the_key_param() {
        let keys = OperatorKeys {
            anthropic: Some(op("anthropic")),
            openai: Some(op("openai")),
            gemini: Some(op("gemini")),
        };
        for path in [
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/chat/completions",
            "/v1/responses",
            "/v1beta/models/m:generateContent",
            "/v1beta/models/m:streamGenerateContent",
            "/v1beta/models/m:countTokens",
            "/v1/receipts",
            "/v1/feedback",
        ] {
            let mut req = axum::http::Request::builder()
                .uri(format!("{path}?alt=sse&key={DECOY}&%6Bey={DECOY}&limit=5"))
                .body(Body::empty())
                .unwrap();
            for h in CALLER_CRED_HEADERS {
                req.headers_mut()
                    .append(h, format!("Bearer {DECOY}-{h}").parse().unwrap());
            }
            rewrite_credentials(&mut req, &keys).unwrap();
            let dump = format!("{:?}", req.headers());
            assert!(!dump.contains(DECOY), "{path}: {dump}");
            if route_class(path) == RouteClass::Other {
                // Not forwarded anywhere; only the `key` parameter itself is removed.
                assert_eq!(
                    req.uri().query(),
                    Some("alt=sse&%6Bey=caller-decoy&limit=5")
                );
                assert!(req.headers().is_empty(), "{path}: nothing injected");
            } else {
                assert_eq!(req.uri().query(), Some("alt=sse"), "{path}");
                assert_eq!(req.headers().len(), 1, "{path}: exactly the injected key");
            }
        }
    }

    /// C1: a mixed built-in ladder escalates across dialects, and each upstream sees only ITS
    /// dialect's operator key (never the caller's, never the other dialect's), on both inbound
    /// paths. `json-valid` fails every rung, so both rungs are called.
    #[tokio::test]
    async fn c1_mixed_builtin_ladder_uses_each_dialects_own_operator_key() {
        let ladders = [
            (
                r#"["openai/gpt-4o-mini", "anthropic/claude-haiku-4-5"]"#,
                "/v1/messages",
                MSG,
            ),
            (
                r#"["anthropic/claude-haiku-4-5", "openai/gpt-4o-mini"]"#,
                "/v1/chat/completions",
                r#"{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}"#,
            ),
        ];
        for (ladder, uri, body) in ladders {
            let mock = Mock::default();
            let upstream = spawn_mock(mock.clone()).await;
            let db = temp_db();
            let toml = format!(
                "{PRICES}[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = {ladder}\n\
                 gates = [\"json-valid\"]\n"
            );
            let mut h = harness(vk_config(
                &db,
                &upstream,
                Some(toml),
                &["anthropic", "openai"],
                &[],
            ))
            .await;
            let k = mk_key(&db, 100.0, &KeySpec::default());
            let (status, out) = h.send(decoyed(uri, body, k.plaintext(), false)).await;
            assert_eq!(status, StatusCode::OK, "{uri}: {out}");
            let t = h.trace().await;
            assert_eq!(t.attempts.len(), 2, "{uri}: escalated");
            let hits = mock.hits();
            assert_eq!(hits.len(), 2, "{uri}");
            for hit in hits {
                let want = if hit.path == "/v1/messages" {
                    ("x-api-key".to_owned(), op("anthropic"))
                } else {
                    assert_eq!(hit.path, "/v1/chat/completions");
                    (
                        "authorization".to_owned(),
                        format!("Bearer {}", op("openai")),
                    )
                };
                assert_eq!(hit.creds, vec![want], "{uri} -> {}", hit.path);
                assert!(!hit.dump.contains(DECOY), "{uri} -> {}", hit.path);
            }
        }
    }

    /// D2 defence in depth: should a rung lose its credential after startup (simulated by
    /// clearing the operator key in the live config), the enforce request is refused with 503
    /// before any upstream call, never sent keyless.
    #[tokio::test]
    async fn c1_request_time_guard_refuses_a_rung_without_credential() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let toml = enforce_toml(
            r#"["openai/gpt-4o-mini", "anthropic/claude-haiku-4-5"]"#,
            "",
        );
        let mut h = harness(vk_config(
            &db,
            &upstream,
            Some(toml),
            &["anthropic", "openai"],
            &[],
        ))
        .await;
        Arc::make_mut(&mut h.state.config).operator_keys.openai = None;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let (status, body) = h.send(msg_req(k.plaintext())).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert!(mock.hits().is_empty(), "{:?}", mock.hits());
    }

    /// C1: startup and request time cannot disagree. For every (ladder, operator keys) pair,
    /// startup accepts iff every inbound path's enforce request reaches an upstream (no 503).
    #[tokio::test]
    async fn c1_startup_and_request_time_agree_on_credentials() {
        let anth = r#"{"model":"claude-haiku-4-5","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#;
        let chat = r#"{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}"#;
        for ladder in [
            r#"["anthropic/claude-haiku-4-5"]"#,
            r#"["openai/gpt-4o-mini"]"#,
            r#"["openai/gpt-4o-mini", "anthropic/claude-haiku-4-5"]"#,
        ] {
            for ops in [&["anthropic", "openai"][..], &["anthropic"], &["openai"]] {
                let mock = Mock::default();
                let upstream = spawn_mock(mock.clone()).await;
                let db = temp_db();
                let cfg = vk_config(&db, &upstream, Some(enforce_toml(ladder, "")), ops, &[]);
                let starts = build(&cfg, env_seam, Timestamp::now()).is_ok();
                let needs_all = ["anthropic", "openai"]
                    .iter()
                    .filter(|p| ladder.contains(&format!("\"{p}/")))
                    .all(|p| ops.contains(p));
                assert_eq!(starts, needs_all, "{ladder} {ops:?}");
                if !starts {
                    continue;
                }
                let h = harness(cfg).await;
                let k = mk_key(&db, 100.0, &KeySpec::default());
                for (uri, body, p) in [
                    ("/v1/messages", anth, "anthropic"),
                    ("/v1/chat/completions", chat, "openai"),
                ] {
                    if !ops.contains(&p) {
                        continue; // that inbound path has no key to inject: T2's 503.
                    }
                    let (status, out) = h.send(decoyed(uri, body, k.plaintext(), false)).await;
                    assert_eq!(status, StatusCode::OK, "{ladder} {ops:?} {uri}: {out}");
                }
            }
        }
    }

    // ── T2 ─────────────────────────────────────────────────────────────────────────────────

    /// T2: no operator key for the path -> 503, the upstream receives nothing.
    #[tokio::test]
    async fn t2_missing_operator_key_is_503_and_nothing_is_forwarded() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        for (uri, body) in [
            (
                "/v1/chat/completions",
                r#"{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "/v1beta/models/gemini-2.0-flash:generateContent",
                r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
            ),
        ] {
            let req = post(uri)
                .header("authorization", format!("Bearer {}", k.plaintext()))
                .body(Body::from(body))
                .unwrap();
            let (status, out) = h.send(req).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{uri}: {out}");
            let v: Value = serde_json::from_str(&out).unwrap();
            assert_eq!(v["error"]["type"], "upstream_credential_unavailable");
        }
        assert!(mock.hits().is_empty());
        assert_eq!(
            h.grants().key_usage(&k.key_id),
            (0.0, 0.0, 0),
            "no admission"
        );
    }

    // ── T3 / T4: opaque 401, revocation ────────────────────────────────────────────────────

    /// T3 (+ corrections 5, 7): unknown id, wrong secret, revoked, expired, malformed, two
    /// different VKs, and a corrupt stored row all get the identical 401; nothing is forwarded.
    /// Exactly one constant-time compare happens on each verify path.
    #[tokio::test]
    async fn t3_every_bad_key_is_the_same_401_with_one_compare() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let good = mk_key(&db, 100.0, &KeySpec::default());
        let s = VkStore::open(&db).unwrap();
        let revoked = mk_key(&db, 100.0, &KeySpec::default());
        s.revoke(&revoked.key_id, Timestamp::now()).unwrap();
        let mut exp = NewKey {
            tenant: "acme".to_owned(),
            daily_usd: 1.0,
            rps: None,
            max_inflight: 1,
            models: vec![],
            label: None,
            expires_at: Some(Timestamp::now() - jiff::SignedDuration::from_secs(60)),
        };
        let expired = s.create(&exp, Timestamp::now()).unwrap();
        exp.expires_at = None;
        let corrupt = s.create(&exp, Timestamp::now()).unwrap();
        s.conn
            .execute(
                "UPDATE virtual_keys SET allowed_models = 'not json' WHERE key_id = ?1",
                [&corrupt.key_id],
            )
            .unwrap();
        let (id, secret) = good.plaintext().split_once('.').unwrap();
        let cases = [
            ("wrong secret", format!("{id}.{}", "0".repeat(64))),
            ("unknown id", format!("vk_{}.{secret}", "f".repeat(16))),
            ("revoked", revoked.plaintext().to_owned()),
            ("expired", expired.plaintext().to_owned()),
            ("malformed", "vk_zz.nope".to_owned()),
            ("corrupt row", corrupt.plaintext().to_owned()),
        ];
        let mut bodies = std::collections::HashSet::new();
        for (name, key) in &cases {
            let (status, body) = h.send(msg_req(key)).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{name}");
            bodies.insert(body);
            // The same verify the middleware runs, on this thread so the compare counter is
            // visible: exactly one compare (the corrupt row errors before comparing, and denies).
            COMPARES.with(|c| c.set(0));
            let got = h.state.vk.as_ref().unwrap().verify(key, Timestamp::now());
            if *name == "corrupt row" {
                assert!(
                    got.is_err(),
                    "a corrupt row is an error (denied), never Valid"
                );
            } else {
                assert!(matches!(got, Ok(None)), "{name}");
                assert_eq!(COMPARES.with(std::cell::Cell::get), 1, "{name}: compares");
            }
        }
        // Two different VKs in one request.
        let req = post("/v1/messages")
            .header("x-api-key", good.plaintext())
            .header("authorization", format!("Bearer {}", revoked.plaintext()))
            .body(Body::from(MSG))
            .unwrap();
        let (status, body) = h.send(req).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        bodies.insert(body);
        assert_eq!(
            bodies.len(),
            1,
            "every failure has the same body: {bodies:?}"
        );
        assert!(mock.hits().is_empty(), "nothing forwarded");
        let (status, _) = h.send(msg_req(good.plaintext())).await;
        assert_eq!(status, StatusCode::OK, "the good key still works");
    }

    /// T4: revoking a key takes effect on the very next request.
    #[tokio::test]
    async fn t4_revocation_applies_to_the_next_request() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        VkStore::open(&db)
            .unwrap()
            .revoke(&k.key_id, Timestamp::now())
            .unwrap();
        assert_eq!(
            h.send(msg_req(k.plaintext())).await.0,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(mock.hits().len(), 1);
    }

    // ── T5-T9: budgets ─────────────────────────────────────────────────────────────────────

    /// T5: a key at its cap gets 402 and nothing is forwarded; the body names no key, team or
    /// figure.
    #[tokio::test]
    async fn t5_key_at_cap_is_402_and_not_forwarded() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let mut h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(
            &db,
            100.0,
            &KeySpec {
                // Fits one request's floor (finding D: a floor above the cap is never admitted)
                // but not its real cost (the mock reports $0.0035).
                daily: 0.002,
                ..KeySpec::default()
            },
        );
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        let t = h.trace().await;
        assert!(t.final_.total_cost_usd > 0.002);
        let (status, body) = h.send(msg_req(k.plaintext())).await;
        assert_eq!(status, StatusCode::PAYMENT_REQUIRED);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "budget_exceeded");
        assert!(
            !body.contains(&k.key_id) && !body.contains("acme"),
            "{body}"
        );
        assert!(!body.contains("1e-9") && !body.contains("0.0"), "{body}");
        assert_eq!(
            mock.hits().len(),
            1,
            "the refused request was not forwarded"
        );
    }

    /// T5 under concurrency (correction 6): with the key's last cost `c` already spent and a cap
    /// of `2.5c`, a burst of 8 concurrent requests admits exactly one: each admission reserves
    /// its estimate before the upstream call, so the burst cannot all pass one unpaid check.
    #[tokio::test]
    async fn t5_concurrent_burst_cannot_overshoot_the_key_cap() {
        let mock = Mock {
            delay_ms: 200,
            ..Mock::default()
        };
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let mut h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let probe = mk_key(&db, 100.0, &KeySpec::default());
        assert_eq!(h.send(msg_req(probe.plaintext())).await.0, StatusCode::OK);
        let c = h.trace().await.final_.total_cost_usd;
        let k = mk_key(
            &db,
            100.0,
            &KeySpec {
                daily: 2.5 * c,
                ..KeySpec::default()
            },
        );
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        h.trace().await;
        let tasks: Vec<_> = (0..8)
            .map(|_| {
                let router = app(h.state.clone()).unwrap();
                let req = msg_req(k.plaintext());
                tokio::spawn(async move { router.oneshot(req).await.unwrap().status() })
            })
            .collect();
        let mut ok = 0;
        for t in tasks {
            match t.await.unwrap() {
                StatusCode::OK => ok += 1,
                s => assert_eq!(s, StatusCode::PAYMENT_REQUIRED),
            }
        }
        assert_eq!(
            ok, 1,
            "only the request that fits under the cap is admitted"
        );
        h.trace().await;
        let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
        assert!(spent <= 2.5 * c + 1e-12, "spent {spent} > cap {}", 2.5 * c);
        assert_eq!((reserved, inflight), (0.0, 0));
    }

    /// Correction 6: the reservation and in-flight slot are released on every exit path: an
    /// upstream transport error, a client that drops a stream mid-way, and an enforce request
    /// rejected before any trace (bad body).
    #[tokio::test]
    async fn reservation_is_released_on_error_disconnect_and_rejection() {
        // (a) Upstream unreachable: an error receipt ($0) is still written and the slot freed.
        let db = temp_db();
        let mut h = harness(vk_config(
            &db,
            "http://127.0.0.1:1",
            None,
            &["anthropic"],
            &[],
        ))
        .await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let (status, _) = h.send(msg_req(k.plaintext())).await;
        assert!(status.is_server_error(), "{status}");
        let t = h.trace().await;
        assert_eq!(t.key_id.as_deref(), Some(k.key_id.as_str()));
        // Dispatched with no usage back: "unknown" is charged the floor, never $0 (second
        // review), and the slot and reservation are freed.
        let floor = (MSG.len() as f64 + 16.0 * 5.0) / 1e6;
        let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
        assert!((spent - floor).abs() < 1e-12, "{spent} {floor}");
        assert_eq!((reserved, inflight), (0.0, 0));

        // (b) Client disconnects mid-stream.
        let hold = Arc::new(tokio::sync::Notify::new());
        let mock = Mock {
            hold: Some(Arc::clone(&hold)),
            ..Mock::default()
        };
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let mut h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let body = r#"{"model":"claude-haiku-4-5","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let req = post("/v1/messages")
            .header("x-api-key", k.plaintext())
            .body(Body::from(body))
            .unwrap();
        let resp = app(h.state.clone()).unwrap().oneshot(req).await.unwrap();
        assert_eq!(h.grants().key_usage(&k.key_id).2, 1);
        read_first_chunk_then_drop(resp).await;
        let t = h.trace().await;
        assert_eq!(t.key_id.as_deref(), Some(k.key_id.as_str()));
        let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
        assert_eq!((reserved, inflight), (0.0, 0));
        // Finding 3: dropped before `message_delta`, so the output is unreported; the key is
        // charged the output-inclusive floor (haiku $1/$5: body bytes in + max_tokens 16 out),
        // not the input-only receipt.
        let floor = (body.len() as f64 * 1.0 + 16.0 * 5.0) / 1e6;
        assert!(t.final_.total_cost_usd > 0.0, "message_start input parsed");
        assert!(
            spent >= floor - 1e-12 && spent >= t.final_.total_cost_usd + 16.0 * 5.0 / 1e6 - 1e-12,
            "partial stream debited {spent}, floor {floor}, receipt {}",
            t.final_.total_cost_usd
        );
        hold.notify_one();

        // (c) Enforce rejects the body before any trace.
        let db = temp_db();
        let toml = enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "");
        let mut h = harness(vk_config(&db, &upstream, Some(toml), &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        // Warm up first, so the rejected request holds a non-zero reservation to release.
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        let spent = h.trace().await.final_.total_cost_usd;
        let req = post("/v1/messages")
            .header("x-api-key", k.plaintext())
            .body(Body::from(r#"{"model":"claude-haiku-4-5"}"#))
            .unwrap();
        let (status, _) = h.send(req).await;
        assert!(status.is_client_error(), "{status}");
        assert_eq!(h.grants().key_usage(&k.key_id), (spent, 0.0, 0));
    }

    /// Read the first body chunk (so the SSE tap parses the first event, as a real client
    /// would), then disconnect.
    async fn read_first_chunk_then_drop(resp: Response) {
        use futures_core::Stream as _;
        let mut s = resp.into_body().into_data_stream();
        let first = std::future::poll_fn(|cx| std::pin::Pin::new(&mut s).poll_next(cx)).await;
        assert!(matches!(first, Some(Ok(_))), "first chunk");
    }

    // ── Findings 2/3: streams are never metered at $0 ────────────────────────────────────

    const CHAT_STREAM: &str = r#"{"model":"gpt-4o-mini","stream":true,"max_tokens":100,"messages":[{"role":"user","content":"hi"}]}"#;
    const RESP_STREAM: &str =
        r#"{"model":"gpt-4o-mini","stream":true,"max_output_tokens":100,"input":"hi"}"#;
    const GEM_STREAM: &str = r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":100}}"#;
    const GEM_STREAM_URI: &str = "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse";

    /// One observe stream on a fresh key: `(spent, receipt)`. With `drop_early` the client
    /// disconnects after the first event (the mock holds there).
    async fn stream_spend(
        uri: &str,
        body: &'static str,
        no_usage: bool,
        drop_early: bool,
    ) -> (f64, Trace) {
        stream_spend_with(PRICES, uri, body, no_usage, drop_early).await
    }

    /// [`stream_spend`] under the config `toml`.
    async fn stream_spend_with(
        toml: &str,
        uri: &str,
        body: &'static str,
        no_usage: bool,
        drop_early: bool,
    ) -> (f64, Trace) {
        let hold = Arc::new(tokio::sync::Notify::new());
        let mock = Mock {
            hold: drop_early.then(|| Arc::clone(&hold)),
            no_usage,
            ..Mock::default()
        };
        let upstream = spawn_mock(mock).await;
        let db = temp_db();
        let mut h = harness(vk_config(
            &db,
            &upstream,
            Some(toml.to_owned()),
            &["openai", "gemini"],
            &[],
        ))
        .await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let req = post(uri)
            .header("x-firstpass-key", k.plaintext())
            .body(Body::from(body))
            .unwrap();
        let resp = app(h.state.clone()).unwrap().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{uri}");
        if drop_early {
            read_first_chunk_then_drop(resp).await;
        } else {
            axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
        }
        let t = h.trace().await;
        let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
        assert_eq!((reserved, inflight), (0.0, 0), "{uri}");
        hold.notify_one();
        (spent, t)
    }

    /// Finding 2b: a VK chat stream that did not ask for usage is sent `include_usage` and is
    /// debited its true cost (gpt-4o-mini $0.15/$0.6: 1000 in + 500 out = $0.00045), not $0 and
    /// not the floor.
    #[tokio::test]
    async fn chat_stream_without_include_usage_is_debited_true_cost() {
        // A session cap wraps the key's own meter, and changes neither.
        for cap in ["", "[budget]\nper_session_usd = 100.0\n"] {
            let toml = format!("{PRICES}\n{cap}");
            let (spent, t) =
                stream_spend_with(&toml, "/v1/chat/completions", CHAT_STREAM, false, false).await;
            assert!((spent - 0.00045).abs() < 1e-12, "spent {spent} {cap}");
            assert!((t.final_.total_cost_usd - 0.00045).abs() < 1e-12);
        }
    }

    /// Finding 2a: a Responses stream is priced from `response.completed`'s usage, receipt and
    /// debit alike.
    #[tokio::test]
    async fn responses_stream_is_debited_from_response_completed() {
        let (spent, t) = stream_spend("/v1/responses", RESP_STREAM, false, false).await;
        assert!((t.final_.total_cost_usd - 0.00045).abs() < 1e-12, "{t:?}");
        assert!((spent - 0.00045).abs() < 1e-12, "spent {spent}");
    }

    /// Finding 2c: a stream that completes but never reports usage is debited the floor: body
    /// bytes in + `max_tokens` (100) out at the model's rates. Each API's stream.
    #[tokio::test]
    async fn stream_without_usage_is_debited_the_fallback() {
        for (uri, body, i, o) in [
            ("/v1/chat/completions", CHAT_STREAM, 0.15, 0.6),
            ("/v1/responses", RESP_STREAM, 0.15, 0.6),
            (GEM_STREAM_URI, GEM_STREAM, 1.5, 7.5),
        ] {
            let (spent, t) = stream_spend(uri, body, true, false).await;
            let floor = (body.len() as f64 * i + 100.0 * o) / 1e6;
            assert_eq!(t.final_.total_cost_usd, 0.0, "{uri}");
            assert!(
                (spent - floor).abs() < 1e-12,
                "{uri}: spent {spent}, floor {floor}"
            );
        }
    }

    /// Finding 3: a client that disconnects before the final usage is debited at least the
    /// output-inclusive floor on the OpenAI chat, Responses and Gemini streams. Gemini has
    /// already reported a partial running count, so its receipt is > $0 (and so not caught by
    /// the "$0 answer" rule) but below the floor.
    #[tokio::test]
    async fn dropped_streams_are_debited_the_fallback() {
        for (uri, body, i, o) in [
            ("/v1/chat/completions", CHAT_STREAM, 0.15, 0.6),
            ("/v1/responses", RESP_STREAM, 0.15, 0.6),
            (GEM_STREAM_URI, GEM_STREAM, 1.5, 7.5),
        ] {
            let (spent, t) = stream_spend(uri, body, false, true).await;
            let floor = (body.len() as f64 * i + 100.0 * o) / 1e6;
            if uri == GEM_STREAM_URI {
                assert!(t.final_.total_cost_usd > 0.0, "partial Gemini usage parsed");
            }
            assert!(
                spent >= floor - 1e-12,
                "{uri}: spent {spent}, floor {floor}"
            );
            assert!(spent > t.final_.total_cost_usd, "{uri}");
        }
    }

    /// Each model's floor is one call's worst case (body bytes in, the largest output cap out);
    /// an unpriced model gets no floor (refused at dispatch); a non-integer cap fails closed.
    #[test]
    fn floors_price_each_model_and_fail_closed() {
        let prices = firstpass_core::cost::PriceTable::new()
            .with_rates("a/x", 1.0, 2.0, None)
            .with_rates("b/y", 3.0, 10.0, None);
        let body = br#"{"max_tokens":10,"max_completion_tokens":1000}"#;
        let n = body.len() as f64;
        let f = floors(&prices, ["a/x", "b/y", "z/unpriced"].into_iter(), body, 0).unwrap();
        assert_eq!(f.len(), 2);
        assert!((f["a/x"] - (n + 2000.0) / 1e6).abs() < 1e-15);
        assert!((f["b/y"] - (n * 3.0 + 10_000.0) / 1e6).abs() < 1e-15);
        let f = floors(&prices, ["a/x"].into_iter(), b"{}", 0).unwrap();
        assert!((f["a/x"] - (2.0 + DEFAULT_MAX_OUTPUT_TOKENS as f64 * 2.0) / 1e6).abs() < 1e-15);
        for bad in [
            &br#"{"max_tokens":1.5}"#[..],
            br#"{"max_tokens":"9"}"#,
            b"[1]",
            b"{",
        ] {
            assert!(floors(&prices, ["a/x"].into_iter(), bad, 0).is_err());
        }
    }

    /// Item 7 and must-fix 1: each inline image adds [`IMAGE_INPUT_TOKENS`] of input; Anthropic's
    /// thinking budget raises the output cap to itself (billed inside `max_tokens`); Gemini's is
    /// added on top, and dynamic (`-1`) adds the default cap.
    #[test]
    fn floors_count_images_and_thinking_budgets() {
        let prices = firstpass_core::cost::PriceTable::new().with_rates("a/x", 1.0, 2.0, None);
        let floor = |body: &[u8], images| {
            floors(&prices, ["a/x"].into_iter(), body, images).unwrap()["a/x"]
        };
        let close = |got: f64, input: f64, out: f64| {
            assert!(
                (got - (input + out * 2.0) / 1e6).abs() < 1e-15,
                "{got} vs {input}+{out}"
            );
        };
        let b = br#"{"max_tokens":10}"#;
        close(
            floor(b, 3),
            b.len() as f64 + 3.0 * IMAGE_INPUT_TOKENS as f64,
            10.0,
        );
        let b = br#"{"max_tokens":10,"thinking":{"type":"enabled","budget_tokens":4000}}"#;
        close(floor(b, 0), b.len() as f64, 4000.0);
        let b = br#"{"max_tokens":9000,"thinking":{"type":"enabled","budget_tokens":4000}}"#;
        close(floor(b, 0), b.len() as f64, 9000.0);
        let b = br#"{"generationConfig":{"maxOutputTokens":100,"thinkingConfig":{"thinkingBudget":500}}}"#;
        close(floor(b, 0), b.len() as f64, 600.0);
        // The spelling `camel_case_only` keeps from virtual keys, and that Gemini also takes.
        let b = br#"{"generation_config":{"max_output_tokens":100,"candidate_count":2,"thinking_config":{"thinking_budget":500}}}"#;
        close(floor(b, 0), b.len() as f64, 1200.0);
        let both = br#"{"generationConfig":{"maxOutputTokens":1},"generation_config":{"max_output_tokens":9}}"#;
        assert!(
            output_cap(both).is_err(),
            "which one counts is not ours to guess"
        );
        let b = br#"{"generationConfig":{"maxOutputTokens":100,"thinkingConfig":{"thinkingBudget":-1}}}"#;
        close(
            floor(b, 0),
            b.len() as f64,
            100.0 + DEFAULT_MAX_OUTPUT_TOKENS as f64,
        );
    }

    /// `floors` applies the long-context tier when the request body exceeds the threshold.
    ///
    /// A request whose body bytes > the long-context threshold gets the higher per-token rate, so
    /// the worst-case floor is higher. Using the base rate would underestimate and allow the cap
    /// to be passed. `cost_with_cache` is the right primitive because it applies the tier first.
    ///
    /// Setup: model with $1/M base, $4/M long-context, threshold = 100 bytes.
    /// Body: 150 bytes (> threshold) → long-context tier applies.
    /// max_tokens = 10 → out = 10. cost = (150 * $4 + 10 * $4) / 1e6 (output rate = $4/M long-ctx).
    ///
    /// Wait, `floors` treats output at `out_rate`. `cost_with_cache` uses `long_context_output_per_mtok`
    /// for output when the tier is active. Here, model price: in=$1, out=$2, lc_in=$4, lc_out=$8,
    /// threshold=100.  body=150 bytes → input=150 (> 100) → tier active.
    /// cost = (150 * $4 + 10 * $8) / 1e6.
    ///
    /// Mutation-check: without the tier, cost = (150 * $1 + 10 * $2) / 1e6 (smaller). If floors
    /// used `p.cost()` instead of `p.cost_with_cache()`, the floor would be underestimated and
    /// the cap could be passed for long-context requests.
    #[test]
    fn floors_applies_long_context_tier_to_budget_estimate() {
        use firstpass_core::cost::PriceTable;
        // Model: $1/M input, $2/M output at base. Long-context threshold = 100 bytes;
        // above it: $4/M input, $8/M output.
        let prices = PriceTable::new()
            .with_rates("lc/model", 1.0, 2.0, None)
            .with_long_context_tier("lc/model", Some(100), Some(4.0), Some(8.0));

        // Body of 150 bytes (> threshold of 100). max_tokens = 10.
        let body = serde_json::json!({"max_tokens": 10, "messages": "x".repeat(130)}).to_string();
        let body_bytes = body.as_bytes();
        let n = body_bytes.len() as f64;
        assert!(
            n > 100.0,
            "body must exceed the 100-byte threshold; got {n}"
        );

        let f = floors(&prices, ["lc/model"].into_iter(), body_bytes, 0).unwrap();
        // Long-context tier active: input rate = $4/M, output rate = $8/M.
        let expected = (n * 4.0 + 10.0 * 8.0) / 1e6;
        assert!(
            (f["lc/model"] - expected).abs() < 1e-10,
            "floor with long-context tier = {}, expected {expected}",
            f["lc/model"]
        );

        // Mutation-check: without the tier (body < threshold), floor uses base rates.
        let short_body = br#"{"max_tokens": 10}"#;
        let n2 = short_body.len() as f64;
        assert!(
            n2 < 100.0,
            "short body must be below the 100-byte threshold"
        );
        let f2 = floors(&prices, ["lc/model"].into_iter(), short_body, 0).unwrap();
        let expected2 = (n2 * 1.0 + 10.0 * 2.0) / 1e6;
        assert!(
            (f2["lc/model"] - expected2).abs() < 1e-10,
            "floor without tier = {}, expected {expected2}",
            f2["lc/model"]
        );
        // The long-context floor must be strictly larger than the base-rate floor.
        assert!(
            f["lc/model"] > f2["lc/model"],
            "long-context floor ({}) must exceed base-rate floor ({})",
            f["lc/model"],
            f2["lc/model"]
        );
    }

    /// `floors` uses body bytes as the input token count, and `long_context_threshold` is in
    /// tokens.  Bytes over-count tokens (UTF-8 text tokenises at <1 token/byte), so the
    /// long-context tier can activate for a body whose actual token count is below the threshold.
    ///
    /// This test makes that behaviour explicit and mutation-checks it: a body whose byte count
    /// exceeds the threshold gets the tiered (higher) rate, even though its actual token count
    /// (here, hand-waved to 50 by using ASCII) might be lower than the 100-token threshold.
    ///
    /// The consequence: a VK whose `max_cost_per_request` is set to a value between the base-rate
    /// floor and the tiered floor will refuse such a request.  Operators must raise the key's
    /// max_cost_per_request to admit it.
    #[test]
    fn floors_bytes_over_token_threshold_activates_tiered_rate() {
        use firstpass_core::cost::PriceTable;
        // Model: $1/M input, $2/M output at base. Long-context threshold = 100 (tokens).
        // Tiered: $4/M input, $8/M output.
        let prices = PriceTable::new()
            .with_rates("lc/model", 1.0, 2.0, None)
            .with_long_context_tier("lc/model", Some(100), Some(4.0), Some(8.0));

        // Build a JSON body whose byte count exceeds 100 but whose real token count would be ~50
        // (this is ASCII text — roughly 4 bytes per token for English prose, so a 110-byte body
        // is about 27-28 tokens, well below 100 tokens).  `floors` sees bytes, not tokens.
        let body = format!(
            "{{\"max_tokens\":10,\"messages\":\"{}\"}}",
            "a".repeat(90) // padding to push total byte count above 100
        );
        let body_bytes = body.as_bytes();
        let n = body_bytes.len() as f64;
        assert!(n > 100.0, "body must exceed the 100-byte threshold; n={n}");

        let f = floors(&prices, ["lc/model"].into_iter(), body_bytes, 0).unwrap();
        // Tiered rate applies (bytes > threshold): $4/M in, $8/M out.
        let tiered = (n * 4.0 + 10.0 * 8.0) / 1e6;
        assert!(
            (f["lc/model"] - tiered).abs() < 1e-10,
            "floor should use tiered rate when bytes > threshold; got {}, expected {tiered}",
            f["lc/model"]
        );

        // Mutation-check: if floors used actual token counts (hypothetically 50 < 100), the base
        // rate would apply and the floor would be smaller.
        let base_floor = (n * 1.0 + 10.0 * 2.0) / 1e6;
        assert!(
            f["lc/model"] > base_floor,
            "tiered floor ({}) must exceed base-rate floor ({base_floor})",
            f["lc/model"]
        );
    }

    /// Finding 2d: with no spend history the first requests reserve the floor, so a concurrent
    /// first burst on a fresh key is bounded by the cap: cap = 2.5 floors admits exactly 2.
    #[tokio::test]
    async fn first_request_burst_is_bounded_by_the_floor() {
        let mock = Mock {
            delay_ms: 300,
            ..Mock::default()
        };
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(
            &db,
            &upstream,
            Some(PRICES.to_owned()),
            &["openai"],
            &[],
        ))
        .await;
        let body = r#"{"model":"gpt-4o-mini","max_tokens":1000,"messages":[{"role":"user","content":"hi"}]}"#;
        let floor = (body.len() as f64 * 0.15 + 1000.0 * 0.6) / 1e6;
        let k = mk_key(
            &db,
            100.0,
            &KeySpec {
                daily: 2.5 * floor,
                inflight: 16,
                ..KeySpec::default()
            },
        );
        let tasks: Vec<_> = (0..6)
            .map(|_| {
                let router = app(h.state.clone()).unwrap();
                let req = post("/v1/chat/completions")
                    .header("x-firstpass-key", k.plaintext())
                    .body(Body::from(body))
                    .unwrap();
                tokio::spawn(async move { router.oneshot(req).await.unwrap().status() })
            })
            .collect();
        let mut codes = Vec::new();
        for t in tasks {
            codes.push(t.await.unwrap());
        }
        let ok = codes.iter().filter(|c| **c == StatusCode::OK).count();
        let refused = codes
            .iter()
            .filter(|c| **c == StatusCode::PAYMENT_REQUIRED)
            .count();
        assert_eq!((ok, refused), (2, 4), "{codes:?}");
        // Finding D: a floor above the whole daily cap is refused even with nothing committed.
        let hits = mock.hits().len();
        let tiny = mk_key(
            &db,
            100.0,
            &KeySpec {
                daily: 0.5 * floor,
                ..KeySpec::default()
            },
        );
        let req = post("/v1/chat/completions")
            .header("x-firstpass-key", tiny.plaintext())
            .body(Body::from(body))
            .unwrap();
        assert_eq!(h.send(req).await.0, StatusCode::PAYMENT_REQUIRED);
        assert_eq!(mock.hits().len(), hits, "nothing forwarded");
        assert_eq!(h.grants().key_usage(&tiny.key_id), (0.0, 0.0, 0));
    }

    /// Finding 2e: `x-firstpass-mode: observe` is honoured for a VK on an enforce route, and the
    /// observe stream it takes is debited like any other (haiku: 1000 in + 500 out = $0.0035).
    #[tokio::test]
    async fn observe_header_on_enforce_route_is_debited() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let toml = enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "");
        let mut h = harness(vk_config(&db, &upstream, Some(toml), &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let body = r#"{"model":"claude-haiku-4-5","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let req = post("/v1/messages")
            .header("x-api-key", k.plaintext())
            .header("x-firstpass-mode", "observe")
            .body(Body::from(body))
            .unwrap();
        assert_eq!(h.send(req).await.0, StatusCode::OK);
        let t = h.trace().await;
        assert_eq!(t.mode, firstpass_core::Mode::Observe);
        assert_eq!(t.key_id.as_deref(), Some(k.key_id.as_str()));
        let (spent, _, _) = h.grants().key_usage(&k.key_id);
        assert!((spent - 0.0035).abs() < 1e-12, "spent {spent}");
    }

    // ── Finding 4: server-side tools and betas ──────────────────────────────────────────

    /// Finding 4: a VK request declaring a server-side tool (or field) is refused with 400 on
    /// each API and nothing reaches the upstream; client-executed tools pass.
    #[tokio::test]
    async fn server_side_tools_are_refused_client_tools_pass() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(
            &db,
            &upstream,
            Some(PRICES.to_owned()),
            &["anthropic", "openai", "gemini"],
            &[],
        ))
        .await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let msg = |extra: &str| {
            format!(
                r#"{{"model":"claude-haiku-4-5","max_tokens":16,"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
            )
        };
        let chat = |extra: &str| {
            format!(
                r#"{{"model":"gpt-4o-mini","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
            )
        };
        let resp = |extra: &str| format!(r#"{{"model":"gpt-4o-mini","input":"hi"{extra}}}"#);
        let gem = |extra: &str| {
            format!(r#"{{"contents":[{{"role":"user","parts":[{{"text":"hi"}}]}}]{extra}}}"#)
        };
        let gem_uri = "/v1beta/models/gemini-2.5-pro:generateContent";
        let fun = r#"{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}"#;
        let refused = [
            (
                "/v1/messages",
                msg(r#","tools":[{"type":"web_search_20250305","name":"web_search"}]"#),
            ),
            (
                "/v1/messages",
                msg(r#","tools":[{"type":"code_execution_20250522","name":"code_execution"}]"#),
            ),
            (
                "/v1/messages",
                msg(r#","mcp_servers":[{"type":"url","url":"http://x","name":"x"}]"#),
            ),
            ("/v1/chat/completions", chat(r#","web_search_options":{}"#)),
            (
                "/v1/chat/completions",
                chat(r#","tools":[{"type":"web_search"}]"#),
            ),
            ("/v1/responses", resp(r#","tools":[{"type":"web_search"}]"#)),
            (
                "/v1/responses",
                resp(r#","tools":[{"type":"web_search_preview"}]"#),
            ),
            (
                "/v1/responses",
                resp(r#","tools":[{"type":"file_search","vector_store_ids":["v"]}]"#),
            ),
            (
                "/v1/responses",
                resp(r#","tools":[{"type":"code_interpreter","container":{"type":"auto"}}]"#),
            ),
            (
                "/v1/responses",
                resp(r#","tools":[{"type":"image_generation"}]"#),
            ),
            (
                "/v1/responses",
                resp(r#","tools":[{"type":"mcp","server_label":"x","server_url":"http://x"}]"#),
            ),
            (gem_uri, gem(r#","tools":[{"googleSearch":{}}]"#)),
            (gem_uri, gem(r#","tools":[{"codeExecution":{}}]"#)),
            (
                gem_uri,
                gem(r#","tools":[{"functionDeclarations":[],"urlContext":{}}]"#),
            ),
        ];
        for (uri, body) in &refused {
            let req = post(uri)
                .header("x-firstpass-key", k.plaintext())
                .body(Body::from(body.clone()))
                .unwrap();
            let (status, out) = h.send(req).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body}: {out}");
            assert!(out.contains("not available with virtual keys"), "{out}");
        }
        assert!(mock.hits().is_empty(), "{:?}", mock.hits());
        let allowed = [
            (
                "/v1/messages",
                msg(r#","tools":[{"name":"f","input_schema":{"type":"object"}}]"#),
            ),
            (
                "/v1/messages",
                msg(r#","tools":[{"type":"bash_20250124","name":"bash"}]"#),
            ),
            (
                "/v1/chat/completions",
                chat(&format!(r#","tools":[{fun}]"#)),
            ),
            (
                "/v1/responses",
                resp(r#","tools":[{"type":"function","name":"f","parameters":{"type":"object"}}]"#),
            ),
            (
                gem_uri,
                gem(r#","tools":[{"functionDeclarations":[{"name":"f"}]}]"#),
            ),
        ];
        for (uri, body) in &allowed {
            let req = post(uri)
                .header("x-firstpass-key", k.plaintext())
                .body(Body::from(body.clone()))
                .unwrap();
            let (status, out) = h.send(req).await;
            assert_eq!(status, StatusCode::OK, "{uri} {body}: {out}");
        }
        assert_eq!(mock.hits().len(), allowed.len());
    }

    /// The operator's OpenAI key is used with the operator's organization, project and betas,
    /// whatever the caller sends, on observe and enforce alike.
    #[tokio::test]
    async fn a_virtual_key_cannot_choose_the_openai_organization_project_or_beta() {
        for toml in [
            PRICES.to_owned(),
            enforce_toml(r#"["openai/gpt-4o-mini"]"#, ""),
        ] {
            let mock = Mock::default();
            let upstream = spawn_mock(mock.clone()).await;
            let db = temp_db();
            let h = harness(vk_config(&db, &upstream, Some(toml), &["openai"], &[])).await;
            let k = mk_key(&db, 100.0, &KeySpec::default());
            for (uri, body) in [
                (
                    "/v1/chat/completions",
                    json!({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}),
                ),
                (
                    "/v1/responses",
                    json!({"model": "gpt-4o-mini", "input": "hi", "store": false}),
                ),
            ] {
                let req = axum::http::Request::post(uri)
                    .header("authorization", format!("Bearer {}", k.plaintext()))
                    .header("openai-organization", DECOY)
                    .header("openai-project", DECOY)
                    .header("openai-beta", DECOY)
                    .body(Body::from(body.to_string()))
                    .unwrap();
                let (status, body) = h.send(req).await;
                assert_eq!(status, StatusCode::OK, "{uri}: {body}");
            }
            let hits = mock.hits();
            assert_eq!(hits.len(), 2);
            for hit in hits {
                assert!(!hit.dump.contains(DECOY), "{}", hit.dump);
                assert!(hit.dump.contains(&op("openai")), "{}", hit.dump);
            }
        }
    }

    /// Finding 4: `anthropic-beta` reaches the upstream holding only allow-listed flags (observe
    /// and enforce), and is dropped when none are allowed.
    #[tokio::test]
    async fn anthropic_beta_is_filtered_to_the_allow_list() {
        for toml in [
            None,
            Some(enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "")),
        ] {
            let mock = Mock::default();
            let upstream = spawn_mock(mock.clone()).await;
            let db = temp_db();
            let h = harness(vk_config(&db, &upstream, toml.clone(), &["anthropic"], &[])).await;
            let k = mk_key(&db, 100.0, &KeySpec::default());
            for beta in [
                "claude-code-20250219, mcp-client-2025-04-04,context-1m-2025-08-07",
                "code-execution-2025-05-22",
            ] {
                let req = post("/v1/messages")
                    .header("x-api-key", k.plaintext())
                    .header("anthropic-beta", beta)
                    .body(Body::from(MSG))
                    .unwrap();
                assert_eq!(h.send(req).await.0, StatusCode::OK);
            }
            let hits = mock.hits();
            assert_eq!(hits.len(), 2);
            let enforce = toml.is_some();
            assert!(
                hits[0].dump.contains("claude-code-20250219"),
                "{enforce}: {}",
                hits[0].dump
            );
            for hit in &hits {
                for bad in ["mcp-client", "context-1m", "code-execution"] {
                    assert!(!hit.dump.contains(bad), "{enforce} {bad}: {}", hit.dump);
                }
            }
            assert!(
                !hits[1].dump.contains("anthropic-beta"),
                "{enforce}: {}",
                hits[1].dump
            );
        }
    }

    /// A route nobody listed is refused for a virtual key and never runs, so one added later is
    /// closed until someone decides otherwise. The relays are such routes.
    #[tokio::test]
    async fn a_route_nobody_listed_is_refused_for_virtual_keys() {
        use axum::routing::any;
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(
            &db,
            &upstream,
            None,
            &["anthropic", "openai"],
            &[],
        ))
        .await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let ran = Arc::new(AtomicU32::new(0));
        let count = ran.clone();
        let unlisted = axum::Router::new()
            .route(
                "/v1/added-later",
                any(move || async move { count.fetch_add(1, Ordering::SeqCst).to_string() }),
            )
            .layer(axum::middleware::from_fn_with_state(
                h.state.clone(),
                crate::tenant_auth::auth_middleware,
            ));
        let router = unlisted.merge(app(h.state.clone()).unwrap());
        for (method, uri) in [
            ("GET", "/v1/added-later"),
            ("POST", "/v1/embeddings"),
            ("POST", "/v1/messages/batches"),
            ("GET", "/v1/messages/batches/b1"),
            ("POST", "/v1/messages/batches/b1/cancel"),
            ("GET", "/v1/messages/batches/b1/results"),
            ("GET", "/v1/responses/r1"),
            ("DELETE", "/v1/responses/r1"),
            ("POST", "/v1/responses/r1/cancel"),
            ("GET", "/v1/responses/r1/input_items"),
        ] {
            for (key, want) in [
                (Some(k.plaintext()), StatusCode::BAD_REQUEST),
                (None, StatusCode::UNAUTHORIZED),
            ] {
                let mut req = axum::http::Request::builder().method(method).uri(uri);
                if let Some(key) = key {
                    req = req.header("x-firstpass-key", key);
                }
                let req = req.body(Body::from("{}")).unwrap();
                let got = router.clone().oneshot(req).await.unwrap().status();
                assert_eq!(got, want, "{method} {uri}");
            }
        }
        assert_eq!(ran.load(Ordering::SeqCst), 0);
        // A path with no route is a 404, as without virtual keys, once the key is good.
        for (key, want) in [
            (k.plaintext(), StatusCode::NOT_FOUND),
            ("vk_zz.nope", StatusCode::UNAUTHORIZED),
        ] {
            let nowhere = axum::http::Request::get("/v1/no-such").header("x-firstpass-key", key);
            let nowhere = nowhere.body(Body::empty()).unwrap();
            let got = router.clone().oneshot(nowhere).await.unwrap().status();
            assert_eq!(got, want);
        }
        assert!(mock.hits().is_empty());
        // The listed ones still answer.
        let listed = axum::http::Request::get("/v1/spend").header("x-firstpass-key", k.plaintext());
        let got = router.oneshot(listed.body(Body::empty()).unwrap()).await;
        assert_eq!(got.unwrap().status(), StatusCode::OK);
    }

    // ── Finding 5: verification under load ──────────────────────────────────────────────

    /// Finding 5: one busy (locked) store connection does not block verification: another pooled
    /// connection serves it.
    #[tokio::test]
    #[expect(
        clippy::await_holding_lock,
        reason = "the held connection IS the busy one under test; verify runs on blocking threads"
    )]
    async fn verification_is_not_serialised_on_one_connection() {
        let db = temp_db();
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let vk = Arc::new(VkState::open(&db, Timestamp::now()).unwrap());
        let held = vk.stores[0].lock().unwrap();
        for _ in 0..VERIFY_CONNECTIONS {
            let (v, p) = (Arc::clone(&vk), k.plaintext().to_owned());
            let r = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                tokio::task::spawn_blocking(move || v.verify(&p, Timestamp::now())),
            )
            .await
            .expect("verified while connection 0 is busy")
            .unwrap()
            .unwrap();
            assert!(r.is_some());
        }
        drop(held);
    }

    /// Finding 5: with every verification slot taken, a request is shed with 429 before any
    /// store read or upstream call; a freed slot serves again.
    #[tokio::test]
    async fn verification_flood_is_shed_with_429() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let vk = h.state.vk.clone().unwrap();
        let all = u32::try_from(MAX_CONCURRENT_VERIFICATIONS).unwrap();
        let taken = Arc::clone(&vk.verify_slots)
            .try_acquire_many_owned(all)
            .unwrap();
        let (status, body) = h.send(msg_req(k.plaintext())).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
        assert!(mock.hits().is_empty());
        drop(taken);
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
    }

    /// Finding 6: startup refuses when a store team (with a budget, or only with keys) has the
    /// name of a legacy `FIRSTPASS_TENANT_KEYS` tenant; a distinct legacy tenant is fine.
    #[test]
    fn team_named_like_a_legacy_tenant_refuses_startup() {
        let hash =
            crate::tenant_auth::TenantKeys::hash_key(&format!("legacy-{}", "secret")).unwrap();
        for (legacy, refused) in [("acme", true), ("other", false)] {
            let db = temp_db();
            mk_key(&db, 100.0, &KeySpec::default()); // team "acme"
            let roster = json!({ legacy: hash }).to_string();
            let cfg = vk_config(
                &db,
                "http://127.0.0.1:1",
                None,
                &["anthropic"],
                &[("FIRSTPASS_TENANT_KEYS_JSON", &roster)],
            );
            let r = build(&cfg, env_seam, Timestamp::now());
            assert_eq!(r.is_err(), refused, "{legacy}");
            if let Err(e) = r {
                assert!(e.to_string().contains("\"acme\""), "{e}");
            }
        }
        // A team that has keys but no budget row is still a team.
        let db = temp_db();
        let s = VkStore::open(&db).unwrap();
        s.conn
            .execute(
                "INSERT INTO virtual_keys (key_id, tenant, secret_hash, daily_usd, max_inflight, \
                 allowed_models, created_at) VALUES ('vk_0000000000000000', 'orphan', 'x', 1.0, 1, \
                 '[]', '2026-01-01T00:00:00Z')",
                [],
            )
            .unwrap();
        assert_eq!(s.team_names().unwrap(), vec!["orphan".to_owned()]);
    }

    // ── Second review: one settlement rule, fail-closed inspection ──────────────────────

    /// Haiku ($1/$5) floor of one call with `MSG`: its bytes in, `max_tokens` 16 out.
    fn msg_floor() -> f64 {
        (MSG.len() as f64 + 16.0 * 5.0) / 1e6
    }

    /// Send `req`, then drop the client future after `after_ms` (mid-flight).
    async fn send_and_abandon(h: &Harness, req: axum::http::Request<Body>, after_ms: u64) {
        let router = app(h.state.clone()).unwrap();
        let task = tokio::spawn(async move { router.oneshot(req).await });
        tokio::time::sleep(std::time::Duration::from_millis(after_ms)).await;
        task.abort();
        let _ = task.await;
    }

    /// Finding A: a non-streaming request whose caller disconnects mid-flight still completes
    /// upstream, writes its receipt and is debited (observe and enforce): never released at $0.
    #[tokio::test]
    async fn cancelled_non_stream_request_is_still_receipted_and_debited() {
        for toml in [
            None,
            Some(enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "")),
        ] {
            let mock = Mock {
                delay_ms: 300,
                ..Mock::default()
            };
            let upstream = spawn_mock(mock.clone()).await;
            let db = temp_db();
            let mut h = harness(vk_config(&db, &upstream, toml.clone(), &["anthropic"], &[])).await;
            let k = mk_key(&db, 100.0, &KeySpec::default());
            send_and_abandon(&h, msg_req(k.plaintext()), 100).await;
            let t = h.trace().await;
            assert_eq!(t.key_id.as_deref(), Some(k.key_id.as_str()));
            let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
            assert!(
                spent >= msg_floor() && spent >= t.final_.total_cost_usd - 1e-12,
                "{spent}"
            );
            assert_eq!((reserved, inflight), (0.0, 0), "enforce={}", toml.is_some());
        }
    }

    /// Finding A (backstop): a grant dropped with no receipt is charged the floor of every call
    /// it dispatched; one that never dispatched (refused before sending) releases at $0.
    #[test]
    fn unreceipted_grant_is_charged_its_dispatched_floors() {
        let m = Arc::new(SpendMeter::default());
        let now = Timestamp::now();
        let rec = test_key_record(10.0);
        let floors: HashMap<String, f64> =
            [("a/x".to_owned(), 0.25), ("b/y".to_owned(), 0.5)].into();
        let g = m.admit(&rec, Some(10.0), now).unwrap();
        assert!(g.reserve_floor(floors.clone(), None));
        drop(g);
        assert_eq!(m.key_usage(&rec.key_id), (0.0, 0.0, 0), "never dispatched");
        let g = m.admit(&rec, Some(10.0), now).unwrap();
        assert!(g.reserve_floor(floors, Some("a/x".to_owned())));
        assert!(g.dispatch(None) && g.dispatch(Some("b/y")));
        drop(g);
        assert_eq!(m.key_usage(&rec.key_id), (0.75, 0.0, 0));
    }

    /// One replica, the case of ADR 0025's huge `max_tokens`: refused, and the ledger is as it was.
    #[test]
    fn a_worst_case_beyond_counting_is_refused_and_changes_nothing() {
        let m = Arc::new(SpendMeter::default());
        let now = Timestamp::now();
        let rec = test_key_record(1.0);
        m.seed(&rec.key_id, &rec.tenant, 0.9, now);
        let prices = firstpass_core::cost::PriceTable::new().with_rates("a/x", 0.0, 1000.0, None);
        let body = format!(r#"{{"max_tokens":{},"n":9}}"#, u64::MAX);
        let huge = floors(&prices, ["a/x"].into_iter(), body.as_bytes(), 0).unwrap();
        for worst in [huge["a/x"], f64::MAX, f64::INFINITY, f64::NAN] {
            let g = m.admit(&rec, Some(5.0), now).unwrap();
            assert!(!g.reserve_floor([("a/x".to_owned(), worst)].into(), None));
            assert_eq!(m.key_usage(&rec.key_id), (0.9, 0.0, 1), "{worst}");
            drop(g);
            assert_eq!(m.key_usage(&rec.key_id), (0.9, 0.0, 0), "{worst}");
            assert_eq!(m.team_usage(&rec.tenant), (0.9, 0.0), "{worst}");
        }
    }

    fn test_key_record(daily: f64) -> KeyRecord {
        KeyRecord {
            key_id: "vk_00000000000000aa".to_owned(),
            tenant: "acme".to_owned(),
            daily_usd: daily,
            rps: None,
            max_inflight: 8,
            allowed_models: vec![],
            label: None,
            created_at: String::new(),
            expires_at: None,
            revoked_at: None,
        }
    }

    /// Finding A: an enforce rung that errored after dispatch (transport failure: the same path
    /// as a timeout) is charged its floor on top of the real cost of the rung that served.
    #[tokio::test]
    async fn errored_rung_is_charged_its_floor() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let toml = enforce_toml(
            r#"["anthropic/claude-haiku-4-5", "openai/gpt-4o-mini"]"#,
            "",
        );
        let mut h = harness(vk_config(
            &db,
            &upstream,
            Some(toml),
            &["anthropic", "openai"],
            &[("FIRSTPASS_UPSTREAM_ANTHROPIC", "http://127.0.0.1:1")],
        ))
        .await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        let t = h.trace().await;
        assert!((t.final_.total_cost_usd - 0.00045).abs() < 1e-12, "{t:?}");
        let spent = h.grants().key_usage(&k.key_id).0;
        let want = 0.00045 + msg_floor();
        assert!((spent - want).abs() < 1e-12, "spent {spent}, want {want}");
    }

    /// A request refused before any dispatch (400 / 403 / 402) is charged nothing.
    #[tokio::test]
    async fn refusal_before_dispatch_costs_nothing() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(
            &db,
            100.0,
            &KeySpec {
                models: &["anthropic/claude-haiku*"],
                ..KeySpec::default()
            },
        );
        let bodies = [
            (
                r#"{"model":"claude-haiku-4-5","max_tokens":16,"messages":[],"tools":[{"type":"web_search_20250305","name":"w"}]}"#,
                StatusCode::BAD_REQUEST,
            ),
            (
                r#"{"model":"claude-opus-4-8","max_tokens":16,"messages":[]}"#,
                StatusCode::FORBIDDEN,
            ),
            (
                r#"{"model":"claude-haiku-4-5","max_tokens":100000000,"messages":[]}"#,
                StatusCode::PAYMENT_REQUIRED,
            ),
        ];
        for (body, want) in bodies {
            let req = post("/v1/messages")
                .header("x-api-key", k.plaintext())
                .body(Body::from(body))
                .unwrap();
            assert_eq!(h.send(req).await.0, want, "{body}");
        }
        assert!(mock.hits().is_empty());
        assert_eq!(h.grants().key_usage(&k.key_id), (0.0, 0.0, 0));
    }

    /// Finding B: an ambiguous body (duplicate key at any depth, also after unescaping),
    /// invalid JSON or a non-object is refused before anything inspects it.
    #[tokio::test]
    async fn ambiguous_bodies_are_refused() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let m = r#""model":"claude-haiku-4-5","messages":[{"role":"user","content":"hi"}]"#;
        for body in [
            format!(
                r#"{{{m},"max_tokens":16,"tools":[{{"name":"f","input_schema":{{}}}}],"tools":[{{"type":"web_search_20250305","name":"w"}}]}}"#
            ),
            format!(r#"{{{m},"max_tokens":16,"max_tokens":100000}}"#),
            format!(r#"{{{m},"max_tokens":16,"tools":[],"tools":[]}}"#),
            format!(r#"{{{m},"max_tokens":16,"metadata":{{"user_id":"a","user_id":"b"}}}}"#),
            r#"[{"model":"claude-haiku-4-5"}]"#.to_owned(),
            "not json".to_owned(),
            format!(r#"{{{m},"max_tokens":16}} trailing"#),
        ] {
            let req = post("/v1/messages")
                .header("x-api-key", k.plaintext())
                .body(Body::from(body.clone()))
                .unwrap();
            let (status, out) = h.send(req).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {out}");
        }
        assert!(mock.hits().is_empty());
        assert_eq!(h.grants().key_usage(&k.key_id), (0.0, 0.0, 0));
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
    }

    /// Current value of the floor-surcharge USD gauge in the process-wide scrape (0 if unset).
    fn surcharge_gauge() -> f64 {
        crate::metrics::install()
            .unwrap()
            .render()
            .lines()
            .find(|l| l.starts_with("firstpass_vk_floor_surcharge_usd_total "))
            .and_then(|l| l.rsplit(' ').next()?.parse().ok())
            .unwrap_or(0.0)
    }

    /// A complete upstream 4xx is proven free (observe non-stream, observe stream, enforce rung);
    /// a 5xx keeps the floor (generation may have run) and the surcharge is published.
    #[tokio::test]
    async fn upstream_4xx_is_free_and_5xx_is_floored() {
        let stream = r#"{"model":"claude-haiku-4-5","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        for code in [429_u16, 400, 500] {
            for (toml, body) in [
                (None, MSG),
                (None, stream),
                (
                    Some(enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "")),
                    MSG,
                ),
            ] {
                let mock = Mock {
                    status: Some(code),
                    ..Mock::default()
                };
                let upstream = spawn_mock(mock).await;
                let db = temp_db();
                let enforce = toml.is_some();
                let mut h = harness(vk_config(&db, &upstream, toml, &["anthropic"], &[])).await;
                let k = mk_key(&db, 100.0, &KeySpec::default());
                let before = surcharge_gauge();
                let req = post("/v1/messages")
                    .header("x-api-key", k.plaintext())
                    .body(Body::from(body))
                    .unwrap();
                let _ = h.send(req).await;
                let t = h.trace().await;
                let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
                assert_eq!((reserved, inflight), (0.0, 0));
                let case = format!("{code} enforce={enforce} stream={}", body == stream);
                assert_eq!(t.final_.total_cost_usd, 0.0, "{case}");
                if code < 500 {
                    assert_eq!(spent, 0.0, "{case}");
                } else {
                    let floor = (body.len() as f64 + 16.0 * 5.0) / 1e6;
                    assert!(spent >= floor - 1e-12, "{case}: {spent} < {floor}");
                    assert!(surcharge_gauge() - before >= floor - 1e-12, "{case}: gauge");
                }
            }
        }
    }

    /// An enforce rung rejected with 429 is debited $0 and the ladder fails over to rung 2, which
    /// is what gets billed.
    #[tokio::test]
    async fn rate_limited_enforce_rung_fails_over_and_costs_nothing() {
        let limited = spawn_mock(Mock {
            status: Some(429),
            retry_after: Some("30"),
            ..Mock::default()
        })
        .await;
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let toml = enforce_toml(
            r#"["anthropic/claude-haiku-4-5", "openai/gpt-4o-mini"]"#,
            "",
        );
        let mut h = harness(vk_config(
            &db,
            &upstream,
            Some(toml),
            &["anthropic", "openai"],
            &[("FIRSTPASS_UPSTREAM_ANTHROPIC", limited.as_str())],
        ))
        .await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        let t = h.trace().await;
        assert_eq!(mock.hits().len(), 1, "rung 2 served");
        let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
        assert_eq!((reserved, inflight), (0.0, 0));
        assert!(
            (spent - t.final_.total_cost_usd).abs() < 1e-12,
            "the refused rung adds no floor: {spent}"
        );
    }

    /// Every rung 429: the client gets 429 and the upstream's `retry-after`, not a 502. The 30s
    /// hint is past the wait cap, so nothing is retried or slept on.
    #[tokio::test]
    async fn every_rung_rate_limited_relays_429_and_retry_after() {
        let mock = Mock {
            status: Some(429),
            retry_after: Some("30"),
            ..Mock::default()
        };
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let toml = enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "");
        let h = harness(vk_config(&db, &upstream, Some(toml), &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let resp = app(h.state.clone())
            .unwrap()
            .oneshot(msg_req(k.plaintext()))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(resp.headers()["retry-after"], "30");
        assert_eq!(mock.hits().len(), 1);
    }

    /// Finding B: the detector on its own: nested and escaped duplicates, trailing bytes and
    /// non-objects fail; distinct keys in sibling objects pass.
    #[test]
    fn unambiguous_object_detects_duplicates_anywhere() {
        assert!(unambiguous_object(br#"{"a":{"b":1},"c":[{"b":2},{"b":3}]}"#).is_ok());
        for bad in [
            &br#"{"a":1,"a":2}"#[..],
            br#"{"a":{"b":1,"b":2}}"#,
            br#"{"a":[{"b":1,"b":2}]}"#,
            br#"{"a":1} {"b":2}"#,
            br#"[]"#,
            br#""s""#,
            br#"{"a":"#,
        ] {
            assert!(
                unambiguous_object(bad).is_err(),
                "{}",
                String::from_utf8_lossy(bad)
            );
        }
    }

    /// Finding C: spend history does not skip the floor. After one cheap request, a request
    /// whose worst case does not fit what is left is refused.
    #[tokio::test]
    async fn floor_is_reserved_with_spend_history() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let mut h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(
            &db,
            100.0,
            &KeySpec {
                daily: 0.05,
                ..KeySpec::default()
            },
        );
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        h.trace().await;
        // haiku: 20 000 output tokens at $5/M = $0.10 > the $0.0465 left.
        let big = r#"{"model":"claude-haiku-4-5","max_tokens":20000,"messages":[{"role":"user","content":"hi"}]}"#;
        let req = post("/v1/messages")
            .header("x-api-key", k.plaintext())
            .body(Body::from(big))
            .unwrap();
        assert_eq!(h.send(req).await.0, StatusCode::PAYMENT_REQUIRED);
        assert_eq!(mock.hits().len(), 1);
    }

    /// Finding E: a VK request never triggers the shadow probe's extra model calls.
    #[tokio::test]
    async fn probe_is_skipped_for_virtual_keys() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let toml = enforce_toml(
            r#"["anthropic/claude-haiku-4-5"]"#,
            "[escalation.probe]\nk = 3\nsample_rate = 1.0\n",
        );
        let mut h = harness(vk_config(&db, &upstream, Some(toml), &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        let t = h.trace().await;
        assert!(t.probe.is_none());
        assert_eq!(mock.hits().len(), 1);
    }

    /// Finding E: no shadow evaluation (rollout control arm) and no paired challenger is spawned
    /// for a VK request: only the served call reaches the upstream.
    #[tokio::test]
    async fn shadow_and_paired_challenger_are_skipped_for_virtual_keys() {
        for extra in [
            "[route.rollout]\npercent = 0.0\nkey = \"request\"\n\
             [route.shadow]\nsample_rate = 1.0\nmax_usd_per_day = 5.0\n",
            "[route.challenger]\nladder = [\"openai/gpt-4o-mini\"]\nmode = \"paired\"\n\
             max_usd_per_day = 1.0\n",
        ] {
            let mock = Mock::default();
            let upstream = spawn_mock(mock.clone()).await;
            let db = temp_db();
            // Paired mode needs a real gate; `json-valid` fails the mock's text, which is fine.
            let toml = format!(
                "{PRICES}[[route]]\nmatch = {{}}\nmode = \"enforce\"\n\
                 ladder = [\"anthropic/claude-haiku-4-5\"]\ngates = [\"json-valid\"]\n{extra}"
            );
            let mut h = harness(vk_config(
                &db,
                &upstream,
                Some(toml),
                &["anthropic", "openai"],
                &[],
            ))
            .await;
            let k = mk_key(&db, 100.0, &KeySpec::default());
            assert_eq!(
                h.send(msg_req(k.plaintext())).await.0,
                StatusCode::OK,
                "{extra}"
            );
            h.trace().await;
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            assert_eq!(mock.hits().len(), 1, "{extra}: {:?}", mock.hits());
        }
    }

    /// Finding F: inputs the floor cannot bound, unpriced tiers and models are refused; inline
    /// media and schema keys that merely look like references pass.
    #[tokio::test]
    async fn unpriceable_inputs_are_refused() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(
            &db,
            &upstream,
            Some(PRICES.to_owned()),
            &["anthropic", "openai", "gemini"],
            &[],
        ))
        .await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let msg = |c: &str| {
            format!(
                r#"{{"model":"claude-haiku-4-5","max_tokens":16,"messages":[{{"role":"user","content":{c}}}]}}"#
            )
        };
        let chat = |extra: &str| {
            format!(
                r#"{{"model":"gpt-4o-mini","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
            )
        };
        let gem = "/v1beta/models/gemini-2.0-flash:generateContent";
        let refused = [
            ("/v1/chat/completions", chat(r#","service_tier":"priority""#)),
            ("/v1/responses", r#"{"model":"gpt-4o-mini","input":"hi","previous_response_id":"r"}"#.to_owned()),
            ("/v1/responses", r#"{"model":"gpt-4o-mini","input":"hi","conversation":"c"}"#.to_owned()),
            ("/v1/responses", r#"{"model":"gpt-4o-mini","input":"hi","prompt":{"id":"p"}}"#.to_owned()),
            ("/v1/responses", r#"{"model":"gpt-4o-mini","input":[{"role":"user","content":[{"type":"input_file","file_id":"f"}]}]}"#.to_owned()),
            ("/v1/chat/completions", chat(r#","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://x/y.png"}}]}]"#).replacen(r#""messages":[{"role":"user","content":"hi"}],"#, "", 1)),
            ("/v1/messages", msg(r#"[{"type":"image","source":{"type":"url","url":"https://x/y.png"}}]"#)),
            ("/v1/messages", msg(r#"[{"type":"text","text":"hi","cache_control":{"type":"ephemeral","ttl":"1h"}}]"#)),
            (gem, r#"{"contents":[{"role":"user","parts":[{"fileData":{"fileUri":"gs://b/o"}}]}]}"#.to_owned()),
            (gem, r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"cachedContent":"c"}"#.to_owned()),
            ("/v1/chat/completions", r#"{"model":"gpt-unpriced","messages":[{"role":"user","content":"hi"}]}"#.to_owned()),
        ];
        for (uri, body) in &refused {
            let req = post(uri)
                .header("x-firstpass-key", k.plaintext())
                .body(Body::from(body.clone()))
                .unwrap();
            let (status, out) = h.send(req).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body}: {out}");
        }
        assert!(mock.hits().is_empty(), "{:?}", mock.hits());
        let allowed = [
            msg(
                r#"[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]"#,
            ),
            msg(r#"[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]"#),
            r#"{"model":"claude-haiku-4-5","max_tokens":16,"service_tier":"standard_only","messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f","input_schema":{"type":"object","properties":{"file_id":{"type":"string"}}}}]}"#.to_owned(),
        ];
        for body in &allowed {
            let req = post("/v1/messages")
                .header("x-firstpass-key", k.plaintext())
                .body(Body::from(body.clone()))
                .unwrap();
            let (status, out) = h.send(req).await;
            assert_eq!(status, StatusCode::OK, "{body}: {out}");
        }
    }

    /// Finding G: provider-facing clients never follow a redirect (observe relay and enforce
    /// rungs), so `x-api-key` / `x-goog-api-key` cannot be carried to another host.
    #[tokio::test]
    async fn redirects_are_not_followed() {
        let target = Mock::default();
        let target_url = spawn_mock(target.clone()).await;
        let redirector = Mock {
            redirect_to: Some(format!("{target_url}/v1/messages")),
            ..Mock::default()
        };
        let upstream = spawn_mock(redirector).await;
        let client = crate::upstream::client_builder().build().unwrap();
        let resp = client
            .post(format!("{upstream}/v1/messages"))
            .header("x-api-key", op("anthropic"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::TEMPORARY_REDIRECT);
        let db = temp_db();
        let toml = enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "");
        let h = harness(vk_config(&db, &upstream, Some(toml), &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let _ = h.send(msg_req(k.plaintext())).await;
        assert!(target.hits().is_empty(), "{:?}", target.hits());
    }

    /// Finding H: a request waits briefly for a verification slot instead of failing at once.
    #[tokio::test]
    async fn verification_waits_briefly_for_a_slot() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let vk = h.state.vk.clone().unwrap();
        let all = u32::try_from(MAX_CONCURRENT_VERIFICATIONS).unwrap();
        let taken = Arc::clone(&vk.verify_slots)
            .try_acquire_many_owned(all)
            .unwrap();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            drop(taken);
        });
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
    }

    /// Finding J: a reservation taken yesterday settles into today's ledger as its actual cost
    /// only; it never releases a reservation today's ledger did not take.
    #[tokio::test]
    async fn yesterdays_reservation_settles_without_touching_todays() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let mut h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        let mut t = h.trace().await; // a real receipt to debit with
        let m = Arc::new(SpendMeter::default());
        let rec = test_key_record(10.0);
        let day1 = Timestamp::now();
        let day2 = day1
            .checked_add(jiff::SignedDuration::from_hours(24))
            .unwrap();
        let g1 = m.admit(&rec, Some(10.0), day1).unwrap();
        assert!(g1.reserve_floor([("a/x".to_owned(), 0.5)].into(), None));
        let g2 = m.admit(&rec, Some(10.0), day2).unwrap(); // rolls the ledger
        assert!(g2.reserve_floor([("a/x".to_owned(), 0.3)].into(), None));
        t.ts = day2;
        t.final_.total_cost_usd = 0.1;
        g1.debit(&mut t);
        drop(g1);
        let (spent, reserved, _) = m.key_usage(&rec.key_id);
        assert!(
            (spent - 0.1).abs() < 1e-12 && (reserved - 0.3).abs() < 1e-12,
            "{spent} {reserved}"
        );
    }

    /// T6: two keys of one team exhaust the team cap; a third key of the team gets 402 although
    /// its own cap is untouched. Another team is unaffected.
    #[tokio::test]
    async fn t6_team_cap_binds_across_keys() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let mut h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let a = mk_key(&db, 100.0, &KeySpec::default());
        let b = mk_key(&db, 100.0, &KeySpec::default());
        let c = mk_key(&db, 100.0, &KeySpec::default());
        let other = mk_key(
            &db,
            100.0,
            &KeySpec {
                tenant: "globex",
                ..KeySpec::default()
            },
        );
        assert_eq!(h.send(msg_req(a.plaintext())).await.0, StatusCode::OK);
        let cost = h.trace().await.final_.total_cost_usd;
        assert!(cost > 0.0);
        // The team cap is read per request: lower it to 2 requests' worth plus half of one
        // request's floor (haiku $1/$5: MSG's bytes in, max_tokens 16 out), so a third key's
        // floor no longer fits.
        let floor = (MSG.len() as f64 + 16.0 * 5.0) / 1e6;
        VkStore::open(&db)
            .unwrap()
            .set_team_budget("acme", 2.0 * cost + floor / 2.0)
            .unwrap();
        assert_eq!(h.send(msg_req(b.plaintext())).await.0, StatusCode::OK);
        h.trace().await;
        let (status, body) = h.send(msg_req(c.plaintext())).await;
        assert_eq!(status, StatusCode::PAYMENT_REQUIRED, "{body}");
        assert!(!body.contains("acme"));
        assert_eq!(h.send(msg_req(other.plaintext())).await.0, StatusCode::OK);
        assert_eq!(mock.hits().len(), 3);
        let (spent, _) = h.grants().team_usage("acme");
        assert!((spent - 2.0 * cost).abs() < 1e-12);
    }

    /// A team cap lowered while a request's body was being read binds that request: the cap is
    /// read again when the worst case is reserved. Left alone, the same request fits.
    #[tokio::test]
    async fn a_team_cap_lowered_after_the_lookup_binds_the_request() {
        for lowered in [false, true] {
            let db = temp_db();
            let k = mk_key(&db, 100.0, &KeySpec::default());
            let now = Timestamp::now();
            let vk = Arc::new(VkState::open(&db, now).unwrap());
            let (key, cap) = vk.verify(k.plaintext(), now).unwrap().unwrap();
            let grant = vk.admit(&key, cap, now).unwrap();
            if lowered {
                let store = VkStore::open(&db).unwrap();
                store.set_team_budget("acme", 0.5).unwrap();
            }
            let floors = HashMap::from([("anthropic/claude-haiku-4-5".to_owned(), 1.0)]);
            let fits = vk.reserve(&grant, floors, None).await.unwrap();
            assert_eq!(fits, !lowered);
            let held = if lowered { 0.0 } else { 1.0 };
            assert_eq!(vk.meter.team_usage("acme").1, held);
        }
    }

    /// T7: 32 concurrent requests on a key with `max_inflight = 4`: at most 4 are ever upstream
    /// at once, and the rest are refused rather than queued.
    #[tokio::test]
    async fn t7_in_flight_bound_holds_under_concurrency() {
        let mock = Mock {
            delay_ms: 300,
            ..Mock::default()
        };
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(
            &db,
            100.0,
            &KeySpec {
                inflight: 4,
                rps: Some(1000), // isolate the in-flight bound from DEFAULT_RPS
                ..KeySpec::default()
            },
        );
        let tasks: Vec<_> = (0..32)
            .map(|_| {
                let router = app(h.state.clone()).unwrap();
                let req = msg_req(k.plaintext());
                tokio::spawn(async move { router.oneshot(req).await.unwrap().status() })
            })
            .collect();
        let mut refused = 0;
        for t in tasks {
            match t.await.unwrap() {
                StatusCode::OK => {}
                s => {
                    assert_eq!(s, StatusCode::PAYMENT_REQUIRED);
                    refused += 1;
                }
            }
        }
        let max = mock.max.load(Ordering::SeqCst);
        assert!(
            (1..=4).contains(&max),
            "max concurrent upstream calls {max}"
        );
        assert!(mock.hits().len() <= 32 - refused);
        assert!(refused >= 28, "refused {refused}");
        // Every grant was released.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert_eq!(h.grants().key_usage(&k.key_id).2, 0);
    }

    /// T8: a restart re-seeds today's spend from stored receipts (and from the durable spill
    /// file), so a key at its cap before the restart is still at its cap after it.
    #[tokio::test]
    async fn t8_restart_reseeds_spend_from_the_store_and_spill() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        for via_spill in [false, true] {
            let db = temp_db();
            let cfg = || vk_config(&db, &upstream, None, &["anthropic"], &[]);
            let mut first = harness(cfg()).await;
            let k = mk_key(
                &db,
                100.0,
                &KeySpec {
                    daily: 0.002, // one floor fits; one real cost ($0.0035) exhausts it
                    ..KeySpec::default()
                },
            );
            assert_eq!(first.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
            let t = first.trace().await;
            assert_eq!(t.key_id.as_deref(), Some(k.key_id.as_str()));
            if via_spill {
                crate::store::append_to_spill(
                    &Arc::new(Mutex::new(
                        std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(store::spill_path(Path::new(&db)))
                            .unwrap(),
                    )),
                    &t,
                )
                .unwrap();
            } else {
                let (tx, _, writer) =
                    crate::store::open_with_receipts(&db, crate::config::ReceiptsMode::BestEffort)
                        .unwrap();
                tx.send(t).await.unwrap();
                drop(tx);
                writer.await.unwrap();
            }
            // "Restart": a fresh process state built the way run::serve builds it.
            let second = harness(cfg()).await;
            let (status, _) = second.send(msg_req(k.plaintext())).await;
            assert_eq!(
                status,
                StatusCode::PAYMENT_REQUIRED,
                "via_spill={via_spill}"
            );
        }
    }

    /// T9: an observe stream holds its reservation and in-flight slot until the stream ends,
    /// then debits exactly the receipt's cost and stamps `key_id`.
    #[tokio::test]
    async fn t9_stream_holds_reservation_until_end_then_debits_trace_cost() {
        let hold = Arc::new(tokio::sync::Notify::new());
        let mock = Mock {
            hold: Some(Arc::clone(&hold)),
            ..Mock::default()
        };
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let mut h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        // Warm-up: gives the key a last cost, so the stream's reservation is non-zero.
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        let warm = h.trace().await.final_.total_cost_usd;
        let body = r#"{"model":"claude-haiku-4-5","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let req = post("/v1/messages")
            .header("x-api-key", k.plaintext())
            .body(Body::from(body))
            .unwrap();
        let resp = app(h.state.clone()).unwrap().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // The handler has returned; the body is still streaming.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
        assert_eq!(inflight, 1, "the stream holds its in-flight slot");
        assert!(
            (reserved - warm).abs() < 1e-12,
            "reservation held: {reserved}"
        );
        assert!((spent - warm).abs() < 1e-12);
        hold.notify_one();
        let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let t = h.trace().await;
        assert_eq!(t.key_id.as_deref(), Some(k.key_id.as_str()));
        let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
        assert_eq!(inflight, 0);
        assert!(reserved.abs() < 1e-12, "reservation released: {reserved}");
        assert!(
            (spent - warm - t.final_.total_cost_usd).abs() < 1e-12,
            "debit equals the receipt's cost"
        );
        assert!(t.final_.total_cost_usd > 0.0);
    }

    /// `stream = "window"` (ADR 0021): concurrent streams cannot overdraw a key, and a stream cut
    /// before its usage arrives is charged its worst case once, on the receipt and on the key.
    #[tokio::test]
    async fn b4_a_window_stream_is_held_to_its_keys_budget() {
        let hold = Arc::new(tokio::sync::Notify::new());
        let mock = Mock {
            hold: Some(Arc::clone(&hold)),
            ..Mock::default()
        };
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        // The mock's Anthropic stream has no text, so the gate must not need any.
        let toml = enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "stream = \"window\"\n");
        let body = r#"{"model":"claude-haiku-4-5","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let floor = (body.len() as f64 + 16.0 * 5.0) / 1e6;
        let mut h = harness(vk_config(&db, &upstream, Some(toml), &["anthropic"], &[])).await;
        // Room for two worst cases, not three.
        let spec = KeySpec {
            daily: 2.5 * floor,
            ..KeySpec::default()
        };
        let k = mk_key(&db, 100.0, &spec);
        let send = || async {
            let req = post("/v1/messages")
                .header("x-api-key", k.plaintext())
                .body(Body::from(body))
                .unwrap();
            app(h.state.clone()).unwrap().oneshot(req).await.unwrap()
        };
        let mut open = Vec::new();
        for i in 0..4 {
            let resp = send().await;
            let want = if i < 2 {
                StatusCode::OK
            } else {
                StatusCode::PAYMENT_REQUIRED
            };
            assert_eq!(resp.status(), want, "request {i}");
            if i < 2 {
                assert_eq!(resp.headers()["x-firstpass-stream-mode"], "window");
                open.push(resp);
            }
        }
        for _ in 0..200 {
            if mock.hits().len() == 2 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        // Let the proxy see the opening event, so both calls are streams and not just sent.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert_eq!(mock.hits().len(), 2);
        assert!((h.grants().key_usage(&k.key_id).1 - 2.0 * floor).abs() < 1e-12);

        // Both clients leave. Each call is charged its floor, once.
        open.clear();
        for _ in 0..2 {
            let t = h.trace().await;
            assert_eq!(t.key_id.as_deref(), Some(k.key_id.as_str()));
            assert!((t.final_.total_cost_usd - floor).abs() < 1e-12);
            let outcome = t.stream_window.map(|w| w.outcome);
            assert_eq!(
                outcome,
                Some(firstpass_core::WindowOutcome::ClientDisconnected)
            );
        }
        let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
        assert!((spent - 2.0 * floor).abs() < 1e-12, "{spent} {floor}");
        assert_eq!((reserved, inflight), (0.0, 0));
        // The upstream only ever saw the operator's key.
        assert!(mock.hits().iter().all(|h| !h.dump.contains(k.plaintext())));
    }

    /// A client that stops reading with the queue full gives its key's slot back after the stall
    /// limit, though its connection stays open.
    #[tokio::test]
    async fn a_stalled_window_client_does_not_keep_its_keys_slot() {
        let mock = Mock {
            // One is held back, the rest fill the queue, so only the end of the answer waits.
            deltas: 33,
            ..Mock::default()
        };
        let upstream = spawn_mock(mock).await;
        let db = temp_db();
        let toml = enforce_toml(
            r#"["anthropic/claude-haiku-4-5"]"#,
            "stream = \"window\"\nstream_window_chars = 1\n",
        );
        let mut h = harness(vk_config(
            &db,
            &upstream,
            Some(toml),
            &["anthropic", "openai"],
            &[],
        ))
        .await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        for uri in ["/v1/messages", "/v1/chat/completions"] {
            let body = r#"{"model":"claude-haiku-4-5","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
            let req = post(uri)
                .header("x-api-key", k.plaintext())
                .body(Body::from(body))
                .unwrap();
            let unread = app(h.state.clone()).unwrap().oneshot(req).await.unwrap();
            let t = h.trace().await;
            assert_eq!(t.stream_window.unwrap().released_chars, 64);
            tokio::time::pause();
            tokio::time::sleep(std::time::Duration::from_secs(61)).await;
            tokio::time::resume();
            assert_eq!(h.grants().key_usage(&k.key_id).2, 0, "{uri}");
            drop(unread);
        }
    }

    // ── T10: cache hit ─────────────────────────────────────────────────────────────────────

    /// T10: a verified-cache hit is admitted, debited its ($0) cost, and stamped with `key_id`.
    #[tokio::test]
    async fn t10_cache_hit_is_admitted_debited_zero_and_stamped() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let toml = enforce_toml(
            r#"["anthropic/claude-haiku-4-5"]"#,
            "[escalation.verified_cache]\nttl_secs = 300\n",
        );
        let mut h = harness(vk_config(&db, &upstream, Some(toml), &["anthropic"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        let first = h.trace().await;
        assert!(first.final_.cache_source.is_none());
        let (spent_before, _, _) = h.grants().key_usage(&k.key_id);
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        let hit = h.trace().await;
        assert_eq!(hit.final_.served_from, firstpass_core::ServedFrom::Cache);
        assert_eq!(hit.key_id.as_deref(), Some(k.key_id.as_str()));
        let (spent, reserved, inflight) = h.grants().key_usage(&k.key_id);
        assert!(
            (spent - spent_before).abs() < 1e-12,
            "a cache hit debits $0"
        );
        assert_eq!((reserved, inflight), (0.0, 0));
        assert_eq!(mock.hits().len(), 1, "the hit never reached the upstream");
    }

    // ── T11: model allow-list ──────────────────────────────────────────────────────────────

    /// T11: a restricted key is refused (403, nothing forwarded) for a disallowed inbound model,
    /// for an allowed inbound whose ladder or challenger ladder has a disallowed rung, and for a
    /// disallowed inbound forced to observe. Allowed everywhere: served.
    #[tokio::test]
    async fn t11_allow_list_covers_inbound_ladder_and_challenger() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let allowed: &[&str] = &["anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-4*"];
        let opus = r#"{"model":"claude-opus-4-5","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#;
        let challenger =
            "[route.challenger]\nladder = [\"anthropic/claude-opus-4-5\"]\npercent = 10.0\n";
        let cases: [(&str, Option<String>, &str, bool, StatusCode); 6] = [
            (
                "disallowed inbound, no routing",
                None,
                opus,
                false,
                StatusCode::FORBIDDEN,
            ),
            (
                "disallowed inbound, observe header",
                Some(enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "")),
                opus,
                true,
                StatusCode::FORBIDDEN,
            ),
            (
                "allowed inbound, disallowed ladder rung",
                Some(enforce_toml(
                    r#"["anthropic/claude-haiku-4-5", "anthropic/claude-opus-4-5"]"#,
                    "",
                )),
                MSG,
                false,
                StatusCode::FORBIDDEN,
            ),
            (
                "allowed inbound and ladder, disallowed challenger",
                Some(enforce_toml(
                    r#"["anthropic/claude-haiku-4-5"]"#,
                    challenger,
                )),
                MSG,
                false,
                StatusCode::FORBIDDEN,
            ),
            (
                "allowed everywhere (glob + effort suffix)",
                Some(enforce_toml(
                    r#"["anthropic/claude-haiku-4-5@low", "anthropic/claude-sonnet-4-5"]"#,
                    "",
                )),
                MSG,
                false,
                StatusCode::OK,
            ),
            (
                "allowed inbound, no routing",
                None,
                MSG,
                false,
                StatusCode::OK,
            ),
        ];
        for (name, toml, body, observe, want) in cases {
            let db = temp_db();
            let h = harness(vk_config(&db, &upstream, toml, &["anthropic"], &[])).await;
            let k = mk_key(
                &db,
                100.0,
                &KeySpec {
                    models: allowed,
                    ..KeySpec::default()
                },
            );
            let before = mock.hits().len();
            let mut b = post("/v1/messages").header("x-api-key", k.plaintext());
            if observe {
                b = b.header("x-firstpass-mode", "observe");
            }
            let (status, out) = h.send(b.body(Body::from(body.to_owned())).unwrap()).await;
            assert_eq!(status, want, "{name}: {out}");
            if want == StatusCode::FORBIDDEN {
                assert!(out.contains("model_not_allowed"), "{name}");
                assert!(
                    !out.contains("haiku") && !out.contains("opus"),
                    "{name}: {out}"
                );
                assert_eq!(mock.hits().len(), before, "{name}: forwarded");
            }
        }
    }

    // ── T12 / T13: isolation and the OQ2 route class ───────────────────────────────────────

    /// T12: a team-A key cannot read team B's receipts or attach feedback to B's trace.
    #[tokio::test]
    async fn t12_team_isolation_for_receipts_and_feedback() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let mut h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let (tx, _, _writer) =
            crate::store::open_with_receipts(&db, crate::config::ReceiptsMode::BestEffort).unwrap();
        h.state.traces = tx;
        let a = mk_key(&db, 100.0, &KeySpec::default());
        let b = mk_key(
            &db,
            100.0,
            &KeySpec {
                tenant: "globex",
                ..KeySpec::default()
            },
        );
        assert_eq!(h.send(msg_req(b.plaintext())).await.0, StatusCode::OK);
        let get = |vk: &str| {
            axum::http::Request::builder()
                .uri("/v1/receipts?limit=50")
                .header("authorization", format!("Bearer {vk}"))
                .body(Body::empty())
                .unwrap()
        };
        // Wait for B's receipt to be written, seen through B's own key.
        let mut b_trace = None;
        for _ in 0..100 {
            let (status, body) = h.send(get(b.plaintext())).await;
            assert_eq!(status, StatusCode::OK);
            let v: Value = serde_json::from_str(&body).unwrap();
            if let Some(id) = v.pointer("/receipts/0/trace_id").and_then(Value::as_str) {
                b_trace = Some(id.to_owned());
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let b_trace = b_trace.expect("B sees its own receipt");
        let (status, body) = h.send(get(a.plaintext())).await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains(&b_trace), "A read B's receipt: {body}");
        let fb = json!({ "trace_id": b_trace, "gate_id": "feedback:ci", "verdict": "fail",
                     "reporter": "ci" })
        .to_string();
        let req = post("/v1/feedback")
            .header("x-firstpass-key", a.plaintext())
            .body(Body::from(fb.clone()))
            .unwrap();
        assert_eq!(
            h.send(req).await.0,
            StatusCode::NOT_FOUND,
            "A attached feedback to B"
        );
        let req = post("/v1/feedback")
            .header("x-firstpass-key", b.plaintext())
            .body(Body::from(fb))
            .unwrap();
        assert_eq!(h.send(req).await.0, StatusCode::ACCEPTED, "B owns it");
    }

    /// T13 (OQ2): with VK mode on, a legacy tenant key is refused on model routes and still
    /// works on the non-model routes.
    #[tokio::test]
    async fn t13_legacy_tenant_key_only_on_non_model_routes() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let secret = format!("legacy-{}", "secret");
        let hash = crate::tenant_auth::TenantKeys::hash_key(&secret).unwrap();
        let json = format!("{{\"acme\": {hash:?}}}");
        let h = harness(vk_config(
            &db,
            &upstream,
            None,
            &["anthropic"],
            &[("FIRSTPASS_TENANT_KEYS_JSON", json.as_str())],
        ))
        .await;
        let legacy = format!("acme.{secret}");
        // count_tokens too: it has no handler-level grant check behind the middleware.
        for uri in ["/v1/messages", "/v1/messages/count_tokens"] {
            let req = post(uri)
                .header("x-firstpass-key", &legacy)
                .body(Body::from(MSG))
                .unwrap();
            assert_eq!(h.send(req).await.0, StatusCode::UNAUTHORIZED, "{uri}");
        }
        let req = axum::http::Request::builder()
            .uri("/v1/receipts")
            .header("x-firstpass-key", &legacy)
            .body(Body::empty())
            .unwrap();
        assert_eq!(h.send(req).await.0, StatusCode::OK);
        assert!(mock.hits().is_empty());
    }

    // ── T16-T18 ────────────────────────────────────────────────────────────────────────────

    /// T16: each startup rule refuses on its own.
    #[test]
    fn t16_startup_rules_each_refuse() {
        let db = temp_db();
        let up = "http://127.0.0.1:1";
        let ok = vk_config(
            &db,
            up,
            Some(enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "")),
            &["anthropic"],
            &[],
        );
        assert!(validate_config(&ok, env_seam).is_ok());
        let hash = crate::tenant_auth::TenantKeys::hash_key("x").unwrap();
        let vk_tenant = format!("{{\"vk_team\": {hash:?}}}");
        let custom = |env: &str| {
            format!("[[provider]]\nid = \"op\"\ndialect = \"openai\"\nbase_url = \"{up}\"\n{env}")
        };
        let cases: Vec<(&str, ProxyConfig)> = vec![
            (
                "REQUIRE_AUTH",
                vk_config(&db, up, None, &[], &[("FIRSTPASS_REQUIRE_AUTH", "0")]),
            ),
            (
                "RECEIPTS=durable",
                vk_config(&db, up, None, &[], &[("FIRSTPASS_RECEIPTS", "best_effort")]),
            ),
            (
                "reserved",
                vk_config(
                    &db,
                    up,
                    None,
                    &[],
                    &[("FIRSTPASS_TENANT_KEYS_JSON", vk_tenant.as_str())],
                ),
            ),
            (
                "has no api_key_env",
                vk_config(
                    &db,
                    up,
                    Some(enforce_toml(r#"["op/m1"]"#, &custom(""))),
                    &[],
                    &[],
                ),
            ),
            (
                "has no credential",
                vk_config(
                    &db,
                    up,
                    Some(enforce_toml(r#"["anthropic/claude-haiku-4-5"]"#, "")),
                    &["openai"],
                    &[],
                ),
            ),
            (
                "has no credential",
                vk_config(
                    &db,
                    up,
                    Some(enforce_toml(
                        r#"["op/m1"]"#,
                        &custom("api_key_env = \"NOPE\"\n"),
                    )),
                    &[],
                    &[],
                ),
            ),
            (
                "has no credential",
                vk_config(
                    &db,
                    up,
                    Some(enforce_toml(
                        r#"["anthropic/claude-haiku-4-5"]"#,
                        "[route.challenger]\nladder = [\"openai/gpt-4o-mini\"]\npercent = 10.0\n",
                    )),
                    &["anthropic"],
                    &[],
                ),
            ),
        ];
        for (want, cfg) in cases {
            let err = validate_config(&cfg, env_seam).unwrap_err().to_string();
            assert!(err.contains(want), "want {want:?}, got {err}");
        }
        // One set key of a pool is a credential; none is not.
        for (envs, ok) in [
            (r#"["NOPE", "PATH"]"#, true),
            (r#"["NOPE", "NOPE2"]"#, false),
        ] {
            let block = custom(&format!("api_key_envs = {envs}\n"));
            let toml = enforce_toml(r#"["op/m1"]"#, &block);
            let cfg = vk_config(&db, up, Some(toml), &[], &[]);
            assert_eq!(validate_config(&cfg, env_seam).is_ok(), ok, "{envs}");
        }
    }

    /// T17: VK traffic is metered by the VK ledger, not `byok_gate`: a tiny `[budget]
    /// per_day_usd` (which would 402 the shared injected operator key) does not refuse it.
    #[tokio::test]
    async fn t17_byok_gate_does_not_meter_virtual_keys() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let toml = "[budget]\nper_day_usd = 0.000000001\n".to_owned();
        let mut h = harness(vk_config(&db, &upstream, Some(toml), &["anthropic"], &[])).await;
        let a = mk_key(&db, 100.0, &KeySpec::default());
        let b = mk_key(&db, 100.0, &KeySpec::default());
        for k in [&a, &a, &b] {
            assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
            h.trace().await;
        }
        assert!(
            h.grants().key_usage(&a.key_id).0 > 0.0,
            "metered by the VK ledger"
        );
    }

    /// T18: a key's own `rps` limit returns 429.
    #[tokio::test]
    async fn t18_per_key_rps_limit() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let k = mk_key(
            &db,
            100.0,
            &KeySpec {
                rps: Some(1),
                ..KeySpec::default()
            },
        );
        let other = mk_key(&db, 100.0, &KeySpec::default());
        assert_eq!(h.send(msg_req(k.plaintext())).await.0, StatusCode::OK);
        assert_eq!(
            h.send(msg_req(k.plaintext())).await.0,
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(
            h.send(msg_req(other.plaintext())).await.0,
            StatusCode::OK,
            "per key"
        );
    }

    /// Finding 7: the per-key limit covers count-tokens (free, but it spends operator quota), and
    /// a key stored without `rps` gets [`DEFAULT_RPS`], not unlimited.
    #[tokio::test]
    async fn rps_covers_count_tokens_and_defaults_when_unset() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let count = |k: &str| {
            post("/v1/messages/count_tokens")
                .header("x-api-key", k)
                .body(Body::from(MSG))
                .unwrap()
        };
        let one = mk_key(
            &db,
            100.0,
            &KeySpec {
                rps: Some(1),
                ..KeySpec::default()
            },
        );
        assert_eq!(h.send(count(one.plaintext())).await.0, StatusCode::OK);
        assert_eq!(
            h.send(count(one.plaintext())).await.0,
            StatusCode::TOO_MANY_REQUESTS
        );
        let unset = mk_key(&db, 100.0, &KeySpec::default());
        let mut codes = Vec::new();
        for _ in 0..2 * DEFAULT_RPS {
            codes.push(h.send(count(unset.plaintext())).await.0);
        }
        let first = usize::try_from(DEFAULT_RPS).unwrap();
        assert!(
            codes[..first].iter().all(|c| *c == StatusCode::OK),
            "{codes:?}"
        );
        assert!(codes.contains(&StatusCode::TOO_MANY_REQUESTS), "{codes:?}");
    }

    /// A Gemini action that writes no receipt (anything but generate / countTokens) would spend
    /// the operator's key unmetered: refused for a VK, nothing forwarded.
    #[tokio::test]
    async fn unmetered_gemini_action_is_refused_for_virtual_keys() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["gemini"], &[])).await;
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let req = post("/v1beta/models/gemini-2.0-flash:embedContent")
            .header("x-goog-api-key", k.plaintext())
            .body(Body::from("{}"))
            .unwrap();
        assert_eq!(h.send(req).await.0, StatusCode::BAD_REQUEST);
        assert!(mock.hits().is_empty());
    }

    /// Finding 1: a percent-encoded `#`, `?` or `/..` in the Gemini `{model_action}` segment
    /// cannot smuggle a generate call through the free countTokens class or past an allow-list.
    /// Refused with 400 and nothing reaches the upstream, with VK mode on and (a general fix)
    /// off. A normal countTokens and generateContent still reach the exact upstream path.
    #[tokio::test]
    async fn encoded_gemini_model_path_is_refused_on_and_off() {
        let smuggled = [
            "/v1beta/models/gemini-2.5-pro:generateContent%23:countTokens",
            "/v1beta/models/gemini-2.5-pro:generateContent%3F:countTokens",
            "/v1beta/models/gemini-2.5-pro%2F..%2Fgemini-3.6-flash:generateContent",
            "/v1beta/models/gemini-2.5-pro%2F..%2Fgemini-3.6-flash:countTokens",
            "/v1beta/models/gemini-2.5-pro",
        ];
        let gem = r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        for vk_on in [true, false] {
            let mock = Mock::default();
            let upstream = spawn_mock(mock.clone()).await;
            let db = temp_db();
            let (h, key) = if vk_on {
                let h = harness(vk_config(&db, &upstream, None, &["gemini"], &[])).await;
                let k = mk_key(
                    &db,
                    100.0,
                    &KeySpec {
                        models: &["gemini/gemini-2.5-pro*"],
                        ..KeySpec::default()
                    },
                );
                (h, k.plaintext().to_owned())
            } else {
                let mut cfg = vk_config(
                    &db,
                    &upstream,
                    None,
                    &[],
                    &[("FIRSTPASS_REQUIRE_AUTH", "0")],
                );
                cfg.virtual_keys = false;
                (harness_without_vk(cfg), format!("{DECOY}-own"))
            };
            for uri in smuggled {
                let req = post(uri)
                    .header("x-goog-api-key", &key)
                    .body(Body::from(gem))
                    .unwrap();
                let (status, body) = h.send(req).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "vk={vk_on} {uri}: {body}");
            }
            assert!(mock.hits().is_empty(), "vk={vk_on}: {:?}", mock.hits());
            for action in ["countTokens", "generateContent"] {
                let uri = format!("/v1beta/models/gemini-2.5-pro:{action}");
                let req = post(&uri)
                    .header("x-goog-api-key", &key)
                    .body(Body::from(gem))
                    .unwrap();
                assert_eq!(h.send(req).await.0, StatusCode::OK, "vk={vk_on} {action}");
                assert_eq!(mock.hits().last().map(|h| h.path.clone()), Some(uri));
            }
        }
    }

    #[test]
    fn gemini_url_appends_one_encoded_segment() {
        let u = crate::upstream::gemini_url("http://h:1/base/", "m:generateContent", "alt=sse")
            .unwrap();
        assert_eq!(
            u.as_str(),
            "http://h:1/base/v1beta/models/m:generateContent?alt=sse"
        );
        let u = crate::upstream::gemini_url("http://h:1", "a/../b#:x?y", "").unwrap();
        assert_eq!(u.path(), "/v1beta/models/a%2F..%2Fb%23:x%3Fy");
        assert_eq!((u.query(), u.fragment()), (None, None));
    }

    /// With `FIRSTPASS_VIRTUAL_KEYS` unset nothing changes: the caller's own credentials reach
    /// the upstream untouched (BYOK), a `vk_`-looking value is just a caller key, and the
    /// receipt carries no `key_id`.
    #[tokio::test]
    async fn vk_unset_leaves_credentials_and_receipts_unchanged() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let mut cfg = vk_config(
            &db,
            &upstream,
            None,
            &["anthropic"],
            &[("FIRSTPASS_REQUIRE_AUTH", "0")],
        );
        cfg.virtual_keys = false;
        assert!(build(&cfg, env_seam, Timestamp::now()).unwrap().is_none());
        let mut h = harness_without_vk(cfg);
        let req = post("/v1/messages")
            .header("x-api-key", "vk_caller.own")
            .body(Body::from(MSG))
            .unwrap();
        assert_eq!(h.send(req).await.0, StatusCode::OK);
        let hits = mock.hits();
        assert_eq!(
            hits[0].creds,
            vec![("x-api-key".to_owned(), "vk_caller.own".to_owned())]
        );
        assert!(h.trace().await.key_id.is_none());
    }

    fn harness_without_vk(config: ProxyConfig) -> Harness {
        let (traces, rx) = mpsc::channel(16);
        let state = AppState {
            providers: crate::provider::ProviderRegistry::from_config(
                &[],
                &config.upstream_anthropic,
                &config.upstream_openai,
            ),
            config: Arc::new(config),
            http: reqwest::Client::new(),
            gate_health: Arc::new(crate::gate::GateHealthRegistry::new()),
            shadow_ledger: Arc::new(crate::shadow::ShadowLedger::new()),
            byok: Default::default(),
            sessions: Default::default(),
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
            vk: None,
            mcp_gateway: None,
        };
        Harness { state, rx }
    }

    /// Unit: the admission arithmetic, including the in-flight bound, refusal without a team
    /// row, and release on drop.
    #[test]
    fn spend_meter_admit_reserve_settle_release() {
        let m = Arc::new(SpendMeter::default());
        let now = Timestamp::now();
        let rec = KeyRecord {
            key_id: "vk_0000000000000001".to_owned(),
            tenant: "acme".to_owned(),
            daily_usd: 1.0,
            rps: None,
            max_inflight: 2,
            allowed_models: vec![],
            label: None,
            created_at: String::new(),
            expires_at: None,
            revoked_at: None,
        };
        assert!(
            m.admit(&rec, None, now).is_none(),
            "no team row: fail closed"
        );
        let g1 = m.admit(&rec, Some(10.0), now).unwrap();
        let g2 = m.admit(&rec, Some(10.0), now).unwrap();
        assert!(m.admit(&rec, Some(10.0), now).is_none(), "in-flight bound");
        drop(g2);
        assert_eq!(m.key_usage(&rec.key_id).2, 1);
        drop(g1);
        assert_eq!(m.key_usage(&rec.key_id), (0.0, 0.0, 0));
        m.seed(&rec.key_id, "acme", 0.6, now);
        let g = m.admit(&rec, Some(10.0), now).unwrap();
        // last_cost is 0 after a seed, so the estimate is 0 and the request fits.
        drop(g);
        m.seed(&rec.key_id, "acme", 0.4, now);
        assert!(m.admit(&rec, Some(10.0), now).is_none(), "key at cap");
        assert!(model_allowed(
            &["openai/gpt-5*".to_owned()],
            "openai/gpt-5-mini@high"
        ));
        assert!(!model_allowed(
            &["openai/gpt-5*".to_owned()],
            "openai/gpt-4o"
        ));
        assert!(model_allowed(&[], "anything/x"));
        // A model name with slashes: matched whole, and never by the vendor inside it.
        let or = "openrouter/anthropic/claude-sonnet-5";
        for (allowed, model, want) in [
            (or, or, true),
            (or, "openrouter/anthropic/claude-sonnet-5@low", true),
            ("openrouter/anthropic/*", or, true),
            ("openrouter/*", or, true),
            ("anthropic/*", or, false),
            ("openrouter/openai/*", or, false),
            (or, "anthropic/claude-sonnet-5", false),
        ] {
            assert!(is_model_pattern(allowed));
            assert_eq!(
                model_allowed(&[allowed.to_owned()], model),
                want,
                "{allowed} {model}"
            );
        }
    }

    #[test]
    fn presented_key_order_and_conflict() {
        let mut h = HeaderMap::new();
        h.insert("x-api-key", "vk_a.1".parse().unwrap());
        h.insert("authorization", "bearer vk_a.1".parse().unwrap());
        assert_eq!(
            presented_key(&h, Some("key=vk_a.1")),
            Presented::One("vk_a.1".to_owned())
        );
        h.insert("x-goog-api-key", "vk_b.2".parse().unwrap());
        assert_eq!(presented_key(&h, None), Presented::Conflict);
        assert_eq!(
            presented_key(&HeaderMap::new(), Some("key=vk_q.3")),
            Presented::One("vk_q.3".to_owned())
        );
        let mut h = HeaderMap::new();
        h.insert("x-api-key", "caller-own".parse().unwrap());
        assert_eq!(presented_key(&h, None), Presented::None);
        assert_eq!(
            route_class("/v1beta/models/m:embedContent"),
            RouteClass::Unmetered
        );
        // Classified on the decoded segment, as the handler sees it.
        assert_eq!(
            route_class("/v1beta/models/m%3AgenerateContent"),
            RouteClass::Model(Dialect::Gemini)
        );
        for smuggled in [
            "/v1beta/models/m:generateContent%23:countTokens",
            "/v1beta/models/m:generateContent%3F:countTokens",
            "/v1beta/models/a%2F..%2Fb:generateContent",
        ] {
            assert_eq!(route_class(smuggled), RouteClass::Unmetered, "{smuggled}");
        }
    }

    // ── Third review: allow-lists, Gemini aliases, media, batch, MCP ────────────────────

    async fn send_vk(h: &Harness, vk: &str, uri: &str, body: &str) -> (StatusCode, String) {
        h.send(
            post(uri)
                .header("x-firstpass-key", vk)
                .body(Body::from(body.to_owned()))
                .unwrap(),
        )
        .await
    }

    const GEM: &str = "/v1beta/models/gemini-2.5-pro:generateContent";

    fn chat_body(extra: &str) -> String {
        format!(r#"{{"model":"gpt-4o-mini","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#)
    }

    fn resp_body(extra: &str) -> String {
        format!(r#"{{"model":"gpt-4o-mini","input":"hi"{extra}}}"#)
    }

    fn msg_body(extra: &str) -> String {
        format!(
            r#"{{"model":"claude-haiku-4-5","max_tokens":16,"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
        )
    }

    fn gem_body(extra: &str) -> String {
        format!(r#"{{"contents":[{{"role":"user","parts":[{{"text":"hi"}}]}}]{extra}}}"#)
    }

    /// The body of a virtual key's request is read before the handlers, under the same time limit.
    #[tokio::test]
    async fn a_virtual_key_has_to_send_its_body_too() {
        use std::time::Duration;
        let (h, mock, key) = vk_harness_all().await;
        // Kept, and never written to: the body does not end.
        let (_unsent, body) = tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(1);
        let slow = post("/v1/messages")
            .header("x-firstpass-key", &key.plaintext)
            .body(Body::from_stream(crate::cap_tests::Chunks(body)))
            .unwrap();
        let answer = h.send(slow);
        let clock = async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            tokio::time::pause();
            tokio::time::advance(Duration::from_secs(61)).await;
            tokio::time::resume();
        };
        let both = async { tokio::join!(answer, clock).0 };
        let answer = tokio::time::timeout(Duration::from_secs(90), both).await;
        assert_eq!(answer.expect("no limit").0, StatusCode::REQUEST_TIMEOUT);
        assert!(mock.hits().is_empty());
    }

    /// Refused with 400 naming `field` and "not available with virtual keys"; nothing sent.
    async fn assert_refused(h: &Harness, mock: &Mock, vk: &str, cases: &[(&str, String, &str)]) {
        for (uri, body, field) in cases {
            let (status, out) = send_vk(h, vk, uri, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body}: {out}");
            assert!(out.contains(field), "{uri} {body}: wanted {field}: {out}");
            assert!(out.contains("not available with virtual keys"), "{out}");
        }
        assert!(mock.hits().is_empty(), "{:?}", mock.hits());
    }

    async fn vk_harness_all() -> (Harness, Mock, CreatedKey) {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(
            &db,
            &upstream,
            Some(PRICES.to_owned()),
            &["anthropic", "openai", "gemini"],
            &[],
        ))
        .await;
        let spec = KeySpec {
            rps: Some(10_000),
            ..KeySpec::default()
        };
        let k = mk_key(&db, 100.0, &spec);
        (h, mock, k)
    }

    /// Must-fix 1 and 3: an unreviewed top-level or nested field, `n` / `candidateCount` other than
    /// 1, `store: true`, a non-standard tier or `include` is refused per API, naming the field;
    /// the traffic real clients send (Codex-, Claude Code- and Gemini CLI-shaped) passes.
    #[tokio::test]
    async fn allow_lists_refuse_unreviewed_fields_and_pass_client_traffic() {
        let (h, mock, k) = vk_harness_all().await;
        let (c, r, m, g) = ("/v1/chat/completions", "/v1/responses", "/v1/messages", GEM);
        let refused = [
            (c, chat_body(r#","n":2"#), "`n` other than 1"),
            (c, chat_body(r#","n":"1""#), "`n` other than 1"),
            (
                g,
                gem_body(r#","generationConfig":{"candidateCount":2}"#),
                "candidateCount",
            ),
            (c, chat_body(r#","plugins":[{"id":"web"}]"#), "`plugins`"),
            (c, chat_body(r#","models":["a/b"]"#), "`models`"),
            (c, chat_body(r#","provider":{"order":["x"]}"#), "`provider`"),
            (c, chat_body(r#","service_tier":"auto""#), "`service_tier`"),
            (
                r,
                resp_body(r#","service_tier":"priority""#),
                "`service_tier`",
            ),
            (m, msg_body(r#","service_tier":"auto""#), "`service_tier`"),
            (c, chat_body(r#","store":true"#), "`store` other than false"),
            (r, resp_body(r#","store":true"#), "`store` other than false"),
            (r, resp_body(r#","background":true"#), "`background`"),
            (
                r,
                resp_body(r#","previous_response_id":"x""#),
                "`previous_response_id`",
            ),
            (r, resp_body(r#","conversation":"c""#), "`conversation`"),
            (r, resp_body(r#","prompt":{"id":"p"}"#), "`prompt`"),
            (
                r,
                r#"{"model":"gpt-4o-mini","input":[{"type":"item_reference","id":"msg_1"}]}"#
                    .to_owned(),
                "`item_reference`",
            ),
            (
                r,
                resp_body(r#","include":["file_search_call.results"]"#),
                "`include`",
            ),
            (g, gem_body(r#","cachedContent":"c""#), "`cachedContent`"),
            (m, msg_body(r#","mcp_servers":[]"#), "`mcp_servers`"),
            (m, msg_body(r#","container":"c""#), "`container`"),
            (
                m,
                msg_body(r#","context_management":{}"#),
                "`context_management`",
            ),
            (
                c,
                chat_body(r#","web_search_options":{}"#),
                "`web_search_options`",
            ),
            (
                c,
                chat_body(r#","modalities":["text","audio"]"#),
                "`modalities`",
            ),
            (
                c,
                chat_body(r#","audio":{"voice":"x","format":"wav"}"#),
                "`audio`",
            ),
            (
                g,
                gem_body(r#","generationConfig":{"responseModalities":["AUDIO"]}"#),
                "`generationConfig.responseModalities`",
            ),
            (
                g,
                gem_body(r#","generationConfig":{"thinkingConfig":{"x":1}}"#),
                "`generationConfig.thinkingConfig.x`",
            ),
            (
                r,
                resp_body(r#","reasoning":{"effort":"low","x":1}"#),
                "`reasoning.x`",
            ),
            (r, resp_body(r#","text":{"x":1}"#), "`text.x`"),
            (
                c,
                chat_body(r#","stream_options":{"x":1}"#),
                "`stream_options.x`",
            ),
            (
                m,
                msg_body(r#","thinking":{"type":"enabled","budget_tokens":1024,"x":1}"#),
                "`thinking.x`",
            ),
            (
                m,
                msg_body(r#","thinking":true"#),
                "`thinking` that is not an object",
            ),
        ];
        assert_refused(&h, &mock, k.plaintext(), &refused).await;
        let fun = r#"{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}"#;
        let allowed = [
            (
                c,
                chat_body(&format!(
                    r#","n":1,"seed":7,"stop":["x"],"temperature":0.2,"top_p":0.9,
                    "frequency_penalty":0,"presence_penalty":0,"max_completion_tokens":64,
                    "stream_options":null,"service_tier":"default","store":false,"user":"u",
                    "metadata":{{"a":"b"}},"response_format":{{"type":"json_object"}},
                    "reasoning_effort":"low","prompt_cache_key":"p","tools":[{fun}],
                    "tool_choice":"auto","parallel_tool_calls":true"#
                )),
            ),
            (
                r,
                resp_body(
                    r#","instructions":"be brief","max_output_tokens":64,
                    "tools":[{"type":"function","name":"f","parameters":{"type":"object"}}],
                    "tool_choice":"auto","parallel_tool_calls":false,
                    "reasoning":{"effort":"medium","summary":"auto"},"store":false,
                    "include":["reasoning.encrypted_content"],"prompt_cache_key":"t",
                    "text":{"verbosity":"low"},"client_metadata":{"x":"y"}"#,
                ),
            ),
            (r, resp_body(r#","reasoning":null,"service_tier":null"#)),
            (
                m,
                msg_body(
                    r#","system":"s","temperature":1,"top_k":5,"stop_sequences":["x"],
                    "metadata":{"user_id":"u"},"thinking":{"type":"enabled","budget_tokens":1024},
                    "service_tier":"standard_only","tool_choice":{"type":"auto"},
                    "tools":[{"name":"f","input_schema":{"type":"object"}}]"#,
                ),
            ),
            (
                g,
                gem_body(
                    r#","systemInstruction":{"parts":[{"text":"s"}]},
                    "generationConfig":{"temperature":0.1,"topP":0.9,"maxOutputTokens":64,
                    "candidateCount":1,"responseMimeType":"application/json",
                    "thinkingConfig":{"thinkingBudget":128,"includeThoughts":true}},
                    "safetySettings":[{"category":"HARM_CATEGORY_HATE_SPEECH","threshold":"BLOCK_NONE"}],
                    "toolConfig":{"functionCallingConfig":{"mode":"AUTO"}}"#,
                ),
            ),
        ];
        for (uri, body) in &allowed {
            let (status, out) = send_vk(&h, k.plaintext(), uri, body).await;
            assert_eq!(status, StatusCode::OK, "{uri} {body}: {out}");
        }
        assert_eq!(mock.hits().len(), allowed.len());
    }

    /// Must-fix 2: Gemini accepts proto (snake_case) names for the same fields, so a VK Gemini
    /// request with any snake_case key outside opaque subtrees is refused; snake_case schema
    /// properties, call arguments and function results pass.
    #[tokio::test]
    async fn gemini_snake_case_aliases_are_refused() {
        let (h, mock, k) = vk_harness_all().await;
        let part = |p: &str| format!(r#"{{"contents":[{{"role":"user","parts":[{p}]}}]}}"#);
        let refused = [
            (GEM, gem_body(r#","cached_content":"c""#), "`cached_content`"),
            (GEM, part(r#"{"file_data":{"file_uri":"gs://b/o"}}"#), "`file_data`"),
            (
                GEM,
                part(r#"{"inline_data":{"mime_type":"audio/wav","data":"AAAA"}}"#),
                "`inline_data`",
            ),
            (
                GEM,
                gem_body(r#","generation_config":{"max_output_tokens":999999}"#),
                "`generation_config`",
            ),
            (
                GEM,
                gem_body(r#","generationConfig":{"max_output_tokens":999999}"#),
                "`generationConfig.max_output_tokens`",
            ),
            (
                GEM,
                gem_body(r#","generationConfig":{"candidate_count":4}"#),
                "`generationConfig.candidate_count`",
            ),
            (
                GEM,
                r#"{"system_instruction":{"parts":[{"text":"s"}]},"contents":[]}"#.to_owned(),
                "`system_instruction`",
            ),
            (
                GEM,
                r#"{"systemInstruction":{"parts":[{"file_data":{"file_uri":"gs://b/o"}}]},"contents":[]}"#
                    .to_owned(),
                "`file_data`",
            ),
        ];
        assert_refused(&h, &mock, k.plaintext(), &refused).await;
        let ok = r#"{"contents":[
            {"role":"user","parts":[{"text":"read it"}]},
            {"role":"model","parts":[{"functionCall":{"name":"read_file","args":{"file_path":"a"}}}]},
            {"role":"user","parts":[{"functionResponse":{"name":"read_file","response":{"exit_code":0}}}]}],
            "tools":[{"functionDeclarations":[{"name":"read_file","parameters":{"type":"object",
            "properties":{"file_path":{"type":"string"}},"required":["file_path"]}}]}]}"#;
        let (status, out) = send_vk(&h, k.plaintext(), GEM, ok).await;
        assert_eq!(status, StatusCode::OK, "{out}");
    }

    /// Item 7: inline audio / video is refused on every dialect; inline images are counted for
    /// the floor surcharge on all of them (one per image part, wherever it sits).
    #[test]
    fn inline_media_is_refused_or_counted() {
        let img = "data:image/png;base64,AAAA";
        let counted = [
            (
                Api::Messages,
                r#"{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"tool_result","tool_use_id":"t","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]}]}]}"#.to_owned(),
                2,
            ),
            (
                Api::Chat,
                format!(r#"{{"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{img}"}}}},{{"type":"text","text":"hi"}}]}}]}}"#),
                1,
            ),
            (
                Api::Responses,
                format!(r#"{{"input":[{{"role":"user","content":[{{"type":"input_image","image_url":"{img}"}},{{"type":"input_image","image_url":"{img}"}}]}}]}}"#),
                2,
            ),
            (
                Api::Gemini,
                r#"{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"image/jpeg","data":"AAAA"}},{"inlineData":{"mimeType":"application/pdf","data":"AAAA"}}]}]}"#.to_owned(),
                1,
            ),
            (Api::Chat, chat_body(""), 0),
        ];
        for (api, body, n) in &counted {
            assert_eq!(inspect(*api, body.as_bytes()), Ok(*n), "{body}");
        }
        let refused = [
            (
                Api::Chat,
                r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]}"#,
                "input_audio",
            ),
            (
                Api::Chat,
                r#"{"messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}]}]}"#,
                "video_url",
            ),
            (
                Api::Responses,
                r#"{"input":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA"}}]}]}"#,
                "input_audio",
            ),
            (
                Api::Messages,
                r#"{"messages":[{"role":"user","content":[{"type":"video","source":{"type":"base64","data":"AAAA"}}]}]}"#,
                "video",
            ),
            (
                Api::Gemini,
                r#"{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"audio/wav","data":"AAAA"}}]}]}"#,
                "audio/wav",
            ),
            (
                Api::Gemini,
                r#"{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"video/mp4","data":"AAAA"}}]}]}"#,
                "video/mp4",
            ),
        ];
        for (api, body, what) in refused {
            let err = inspect(api, body.as_bytes()).unwrap_err();
            assert!(err.contains(what), "{body}: {err}");
        }
    }

    /// Item 7 wiring: the request path passes the image count to the floor. A key whose daily
    /// cap fits the text floor but not text + one image surcharge refuses the image (402) and
    /// still admits the same request without it.
    #[tokio::test]
    async fn inline_image_surcharge_reaches_the_floor() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let h = harness(vk_config(&db, &upstream, None, &["anthropic"], &[])).await;
        let content = |part: &str| {
            format!(
                r#"{{"model":"claude-haiku-4-5","max_tokens":16,"messages":[{{"role":"user","content":[{part}]}}]}}"#
            )
        };
        let image = content(
            r#"{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}"#,
        );
        // Same length, so only the surcharge differs: haiku input is $1/Mtok.
        let text = content(&format!(
            r#"{{"type":"text","text":"{}"}}"#,
            "x".repeat(image.len() - content(r#"{"type":"text","text":""}"#).len())
        ));
        assert_eq!(text.len(), image.len());
        let text_floor = (text.len() as f64 + 16.0 * 5.0) / 1e6;
        let daily = text_floor + IMAGE_INPUT_TOKENS as f64 / 2.0 / 1e6;
        let k = mk_key(
            &db,
            100.0,
            &KeySpec {
                daily,
                ..KeySpec::default()
            },
        );
        let (status, out) = send_vk(&h, k.plaintext(), "/v1/messages", &image).await;
        assert_eq!(status, StatusCode::PAYMENT_REQUIRED, "{out}");
        assert!(mock.hits().is_empty());
        let (status, out) = send_vk(&h, k.plaintext(), "/v1/messages", &text).await;
        assert_eq!(status, StatusCode::OK, "{out}");
    }

    /// An Anthropic Batch API stand-in: the submit answers `submit` (200 with id `b1`, or that
    /// status), polling `b1` answers 404. Counts every hit.
    async fn spawn_batch_upstream(submit: u16) -> (String, Arc<AtomicU32>) {
        use axum::routing::{get, post as post_route};
        let hits = Arc::new(AtomicU32::new(0));
        let (h1, h2) = (Arc::clone(&hits), Arc::clone(&hits));
        let app = axum::Router::new()
            .route(
                "/v1/messages/batches",
                post_route(move || {
                    h1.fetch_add(1, Ordering::SeqCst);
                    async move {
                        if submit == 200 {
                            axum::Json(json!({"id": "b1"})).into_response()
                        } else {
                            let s = StatusCode::from_u16(submit).unwrap();
                            (s, axum::Json(json!({"type": "error"}))).into_response()
                        }
                    }
                }),
            )
            .route(
                "/v1/messages/batches/b1",
                get(move || {
                    h2.fetch_add(1, Ordering::SeqCst);
                    async { (StatusCode::NOT_FOUND, axum::Json(json!({"type": "error"}))) }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), hits)
    }

    /// Item 4: on an `@batch` rung only a refused SUBMIT is free. A 4xx while polling comes after
    /// the provider accepted the batch (it may run and bill), so the call's floor is kept.
    #[tokio::test]
    async fn batch_poll_4xx_keeps_the_floor_submit_4xx_is_free() {
        for (submit, calls, charged) in [(200u16, 2, true), (400, 1, false)] {
            let (url, hits) = spawn_batch_upstream(submit).await;
            let db = temp_db();
            let toml = enforce_toml(r#"["anthropic/claude-haiku-4-5@batch"]"#, "");
            let mut h = harness(vk_config(&db, &url, Some(toml), &["anthropic"], &[])).await;
            let k = mk_key(&db, 100.0, &KeySpec::default());
            let mut req = msg_req(k.plaintext());
            req.headers_mut()
                .insert("x-firstpass-latency", "24h".parse().unwrap());
            let (status, out) = h.send(req).await;
            assert!(!status.is_success(), "{submit}: {status} {out}");
            h.trace().await;
            assert_eq!(hits.load(Ordering::SeqCst), calls, "{submit}");
            let (spent, _, _) = h.grants().key_usage(&k.key_id);
            if charged {
                assert!(spent > 0.0, "poll 4xx must keep the floor, spent {spent}");
            } else {
                assert!(spent == 0.0, "submit 4xx is free, spent {spent}");
            }
        }
    }

    /// Item 5: with the MCP gateway enabled, a virtual key on `/mcp/*` is refused with the same
    /// opaque 401 a legacy key gets on a model route, before verification (a valid and an unknown
    /// `vk_` value look the same) and before the gateway or its upstream is reached. A request
    /// with no key still reaches the tenant-key path (its own 401 here), not a 404.
    #[tokio::test]
    async fn virtual_keys_are_refused_on_the_mcp_gateway() {
        let mock = Mock::default();
        let upstream = spawn_mock(mock.clone()).await;
        let db = temp_db();
        let toml = format!(
            "{PRICES}[[mcp_server]]\nid = \"gh\"\nurl = \"{upstream}/mcp\"\n\
             tenants = [\"acme\"]\nallow_private_network = true\n"
        );
        let mut h = harness(vk_config(&db, &upstream, Some(toml), &["anthropic"], &[])).await;
        let (tx, _rx) = mpsc::channel(16);
        let lookup: crate::mcp_gateway::Lookup = Arc::new(|_| {
            Box::pin(async { Ok(vec![]) })
                as std::pin::Pin<
                    Box<
                        dyn std::future::Future<Output = std::io::Result<Vec<std::net::IpAddr>>>
                            + Send,
                    >,
                >
        });
        h.state.mcp_gateway = crate::mcp_gateway::McpGateway::build_with(
            &h.state.config,
            &|_| None,
            crate::mcp_gateway::ReceiptSink::new(tx),
            lookup,
        )
        .unwrap();
        assert!(h.state.mcp_gateway.is_some(), "gateway enabled");
        let k = mk_key(&db, 100.0, &KeySpec::default());
        let unknown = format!("{KEY_PREFIX}{}", "0".repeat(40));
        let rpc = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#;
        for (header, value) in [
            ("x-firstpass-key", k.plaintext().to_owned()),
            ("authorization", format!("Bearer {}", k.plaintext())),
            ("x-firstpass-key", unknown),
        ] {
            let req = post("/mcp/gh")
                .header("accept", "application/json, text/event-stream")
                .header(header, value)
                .body(Body::from(rpc))
                .unwrap();
            let (status, out) = h.send(req).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{header}: {out}");
        }
        assert!(mock.hits().is_empty(), "{:?}", mock.hits());
        let req = post("/mcp/gh").body(Body::from(rpc)).unwrap();
        assert_eq!(h.send(req).await.0, StatusCode::UNAUTHORIZED);
        assert_eq!(route_class("/mcp/gh"), RouteClass::Mcp);
    }
}

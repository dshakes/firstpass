//! Virtual keys: storage, generation and verification (ADR 0017 D1/D6).
//!
//! **Inert in this phase.** Nothing on the request path reads this module; it backs the
//! `firstpass key` operator CLI only. Serving (middleware, credential rewrite, admission) comes
//! in a later change.
//!
//! A key is `vk_<16 lowercase hex id>.<64 lowercase hex secret>`. The id is public. The secret is
//! 256 bits from the OS RNG, shown once at creation, and stored only as `hex(SHA-256(secret))`
//! (ADR 0017 OQ1: a high-entropy secret needs no slow hash). Hashes are compared with the
//! constant-time `Output` equality from the already-vendored `password-hash` crate, reached
//! through `argon2::password_hash` -- no new dependency.

use std::path::Path;

use argon2::password_hash::Output;
use argon2::password_hash::rand_core::{OsRng, RngCore};
use jiff::Timestamp;
use rusqlite::{Connection, OptionalExtension as _};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::store::{self, StoreError};

/// Prefix of every virtual key and key id.
pub const KEY_PREFIX: &str = "vk_";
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
    /// Per-key requests/sec limit; `None` = no per-key limit.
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
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KeyRecord {
    /// `vk_<16hex>`.
    pub key_id: String,
    /// Owning team.
    pub tenant: String,
    /// Per-key daily USD cap.
    pub daily_usd: f64,
    /// Per-key requests/sec limit.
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
        check_tenant(tenant)?;
        check_budget(usd)?;
        self.conn.execute(
            "INSERT INTO virtual_key_teams (tenant, daily_usd) VALUES (?1, ?2)
             ON CONFLICT(tenant) DO UPDATE SET daily_usd = excluded.daily_usd",
            rusqlite::params![tenant, usd],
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
        if self.team_budget(&new.tenant)?.is_none() {
            return Err(VkError::NoTeamBudget(new.tenant.clone()));
        }
        let key_id = format!("{KEY_PREFIX}{}", random_hex(ID_HEX_LEN / 2)?);
        let secret = random_hex(SECRET_HEX_LEN / 2)?;
        let models = serde_json::to_string(&new.models).map_err(StoreError::from)?;
        self.conn.execute(
            "INSERT INTO virtual_keys
               (key_id, tenant, secret_hash, daily_usd, rps, max_inflight, allowed_models,
                label, created_at, expires_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            rusqlite::params![
                key_id,
                new.tenant,
                hex::encode(digest(&secret)),
                new.daily_usd,
                new.rps,
                new.max_inflight,
                models,
                new.label,
                now.to_string(),
                new.expires_at.map(|t| t.to_string()),
            ],
        )?;
        Ok(CreatedKey {
            plaintext: format!("{key_id}.{secret}"),
            key_id,
        })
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

    /// Verify a presented `vk_<id>.<secret>` at time `now`.
    ///
    /// One code path for every outcome: a malformed credential skips the database, an unknown id
    /// has no row, and both fall through to the same single constant-time comparison, against a
    /// fixed decoy. Revoked and expired keys are rejected after that comparison, with the same
    /// result as a wrong secret.
    ///
    /// # Errors
    /// [`VkError::Store`] on a database error (callers must treat that as a denial).
    pub fn verify(&self, presented: &str, now: Timestamp) -> Result<Verification, VkError> {
        let parsed = parse_presented(presented);
        let row = match parsed {
            Some((id, _)) => self.lookup_with_hash(id)?,
            None => None,
        };
        let presented_digest = digest(parsed.map_or(presented, |(_, s)| s));
        let stored = row
            .as_ref()
            .and_then(|(_, h)| hex::decode(h).ok())
            .and_then(|v| <[u8; 32]>::try_from(v).ok());
        let matched = digests_equal(&presented_digest, &stored.unwrap_or_else(decoy_digest));
        Ok(match row {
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
        })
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

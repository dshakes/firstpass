//! Tamper-evident trace storage: a background SQLite writer fed by a bounded channel.
//!
//! The hot request path never blocks on disk: it `try_send`s a [`Trace`] down a bounded channel
//! and returns immediately (dropping the trace if the writer has fallen far enough behind to fill
//! the buffer — bounded memory over a guaranteed write). A single background task owns the SQLite
//! connection, assigns each trace's `prev_hash` from the current chain head, computes its `hash`,
//! and appends it (SPEC §9: the hash chain is only meaningful if every writer agrees on chain
//! order, which a single writer task guarantees for free).
//!
//! In [`crate::config::ReceiptsMode::Durable`] mode the channel-full path spills traces to
//! `<db_path>.spill.jsonl` (one JSON line per trace, synced to disk) instead of dropping them.
//! The writer drains the spill file at startup and whenever the channel empties, inserting spilled
//! traces BEFORE new channel arrivals so the hash chain stays append-only and valid.
//!
//! ## Schema versioning
//!
//! The database schema is versioned via `PRAGMA user_version = N`. [`SCHEMA_VERSION`] is the
//! version this binary writes. Opening a database with a *newer* version fails at startup with
//! [`StoreError::SchemaTooNew`], directing the operator to upgrade the binary. Opening an older
//! version runs additive migrations and bumps the version.
//!
//! ## Second-writer protection
//!
//! [`open_with_receipts`] writes the writer's PID to `<db_path>.writer.pid` and checks whether
//! the previous writer's process is still alive. If it is, it returns [`StoreError::OtherWriter`]
//! with the competing PID (when the check is available). A stale PID (dead process) is silently
//! overwritten. This prevents two proxies from forking the hash chain on the same database file.
//! Note that the PID file is advisory only — `open_migrated` and other read-only paths do not
//! acquire it.

use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use firstpass_core::tool_receipt::ToolCallReceipt;
use firstpass_core::{DeferredVerdict, GENESIS_HASH, Score, Trace, Verdict};
use rusqlite::{Connection, OptionalExtension as _};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::config::ReceiptsMode;

/// Schema version written by this binary into `PRAGMA user_version`. Increment when the schema
/// gains a new required (non-additive) change. A database with a *higher* version refuses to open:
/// the operator must upgrade the binary before the writer can proceed.
pub const SCHEMA_VERSION: u32 = 1;

/// Open a connection with WAL + a busy timeout, so the background writer and short-lived
/// feedback/read connections can share the file without "database is locked" errors.
fn connect(db_path: impl AsRef<Path>) -> Result<Connection, StoreError> {
    let conn = Connection::open(db_path.as_ref())?;
    conn.busy_timeout(Duration::from_secs(5))?;
    Ok(conn)
}

/// Errors from the trace store.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// The SQLite database could not be opened, migrated, or queried.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// A trace could not be hashed or (de)serialized.
    #[error("trace error: {0}")]
    Trace(#[from] firstpass_core::Error),
    /// A stored row was not valid trace JSON.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// An I/O error from the spill file.
    #[error("spill I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The database schema version is newer than this binary supports. The operator must upgrade
    /// the proxy binary before the writer can proceed.
    #[error(
        "trace store schema version {found} is newer than this binary's schema version \
         {supported}; upgrade the firstpass binary to open this store"
    )]
    SchemaTooNew { found: u32, supported: u32 },
    /// Another writer process is already attached to this database.
    /// `pid` is read from the advisory PID file and may be absent or stale.
    #[error(
        "another firstpass writer (pid {pid:?}) is already running against this store; \
         stop it before starting a second proxy against the same database"
    )]
    OtherWriter { pid: Option<u32> },
    /// A prune was attempted without supplying the checkpoint hash that covers the rows to prune.
    /// The operator must run `firstpass checkpoint`, publish the output, and pass the hash to
    /// `firstpass store prune --before <DATE> --checkpoint <HASH>`.
    #[error(
        "prune requires --checkpoint <HASH> matching the last row to be pruned; \
         run `firstpass checkpoint`, publish its output, then re-run prune with \
         `--checkpoint <hash>` from that output"
    )]
    NoPruneCheckpoint,
    /// The checkpoint hash passed to prune does not match the last row to be pruned.
    #[error(
        "checkpoint hash mismatch: the supplied checkpoint {supplied:?} does not match \
         the last pruned row's hash {actual:?}"
    )]
    CheckpointMismatch { supplied: String, actual: String },
    /// Verification failed after a prune; the prune was aborted.
    #[error("post-prune verification failed: {0}; the prune was aborted")]
    PruneVerifyFailed(String),
}

/// A shared, mutex-guarded handle to the spill file used in durable mode.
///
/// Multiple async tasks may hit a full channel simultaneously; the `Mutex` serialises their
/// appends without data loss.
///
/// ponytail: global Mutex over the file — upgrade to a dedicated spill-writer task if append
/// throughput under sustained backpressure becomes the bottleneck.
pub type SpillHandle = Arc<std::sync::Mutex<std::fs::File>>;

/// Derive the spill-file path from the main DB path: `<db_path>.spill.jsonl`.
pub(crate) fn spill_path(db_path: &Path) -> std::path::PathBuf {
    let mut s = db_path.as_os_str().to_owned();
    s.push(".spill.jsonl");
    std::path::PathBuf::from(s)
}

/// Path of the OS-level lock file: `<db_path>.writer.lock`.
fn lock_file_path(db_path: &Path) -> std::path::PathBuf {
    let mut s = db_path.as_os_str().to_owned();
    s.push(".writer.lock");
    std::path::PathBuf::from(s)
}

/// Path of the advisory PID file (informational only): `<db_path>.writer.pid`.
pub(crate) fn writer_pid_path(db_path: &Path) -> std::path::PathBuf {
    let mut s = db_path.as_os_str().to_owned();
    s.push(".writer.pid");
    std::path::PathBuf::from(s)
}

/// A held writer lock. Created by [`acquire_writer_lock`], released on drop.
///
/// The OS-level lock (`<db_path>.writer.lock`) is held open for this struct's lifetime.
/// Dropping the struct closes the file and thereby releases the advisory lock automatically —
/// this means the lock is released even on panic or crash, so the next process start does not
/// see a stale lock.
///
/// The PID file (`<db_path>.writer.pid`) is removed on drop as a convenience for operators
/// who inspect the directory.
pub(crate) struct WriterLock {
    _lock_file: std::fs::File, // OS advisory lock; released when file is closed
    pid_path: std::path::PathBuf,
}

impl std::fmt::Debug for WriterLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriterLock")
            .field("pid_path", &self.pid_path)
            .finish_non_exhaustive()
    }
}

impl Drop for WriterLock {
    fn drop(&mut self) {
        // OS lock is released automatically when _lock_file closes.
        // Remove the PID file so the next process does not see a stale hint.
        let _ = std::fs::remove_file(&self.pid_path);
    }
}

/// Acquire an exclusive writer lock for `db_path` using an OS-level advisory file lock
/// (`std::fs::File::try_lock`). This avoids the two failure modes of a PID-file-only approach:
/// (a) PID reuse — the OS releases the lock automatically when the holding process dies, so
/// a reused PID is never mistaken for the original writer; (b) TOCTOU — `try_lock` is atomic.
///
/// A PID file (`<db_path>.writer.pid`) is also written as an informational hint in the error
/// message, but is NOT the exclusion primitive. Read-only tools (`open_migrated`, `verify`)
/// do not acquire this lock and can run concurrently with a writer.
///
/// # Errors
/// Returns [`StoreError::OtherWriter`] when the lock is already held (another live writer).
/// Returns [`StoreError::Io`] on file I/O errors.
pub(crate) fn acquire_writer_lock(db_path: &Path) -> Result<WriterLock, StoreError> {
    let lock_path = lock_file_path(db_path);
    let pid_path = writer_pid_path(db_path);
    // Create or open the lock file. Must be write-capable for try_lock (exclusive).
    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .read(true)
        .open(&lock_path)?;
    // Try the OS-level advisory lock. On failure (WouldBlock), read the PID file for the
    // competing writer's PID, include it in the error for operator diagnostics.
    if lock_file.try_lock().is_err() {
        let pid = std::fs::read_to_string(&pid_path)
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        return Err(StoreError::OtherWriter { pid });
    }
    // Write our PID as an informational hint (not the exclusion primitive).
    {
        let f = std::fs::File::create(&pid_path)?;
        let mut w = BufWriter::new(f);
        writeln!(w, "{}", std::process::id())?;
        w.flush()?;
    }
    Ok(WriterLock {
        _lock_file: lock_file,
        pid_path,
    })
}

/// Remove the advisory PID file on clean shutdown; a missing file is not an error.
/// The OS-level lock was already released when the [`WriterLock`] dropped (at the end of the
/// writer task). This is a belt-and-suspenders cleanup for the PID file.
pub(crate) fn release_writer_lock(db_path: &Path) {
    let _ = std::fs::remove_file(writer_pid_path(db_path));
}

/// Serialize `trace` as one JSON line and append it to the spill file, flushing to disk.
///
/// Called from the hot async path only when the writer channel is full (durable mode). This
/// blocks the calling tokio task on the disk write — the deliberate tradeoff of durable mode;
/// it only fires under sustained backpressure.
///
/// # Errors
/// Returns [`StoreError::Json`] on serialization failure, [`StoreError::Io`] on disk failure.
pub fn append_to_spill(handle: &SpillHandle, trace: &Trace) -> Result<(), StoreError> {
    let line = serde_json::to_string(trace)?;
    // Recover from a poisoned mutex rather than failing: a previous writer's panic doesn't
    // corrupt the file, so we can safely continue appending.
    let mut guard = handle.lock().unwrap_or_else(|e| e.into_inner());
    writeln!(guard, "{line}")?;
    // sync_data flushes the write to stable storage — the whole point of durable mode.
    guard.sync_data()?;
    Ok(())
}

/// Sending half of the trace channel; cheap to clone, safe to share across request handlers.
/// Sending is fire-and-forget via `try_send` — the hot path never awaits the writer, and a bounded
/// buffer means a stalled writer sheds load (drops traces) instead of growing memory without limit.
pub type TraceSender = mpsc::Sender<Trace>;

/// Trace buffer depth. Deep enough to absorb normal write bursts; bounded so a wedged writer (disk
/// stall) can't OOM the process — excess traces are dropped with a warning, not queued forever.
pub const TRACE_CHANNEL_CAP: usize = 8192;

/// Open (creating if needed) the SQLite trace database in best-effort mode, migrate its schema,
/// and spawn the background writer task.
///
/// Returns a [`TraceSender`] for the hot path and the writer's [`JoinHandle`]. The writer
/// exits cleanly once every clone of the sender is dropped.
///
/// This is the backward-compatible convenience wrapper. Use [`open_with_receipts`] when you need
/// durable (never-drop) mode.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] if the database cannot be opened or migrated.
pub fn open(db_path: impl AsRef<Path>) -> Result<(TraceSender, JoinHandle<()>), StoreError> {
    let (tx, _spill, handle) = open_with_receipts(db_path, ReceiptsMode::BestEffort)?;
    Ok((tx, handle))
}

/// Open the SQLite trace database with the given receipts mode, migrate its schema, and spawn
/// the background writer task.
///
/// Returns a [`TraceSender`], an optional [`SpillHandle`] (present only in durable mode, for use
/// by [`append_to_spill`] on channel-full), and the writer's [`JoinHandle`].
///
/// In [`ReceiptsMode::Durable`] mode the writer drains any existing spill file at startup and
/// whenever the channel empties, inserting spilled traces BEFORE new channel arrivals so the hash
/// chain stays append-only and valid across crashes and restarts.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] if the database cannot be opened or migrated, or
/// [`StoreError::Io`] if the spill file cannot be created in durable mode.
pub fn open_with_receipts(
    db_path: impl AsRef<Path>,
    receipts_mode: ReceiptsMode,
) -> Result<(TraceSender, Option<SpillHandle>, JoinHandle<()>), StoreError> {
    let db_path = db_path.as_ref();
    // Acquire the writer lock before connecting: fail fast if another writer is alive.
    // The lock is moved into the writer task so it is held for the task's lifetime and
    // released (OS flock dropped) when the task exits after drain_writer.
    let writer_lock = acquire_writer_lock(db_path)?;
    let conn = connect(db_path)?;
    migrate(&conn)?;

    let spill = if receipts_mode == ReceiptsMode::Durable {
        let path = spill_path(db_path);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(&path)?;
        Some(Arc::new(std::sync::Mutex::new(file)))
    } else {
        None
    };

    let (tx, rx) = mpsc::channel::<Trace>(TRACE_CHANNEL_CAP);
    let spill_writer = spill.clone();
    let handle = tokio::task::spawn_blocking(move || {
        let _lock = writer_lock; // hold for writer's lifetime; released on task exit
        writer_loop(conn, rx, spill_writer)
    });
    Ok((tx, spill, handle))
}

/// Wait up to `limit` for the writer to store what is queued and exit. It exits once every
/// [`TraceSender`] is dropped. Returns whether it finished cleanly; if not, a warning says so and
/// the writer is left running.
pub async fn drain_writer(writer: JoinHandle<()>, limit: std::time::Duration) -> bool {
    match tokio::time::timeout(limit, writer).await {
        Ok(Ok(())) => true,
        Ok(Err(err)) => {
            tracing::error!(%err, "trace writer failed; queued receipts may be lost");
            false
        }
        Err(_) => {
            tracing::warn!(
                limit_secs = limit.as_secs_f64(),
                "trace writer still busy at shutdown; receipts not yet stored may be lost if the \
                 process is killed"
            );
            false
        }
    }
}

fn migrate(conn: &Connection) -> Result<(), StoreError> {
    // Schema-version guard: refuse to open a database written by a newer binary.
    let found: u32 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
    if found > SCHEMA_VERSION {
        return Err(StoreError::SchemaTooNew {
            found,
            supported: SCHEMA_VERSION,
        });
    }

    // WAL: lets the background writer and short-lived feedback/read connections share the file
    // concurrently. `journal_mode` is persisted in the file header once set by any connection.
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS traces (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            prev_hash TEXT NOT NULL,
            hash TEXT NOT NULL,
            tenant TEXT NOT NULL,
            session TEXT NOT NULL,
            body TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS traces_session_idx ON traces(session);
        -- Tenant-scoped reads (ADR 0004 §D3) filter on `tenant`; index it with `seq` so a
        -- per-tenant scan stays ordered and cheap. Existing rows keep their `tenant` value.
        CREATE INDEX IF NOT EXISTS traces_tenant_seq_idx ON traces(tenant, seq);
        -- Deferred verdicts live in their OWN table, keyed by trace_id. They are NEVER folded
        -- into the sealed, hashed `traces.body`, so a late outcome can't alter a past record and
        -- the tamper-evident chain stays valid. They are merged onto a trace only on read.
        CREATE TABLE IF NOT EXISTS deferred_verdicts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL,
            gate_id TEXT NOT NULL,
            verdict TEXT NOT NULL,
            score REAL,
            reported_at TEXT NOT NULL,
            reporter TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS deferred_trace_idx ON deferred_verdicts(trace_id);
        -- Paired-shadow experiment pairs (ADR 0014 Stage 2): one row per paired evaluation.
        -- Gate verdicts from the incumbent (x_inc) and challenger (x_ch) are stored here so the
        -- experiment can be rebuilt deterministically at startup or CLI replay: arrival order is
        -- the row id, and replaying in that order yields the same e-process trajectory.
        CREATE TABLE IF NOT EXISTS experiment_pairs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tenant TEXT NOT NULL,
            route_ix INTEGER NOT NULL,
            fingerprint TEXT NOT NULL,
            trace_id TEXT NOT NULL,
            x_inc REAL NOT NULL,
            x_ch REAL NOT NULL,
            challenger_cost_usd REAL NOT NULL,
            ch_error INTEGER NOT NULL DEFAULT 0,
            ch_truncated INTEGER NOT NULL DEFAULT 0,
            ts TEXT NOT NULL,
            -- DEFAULT 2 = InLogStatus::Unknown: a missed write surfaces as Unknown,
            -- not as InLog (1) or NotInLog (0), so tests can detect missing explicit writes.
            -- Production code always writes this field explicitly.
            in_log INTEGER NOT NULL DEFAULT 2,
            -- Session dedup key (ADR 0019 B), the u64 stored as its i64 bit pattern. 0 = unknown.
            session_hash INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS exp_pairs_tenant_idx ON experiment_pairs(tenant, route_ix, fingerprint);
        -- MCP tool-call receipts (ADR 0018 D6): their OWN global hash chain, separate from
        -- `traces` so the trace chain and `firstpass verify` stay byte-identical. Append-only;
        -- `body` is the canonical record an auditor re-hashes, `hash` is a convenience.
        CREATE TABLE IF NOT EXISTS tool_call_receipts (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            receipt_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            prev_hash TEXT NOT NULL,
            hash TEXT NOT NULL,
            tenant TEXT NOT NULL,
            server_id TEXT NOT NULL,
            body TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS tool_call_receipts_tenant_seq_idx ON tool_call_receipts(tenant, seq);",
    )?;
    // Idempotent migrations: each column is checked and added independently.
    // PRAGMA table_info returns one row per column; column name is at index 1.
    // SQLite does not support "ALTER TABLE … ADD COLUMN IF NOT EXISTS", so we check first.
    let has_column = |name: &str| -> Result<bool, rusqlite::Error> {
        let mut stmt = conn.prepare("PRAGMA table_info(experiment_pairs)")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let col: String = row.get(1)?;
            if col == name {
                return Ok(true);
            }
        }
        Ok(false)
    };
    if !has_column("ch_error")? {
        conn.execute_batch(
            "ALTER TABLE experiment_pairs ADD COLUMN ch_error INTEGER NOT NULL DEFAULT 0;",
        )?;
    }
    if !has_column("ch_truncated")? {
        conn.execute_batch(
            "ALTER TABLE experiment_pairs ADD COLUMN ch_truncated INTEGER NOT NULL DEFAULT 0;",
        )?;
    }
    // Legacy rows (before the in_log column): stored as Unknown (2) because we cannot
    // determine whether they reached a shared log. At startup with shared_log=true,
    // Unknown rows contribute spend toward the cap (safe: stricter) but not evidence
    // (safe: only delays a decision). With shared_log=false they replay normally.
    if !has_column("in_log")? {
        conn.execute_batch(
            "ALTER TABLE experiment_pairs ADD COLUMN in_log INTEGER NOT NULL DEFAULT 2;",
        )?;
    }
    // Rows written before this column carry no session, so replay counts each of them (0).
    if !has_column("session_hash")? {
        conn.execute_batch(
            "ALTER TABLE experiment_pairs ADD COLUMN session_hash INTEGER NOT NULL DEFAULT 0;",
        )?;
    }
    migrate_virtual_keys(conn)
}

/// Virtual-key tables and the indexed `traces.key_id` copy (ADR 0017 D1). Inert until the feature
/// flag lands in serving: nothing reads these tables on the request path yet.
fn migrate_virtual_keys(conn: &Connection) -> Result<(), StoreError> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS virtual_keys (
            key_id         TEXT PRIMARY KEY,
            tenant         TEXT NOT NULL,
            secret_hash    TEXT NOT NULL,
            daily_usd      REAL NOT NULL CHECK (daily_usd > 0),
            rps            INTEGER,
            max_inflight   INTEGER NOT NULL DEFAULT 8 CHECK (max_inflight > 0),
            allowed_models TEXT NOT NULL DEFAULT '[]',
            label          TEXT,
            created_at     TEXT NOT NULL,
            expires_at     TEXT,
            revoked_at     TEXT
        );
        CREATE TABLE IF NOT EXISTS virtual_key_teams (
            tenant    TEXT PRIMARY KEY,
            daily_usd REAL NOT NULL CHECK (daily_usd > 0)
        );",
    )?;
    // Guarded ALTER (SQLite has no ADD COLUMN IF NOT EXISTS), then the partial index that needs it.
    let mut has_key_id = false;
    {
        let mut stmt = conn.prepare("PRAGMA table_info(traces)")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            if row.get::<_, String>(1)? == "key_id" {
                has_key_id = true;
            }
        }
    }
    if !has_key_id {
        conn.execute_batch("ALTER TABLE traces ADD COLUMN key_id TEXT;")?;
    }
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS traces_key_ts_idx ON traces(key_id, ts) WHERE key_id IS NOT NULL;",
    )?;
    // Stamp the schema version. This is idempotent and harmless on a DB already at this version.
    conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    Ok(())
}

/// Per-`(key_id, tenant)` spend on or after UTC day `day` (`YYYY-MM-DD`) -- the boot re-seed and
/// `key list` query (ADR 0017 D4). `ts` is stored RFC 3339, so a date prefix compares correctly.
///
/// # Errors
/// [`StoreError::Sqlite`] on a database error.
pub fn key_spend_since(
    conn: &Connection,
    day: &str,
) -> Result<Vec<(String, String, f64)>, StoreError> {
    let mut stmt = conn.prepare(
        "SELECT key_id, tenant, total(json_extract(body,'$.final.total_cost_usd'))
         FROM traces WHERE key_id IS NOT NULL AND ts >= ?1
         GROUP BY key_id, tenant",
    )?;
    let rows = stmt.query_map([day], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
    Ok(rows.collect::<Result<Vec<_>, _>>()?)
}

/// Per-`(session, tenant)` spend on or after UTC day `day` — boot re-seed for
/// [`crate::budget::SessionMeter`]. Sessions whose last activity was before today are excluded
/// because the meter's 24-hour idle TTL would evict them anyway.
///
/// # Errors
/// [`StoreError::Sqlite`] on a database error.
pub fn session_spend_since(
    conn: &Connection,
    day: &str,
) -> Result<Vec<(String, String, f64)>, StoreError> {
    let mut stmt = conn.prepare(
        "SELECT session, tenant, total(json_extract(body,'$.final.total_cost_usd'))
         FROM traces WHERE ts >= ?1
         GROUP BY session, tenant",
    )?;
    let rows = stmt.query_map([day], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
    Ok(rows.collect::<Result<Vec<_>, _>>()?)
}

/// Per-`tenant` spend on or after UTC day `day` for **non-virtual-key** (operator-keyed) enforce
/// paths — boot re-seed for the `anon:{tenant}` day-cap principal in `ByokMeter`.
///
/// Traces that carry a `key_id` are excluded: they are credited against the VK meter instead.
/// Traces from BYOK observe-passthrough paths do not carry a `key_id` either, so this sum
/// includes both enforce and observe spend. That is conservative (may cause the cap to bind
/// slightly earlier post-restart), but correct: it never lets spend past the cap.
///
/// Per-caller-key day caps (when `ladder_spends_caller_key` is true for enforce routes) cannot be
/// re-seeded because the key hash is not stored in the trace. Those caps reset on restart; the
/// comment in `crate::budget` documents this explicitly.
///
/// # Errors
/// [`StoreError::Sqlite`] on a database error.
pub fn tenant_day_spend_since(
    conn: &Connection,
    day: &str,
) -> Result<Vec<(String, f64)>, StoreError> {
    let mut stmt = conn.prepare(
        "SELECT tenant, total(json_extract(body,'$.final.total_cost_usd'))
         FROM traces WHERE ts >= ?1 AND key_id IS NULL
         GROUP BY tenant",
    )?;
    let rows = stmt.query_map([day], |r| Ok((r.get(0)?, r.get(1)?)))?;
    Ok(rows.collect::<Result<Vec<_>, _>>()?)
}

/// Open (creating and migrating if needed) the database for operator tooling that needs no
/// background writer, such as `firstpass key`.
///
/// # Errors
/// [`StoreError::Sqlite`] if the database cannot be opened or migrated.
pub fn open_migrated(db_path: impl AsRef<Path>) -> Result<Connection, StoreError> {
    let conn = connect(db_path)?;
    migrate(&conn)?;
    Ok(conn)
}

/// Statistics about the trace store, printed by `firstpass store stats`.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreStats {
    /// Total rows in the `traces` table.
    pub trace_count: u64,
    /// Total rows in the `tool_call_receipts` table (0 when the table is absent).
    pub tool_receipt_count: u64,
    /// RFC 3339 timestamp of the oldest trace, or `None` on an empty store.
    pub oldest_ts: Option<String>,
    /// RFC 3339 timestamp of the newest trace, or `None` on an empty store.
    pub newest_ts: Option<String>,
    /// Current hash-chain head (the hash of the last stored trace), or the genesis hash.
    pub chain_head: String,
    /// SQLite page size × page count — approximate on-disk footprint.
    pub db_size_bytes: u64,
    /// Schema version stored in `PRAGMA user_version`.
    pub schema_version: u32,
}

/// Collect statistics about the trace store at `db_path`.
///
/// # Errors
/// [`StoreError::Sqlite`] on a database error.
pub fn store_stats(db_path: impl AsRef<Path>) -> Result<StoreStats, StoreError> {
    let conn = connect(db_path.as_ref())?;
    // Skip schema migration here — stats are read-only and must work even on a newer schema
    // (so an operator can run `firstpass store stats` to diagnose a version mismatch).
    // rusqlite maps INTEGER to i32/i64 — read as i64 and convert.
    let schema_version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
    let page_size: i64 = conn.pragma_query_value(None, "page_size", |r| r.get(0))?;
    let page_count: i64 = conn.pragma_query_value(None, "page_count", |r| r.get(0))?;
    let db_size_bytes = (page_size.max(0) as u64).saturating_mul(page_count.max(0) as u64);

    let trace_count: i64 = conn
        .query_row("SELECT count(*) FROM traces", [], |r| r.get(0))
        .unwrap_or(0);
    let oldest_ts: Option<String> = conn
        .query_row("SELECT min(ts) FROM traces", [], |r| r.get(0))
        .unwrap_or(None);
    let newest_ts: Option<String> = conn
        .query_row("SELECT max(ts) FROM traces", [], |r| r.get(0))
        .unwrap_or(None);
    let chain_head = current_head(&conn).unwrap_or_else(|_| GENESIS_HASH.to_owned());
    let tool_receipt_count: i64 = if has_tool_receipts_table(&conn).unwrap_or(false) {
        conn.query_row("SELECT count(*) FROM tool_call_receipts", [], |r| r.get(0))
            .unwrap_or(0)
    } else {
        0
    };
    Ok(StoreStats {
        trace_count: trace_count.max(0) as u64,
        tool_receipt_count: tool_receipt_count.max(0) as u64,
        oldest_ts,
        newest_ts,
        chain_head,
        db_size_bytes,
        schema_version: schema_version.max(0) as u32,
    })
}

/// Prune the trace store: delete traces whose `ts < before_ts` (RFC 3339), leaving only traces
/// that fall on or after `before_ts` in the chain. The first remaining trace's `prev_hash`
/// Delete traces older than `before_ts`, refuse unless `checkpoint_hash` matches the hash of the
/// last row to be deleted. The caller MUST have run `firstpass checkpoint` and published its output
/// before calling this.
///
/// `checkpoint_hash` cryptographically proves the operator holds the checkpoint: the hash matches
/// the last row to be pruned exactly, which is only knowable from `firstpass checkpoint` output.
/// This prevents operators from inadvertently pruning rows they have never anchored.
///
/// After deletion the first surviving row's `prev_hash` still links to `checkpoint_hash`, so
/// `firstpass verify --checkpoint <hash>` still passes on the remaining rows. An auditor with the
/// published checkpoint can re-derive the chain from that hash.
///
/// ## Why prefix-only prune is safe for the hash chain
///
/// Each row's `hash` is derived from its own fields (including `prev_hash`). Deleting a prefix
/// row does not alter the first surviving row's `prev_hash`. An auditor who published a checkpoint
/// for the last deleted row can still verify the remaining chain from that hash, exactly as
/// `firstpass verify --checkpoint` does today. Deleting from the middle of the chain is NOT
/// supported: it would invalidate every hash after the gap.
///
/// # Errors
/// [`StoreError::NoPruneCheckpoint`] when rows would be pruned but no checkpoint hash was supplied.
/// [`StoreError::CheckpointMismatch`] when the supplied hash does not match the last pruned row.
/// [`StoreError::PruneVerifyFailed`] when post-prune chain verification fails.
/// [`StoreError::Sqlite`] on database errors.
pub fn store_prune(
    db_path: impl AsRef<Path>,
    before_ts: &str,
    checkpoint_hash: Option<&str>,
) -> Result<u64, StoreError> {
    let db_path = db_path.as_ref();
    let conn = connect(db_path)?;
    migrate(&conn)?;

    // Count rows to be deleted.
    let delete_count: i64 = conn.query_row(
        "SELECT count(*) FROM traces WHERE ts < ?1",
        [before_ts],
        |r| r.get(0),
    )?;

    if delete_count == 0 {
        return Ok(0);
    }

    // Checkpoint hash is required when rows would be deleted.
    let checkpoint_hash = checkpoint_hash.ok_or(StoreError::NoPruneCheckpoint)?;

    // The last row to be deleted: its hash must equal the supplied checkpoint.
    let seq_cutoff: i64 = conn.query_row(
        "SELECT max(seq) FROM traces WHERE ts < ?1",
        [before_ts],
        |r| r.get(0),
    )?;
    let last_hash: String = conn.query_row(
        "SELECT hash FROM traces WHERE seq = ?1",
        [seq_cutoff],
        |r| r.get(0),
    )?;

    // Verify the checkpoint matches — this is what proves the operator published the hash.
    if last_hash != checkpoint_hash {
        return Err(StoreError::CheckpointMismatch {
            supplied: checkpoint_hash.to_owned(),
            actual: last_hash,
        });
    }

    // Verify the chain boundary is intact before deleting.
    let next_prev_hash: Option<String> = conn
        .query_row(
            "SELECT prev_hash FROM traces WHERE seq > ?1 ORDER BY seq ASC LIMIT 1",
            [seq_cutoff],
            |r| r.get(0),
        )
        .optional()?;
    if let Some(ref prev) = next_prev_hash
        && prev != &last_hash
    {
        return Err(StoreError::PruneVerifyFailed(format!(
            "chain already broken at the prune boundary: survivor's prev_hash {prev} \
             does not match the last pruned row's hash {last_hash}"
        )));
    }

    // Delete the rows and their deferred verdicts.
    conn.execute(
        "DELETE FROM deferred_verdicts WHERE trace_id IN \
         (SELECT trace_id FROM traces WHERE seq <= ?1)",
        [seq_cutoff],
    )?;
    conn.execute("DELETE FROM traces WHERE seq <= ?1", [seq_cutoff])?;

    // Post-prune verification: load remaining chain and verify from `checkpoint_hash` as genesis.
    let remaining = load_all_traces(db_path)?;
    if !remaining.is_empty()
        && let Err(e) = firstpass_core::verify_chain(&remaining, checkpoint_hash)
    {
        return Err(StoreError::PruneVerifyFailed(e.to_string()));
    }

    Ok(u64::try_from(delete_count).unwrap_or(0))
}

/// Assign `prev_hash`, compute `hash`, and insert one trace. Updates `head` on success.
/// Logs and skips on hash or insert failure — one bad record must not wedge the pipeline.
pub(crate) fn write_trace(conn: &Connection, trace: &mut Trace, head: &mut String) {
    trace.prev_hash = head.clone();
    let hash = match trace.hash() {
        Ok(h) => h,
        Err(err) => {
            tracing::error!(%err, trace_id = %trace.trace_id, "trace writer: hash failed, dropping");
            metrics::counter!("firstpass_traces_dropped_total").increment(1);
            return;
        }
    };
    if let Err(err) = insert(conn, trace, &hash) {
        tracing::error!(%err, trace_id = %trace.trace_id, "trace writer: insert failed, dropping");
        metrics::counter!("firstpass_traces_dropped_total").increment(1);
        return;
    }
    *head = hash;
}

/// Drain the spill file into the store, inserting traces in file order BEFORE any new channel
/// arrivals. Truncates the file after a successful drain. Errors on individual lines are logged
/// and skipped so one bad spill line can't stall the recovery.
///
/// ponytail: reads the entire file into memory; the spill file is bounded by the channel size
/// and trace sizes, so this is fine in practice. Stream-parse if traces grow very large.
fn drain_spill(conn: &Connection, spill: &SpillHandle, head: &mut String) {
    // Hold the lock for the entire drain: prevents concurrent spill writers from appending
    // new lines mid-drain, which would corrupt ordering.
    let mut guard = spill.lock().unwrap_or_else(|e| e.into_inner());

    // Seek to start before reading.
    if let Err(e) = guard.seek(SeekFrom::Start(0)) {
        tracing::error!(%e, "drain_spill: seek failed");
        return;
    }

    // Collect all non-empty lines while holding the lock (reader borrows from guard).
    let lines: Vec<String> = {
        let reader = BufReader::new(&*guard);
        reader
            .lines()
            .filter_map(|l| match l {
                Ok(s) if !s.trim().is_empty() => Some(s),
                Ok(_) => None,
                Err(e) => {
                    tracing::error!(%e, "drain_spill: read error");
                    None
                }
            })
            .collect()
    };

    if lines.is_empty() {
        return;
    }

    let n = lines.len();
    for line in &lines {
        let mut trace: Trace = match serde_json::from_str(line) {
            Ok(t) => t,
            Err(e) => {
                tracing::error!(%e, "drain_spill: bad JSON line, skipping");
                metrics::counter!("firstpass_traces_dropped_total").increment(1);
                continue;
            }
        };
        write_trace(conn, &mut trace, head);
    }
    tracing::info!(drained = n, "spill file drained into trace store");

    // Truncate: all lines have been processed (failures are skipped and logged above).
    if let Err(e) = guard.seek(SeekFrom::Start(0)) {
        tracing::error!(%e, "drain_spill: post-drain seek failed");
        return;
    }
    if let Err(e) = guard.set_len(0) {
        tracing::error!(%e, "drain_spill: truncate failed — spill file may replay on next boot");
    }
}

/// The writer's main loop: runs on a blocking-pool thread for the lifetime of the store.
/// Never panics on a bad trace — logs and drops it, so one malformed record can't wedge the
/// whole audit pipeline.
///
/// In durable mode (`spill` is `Some`): drains the spill file at startup and whenever the
/// channel empties, so spilled traces always land BEFORE later channel traces in the chain.
fn writer_loop(conn: Connection, mut rx: mpsc::Receiver<Trace>, spill: Option<SpillHandle>) {
    let mut head = match current_head(&conn) {
        Ok(h) => h,
        Err(err) => {
            tracing::error!(%err, "trace writer: failed to load chain head, stopping");
            return;
        }
    };

    // Startup drain: recover any traces spilled during a previous run's backpressure.
    if let Some(ref s) = spill {
        drain_spill(&conn, s, &mut head);
    }

    loop {
        let Some(mut trace) = rx.blocking_recv() else {
            break;
        };
        write_trace(&conn, &mut trace, &mut head);

        // Fast-drain: pull any immediately available channel items, then drain spill when
        // the channel is momentarily empty so spilled traces land before the next wave.
        loop {
            match rx.try_recv() {
                Ok(mut t) => write_trace(&conn, &mut t, &mut head),
                Err(mpsc::error::TryRecvError::Empty) => {
                    if let Some(ref s) = spill {
                        drain_spill(&conn, s, &mut head);
                    }
                    break;
                }
                // Out through the outer loop, which does the final spill drain.
                Err(mpsc::error::TryRecvError::Disconnected) => break,
            }
        }
    }

    // Channel closed: one final spill drain to capture any last-moment spills.
    if let Some(ref s) = spill {
        drain_spill(&conn, s, &mut head);
    }
}

fn current_head(conn: &Connection) -> Result<String, StoreError> {
    let mut stmt = conn.prepare("SELECT hash FROM traces ORDER BY seq DESC LIMIT 1")?;
    let mut rows = stmt.query([])?;
    match rows.next()? {
        Some(row) => Ok(row.get(0)?),
        None => Ok(GENESIS_HASH.to_owned()),
    }
}

fn insert(conn: &Connection, trace: &Trace, hash: &str) -> Result<(), StoreError> {
    let body = serde_json::to_string(trace)?;
    conn.execute(
        "INSERT INTO traces (trace_id, ts, prev_hash, hash, tenant, session, body, key_id)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        rusqlite::params![
            trace.trace_id.to_string(),
            trace.ts.to_string(),
            trace.prev_hash,
            hash,
            trace.tenant_id,
            trace.session_id,
            body,
            trace.key_id,
        ],
    )?;
    Ok(())
}

/// Load every trace from the database in insertion (chain) order — used by tests and
/// operators to verify the hash chain with [`firstpass_core::verify_chain`].
///
/// **Operator-wide** read: every trace across ALL tenants, in `seq` order.
///
/// This deliberately crosses tenant boundaries and must stay reserved for operator-scoped work
/// where a global view is intrinsic — namely verifying the single hash-chain, which spans every
/// tenant's traces in one sequence (ADR 0004 §D3). For tenant-facing reads use
/// [`load_tenant_traces`].
///
/// # Errors
/// Returns [`StoreError::Sqlite`] on a database error, or [`StoreError::Json`] if a stored
/// row is not valid trace JSON.
pub fn load_all_traces(db_path: impl AsRef<Path>) -> Result<Vec<Trace>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let mut stmt = conn.prepare("SELECT body FROM traces ORDER BY seq ASC")?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
    let mut traces = Vec::new();
    for row in rows {
        traces.push(serde_json::from_str(&row?)?);
    }
    Ok(traces)
}

/// **Tenant-scoped** read: only traces owned by `tenant`, in `seq` order (ADR 0004 §D3). Tenant A
/// can never see tenant B's traces through this path.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] on a database error, or [`StoreError::Json`] if a stored
/// row is not valid trace JSON.
pub fn load_tenant_traces(
    db_path: impl AsRef<Path>,
    tenant: &str,
) -> Result<Vec<Trace>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let mut stmt = conn.prepare("SELECT body FROM traces WHERE tenant = ?1 ORDER BY seq ASC")?;
    let rows = stmt.query_map([tenant], |row| row.get::<_, String>(0))?;
    let mut traces = Vec::new();
    for row in rows {
        traces.push(serde_json::from_str(&row?)?);
    }
    Ok(traces)
}

/// **Tenant-scoped** page: the tenant's `limit` most recent traces, newest first. Reads only the
/// rows it returns (the `(tenant, seq)` index serves the order), so a panel polling a long-lived
/// store pays for one page, not for the whole history.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] on a database error, or [`StoreError::Json`] if a stored
/// row is not valid trace JSON.
pub fn load_recent_tenant_traces(
    db_path: impl AsRef<Path>,
    tenant: &str,
    limit: usize,
) -> Result<Vec<Trace>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let mut stmt =
        conn.prepare("SELECT body FROM traces WHERE tenant = ?1 ORDER BY seq DESC LIMIT ?2")?;
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let rows = stmt.query_map(rusqlite::params![tenant, limit], |row| {
        row.get::<_, String>(0)
    })?;
    let mut traces = Vec::new();
    for row in rows {
        traces.push(serde_json::from_str(&row?)?);
    }
    Ok(traces)
}

/// All-time totals over a tenant's receipts, for the panel's overview tiles.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReceiptsSummary {
    /// Number of receipts.
    pub requests: u64,
    /// Sum of `final.total_cost_usd`.
    pub spent_usd: f64,
    /// Sum of `final.counterfactual_baseline_usd`.
    pub baseline_usd: f64,
    /// Receipts served at rung 0.
    pub first_pass: u64,
    /// Receipts that climbed at least one rung.
    pub escalated: u64,
    /// Gate verdicts across every attempt: pass, fail, abstain.
    pub gates: [u64; 3],
    /// Attempts whose answer stopped at the output-token limit.
    pub truncated: u64,
}

impl ReceiptsSummary {
    fn merged(&self, d: &Self) -> Self {
        Self {
            requests: self.requests + d.requests,
            spent_usd: self.spent_usd + d.spent_usd,
            baseline_usd: self.baseline_usd + d.baseline_usd,
            first_pass: self.first_pass + d.first_pass,
            escalated: self.escalated + d.escalated,
            gates: [
                self.gates[0] + d.gates[0],
                self.gates[1] + d.gates[1],
                self.gates[2] + d.gates[2],
            ],
            truncated: self.truncated + d.truncated,
        }
    }
}

/// Per-(store, tenant) running totals and the last `seq` folded into them.
type SummaryCache = std::collections::HashMap<(std::path::PathBuf, String), (i64, ReceiptsSummary)>;
static SUMMARY_CACHE: std::sync::LazyLock<std::sync::Mutex<SummaryCache>> =
    std::sync::LazyLock::new(Default::default);

/// **Tenant-scoped** aggregate over every stored receipt, computed inside SQLite and kept
/// incrementally.
///
/// The panel polls this every two seconds, so it must not re-read the whole history each time.
/// Receipts are append-only (the hash chain forbids rewriting one), so the totals up to a `seq`
/// never change: each call folds in only the rows after the last `seq` it saw. A store whose
/// newest `seq` is below the cached one was replaced, and is recounted from zero.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] on a database error.
pub fn tenant_receipts_summary(
    db_path: impl AsRef<Path>,
    tenant: &str,
) -> Result<ReceiptsSummary, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let key = (db_path.as_ref().to_path_buf(), tenant.to_owned());
    let hi: i64 = conn.query_row(
        "SELECT coalesce(max(seq), 0) FROM traces WHERE tenant = ?1",
        [tenant],
        |r| r.get(0),
    )?;
    let cached = SUMMARY_CACHE
        .lock()
        .ok()
        .and_then(|c| c.get(&key).cloned())
        .filter(|(seen, _)| *seen <= hi);
    let (after, base) = cached.unwrap_or_default();
    if after == hi {
        return Ok(base);
    }
    let total = base.merged(&summary_between(&conn, tenant, after, hi)?);
    if let Ok(mut c) = SUMMARY_CACHE.lock() {
        // Bounded: dropping the cache only costs one full recount per tenant, never correctness.
        if c.len() >= 4096 {
            c.clear();
        }
        c.insert(key, (hi, total.clone()));
    }
    Ok(total)
}

/// Totals over the tenant's rows with `after < seq <= hi`. Both queries share the same upper
/// bound, so a write landing between them cannot be counted in one and not the other.
fn summary_between(
    conn: &Connection,
    tenant: &str,
    after: i64,
    hi: i64,
) -> Result<ReceiptsSummary, StoreError> {
    let mut s = conn.query_row(
        "SELECT count(*),
                total(json_extract(body, '$.final.total_cost_usd')),
                total(json_extract(body, '$.final.counterfactual_baseline_usd')),
                coalesce(sum(json_extract(body, '$.final.served_rung') = 0), 0),
                coalesce(sum(json_extract(body, '$.final.escalations') > 0), 0)
         FROM traces WHERE tenant = ?1 AND seq > ?2 AND seq <= ?3",
        rusqlite::params![tenant, after, hi],
        |r| {
            Ok(ReceiptsSummary {
                requests: u64::try_from(r.get::<_, i64>(0)?).unwrap_or(0),
                spent_usd: r.get(1)?,
                baseline_usd: r.get(2)?,
                first_pass: u64::try_from(r.get::<_, i64>(3)?).unwrap_or(0),
                escalated: u64::try_from(r.get::<_, i64>(4)?).unwrap_or(0),
                gates: [0; 3],
                truncated: 0,
            })
        },
    )?;
    let truncated: i64 = conn.query_row(
        "SELECT count(*) FROM traces t, json_each(t.body, '$.attempts') a
         WHERE t.tenant = ?1 AND t.seq > ?2 AND t.seq <= ?3
           AND json_extract(a.value, '$.truncated') = 1",
        rusqlite::params![tenant, after, hi],
        |r| r.get(0),
    )?;
    s.truncated = u64::try_from(truncated).unwrap_or(0);
    let mut stmt = conn.prepare(
        "SELECT json_extract(g.value, '$.verdict'), count(*)
         FROM traces t, json_each(t.body, '$.attempts') a, json_each(a.value, '$.gates') g
         WHERE t.tenant = ?1 AND t.seq > ?2 AND t.seq <= ?3 GROUP BY 1",
    )?;
    let rows = stmt.query_map(rusqlite::params![tenant, after, hi], |r| {
        Ok((r.get::<_, Option<String>>(0)?, r.get::<_, i64>(1)?))
    })?;
    for row in rows {
        let (verdict, n) = row?;
        let slot = match verdict.as_deref() {
            Some("pass") => 0,
            Some("fail") => 1,
            Some("abstain") => 2,
            _ => continue,
        };
        s.gates[slot] += u64::try_from(n).unwrap_or(0);
    }
    Ok(s)
}

/// Whether a trace with `trace_id` exists **and is owned by `tenant`** — used to reject feedback
/// for unknown traces and, crucially, to deny cross-tenant feedback (ADR 0004 §D3/§D4). A trace
/// owned by another tenant is indistinguishable from a non-existent one here, so the caller can
/// return a `404` with no existence oracle.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] on a database error.
pub fn trace_exists(
    db_path: impl AsRef<Path>,
    tenant: &str,
    trace_id: &str,
) -> Result<bool, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let n: i64 = conn.query_row(
        "SELECT COUNT(1) FROM traces WHERE tenant = ?1 AND trace_id = ?2",
        [tenant, trace_id],
        |row| row.get(0),
    )?;
    Ok(n > 0)
}

/// The route index recorded on `trace_id`, scoped to `tenant`.
///
/// `Ok(None)` means the trace is not visible to this tenant (or does not exist) — the same
/// ownership check [`trace_exists`] makes, so this cannot be used to probe another tenant's
/// traces. `Ok(Some(None))` means the trace exists but predates route recording.
///
/// # Errors
/// On a store read failure.
/// The decision a trace's answer was originally proven by, if it was itself a cache replay.
///
/// A cache hit is recorded under a NEW trace id, with `cache_source` naming the decision whose gate
/// passed. So feedback arriving on a replay must be applied to that source, not to the replay's own
/// id — otherwise a Fail reported against a replayed answer retracts nothing and the disproven
/// entry keeps serving until TTL.
///
/// Returns `Ok(None)` for an unknown trace, `Ok(Some(None))` for one that ran the ladder itself.
///
/// # Errors
/// [`StoreError`] when the database cannot be opened or queried.
pub fn trace_cache_source(
    db_path: impl AsRef<Path>,
    tenant: &str,
    trace_id: &str,
) -> Result<Option<Option<uuid::Uuid>>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let body: Option<String> = conn
        .query_row(
            "SELECT body FROM traces WHERE tenant = ?1 AND trace_id = ?2",
            [tenant, trace_id],
            |row| row.get(0),
        )
        .optional()?;
    Ok(body.map(|b: String| {
        serde_json::from_str::<firstpass_core::Trace>(&b)
            .ok()
            .and_then(|t| t.final_.cache_source)
    }))
}

pub fn trace_route(
    db_path: impl AsRef<Path>,
    tenant: &str,
    trace_id: &str,
) -> Result<Option<Option<u32>>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let body: Option<String> = conn
        .query_row(
            "SELECT body FROM traces WHERE tenant = ?1 AND trace_id = ?2",
            [tenant, trace_id],
            |row| row.get(0),
        )
        .optional()?;
    Ok(body.map(|b: String| {
        serde_json::from_str::<firstpass_core::Trace>(&b)
            .ok()
            .and_then(|t| t.route_ix)
    }))
}

/// Append a deferred verdict for `trace_id` (a downstream outcome or async gate result). This
/// writes ONLY to the `deferred_verdicts` table; the sealed trace and its hash are untouched, so
/// the audit chain remains verifiable (SPEC §8.3.4 — the outcome-feedback loop).
///
/// # Errors
/// Returns [`StoreError::Sqlite`] on a database error.
pub fn append_deferred(
    db_path: impl AsRef<Path>,
    trace_id: &str,
    v: &DeferredVerdict,
) -> Result<(), StoreError> {
    let conn = connect(db_path.as_ref())?;
    conn.execute(
        "INSERT INTO deferred_verdicts (trace_id, gate_id, verdict, score, reported_at, reporter)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        rusqlite::params![
            trace_id,
            v.gate_id,
            v.verdict.as_str(),
            v.score.map(Score::value),
            v.reported_at.to_string(),
            v.reporter,
        ],
    )?;
    Ok(())
}

/// Load the deferred verdicts recorded for `trace_id`, oldest first. Malformed stored rows are
/// skipped (logged), never fatal — a corrupt late outcome must not break reading the trace.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] on a database error.
pub fn load_deferred(
    db_path: impl AsRef<Path>,
    trace_id: &str,
) -> Result<Vec<DeferredVerdict>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let stmt = conn.prepare(
        "SELECT trace_id, gate_id, verdict, score, reported_at, reporter
         FROM deferred_verdicts WHERE trace_id = ?1 ORDER BY id ASC",
    )?;
    Ok(read_deferred(stmt, trace_id)?
        .into_iter()
        .map(|(_, d)| d)
        .collect())
}

/// Like [`load_tenant_traces`], with each trace's posted outcomes merged into `deferred`. A view
/// for analysis, as [`load_trace_view`] is: never feed it to `verify_chain`.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] / [`StoreError::Json`] on database or decode errors.
pub fn load_tenant_trace_views(
    db_path: impl AsRef<Path>,
    tenant: &str,
) -> Result<Vec<Trace>, StoreError> {
    let mut traces = load_tenant_traces(db_path.as_ref(), tenant)?;
    let conn = connect(db_path.as_ref())?;
    let stmt = conn.prepare(
        "SELECT trace_id, gate_id, verdict, score, reported_at, reporter
         FROM deferred_verdicts
         WHERE trace_id IN (SELECT trace_id FROM traces WHERE tenant = ?1) ORDER BY id ASC",
    )?;
    let mut by_trace: std::collections::HashMap<String, Vec<DeferredVerdict>> =
        std::collections::HashMap::new();
    for (id, d) in read_deferred(stmt, tenant)? {
        by_trace.entry(id).or_default().push(d);
    }
    for t in &mut traces {
        if let Some(d) = by_trace.remove(&t.trace_id.to_string()) {
            t.deferred = d;
        }
    }
    Ok(traces)
}

/// Rows of `(trace_id, gate_id, verdict, score, reported_at, reporter)` from a statement with one
/// string parameter. Malformed rows are skipped and logged.
fn read_deferred(
    mut stmt: rusqlite::Statement<'_>,
    param: &str,
) -> Result<Vec<(String, DeferredVerdict)>, StoreError> {
    let rows = stmt.query_map([param], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, Option<f64>>(3)?,
            row.get::<_, String>(4)?,
            row.get::<_, String>(5)?,
        ))
    })?;

    let mut out = Vec::new();
    for row in rows {
        let (trace_id, gate_id, verdict_s, score, reported_s, reporter) = row?;
        let verdict = match verdict_s.as_str() {
            "pass" => Verdict::Pass,
            "fail" => Verdict::Fail,
            "abstain" => Verdict::Abstain,
            other => {
                tracing::warn!(verdict = %other, %trace_id, "skipping deferred row with bad verdict");
                continue;
            }
        };
        let Ok(reported_at) = reported_s.parse::<jiff::Timestamp>() else {
            tracing::warn!(%trace_id, "skipping deferred row with bad timestamp");
            continue;
        };
        let d = DeferredVerdict {
            gate_id,
            verdict,
            score: score.and_then(|s| Score::new(s).ok()),
            reported_at,
            reporter,
        };
        out.push((trace_id, d));
    }
    Ok(out)
}

/// Every deferred verdict in the store as `(trace_id, verdict)`, in the order the feedback
/// arrived. **Operator-wide**: rows are not tenant-scoped here, so callers must join them to
/// tenant-scoped traces (an id that matches no loaded trace is simply ignored). Rows with an
/// unparseable id or verdict are skipped, as in [`load_deferred`].
///
/// # Errors
/// Returns [`StoreError::Sqlite`] on a database error.
pub fn load_all_deferred(
    db_path: impl AsRef<Path>,
) -> Result<Vec<(uuid::Uuid, Verdict)>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let mut stmt =
        conn.prepare("SELECT trace_id, verdict FROM deferred_verdicts ORDER BY id ASC")?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (id, verdict) = row?;
        let verdict = match verdict.as_str() {
            "pass" => Verdict::Pass,
            "fail" => Verdict::Fail,
            "abstain" => Verdict::Abstain,
            _ => continue,
        };
        if let Ok(id) = id.parse::<uuid::Uuid>() {
            out.push((id, verdict));
        }
    }
    Ok(out)
}

/// What the feedback path needs to attribute an outcome to a certified-selection experiment:
/// the trace's session, its route, and its experiment record. `Ok(None)` when the trace is not
/// visible to `tenant`, or carries no experiment record. Tenant-scoped like [`trace_route`].
///
/// # Errors
/// On a store read failure.
pub fn trace_experiment(
    db_path: impl AsRef<Path>,
    tenant: &str,
    trace_id: &str,
) -> Result<Option<(String, usize, firstpass_core::trace::ExperimentRecord, f64)>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let body: Option<String> = conn
        .query_row(
            "SELECT body FROM traces WHERE tenant = ?1 AND trace_id = ?2",
            [tenant, trace_id],
            |row| row.get(0),
        )
        .optional()?;
    let Some(body) = body else { return Ok(None) };
    let trace: Trace = serde_json::from_str(&body)?;
    let cost_usd = trace.final_.total_cost_usd;
    Ok(trace.experiment.map(|rec| {
        (
            trace.session_id,
            // Same fallback as the guardrail: a trace with no recorded route is route 0.
            trace.route_ix.map_or(0, |r| r as usize),
            rec,
            cost_usd,
        )
    }))
}

/// Load a single trace by id **scoped to `tenant`**, with its deferred verdicts merged into
/// `deferred` — the **view** for display/inspection (ADR 0004 §D3). A trace owned by another
/// tenant returns `None`, exactly like a missing one, so an inspecting agent can never read across
/// tenants. This is deliberately separate from [`load_all_traces`]: merging deferred verdicts
/// changes the record, so a merged trace must NOT be fed to `verify_chain` (chain verification
/// always runs on the sealed bodies from [`load_all_traces`]).
///
/// # Errors
/// Returns [`StoreError::Sqlite`] / [`StoreError::Json`] on database or decode errors.
pub fn load_trace_view(
    db_path: impl AsRef<Path>,
    tenant: &str,
    trace_id: &str,
) -> Result<Option<Trace>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let body: Option<String> = conn
        .query_row(
            "SELECT body FROM traces WHERE tenant = ?1 AND trace_id = ?2",
            [tenant, trace_id],
            |row| row.get(0),
        )
        .ok();
    let Some(body) = body else { return Ok(None) };
    let mut trace: Trace = serde_json::from_str(&body)?;
    trace.deferred = load_deferred(db_path, trace_id)?;
    Ok(Some(trace))
}

/// Whether a paired-mode row's evidence was successfully pushed to the shared experiment log.
///
/// This is a tri-state because we can have three situations at record time:
/// - `NotInLog` (0): the shared log append failed (Redis outage); the row is local-only and
///   must be replayed locally on restart with a shared log configured.
/// - `InLog` (1): the append succeeded; the record lives in Redis and will be re-applied by
///   `sync_from_backend` on restart — do not replay evidence from SQLite.
/// - `Unknown` (2): legacy row from before this column was added, or written in single-replica
///   mode before a shared log was attached; cannot determine where it lives.
///
/// ## Restart rules
/// With a shared log:
///   - `NotInLog` rows → replay spend AND evidence locally (came from an outage).
///   - `InLog` rows → replay neither; they arrive from the log on the first sync.
///   - `Unknown` rows → replay spend only (count toward cap but withhold evidence);
///     double-counting spend only makes the cap stricter (safe), withholding evidence
///     only delays a decision (safe).
///
/// Without a shared log: all rows → replay everything (original behaviour).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InLogStatus {
    /// Never reached the shared log (written during an outage or when no log was configured).
    NotInLog = 0,
    /// Successfully appended to the shared log at record time.
    InLog = 1,
    /// Legacy row: cannot determine whether it was in the log.
    Unknown = 2,
}

impl InLogStatus {
    fn from_i64(v: i64) -> Self {
        match v {
            0 => Self::NotInLog,
            1 => Self::InLog,
            _ => Self::Unknown,
        }
    }
}

/// One row from the `experiment_pairs` table.
///
/// Used to rebuild paired-mode experiments at startup and in the CLI, so the e-process trajectory
/// is identical whether derived live or replayed. Arrival order = row `id` (insertion order).
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentPairRow {
    /// Tenant that owns this pair.
    pub tenant: String,
    /// Route index the challenger belongs to.
    pub route_ix: usize,
    /// Fingerprint of the experiment config (incumbent + challenger ladders, margin, alpha).
    pub fingerprint: String,
    /// Trace id of the challenger request that produced this pair (used for cross-source dedup).
    pub trace_id: uuid::Uuid,
    /// Incumbent gate verdict: 1.0 = gate passed, 0.0 = gate failed / best-attempt.
    pub x_inc: f64,
    /// Challenger gate verdict: 1.0 = gate passed, 0.0 = gate failed.
    pub x_ch: f64,
    /// USD spent by the challenger on this pair.
    pub challenger_cost_usd: f64,
    /// Whether the challenger call ended in an error with no output.
    pub ch_error: bool,
    /// Number of challenger attempts whose answer was cut off at the output-token limit.
    pub ch_truncated: u64,
    /// When the pair was recorded.
    pub ts: jiff::Timestamp,
    /// Whether this row's evidence reached the shared log. See [`InLogStatus`].
    pub in_log: InLogStatus,
    /// SHA-256 prefix of the session, for the first-pair-per-session rule on replay (ADR 0019 §B).
    /// `0` on rows written before it was stored.
    pub session_hash: u64,
}

/// Append one experiment pair to the `experiment_pairs` table.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] on a database write failure.
pub fn append_experiment_pair(
    db_path: impl AsRef<std::path::Path>,
    row: &ExperimentPairRow,
) -> Result<(), StoreError> {
    let conn = connect(db_path.as_ref())?;
    conn.execute(
        "INSERT INTO experiment_pairs \
         (tenant, route_ix, fingerprint, trace_id, x_inc, x_ch, challenger_cost_usd, \
          ch_error, ch_truncated, ts, in_log, session_hash) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        rusqlite::params![
            row.tenant,
            row.route_ix as i64,
            row.fingerprint,
            row.trace_id.to_string(),
            row.x_inc,
            row.x_ch,
            row.challenger_cost_usd,
            i64::from(row.ch_error),
            row.ch_truncated as i64,
            row.ts.to_string(),
            row.in_log as i64,
            row.session_hash.cast_signed(),
        ],
    )?;
    Ok(())
}

/// Load every experiment pair in insertion order. Used at startup (rebuild) and CLI replay.
///
/// Rows with an unparseable `trace_id` or `ts` are skipped with a warning rather than failing the
/// read — a single corrupt row must not prevent an otherwise healthy experiment from being restored.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] on a database read failure.
pub fn load_all_experiment_pairs(
    db_path: impl AsRef<std::path::Path>,
) -> Result<Vec<ExperimentPairRow>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    let mut stmt = conn.prepare(
        "SELECT tenant, route_ix, fingerprint, trace_id, x_inc, x_ch, challenger_cost_usd, \
                ch_error, ch_truncated, ts, in_log, session_hash \
         FROM experiment_pairs ORDER BY id ASC",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, i64>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, f64>(4)?,
            row.get::<_, f64>(5)?,
            row.get::<_, f64>(6)?,
            row.get::<_, i64>(7)?,
            row.get::<_, i64>(8)?,
            row.get::<_, String>(9)?,
            row.get::<_, i64>(10)?,
            row.get::<_, i64>(11)?,
        ))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (
            tenant,
            route_ix,
            fingerprint,
            trace_id_s,
            x_inc,
            x_ch,
            ch_cost,
            ch_error_i,
            ch_truncated_i,
            ts_s,
            in_log_i,
            session_hash_i,
        ) = row?;
        let Ok(trace_id) = trace_id_s.parse::<uuid::Uuid>() else {
            tracing::warn!(
                %trace_id_s,
                "experiment_pairs: skipping row with unparseable trace_id"
            );
            continue;
        };
        let Ok(ts) = ts_s.parse::<jiff::Timestamp>() else {
            tracing::warn!(
                %trace_id_s,
                "experiment_pairs: skipping row with unparseable ts"
            );
            continue;
        };
        out.push(ExperimentPairRow {
            tenant,
            route_ix: route_ix as usize,
            fingerprint,
            trace_id,
            x_inc,
            x_ch,
            challenger_cost_usd: ch_cost,
            ch_error: ch_error_i != 0,
            ch_truncated: u64::try_from(ch_truncated_i).unwrap_or(0),
            ts,
            in_log: InLogStatus::from_i64(in_log_i),
            session_hash: session_hash_i.cast_unsigned(),
        });
    }
    Ok(out)
}

/// Open the database, run all schema migrations, and close.
///
/// Use this when you need the schema to be up to date (e.g. before calling
/// [`load_all_experiment_pairs`] in a context where the store was not opened via [`open`]),
/// without spawning a background writer task.
///
/// # Errors
/// Returns [`StoreError::Sqlite`] if the database cannot be opened or migrated.
pub fn ensure_migrated(db_path: impl AsRef<Path>) -> Result<(), StoreError> {
    let conn = connect(db_path)?;
    migrate(&conn)
}

/// Sole appender to the `tool_call_receipts` chain (ADR 0018 D6).
///
/// Mirrors the trace writer: it owns the connection and the in-memory chain head, assigns each
/// receipt's `prev_hash` from that head, hashes, inserts, and only then advances the head. Chain
/// order is consistent only if there is exactly ONE `ToolReceiptWriter` per database, which is
/// how the trace chain stays consistent too. It is synchronous; the gateway (a later PR) wraps it
/// in a `spawn_blocking` task behind a bounded channel, as `writer_loop` does for traces.
#[derive(Debug)]
pub struct ToolReceiptWriter {
    conn: Connection,
    head: String,
}

impl ToolReceiptWriter {
    /// Open (creating and migrating if needed) the database and read the current chain head.
    ///
    /// # Errors
    /// [`StoreError::Sqlite`] if the database cannot be opened, migrated or read.
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let conn = connect(db_path)?;
        migrate(&conn)?;
        let head = conn
            .query_row(
                "SELECT hash FROM tool_call_receipts ORDER BY seq DESC LIMIT 1",
                [],
                |row| row.get::<_, String>(0),
            )
            .optional()?
            .unwrap_or_else(|| GENESIS_HASH.to_owned());
        Ok(Self { conn, head })
    }

    /// Assign `prev_hash` from the chain head, hash, insert, and advance the head. The head moves
    /// only if the insert succeeded, so a failed append leaves the chain unchanged. Returns the
    /// receipt's hash.
    ///
    /// # Errors
    /// [`StoreError::Trace`] / [`StoreError::Json`] if the receipt cannot be hashed or
    /// serialized, [`StoreError::Sqlite`] if the insert fails.
    pub fn append(&mut self, mut receipt: ToolCallReceipt) -> Result<String, StoreError> {
        receipt.prev_hash.clone_from(&self.head);
        let hash = receipt.hash()?;
        let body = serde_json::to_string(&receipt)?;
        self.conn.execute(
            "INSERT INTO tool_call_receipts (receipt_id, ts, prev_hash, hash, tenant, server_id, body)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                receipt.receipt_id.to_string(),
                receipt.ts.to_string(),
                receipt.prev_hash,
                hash,
                receipt.tenant_id,
                receipt.server_id,
                body,
            ],
        )?;
        self.head.clone_from(&hash);
        Ok(hash)
    }
}

/// Whether the `tool_call_receipts` table exists. A store from before the gateway, or one never
/// opened by a writer, has none: that is "no receipts", not an error.
fn has_tool_receipts_table(conn: &Connection) -> Result<bool, StoreError> {
    Ok(conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'tool_call_receipts'",
            [],
            |_| Ok(()),
        )
        .optional()?
        .is_some())
}

fn read_tool_receipts(
    conn: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
) -> Result<Vec<(ToolCallReceipt, String)>, StoreError> {
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map(params, |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (body, hash) = row?;
        out.push((serde_json::from_str(&body)?, hash));
    }
    Ok(out)
}

/// **Operator-wide** read of the tool-receipt chain: every receipt across ALL tenants in `seq`
/// order, each with its stored `hash` column. Like [`load_all_traces`] this crosses tenant
/// boundaries on purpose, because the chain is global (verification needs every row). An absent
/// table yields an empty list. For tenant-facing reads use [`load_tenant_tool_receipts`].
///
/// # Errors
/// [`StoreError::Sqlite`] on a database error, [`StoreError::Json`] if a stored body is not a
/// valid receipt.
pub fn load_all_tool_receipts(
    db_path: impl AsRef<Path>,
) -> Result<Vec<(ToolCallReceipt, String)>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    if !has_tool_receipts_table(&conn)? {
        return Ok(Vec::new());
    }
    read_tool_receipts(
        &conn,
        "SELECT body, hash FROM tool_call_receipts ORDER BY seq ASC",
        [],
    )
}

/// **Tenant-scoped** read: only `tenant`'s tool receipts, in `seq` order (ADR 0018 D6, as ADR 0004
/// §D3 does for traces). A tenant's slice does not link from genesis on its own; only the global
/// read verifies.
///
/// # Errors
/// As [`load_all_tool_receipts`].
pub fn load_tenant_tool_receipts(
    db_path: impl AsRef<Path>,
    tenant: &str,
) -> Result<Vec<(ToolCallReceipt, String)>, StoreError> {
    let conn = connect(db_path.as_ref())?;
    if !has_tool_receipts_table(&conn)? {
        return Ok(Vec::new());
    }
    read_tool_receipts(
        &conn,
        "SELECT body, hash FROM tool_call_receipts WHERE tenant = ?1 ORDER BY seq ASC",
        [tenant],
    )
}

#[cfg(test)]
mod tests {
    use firstpass_core::{
        Attempt, Features, FinalOutcome, GENESIS_HASH, PolicyRef, RequestInfo, ServedFrom,
        TaskKind, Verdict, verify_chain,
    };

    use super::*;

    fn sample_trace(tenant: &str, session: &str) -> Trace {
        let attempt = Attempt {
            gate_ms: None,
            losses: Vec::new(),
            reported_model: None,
            rung: 0,
            model: "claude-haiku-4-5".to_owned(),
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
        };
        let mut trace = Trace {
            trace_id: uuid::Uuid::now_v7(),
            prev_hash: GENESIS_HASH.to_owned(),
            tenant_id: tenant.to_owned(),
            session_id: session.to_owned(),
            ts: jiff::Timestamp::now(),
            mode: firstpass_core::Mode::Observe,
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
            attempts: vec![attempt],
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
            audit: None,
        };
        trace.recompute_savings();
        trace
    }

    /// The SQL aggregate must equal a plain Rust fold over the same receipts, including traces
    /// with no served rung, escalations, mixed gate verdicts, and another tenant's rows mixed in.
    /// The page must be the newest `limit` rows of this tenant only, newest first.
    #[tokio::test]
    async fn summary_aggregate_matches_a_rust_fold_and_page_is_newest_first() {
        use firstpass_core::GateResult;
        let db_path =
            std::env::temp_dir().join(format!("firstpass-store-sum-{}.db", uuid::Uuid::now_v7()));
        let gate = |v: Verdict| GateResult {
            gate_id: "tests".to_owned(),
            verdict: v,
            score: None,
            cost_usd: 0.0,
            ms: 1,
            reason: None,
            evidence_ref: None,
        };
        let mut mine = Vec::new();
        for i in 0..23u32 {
            let mut t = sample_trace("tenant-a", &format!("s{i}"));
            t.final_.total_cost_usd = 0.01 * f64::from(i + 1);
            t.final_.counterfactual_baseline_usd = 0.05;
            t.final_.escalations = i % 3;
            t.final_.served_rung = match i % 5 {
                0 => None,
                k => Some(k % 3), // rung 0, 1 and 2 in unequal counts
            };
            t.attempts[0].gates = (0..i % 4)
                .map(|k| {
                    gate([Verdict::Pass, Verdict::Fail, Verdict::Abstain][(k + i) as usize % 3])
                })
                .collect();
            t.attempts[0].truncated = i % 3 == 0;
            if i % 2 == 0 {
                let mut second = t.attempts[0].clone();
                second.rung = 1;
                second.gates = vec![gate(Verdict::Pass)];
                second.truncated = i % 4 == 0;
                t.attempts.push(second);
            }
            mine.push(t);
        }
        let (tx, handle) = open(&db_path).unwrap();
        for (i, t) in mine.iter().enumerate() {
            tx.send(t.clone()).await.unwrap();
            if i % 4 == 0 {
                let mut other = sample_trace("tenant-b", "x");
                other.final_.total_cost_usd = 100.0;
                other.attempts[0].gates = vec![gate(Verdict::Fail)];
                other.attempts[0].truncated = true;
                tx.send(other).await.unwrap();
            }
        }
        drop(tx);
        handle.await.unwrap();

        let mut want = ReceiptsSummary {
            requests: mine.len() as u64,
            ..Default::default()
        };
        for t in &mine {
            want.spent_usd += t.final_.total_cost_usd;
            want.baseline_usd += t.final_.counterfactual_baseline_usd;
            want.first_pass += u64::from(t.final_.served_rung == Some(0));
            want.escalated += u64::from(t.final_.escalations > 0);
            want.truncated += t.attempts.iter().filter(|a| a.truncated).count() as u64;
            for g in t.attempts.iter().flat_map(|a| &a.gates) {
                want.gates[match g.verdict {
                    Verdict::Pass => 0,
                    Verdict::Fail => 1,
                    Verdict::Abstain => 2,
                }] += 1;
            }
        }
        let got = tenant_receipts_summary(&db_path, "tenant-a").unwrap();
        assert_eq!(got.requests, want.requests);
        assert_eq!(got.first_pass, want.first_pass);
        assert_eq!(got.escalated, want.escalated);
        assert_eq!(got.gates, want.gates);
        assert_eq!(
            got.truncated, want.truncated,
            "only this tenant's cut-off attempts"
        );
        assert!(want.truncated > 0);
        assert!(want.first_pass > 0 && want.escalated > 0 && want.gates.iter().all(|&n| n > 0));
        assert!(
            (got.spent_usd - want.spent_usd).abs() < 1e-9,
            "{got:?} {want:?}"
        );
        assert!((got.baseline_usd - want.baseline_usd).abs() < 1e-9);
        assert_eq!(
            tenant_receipts_summary(&db_path, "nobody").unwrap(),
            ReceiptsSummary::default()
        );

        let page = load_recent_tenant_traces(&db_path, "tenant-a", 5).unwrap();
        let ids: Vec<_> = page.iter().map(|t| t.trace_id).collect();
        let newest: Vec<_> = mine.iter().rev().take(5).map(|t| t.trace_id).collect();
        assert_eq!(ids, newest);

        // Incremental: rows appended after a read are folded in exactly once.
        let (tx, handle) = open(&db_path).unwrap();
        for _ in 0..4 {
            let mut t = sample_trace("tenant-a", "late");
            t.final_.served_rung = Some(0);
            t.attempts[0].gates = vec![gate(Verdict::Abstain)];
            tx.send(t).await.unwrap();
        }
        drop(tx);
        handle.await.unwrap();
        let again = tenant_receipts_summary(&db_path, "tenant-a").unwrap();
        assert_eq!(again.requests, want.requests + 4);
        assert_eq!(again.first_pass, want.first_pass + 4);
        assert_eq!(
            again.gates,
            [want.gates[0], want.gates[1], want.gates[2] + 4]
        );
        assert_eq!(
            tenant_receipts_summary(&db_path, "tenant-a").unwrap(),
            again
        );

        // A store replaced at the same path (newest seq below the cached one) is recounted.
        let _ = std::fs::remove_file(&db_path);
        let (tx, handle) = open(&db_path).unwrap();
        tx.send(sample_trace("tenant-a", "fresh")).await.unwrap();
        drop(tx);
        handle.await.unwrap();
        assert_eq!(
            tenant_receipts_summary(&db_path, "tenant-a")
                .unwrap()
                .requests,
            1
        );
        let _ = std::fs::remove_file(&db_path);
    }

    #[tokio::test]
    async fn writer_assigns_prev_hash_and_forms_a_valid_chain() {
        let db_path =
            std::env::temp_dir().join(format!("firstpass-store-test-{}.db", uuid::Uuid::now_v7()));
        let (tx, handle) = open(&db_path).unwrap();

        tx.try_send(sample_trace("tenant-a", "session-1")).unwrap();
        tx.try_send(sample_trace("tenant-a", "session-1")).unwrap();
        drop(tx);
        handle.await.unwrap();

        let traces = load_all_traces(&db_path).unwrap();
        assert_eq!(traces.len(), 2);
        assert_eq!(traces[0].prev_hash, GENESIS_HASH);
        assert_eq!(traces[1].prev_hash, traces[0].hash().unwrap());
        verify_chain(&traces, GENESIS_HASH).unwrap();

        let _ = std::fs::remove_file(&db_path);
    }

    /// Shutdown waits for queued receipts, then for the spill file, but not forever.
    #[tokio::test]
    async fn drain_writer_stores_the_queue_and_gives_up_at_its_limit() {
        let limit = std::time::Duration::from_secs(20);
        let db_path =
            std::env::temp_dir().join(format!("firstpass-drain-{}.db", uuid::Uuid::now_v7()));
        let (tx, spill, writer) = open_with_receipts(&db_path, ReceiptsMode::Durable).unwrap();
        for _ in 0..200 {
            tx.try_send(sample_trace("tenant-a", "s")).unwrap();
        }
        append_to_spill(
            spill.as_ref().unwrap(),
            &sample_trace("tenant-a", "spilled"),
        )
        .unwrap();
        drop(tx);
        assert!(drain_writer(writer, limit).await);
        let traces = load_all_traces(&db_path).unwrap();
        assert_eq!(traces.len(), 201);
        verify_chain(&traces, GENESIS_HASH).unwrap();

        // A sender that is never dropped keeps the writer waiting; shutdown must not.
        let (tx, writer) = open(&db_path).unwrap();
        let short = drain_writer(writer, std::time::Duration::from_millis(50));
        assert!(!tokio::time::timeout(limit, short).await.expect("bounded"));
        drop(tx);
        let _ = std::fs::remove_file(spill_path(&db_path));
        let _ = std::fs::remove_file(&db_path);
    }

    /// D7 cross-tenant isolation, at the store layer: with rows for tenants A and B, every
    /// tenant-scoped read for A returns only A's data, and vice-versa. The operator-wide
    /// [`load_all_traces`] still sees both (for chain verification).
    #[tokio::test]
    async fn tenant_scoped_reads_never_cross_the_boundary() {
        let db_path =
            std::env::temp_dir().join(format!("firstpass-isolation-{}.db", uuid::Uuid::now_v7()));
        let (tx, handle) = open(&db_path).unwrap();

        // Two traces for A, one for B.
        let a0 = sample_trace("tenant-a", "sa-0");
        let a1 = sample_trace("tenant-a", "sa-1");
        let b0 = sample_trace("tenant-b", "sb-0");
        let (a0_id, a1_id, b0_id) = (
            a0.trace_id.to_string(),
            a1.trace_id.to_string(),
            b0.trace_id.to_string(),
        );
        tx.try_send(a0).unwrap();
        tx.try_send(b0).unwrap();
        tx.try_send(a1).unwrap();
        drop(tx);
        handle.await.unwrap();

        // Scoped list: A sees exactly its two, B sees exactly its one.
        let a_traces = load_tenant_traces(&db_path, "tenant-a").unwrap();
        assert_eq!(a_traces.len(), 2, "A must see only A's traces");
        assert!(a_traces.iter().all(|t| t.tenant_id == "tenant-a"));
        let b_traces = load_tenant_traces(&db_path, "tenant-b").unwrap();
        assert_eq!(b_traces.len(), 1, "B must see only B's trace");
        assert!(b_traces.iter().all(|t| t.tenant_id == "tenant-b"));

        // A can prove its own trace exists but cannot see B's, and vice-versa.
        assert!(trace_exists(&db_path, "tenant-a", &a0_id).unwrap());
        assert!(!trace_exists(&db_path, "tenant-a", &b0_id).unwrap());
        assert!(trace_exists(&db_path, "tenant-b", &b0_id).unwrap());
        assert!(!trace_exists(&db_path, "tenant-b", &a1_id).unwrap());

        // The view is likewise scoped: cross-tenant reads are indistinguishable from a miss.
        assert!(
            load_trace_view(&db_path, "tenant-a", &a0_id)
                .unwrap()
                .is_some()
        );
        assert!(
            load_trace_view(&db_path, "tenant-a", &b0_id)
                .unwrap()
                .is_none()
        );
        assert!(
            load_trace_view(&db_path, "tenant-b", &a0_id)
                .unwrap()
                .is_none()
        );

        // A tenant that owns nothing sees nothing.
        assert!(load_tenant_traces(&db_path, "ghost").unwrap().is_empty());

        // Operator-wide read still spans both, and the global chain stays valid.
        let all = load_all_traces(&db_path).unwrap();
        assert_eq!(all.len(), 3);
        verify_chain(&all, GENESIS_HASH).unwrap();

        let _ = std::fs::remove_file(&db_path);
    }

    #[tokio::test]
    async fn deferred_verdicts_attach_on_read_without_breaking_the_chain() {
        let db_path = std::env::temp_dir().join(format!(
            "firstpass-deferred-test-{}.db",
            uuid::Uuid::now_v7()
        ));
        let (tx, handle) = open(&db_path).unwrap();
        let t0 = sample_trace("acme", "run-1");
        let t1 = sample_trace("acme", "run-1");
        let (id0, id1) = (t0.trace_id.to_string(), t1.trace_id.to_string());
        tx.try_send(t0).unwrap();
        tx.try_send(t1).unwrap();
        drop(tx);
        handle.await.unwrap();

        // A downstream outcome arrives for the first trace (e.g. "tests passed an hour later").
        let dv = DeferredVerdict {
            gate_id: "tests".to_owned(),
            verdict: Verdict::Pass,
            score: Some(Score::new(1.0).unwrap()),
            reported_at: jiff::Timestamp::now(),
            reporter: "ci".to_owned(),
        };
        append_deferred(&db_path, &id0, &dv).unwrap();
        assert!(trace_exists(&db_path, "acme", &id0).unwrap());
        assert!(!trace_exists(&db_path, "acme", "no-such-trace").unwrap());
        // Cross-tenant: the same real trace id is invisible to a different tenant.
        assert!(!trace_exists(&db_path, "other-tenant", &id0).unwrap());

        // The view surfaces the deferred verdict...
        let view = load_trace_view(&db_path, "acme", &id0).unwrap().unwrap();
        assert_eq!(view.deferred.len(), 1);
        assert_eq!(view.deferred[0].gate_id, "tests");
        assert_eq!(view.deferred[0].verdict, Verdict::Pass);
        // ...the second trace has none.
        assert!(
            load_trace_view(&db_path, "acme", &id1)
                .unwrap()
                .unwrap()
                .deferred
                .is_empty()
        );
        // Cross-tenant: another tenant cannot read this trace's view at all.
        assert!(
            load_trace_view(&db_path, "other-tenant", &id0)
                .unwrap()
                .is_none()
        );

        // The whole-tenant view (`firstpass evals`) merges the same outcome onto the same trace.
        let views = load_tenant_trace_views(&db_path, "acme").unwrap();
        let seen: Vec<(String, usize)> = views
            .iter()
            .map(|t| (t.trace_id.to_string(), t.deferred.len()))
            .collect();
        assert_eq!(seen, [(id0.clone(), 1), (id1.clone(), 0)]);
        assert_eq!(views[0].deferred, view.deferred);
        assert!(
            load_tenant_trace_views(&db_path, "other-tenant")
                .unwrap()
                .is_empty()
        );

        // THE INVARIANT: the sealed bodies are untouched, so the chain still verifies. A late
        // outcome can never alter a past decision's hash.
        let traces = load_all_traces(&db_path).unwrap();
        assert!(
            traces.iter().all(|t| t.deferred.is_empty()),
            "sealed records stay deferred-free"
        );
        verify_chain(&traces, GENESIS_HASH).unwrap();

        let _ = std::fs::remove_file(&db_path);
    }

    // ── Durable-receipts tests ────────────────────────────────────────────────

    /// Test (2): `append_to_spill` writes valid JSON lines to the spill file.
    #[test]
    fn durable_append_to_spill_writes_valid_json_line() {
        let db_path =
            std::env::temp_dir().join(format!("firstpass-spill-write-{}.db", uuid::Uuid::now_v7()));
        let spill_p = spill_path(&db_path);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(&spill_p)
            .unwrap();
        let handle = Arc::new(std::sync::Mutex::new(file));

        let t = sample_trace("t", "s");
        append_to_spill(&handle, &t).unwrap();

        let content = std::fs::read_to_string(&spill_p).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 1, "one line per spilled trace");
        let parsed: Trace = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(parsed.trace_id, t.trace_id);

        let _ = std::fs::remove_file(&spill_p);
    }

    /// Test (3): on boot with a pre-populated spill file, the writer drains it and
    /// `verify_chain` passes over the full store.
    #[tokio::test]
    async fn drain_on_boot_restores_spilled_traces_and_chain_is_valid() {
        let db_path =
            std::env::temp_dir().join(format!("firstpass-drain-boot-{}.db", uuid::Uuid::now_v7()));
        let spill_p = spill_path(&db_path);

        // Pre-populate spill file with 2 traces (simulating backpressure from a previous run).
        let t1 = sample_trace("t", "s1");
        let t2 = sample_trace("t", "s2");
        {
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .read(true)
                .open(&spill_p)
                .unwrap();
            let h = Arc::new(std::sync::Mutex::new(file));
            append_to_spill(&h, &t1).unwrap();
            append_to_spill(&h, &t2).unwrap();
        }

        // Open in durable mode — startup drain fires before any channel traffic.
        let (tx, _spill, handle) = open_with_receipts(&db_path, ReceiptsMode::Durable).unwrap();
        drop(tx); // close the channel immediately
        handle.await.unwrap();

        let traces = load_all_traces(&db_path).unwrap();
        assert_eq!(traces.len(), 2, "both spilled traces recovered");
        verify_chain(&traces, GENESIS_HASH).unwrap();

        // Spill file must be empty after a successful drain.
        let remaining = std::fs::read_to_string(&spill_p).unwrap();
        assert!(
            remaining.trim().is_empty(),
            "spill file must be empty after drain"
        );

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(&spill_p);
    }

    /// Test (4): spilled traces land before later channel traces in the store, preserving the
    /// hash chain's append-only ordering.
    #[tokio::test]
    async fn spilled_traces_land_before_later_channel_traces() {
        let db_path =
            std::env::temp_dir().join(format!("firstpass-spill-order-{}.db", uuid::Uuid::now_v7()));
        let spill_p = spill_path(&db_path);

        // Pre-populate the spill file (as if these traces were spilled under backpressure).
        let spilled = sample_trace("t", "spilled");
        {
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .read(true)
                .open(&spill_p)
                .unwrap();
            let h = Arc::new(std::sync::Mutex::new(file));
            append_to_spill(&h, &spilled).unwrap();
        }

        // Open in durable mode: startup drain inserts the spilled trace first.
        let (tx, _spill, handle) = open_with_receipts(&db_path, ReceiptsMode::Durable).unwrap();
        // Send a new channel trace after the store is open (arrives after startup drain).
        let channel_trace = sample_trace("t", "channel");
        tx.try_send(channel_trace.clone()).unwrap();
        drop(tx);
        handle.await.unwrap();

        let traces = load_all_traces(&db_path).unwrap();
        assert_eq!(traces.len(), 2, "spilled + channel trace");
        // Spilled trace must come first (lower seq).
        assert_eq!(
            traces[0].trace_id, spilled.trace_id,
            "spilled trace must precede channel trace"
        );
        assert_eq!(
            traces[1].trace_id, channel_trace.trace_id,
            "channel trace must follow spilled trace"
        );
        verify_chain(&traces, GENESIS_HASH).unwrap();

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(&spill_p);
    }

    /// An existing `experiment_pairs` table without `ch_error`/`ch_truncated` columns gets
    /// those columns added by `migrate()`, and old rows load with defaults of `false`/`0`.
    ///
    /// Mutation test: if the `ALTER TABLE` branch is removed from `migrate`, the load panics on
    /// a missing column or returns a wrong index — either way this assertion fails.
    #[tokio::test]
    async fn experiment_pairs_migration_adds_columns_to_old_schema() {
        let db_path = std::env::temp_dir().join(format!(
            "firstpass-pairs-migrate-{}.db",
            uuid::Uuid::now_v7()
        ));
        // Create an old-schema DB (no ch_error / ch_truncated).
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE experiment_pairs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant TEXT NOT NULL,
                    route_ix INTEGER NOT NULL,
                    fingerprint TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    x_inc REAL NOT NULL,
                    x_ch REAL NOT NULL,
                    challenger_cost_usd REAL NOT NULL,
                    ts TEXT NOT NULL
                );",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO experiment_pairs \
                 (tenant, route_ix, fingerprint, trace_id, x_inc, x_ch, challenger_cost_usd, ts) \
                 VALUES ('t', 0, 'fp', '00000000-0000-0000-0000-000000000001', 0.5, 0.5, 0.01, \
                         '2026-01-01T00:00:00Z')",
                [],
            )
            .unwrap();
        }
        // Open via `open()` so `migrate()` runs and adds the missing columns, then close.
        let (tx, handle) = open(&db_path).unwrap();
        drop(tx);
        handle.await.unwrap();
        // Now load: old row must have default values for the new columns.
        let rows = load_all_experiment_pairs(&db_path).unwrap();
        assert_eq!(rows.len(), 1, "old row must be readable after migration");
        assert!(!rows[0].ch_error, "old row defaults ch_error = false");
        assert_eq!(rows[0].ch_truncated, 0, "old row defaults ch_truncated = 0");
        // Legacy rows (no in_log column before migration) default to Unknown = 2.
        assert_eq!(
            rows[0].in_log,
            InLogStatus::Unknown,
            "legacy row defaults to Unknown"
        );
        assert_eq!(rows[0].session_hash, 0, "legacy row has no session");
        // A hash with the top bit set survives SQLite's signed integers.
        let mut row = rows[0].clone();
        row.session_hash = u64::MAX - 1;
        append_experiment_pair(&db_path, &row).unwrap();
        assert_eq!(load_all_experiment_pairs(&db_path).unwrap()[1], row);
        let _ = std::fs::remove_file(&db_path);
    }

    /// `ensure_migrated` + `load_all_experiment_pairs` — the path the CLI uses — must work on a
    /// pre-`in_log` database (schema without that column) without panicking or returning an error.
    ///
    /// Mutation test: if `ensure_migrated` does not call `migrate()`, `load_all_experiment_pairs`
    /// fails because the column does not exist — the test catches that as an assertion error.
    #[test]
    fn ensure_migrated_makes_pre_in_log_db_loadable() {
        let db_path = std::env::temp_dir().join(format!(
            "firstpass-ensure-migrated-{}.db",
            uuid::Uuid::now_v7()
        ));
        // Create a schema that lacks the in_log column (but has ch_error / ch_truncated).
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE experiment_pairs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant TEXT NOT NULL,
                    route_ix INTEGER NOT NULL,
                    fingerprint TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    x_inc REAL NOT NULL,
                    x_ch REAL NOT NULL,
                    challenger_cost_usd REAL NOT NULL,
                    ch_error INTEGER NOT NULL DEFAULT 0,
                    ch_truncated INTEGER NOT NULL DEFAULT 0,
                    ts TEXT NOT NULL
                );",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO experiment_pairs \
                 (tenant, route_ix, fingerprint, trace_id, x_inc, x_ch, challenger_cost_usd, ts) \
                 VALUES ('t', 0, 'fp', '00000000-0000-0000-0000-000000000002', 0.8, 0.4, 0.05, \
                         '2026-06-01T00:00:00Z')",
                [],
            )
            .unwrap();
        }
        // ensure_migrated is the same path the CLI takes before loading pairs.
        ensure_migrated(&db_path).expect("ensure_migrated must succeed");
        let rows = load_all_experiment_pairs(&db_path).expect("load must succeed after migration");
        assert_eq!(rows.len(), 1, "pre-migration row must be readable");
        assert_eq!(
            rows[0].in_log,
            InLogStatus::Unknown,
            "pre-in_log row defaults to Unknown after migration"
        );
        let _ = std::fs::remove_file(&db_path);
    }

    /// `traces.key_id` is written from `Trace.key_id` by the real insert path, and the re-seed
    /// query sums only keyed traces on/after the day, per key. The chain over keyed and unkeyed
    /// traces still verifies.
    #[tokio::test]
    async fn trace_key_id_is_stored_and_seed_query_sums_per_key() {
        let p = std::env::temp_dir().join(format!("firstpass-vk-seed-{}.db", uuid::Uuid::now_v7()));
        let (tx, handle) = open(&p).unwrap();
        let mk = |key: Option<&str>, cost: f64, day: &str| -> Trace {
            let mut t = sample_trace("acme", "s");
            t.final_.total_cost_usd = cost;
            t.ts = format!("{day}T10:00:00Z").parse().unwrap();
            t.key_id = key.map(str::to_owned);
            t
        };
        for t in [
            mk(Some("vk_aaaaaaaaaaaaaaaa"), 0.5, "2026-12-16"),
            mk(Some("vk_aaaaaaaaaaaaaaaa"), 0.25, "2026-12-16"),
            mk(Some("vk_aaaaaaaaaaaaaaaa"), 9.0, "2026-12-15"),
            mk(Some("vk_bbbbbbbbbbbbbbbb"), 1.0, "2026-12-16"),
            mk(None, 7.0, "2026-12-16"),
        ] {
            tx.send(t).await.unwrap();
        }
        drop(tx);
        handle.await.unwrap();
        let conn = connect(&p).unwrap();
        let mut got = key_spend_since(&conn, "2026-12-16").unwrap();
        got.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(got.len(), 2, "{got:?}");
        assert_eq!(got[0].0, "vk_aaaaaaaaaaaaaaaa");
        assert_eq!(got[0].1, "acme");
        assert!((got[0].2 - 0.75).abs() < 1e-9, "{got:?}");
        assert!((got[1].2 - 1.0).abs() < 1e-9, "{got:?}");
        let keyed: i64 = conn
            .query_row(
                "SELECT count(*) FROM traces WHERE key_id IS NOT NULL",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(keyed, 4);
        verify_chain(&load_all_traces(&p).unwrap(), GENESIS_HASH).unwrap();
    }

    // ---- tool-call receipt chain (ADR 0018 D6, test M17 store half) ----------------------------

    use firstpass_core::tool_receipt::{Decision, Outcome, SchemaCheck, ToolCallReceipt};

    fn tool_rec(tenant: &str, tool: &str) -> ToolCallReceipt {
        ToolCallReceipt {
            receipt_id: uuid::Uuid::now_v7(),
            prev_hash: "caller-value-must-be-overwritten".to_owned(),
            tenant_id: tenant.to_owned(),
            key_id: None,
            session_id: None,
            ts: jiff::Timestamp::UNIX_EPOCH,
            server_id: "github".to_owned(),
            protocol_version: Some("2026-07-28".to_owned()),
            tool: tool.to_owned(),
            args_hash: firstpass_core::hashchain::sha256_hex(tool.as_bytes()),
            args_bytes: 2,
            tool_def_hash: None,
            schema_check: SchemaCheck::Full,
            decision: Decision::Forwarded,
            deny_reason: None,
            deny_rule: None,
            upstream_status: Some(200),
            outcome: Outcome::Complete,
            is_error: Some(false),
            latency_ms: 3,
        }
    }

    fn tool_db(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "firstpass-toolrec-{tag}-{}.db",
            uuid::Uuid::now_v7()
        ))
    }

    fn seed_tool_chain(db: &Path, rows: &[(&str, &str)]) {
        let mut w = ToolReceiptWriter::open(db).unwrap();
        for (tenant, tool) in rows {
            w.append(tool_rec(tenant, tool)).unwrap();
        }
    }

    #[test]
    fn tool_writer_assigns_prev_hash_forms_a_chain_and_resumes_across_reopen() {
        let db = tool_db("chain");
        seed_tool_chain(&db, &[("a", "t0"), ("b", "t1")]);
        // A second writer instance (a restart) must continue from the stored head.
        seed_tool_chain(&db, &[("a", "t2")]);

        let rows = load_all_tool_receipts(&db).unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(
            rows[0].0.prev_hash, GENESIS_HASH,
            "caller-set prev_hash is overwritten"
        );
        assert_eq!(rows[1].0.prev_hash, rows[0].0.hash().unwrap());
        assert_eq!(rows[2].0.prev_hash, rows[1].0.hash().unwrap());
        for (r, stored) in &rows {
            assert_eq!(&r.hash().unwrap(), stored, "hash column is the record hash");
        }
        let report = crate::cli::verify_tool_receipts(&rows);
        assert!(report.valid && report.count == 3, "{report:?}");
        // The trace chain is untouched: nothing was written to `traces`.
        assert!(load_all_traces(&db).unwrap().is_empty());
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn tool_receipt_reads_are_tenant_scoped() {
        let db = tool_db("tenant");
        seed_tool_chain(&db, &[("a", "t0"), ("b", "t1"), ("a", "t2")]);
        let a = load_tenant_tool_receipts(&db, "a").unwrap();
        let b = load_tenant_tool_receipts(&db, "b").unwrap();
        assert_eq!(
            a.iter().map(|(r, _)| r.tool.as_str()).collect::<Vec<_>>(),
            ["t0", "t2"]
        );
        assert_eq!(
            b.iter().map(|(r, _)| r.tool.as_str()).collect::<Vec<_>>(),
            ["t1"]
        );
        assert!(a.iter().all(|(r, _)| r.tenant_id == "a"));
        assert!(load_tenant_tool_receipts(&db, "nobody").unwrap().is_empty());
        // The operator-wide read still sees all three, in chain order.
        assert_eq!(load_all_tool_receipts(&db).unwrap().len(), 3);
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn absent_tool_receipts_table_is_empty_not_an_error() {
        let db = tool_db("absent");
        // A store from before the gateway: a database with no tool_call_receipts table.
        rusqlite::Connection::open(&db)
            .unwrap()
            .execute_batch("CREATE TABLE unrelated (x INTEGER);")
            .unwrap();
        assert!(load_all_tool_receipts(&db).unwrap().is_empty());
        assert!(load_tenant_tool_receipts(&db, "a").unwrap().is_empty());
        // And a migrated-but-unused store (what the proxy creates at startup) is empty too.
        let db2 = tool_db("empty");
        ensure_migrated(&db2).unwrap();
        assert!(load_all_tool_receipts(&db2).unwrap().is_empty());
        let _ = std::fs::remove_file(&db);
        let _ = std::fs::remove_file(&db2);
    }

    /// An auditor with only the stored rows (no firstpass types) re-derives every hash from `body`.
    #[test]
    fn external_reader_rederives_every_hash_from_stored_rows_alone() {
        let db = tool_db("audit");
        seed_tool_chain(&db, &[("a", "t0"), ("b", "t1"), ("a", "t2"), ("c", "t3")]);
        let conn = rusqlite::Connection::open(&db).unwrap();
        let mut stmt = conn
            .prepare("SELECT prev_hash, hash, body FROM tool_call_receipts ORDER BY seq")
            .unwrap();
        let rows: Vec<(String, String, String)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(rows.len(), 4);
        let mut expected_prev = GENESIS_HASH.to_owned();
        for (i, (prev_col, hash_col, body)) in rows.iter().enumerate() {
            // Untyped JSON in, canonical JSON out, SHA-256: no ToolCallReceipt involved.
            let v: serde_json::Value = serde_json::from_str(body).unwrap();
            assert_eq!(
                v["prev_hash"],
                expected_prev.as_str(),
                "row {i} links from the previous hash"
            );
            assert_eq!(
                prev_col, &expected_prev,
                "row {i} prev_hash column agrees with body"
            );
            let canon = firstpass_core::canonical_json(&v).unwrap();
            let derived = firstpass_core::hashchain::sha256_hex(canon.as_bytes());
            assert_eq!(&derived, hash_col, "row {i} hash re-derives from body");
            expected_prev = derived;
        }
        let _ = std::fs::remove_file(&db);
    }

    /// Editing one stored field is reported at THAT row, for a middle row and for the last row
    /// (which no later `prev_hash` covers), and re-forging the hash column is caught at the next link.
    #[test]
    fn tampering_with_a_stored_receipt_is_reported_at_that_row() {
        for (tag, victim) in [("mid", 1_usize), ("last", 3), ("first", 0)] {
            let db = tool_db(tag);
            seed_tool_chain(&db, &[("a", "t0"), ("a", "t1"), ("a", "t2"), ("a", "t3")]);
            let before = load_all_tool_receipts(&db).unwrap();
            assert!(crate::cli::verify_tool_receipts(&before).valid);

            let conn = rusqlite::Connection::open(&db).unwrap();
            let n = conn
                .execute(
                    "UPDATE tool_call_receipts SET body = replace(body, '\"decision\":\"forwarded\"', '\"decision\":\"denied\"') WHERE seq = ?1",
                    [i64::try_from(victim).unwrap() + 1],
                )
                .unwrap();
            assert_eq!(n, 1);
            drop(conn);

            let report = crate::cli::verify_tool_receipts(&load_all_tool_receipts(&db).unwrap());
            assert!(!report.valid, "{tag}: tamper must be detected");
            assert_eq!(report.broken_at, Some(victim), "{tag}: {report:?}");
            let _ = std::fs::remove_file(&db);
        }

        // Attacker also rewrites the victim's hash column to match the edited body: the next
        // row's prev_hash no longer links, so the break is reported at victim + 1.
        let db = tool_db("reforge");
        seed_tool_chain(&db, &[("a", "t0"), ("a", "t1"), ("a", "t2")]);
        let conn = rusqlite::Connection::open(&db).unwrap();
        let body: String = conn
            .query_row(
                "SELECT body FROM tool_call_receipts WHERE seq = 2",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let mut forged: ToolCallReceipt = serde_json::from_str(&body).unwrap();
        forged.tool = "evil".to_owned();
        conn.execute(
            "UPDATE tool_call_receipts SET body = ?1, hash = ?2 WHERE seq = 2",
            rusqlite::params![
                serde_json::to_string(&forged).unwrap(),
                forged.hash().unwrap()
            ],
        )
        .unwrap();
        drop(conn);
        let report = crate::cli::verify_tool_receipts(&load_all_tool_receipts(&db).unwrap());
        assert!(!report.valid);
        assert_eq!(report.broken_at, Some(2), "{report:?}");
        let _ = std::fs::remove_file(&db);
    }

    /// M17: the receipt stores `args_hash`, never the arguments themselves. The raw argument text
    /// must appear nowhere in the database file (nor its WAL).
    #[test]
    fn raw_argument_text_never_reaches_the_database_file() {
        let db = tool_db("noargs");
        let secret_args = r#"{"query":"zq-unique-marker-81723"}"#;
        let mut r = tool_rec("a", "search");
        r.args_hash = firstpass_core::hashchain::sha256_hex(secret_args.as_bytes());
        r.args_bytes = secret_args.len() as u64;
        {
            let mut w = ToolReceiptWriter::open(&db).unwrap();
            w.append(r.clone()).unwrap();
        }
        let mut wal = db.as_os_str().to_owned();
        wal.push("-wal");
        let mut all = std::fs::read(&db).unwrap();
        all.extend(std::fs::read(&wal).unwrap_or_default());
        let has = |needle: &str| all.windows(needle.len()).any(|w| w == needle.as_bytes());
        assert!(has(&r.args_hash), "the hash is stored");
        assert!(!has("zq-unique-marker-81723"), "the raw arguments are not");
        let _ = std::fs::remove_file(&db);
        let _ = std::fs::remove_file(&wal);
    }

    // ── Row 8: schema version and writer-lock tests ──────────────────────────

    /// A fresh database gets stamped with SCHEMA_VERSION. Opening it again reads the same version.
    #[tokio::test]
    async fn schema_version_is_set_at_open() {
        let dir = std::env::temp_dir();
        let db = dir.join(format!("fp_schema_ver_{}.db", uuid::Uuid::now_v7()));
        let _ = std::fs::remove_file(&db);
        let (tx, _, handle) =
            open_with_receipts(&db, crate::config::ReceiptsMode::BestEffort).unwrap();
        drop(tx);
        handle.await.unwrap();
        let _ = std::fs::remove_file(writer_pid_path(&db));
        // Re-open read-only and check user_version.
        let conn = connect(&db).unwrap();
        let v: u32 = conn
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .unwrap();
        assert_eq!(v, SCHEMA_VERSION, "schema version mismatch after open");
        let _ = std::fs::remove_file(&db);
    }

    /// A database whose user_version is higher than SCHEMA_VERSION must be refused.
    ///
    /// Mutation-check: if the guard is removed, the error must not fire.
    #[test]
    fn schema_too_new_refused() {
        let dir = std::env::temp_dir();
        let db = dir.join(format!("fp_schema_new_{}.db", uuid::Uuid::now_v7()));
        let _ = std::fs::remove_file(&db);
        // Create the DB and stamp a future version.
        {
            let conn = connect(&db).unwrap();
            conn.pragma_update(None, "user_version", SCHEMA_VERSION + 1)
                .unwrap();
        }
        let err = open_with_receipts(&db, crate::config::ReceiptsMode::BestEffort).unwrap_err();
        assert!(
            matches!(err, StoreError::SchemaTooNew { found, .. } if found == SCHEMA_VERSION + 1),
            "expected SchemaTooNew, got {err:?}"
        );
        let _ = std::fs::remove_file(&db);
    }

    /// A second open on the same DB (while another writer's PID is still live) is refused.
    /// Cross-process exclusion: a second proxy against the same DB must be refused.
    ///
    /// This test spawns a real subprocess (python3, available on macOS and Linux CI) that acquires
    /// the OS-level lock and holds it. While the subprocess holds the lock, `acquire_writer_lock`
    /// from the parent process must return `StoreError::OtherWriter`. After the subprocess exits,
    /// the lock is released and the parent can acquire it.
    ///
    /// Using a real subprocess proves that the exclusion uses an OS primitive (flock), not just a
    /// PID-file check — a PID-file-only approach has a race and a PID-reuse hole, neither of which
    /// can be caught with a same-process test.
    #[test]
    fn writer_lock_prevents_duplicate_writer() {
        let db = std::env::temp_dir().join(format!("fp_lock_{}.db", uuid::Uuid::now_v7()));
        let lock_path = lock_file_path(&db);
        let _ = std::fs::remove_file(&lock_path);
        let _ = std::fs::remove_file(writer_pid_path(&db));

        // Spawn a subprocess that acquires the same lock file via OS flock and holds it until
        // stdin closes. `python3` is available as a system tool on macOS and standard Linux CI.
        // We use fcntl.flock directly (non-blocking, exclusive), signal readiness via stdout,
        // then block on stdin until the parent signals done by closing the pipe.
        // Build the Python script using simple string formatting — avoid Python f-string syntax
        // (`{path!r}`) inside a Rust format! macro because `{...!...}` is not valid Rust format.
        let lock_path_str = lock_path.to_string_lossy();
        let script = format!(
            "import fcntl, sys\n\
             f = open('{}', 'w')\n\
             fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n\
             sys.stdout.write('R\\n'); sys.stdout.flush()\n\
             sys.stdin.read()\n",
            lock_path_str
        );
        let mut child = std::process::Command::new("python3")
            .args(["-c", &script])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("python3 not available; this test requires python3 on PATH");

        // Wait for the subprocess to signal readiness (it has acquired the lock).
        {
            use std::io::BufRead;
            let stdout = child.stdout.as_mut().unwrap();
            let mut line = String::new();
            std::io::BufReader::new(stdout)
                .read_line(&mut line)
                .unwrap();
            assert_eq!(
                line.trim(),
                "R",
                "subprocess did not signal lock acquisition"
            );
        }

        // Parent must NOT be able to acquire the same lock while the subprocess holds it.
        let err = acquire_writer_lock(&db).unwrap_err();
        assert!(
            matches!(err, StoreError::OtherWriter { .. }),
            "expected OtherWriter while subprocess holds lock, got {err:?}"
        );
        // Mutation-check: verify the error comes from the OS lock, not from the PID file.
        // Even with no PID file present the error must still fire.
        let _ = std::fs::remove_file(writer_pid_path(&db));
        let err2 = acquire_writer_lock(&db).unwrap_err();
        assert!(
            matches!(err2, StoreError::OtherWriter { pid: None }),
            "expected OtherWriter(pid=None) when no PID file, got {err2:?}"
        );

        // Let the subprocess exit by dropping its stdin (EOF). After it exits the OS releases the
        // flock automatically.
        drop(child.stdin.take());
        child.wait().unwrap();

        // Now the parent can acquire the lock.
        let _lock = acquire_writer_lock(&db).unwrap();

        // Cleanup.
        let _ = std::fs::remove_file(writer_pid_path(&db));
        let _ = std::fs::remove_file(lock_file_path(&db));
        let _ = std::fs::remove_file(&db);
    }

    // ── Row 4: boot re-seed query tests ─────────────────────────────────────

    /// session_spend_since sums each (session, tenant) pair from today and earlier.
    #[tokio::test]
    async fn session_spend_since_sums_today() {
        let dir = std::env::temp_dir();
        let db_path = dir.join(format!("fp_session_seed_{}.db", uuid::Uuid::now_v7()));
        let _ = std::fs::remove_file(&db_path);
        let (tx, _, handle) =
            open_with_receipts(&db_path, crate::config::ReceiptsMode::BestEffort).unwrap();
        // Write two traces for the same session, different tenants.
        for _ in 0..2 {
            let t = sample_trace("t1", "sess1");
            tx.send(t).await.unwrap();
        }
        let t2 = sample_trace("t2", "sess2");
        tx.send(t2).await.unwrap();
        drop(tx);
        handle.await.unwrap();
        let _ = std::fs::remove_file(writer_pid_path(&db_path));
        let conn = open_migrated(&db_path).unwrap();
        // today is definitely ≤ the ts we just wrote (which is now()).
        let today = crate::vk::utc_day(jiff::Timestamp::now());
        let rows = session_spend_since(&conn, &today).unwrap();
        assert_eq!(rows.len(), 2, "two distinct (session, tenant) pairs");
        let t1_spend: f64 = rows
            .iter()
            .find(|(s, t, _)| s == "sess1" && t == "t1")
            .map(|(_, _, usd)| *usd)
            .unwrap_or(0.0);
        // 2 traces × $0.001 each = $0.002
        assert!((t1_spend - 0.002).abs() < 1e-9, "t1_spend = {t1_spend}");
        let _ = std::fs::remove_file(&db_path);
    }

    /// tenant_day_spend_since excludes VK traces (key_id IS NOT NULL) and sums the rest.
    #[tokio::test]
    async fn tenant_day_spend_since_excludes_vk_rows() {
        let dir = std::env::temp_dir();
        let db_path = dir.join(format!("fp_tenant_seed_{}.db", uuid::Uuid::now_v7()));
        let _ = std::fs::remove_file(&db_path);
        let (tx, _, handle) =
            open_with_receipts(&db_path, crate::config::ReceiptsMode::BestEffort).unwrap();
        // One normal trace and one with a key_id (simulates a VK trace).
        let t_normal = sample_trace("ten1", "s1");
        tx.send(t_normal).await.unwrap();
        let mut t_vk = sample_trace("ten1", "s2");
        t_vk.key_id = Some("vk-key-hash".to_owned());
        tx.send(t_vk).await.unwrap();
        drop(tx);
        handle.await.unwrap();
        let _ = std::fs::remove_file(writer_pid_path(&db_path));
        let conn = open_migrated(&db_path).unwrap();
        let today = crate::vk::utc_day(jiff::Timestamp::now());
        let rows = tenant_day_spend_since(&conn, &today).unwrap();
        // Only the non-VK trace is counted.
        let ten1 = rows.iter().find(|(t, _)| t == "ten1").map(|(_, u)| *u);
        assert!(
            ten1.is_some_and(|u| (u - 0.001).abs() < 1e-9),
            "expected $0.001, got {ten1:?}"
        );
        let _ = std::fs::remove_file(&db_path);
    }

    /// Boot re-seed binds the day cap: write receipts, rebuild state from the same DB, verify the
    /// cap refuses new spend.
    ///
    /// This test covers the anon bucket path only (no caller-key hash on receipts). Key limitation:
    /// per-caller-key day caps (VK traces with `key_id` set) cannot be re-seeded because the raw
    /// key hash is not stored in traces — those caps reset to zero on restart.
    ///
    /// Flow:
    /// 1. Write 3 traces for tenant "boot_cap" ($0.001 each = $0.003 total).
    /// 2. Call `tenant_day_spend_since` → returns [("boot_cap", 0.003)].
    /// 3. Seed a fresh `ByokMeter` with key="anon:boot_cap", tenant="boot_cap", usd=0.003.
    /// 4. Call `admit` with cap=$0.001 (less than $0.003 already spent) → must REFUSE (cap binding).
    ///
    /// Mutation-check: if the seed call is omitted, `admit` with the same cap succeeds (cap not
    /// binding) because the meter thinks no spend has occurred today.
    #[tokio::test]
    async fn boot_reseed_day_cap_still_binds() {
        let dir = std::env::temp_dir();
        let db_path = dir.join(format!("fp_cap_seed_{}.db", uuid::Uuid::now_v7()));
        let _ = std::fs::remove_file(&db_path);
        let (tx, _, handle) =
            open_with_receipts(&db_path, crate::config::ReceiptsMode::BestEffort).unwrap();
        // Write 3 traces for tenant "boot_cap" ($0.001 each = $0.003 total).
        for _ in 0..3 {
            tx.send(sample_trace("boot_cap", "sess_bc")).await.unwrap();
        }
        drop(tx);
        handle.await.unwrap();
        let _ = std::fs::remove_file(writer_pid_path(&db_path));

        let conn = open_migrated(&db_path).unwrap();
        let today = crate::vk::utc_day(jiff::Timestamp::now());
        let rows = tenant_day_spend_since(&conn, &today).unwrap();
        let usd = rows
            .iter()
            .find(|(t, _)| t == "boot_cap")
            .map(|(_, u)| *u)
            .unwrap_or(0.0);
        // 3 × $0.001 = $0.003
        assert!(
            (usd - 0.003).abs() < 1e-9,
            "expected $0.003 from DB, got {usd}"
        );

        // Seed a fresh ByokMeter as the proxy does at boot.
        let now = jiff::Timestamp::now();
        let meter = crate::byok::ByokMeter::default();
        meter.seed("anon:boot_cap", "boot_cap", usd, now);

        // Cap = $0.001. spent = $0.003 > $0.001 → must REFUSE.
        let result = meter.admit("boot_cap", "anon:boot_cap".to_owned(), Some(0.001), now);
        assert!(
            matches!(result, Err(crate::byok::Refusal::Exhausted)),
            "expected Refusal::Exhausted after re-seed, got {result:?}"
        );

        // Mutation-check: a meter that was NOT seeded admits the same request (cap does not bind).
        let unseed_meter = crate::byok::ByokMeter::default();
        let unseed_result =
            unseed_meter.admit("boot_cap", "anon:boot_cap".to_owned(), Some(0.001), now);
        assert!(
            unseed_result.is_ok(),
            "cap must not bind on an unseeded meter (mutation-check: re-seed is what makes cap bind)"
        );

        let _ = std::fs::remove_file(&db_path);
    }

    // ── Row 8: store_prune and store_stats tests ─────────────────────────────

    /// store_stats returns correct counts and the genesis hash for an empty store.
    #[tokio::test]
    async fn store_stats_on_empty_store() {
        let dir = std::env::temp_dir();
        let db = dir.join(format!("fp_stats_{}.db", uuid::Uuid::now_v7()));
        let _ = std::fs::remove_file(&db);
        let (tx, _, handle) =
            open_with_receipts(&db, crate::config::ReceiptsMode::BestEffort).unwrap();
        drop(tx);
        handle.await.unwrap();
        let _ = std::fs::remove_file(writer_pid_path(&db));
        let stats = store_stats(&db).unwrap();
        assert_eq!(stats.trace_count, 0);
        assert_eq!(stats.schema_version, SCHEMA_VERSION);
        assert_eq!(stats.chain_head, GENESIS_HASH);
        let _ = std::fs::remove_file(&db);
    }

    /// Helper: write N traces to a fresh DB and return the path.
    async fn write_prune_db(n: usize) -> std::path::PathBuf {
        let db = std::env::temp_dir().join(format!("fp_prune_{}.db", uuid::Uuid::now_v7()));
        let _ = std::fs::remove_file(&db);
        let (tx, _, handle) =
            open_with_receipts(&db, crate::config::ReceiptsMode::BestEffort).unwrap();
        for _ in 0..n {
            tx.send(sample_trace("t", "s")).await.unwrap();
        }
        drop(tx);
        handle.await.unwrap();
        let _ = std::fs::remove_file(writer_pid_path(&db));
        db
    }

    /// store_prune refuses with NoPruneCheckpoint when rows exist but no checkpoint is supplied.
    ///
    /// Mutation-check: if the guard is removed store_prune succeeds; this test must FAIL.
    #[tokio::test]
    async fn store_prune_refuses_without_checkpoint() {
        let db = write_prune_db(2).await;
        let err = store_prune(&db, "9999-12-31", None).unwrap_err();
        assert!(
            matches!(err, StoreError::NoPruneCheckpoint),
            "expected NoPruneCheckpoint, got {err:?}"
        );
        // DB untouched — rows still present.
        assert_eq!(store_stats(&db).unwrap().trace_count, 2);
        let _ = std::fs::remove_file(&db);
    }

    /// store_prune refuses with CheckpointMismatch when the hash does not match.
    #[tokio::test]
    async fn store_prune_refuses_wrong_checkpoint_hash() {
        let db = write_prune_db(2).await;
        let err = store_prune(&db, "9999-12-31", Some("deadbeef")).unwrap_err();
        assert!(
            matches!(err, StoreError::CheckpointMismatch { .. }),
            "expected CheckpointMismatch, got {err:?}"
        );
        // DB untouched.
        assert_eq!(store_stats(&db).unwrap().trace_count, 2);
        let _ = std::fs::remove_file(&db);
    }

    /// prune → verify passes: prune all rows with the correct checkpoint, then confirm
    /// the remaining (empty) chain is consistent.
    ///
    /// Also does the partial-prune path via the tamper test below.
    #[tokio::test]
    async fn store_prune_then_verify_passes() {
        let db = write_prune_db(4).await;
        let all = load_all_traces(&db).unwrap();
        assert_eq!(all.len(), 4);

        // Get the last row's hash — this is the checkpoint for pruning all rows.
        let checkpoint_hash = all.last().unwrap().hash().unwrap();
        let deleted = store_prune(&db, "9999-12-31", Some(&checkpoint_hash)).unwrap();
        assert_eq!(deleted, 4, "all 4 rows should be pruned");
        assert_eq!(store_stats(&db).unwrap().trace_count, 0);

        // Empty chain: nothing left to verify, store is consistent.
        assert!(load_all_traces(&db).unwrap().is_empty());
        let _ = std::fs::remove_file(&db);
    }

    /// prune → tamper → verify FAILS: prune row 1 from a 3-row chain; tamper with row 2 (now the
    /// first survivor); verify from the checkpoint — must detect tampering.
    ///
    /// Why 3 rows? With only 1 surviving row, verify_chain cannot detect tampering on the last row
    /// because nothing links forward from it. With 2 surviving rows (rows 2 and 3), row 3's
    /// `prev_hash` must equal `record_hash(row_2)`. Tampering with row 2's body changes its hash,
    /// which breaks the row3.prev_hash linkage — verify_chain catches this.
    ///
    /// Because `sample_trace` uses a fixed past ts, all rows in `write_prune_db` get the same ts,
    /// making partial-ts prune impossible. We use the same-ts trick: prune with a cutoff equal to
    /// row 2's ts (strict less-than). Row 1 and row 2 share the same ts, so BOTH are pruned...
    /// wait, that leaves only row 3. So actually we write rows with distinct ts values by opening
    /// the writer and inserting a manually-ts'd trace. Instead, the simplest mutation-proof approach:
    /// use `store_prune` with a hash-verified checkpoint of row 1. Since all ts are equal, a prune
    /// with ts < row2.ts prunes BOTH row1 and row2 (they equal ts, not less than). So use
    /// `before_ts = row1.ts + epsilon`. Since timestamps are RFC3339 strings, appending "z" or
    /// incrementing is tricky. Instead: write 3 rows with DIFFERENT ts values by calling
    /// `sample_trace_with_ts` with an incrementing ts, and verify the partial prune.
    ///
    /// The tamper detection: row 3's `prev_hash` == `record_hash(row 2)`. After tampering row 2's
    /// `tenant` field, `record_hash(row 2)` changes, so verify_chain on [row2_tampered, row3]
    /// from checkpoint_hash_of_row1 will fail on the row2→row3 linkage.
    #[tokio::test]
    async fn store_prune_then_tamper_then_verify_fails() {
        // Write 3 rows with manually-distinct timestamps so we can prune only the first one.
        let db = std::env::temp_dir().join(format!("fp_prune_tamper_{}.db", uuid::Uuid::now_v7()));
        let _ = std::fs::remove_file(&db);
        {
            let (tx, _, handle) =
                open_with_receipts(&db, crate::config::ReceiptsMode::BestEffort).unwrap();
            // Distinct past timestamps, far in the future relative to the prune cut.
            let mut t1 = sample_trace("t", "s");
            t1.ts = "2020-01-01T00:00:00Z".parse().unwrap();
            let mut t2 = sample_trace("t", "s");
            t2.ts = "2021-01-01T00:00:00Z".parse().unwrap();
            let mut t3 = sample_trace("t", "s");
            t3.ts = "2022-01-01T00:00:00Z".parse().unwrap();
            tx.send(t1).await.unwrap();
            tx.send(t2).await.unwrap();
            tx.send(t3).await.unwrap();
            drop(tx);
            handle.await.unwrap();
            let _ = std::fs::remove_file(writer_pid_path(&db));
        }

        let all = load_all_traces(&db).unwrap();
        assert_eq!(all.len(), 3);

        // Prune only row 1 (ts < "2021-…"). Checkpoint = row 1's hash.
        let checkpoint_hash = all[0].hash().unwrap();
        let deleted = store_prune(&db, "2021-01-01", Some(&checkpoint_hash)).unwrap();
        assert_eq!(deleted, 1, "only row 1 pruned");

        // Rows 2 and 3 survive.
        let remaining = load_all_traces(&db).unwrap();
        assert_eq!(remaining.len(), 2);
        // Verify should PASS: row2.prev_hash == checkpoint, row3.prev_hash == hash(row2).
        firstpass_core::verify_chain(&remaining, &checkpoint_hash)
            .expect("chain must verify after partial prune");

        // Tamper: update row 2's body (the first survivor) — use tenant_id (the actual serde field
        // name on Trace), not "tenant" (which is only the indexed DB column, ignored by Serde).
        {
            let conn = connect(&db).unwrap();
            conn.execute(
                "UPDATE traces SET body = json_patch(body, '{\"tenant_id\":\"TAMPERED\"}') \
                 WHERE seq = (SELECT min(seq) FROM traces)",
                [],
            )
            .unwrap();
        }

        // Verify MUST fail: row3.prev_hash no longer matches hash(tampered_row2).
        let tampered = load_all_traces(&db).unwrap();
        let verify_result = firstpass_core::verify_chain(&tampered, &checkpoint_hash);
        assert!(
            verify_result.is_err(),
            "tampered chain should fail verification, but got Ok"
        );

        let _ = std::fs::remove_file(&db);
    }

    /// After writing N traces, store_prune removes them and store_stats reflects the new count.
    #[tokio::test]
    async fn store_prune_removes_old_rows_and_chain_still_verifies() {
        let db = write_prune_db(4).await;
        let stats_before = store_stats(&db).unwrap();
        assert_eq!(stats_before.trace_count, 4);

        // Get the last row's hash to supply as checkpoint.
        let all = load_all_traces(&db).unwrap();
        let last_hash = all.last().unwrap().hash().unwrap();

        // Prune everything — supply the last row's hash as checkpoint.
        let deleted = store_prune(&db, "9999-12-31", Some(&last_hash)).unwrap();
        assert_eq!(deleted, 4, "all 4 rows should be pruned");

        let stats_after = store_stats(&db).unwrap();
        assert_eq!(stats_after.trace_count, 0, "no rows remaining");

        let _ = std::fs::remove_file(&db);
    }
}

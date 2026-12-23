# Trace store runbook

The trace store is a local SQLite database (`firstpass.db` by default, or `FIRSTPASS_DB`).
Every routing decision is a row in a hash-chained append-only log. The chain is re-derivable by
an external auditor; see `firstpass verify` and `firstpass checkpoint`.

## Schema version

The database carries a `PRAGMA user_version` stamped by the binary that wrote it. The current
version is `SCHEMA_VERSION = 1`. Opening a database whose version is **higher** than the binary
supports fails at startup with:

```
trace store schema version N is newer than this binary's schema version M; upgrade the firstpass binary
```

Migrations are additive (new columns with defaults): opening an older version runs the migration
and bumps the version.

## Exclusive writer lock

`open_with_receipts` acquires an OS-level exclusive advisory lock on `<db_path>.writer.lock`
(via `flock(2)`). A second proxy process opening the same file finds the lock held and fails with:

```
another firstpass writer is already running against this store; stop it before starting a second proxy against the same database
```

The lock is released automatically when the process exits, even on crash. A stale lock file from a
dead process is not a problem: `flock(2)` releases on process exit, so the next writer acquires it
cleanly. The lock is advisory: read-only tools (`firstpass verify`, `firstpass store stats`,
`firstpass trace`) do not acquire it.

**Multiple replicas:** each replica must use its own database file. Shared databases are not
supported; two writers fork the hash chain.

## Stats

```
firstpass store stats
```

Prints: schema version, trace row count, tool-receipt row count, oldest/newest timestamps,
chain head hash, approximate database size.

## Checkpoint

```
firstpass checkpoint           # prints each chain's head (TRACE_CHAIN, TOOL_RECEIPT_CHAIN)
```

Publish the output somewhere you do not control alone (a Git commit, a team Slack message, an
append-only log). This anchors the chain: an auditor with the checkpoint can verify any trailing
window of a file, or verify the archive after rotation.

## Rotation (retention / archiving)

**In-place pruning is not supported.** Deleting rows from the middle or leading prefix of a live
chain breaks `firstpass verify` (which requires that every chain starts from the genesis hash) and
prevents new checkpoints until the break is repaired. Supporting pruning safely would require a
stored anchor that `verify` and `checkpoint` understand — a change to the audit contract that needs
its own ADR.

Instead, manage retention with **rotation**: every file in the archive is a complete, self-contained
chain from genesis. Nothing links the new chain to the old one except the operator's own published
checkpoints.

### Rotation procedure

```sh
# 1. Publish and record a checkpoint of the live chain.
firstpass checkpoint | tee checkpoint-$(date +%Y%m%d).txt
# Publish that file (Git, S3, Slack — anywhere you can't silently edit it later).

# 2. Stop the proxy (wait for it to flush the WAL and release the lock).
systemctl stop firstpass        # or your process manager

# 3. Move the live database to the archive. Move the WAL and SHM if present.
mv firstpass.db    archive/firstpass-$(date +%Y%m%d).db
mv firstpass.db-wal archive/firstpass-$(date +%Y%m%d).db-wal 2>/dev/null || true
mv firstpass.db-shm archive/firstpass-$(date +%Y%m%d).db-shm 2>/dev/null || true

# 4. Start the proxy. It creates a new database and starts a fresh chain at genesis.
systemctl start firstpass
```

After rotation the archived file is a complete chain:

```sh
FIRSTPASS_DB=archive/firstpass-20260101.db \
  firstpass verify --checkpoint checkpoint-20260101.txt
```

The new live database starts at genesis and can be verified without any prior checkpoint:

```sh
firstpass verify
```

**Day-cap note:** the day budget counter resets to zero on restart (the new chain has no prior spend
to seed from). Session caps are re-seeded from the new store's existing session rows. This is
intentional: the rotation boundary is a clean break.

## Backup

```sh
# 1. Stop the proxy (or quiesce writes).
# 2. Copy the DB file and its WAL:
cp firstpass.db firstpass.db.bak
cp firstpass.db-wal firstpass.db.bak-wal   # may not exist; that is fine
# 3. Restart the proxy.
```

For a consistent online copy without stopping the proxy:

```sh
sqlite3 firstpass.db ".backup 'firstpass.db.bak'"
```

The `.backup` command uses SQLite's online backup API and produces a consistent snapshot even
while the writer is active.

## Restore

```sh
# 1. Stop the proxy.
# 2. Replace the live DB with the backup:
cp firstpass.db.bak firstpass.db
rm -f firstpass.db-wal firstpass.db-shm   # remove stale WAL and shared memory
# 3. Start the proxy.
```

After restore, run `firstpass verify` to confirm the chain is intact from the genesis hash (or
from the last published checkpoint with `--checkpoint`).

## Upgrade

When upgrading to a binary with a new `SCHEMA_VERSION`:

1. Back up the database (see above).
2. Start the new binary. The migration runs automatically and bumps `user_version`.
3. Verify the chain: `firstpass verify`.

Downgrading to a binary with a lower `SCHEMA_VERSION` will fail to open the database (see
"Schema version" above). Restore from backup to downgrade.

## Tampering detection

Altering any row's `body`, `hash`, `prev_hash`, `tenant`, `session`, or `ts` field breaks every
hash after it. `firstpass verify` detects this. Deleting a row from the middle of the chain
similarly breaks the linkage. The only safe way to remove old rows is rotation (above), which
replaces the entire file with a new chain rather than modifying an existing one.

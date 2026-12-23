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
firstpass checkpoint           # prints each chain's head
```

Publish the output somewhere you do not control alone (a Git commit, a team message, an
append-only log). `firstpass verify --checkpoint <line or file>` then detects truncation or a
rewrite up to that point.

## Rotation and retention

**Pruning the store in place is not supported.** `firstpass verify` checks the chain from
genesis, so a database with its oldest rows deleted reports `TAMPERED` and fails
`verify --checkpoint`. There is no prune command.

Rotate the whole file instead:

1. Publish a checkpoint.
2. Stop the proxy. Check that `firstpass verify` exits 0.
3. Move `firstpass.db` (and any `-wal`, `-shm` and `.spill.jsonl` files) to your archive. If a
   `.spill.jsonl` file is not empty, start and stop the proxy once first so it drains.
4. Start the proxy. It creates a new database with a new chain from genesis.

The archived file still verifies with `FIRSTPASS_DB=<archive> firstpass verify --checkpoint <line>`.
Nothing links the new chain to the old one except your published checkpoints. Session caps are
re-seeded from the store at boot, so they restart at zero in the new file; the day cap restarts
at zero on every restart. Rotate at the day boundary if caps matter. Everything else kept in that file starts over too: feedback
verdicts, experiment results and halts, and virtual keys. Do not rotate a store you rely on for
those without planning for it.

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

Editing a receipt body breaks the link at the next row, and `firstpass verify` reports it. It does
not catch an edit to the newest row, removal of rows from the end, or a rewrite of the whole
chain; `verify --checkpoint` covers those up to the checkpoint. Deleting a row from the middle or
the start also breaks verification.

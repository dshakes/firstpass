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

`open_with_receipts` writes the writer's PID to `<db_path>.writer.pid`. A second proxy process
opening the same file sees the live PID and fails with:

```
another firstpass writer (pid N) is already running against this store; stop it before starting a second proxy against the same database
```

A stale lock file (dead PID) is silently overwritten at next startup. The lock file is advisory:
read-only tools (`firstpass verify`, `firstpass store stats`, `firstpass trace`) do not acquire it.

**Multiple replicas:** each replica must use its own database file. Shared databases are not
supported; two writers fork the hash chain.

## Stats

```
firstpass store stats
```

Prints: schema version, trace row count, tool-receipt row count, oldest/newest timestamps,
chain head hash, approximate database size.

## Checkpoint

Before pruning, publish a checkpoint:

```
firstpass checkpoint           # prints each chain's head (TRACE_CHAIN, TOOL_RECEIPT_CHAIN)
```

Publish the output somewhere you do not control alone (a Git commit, a team Slack message, an
append-only log). This anchors the chain: an auditor with the checkpoint can verify any trailing
window even after pruning.

## Prune

```
firstpass store prune --before 90d          # delete rows older than 90 days
firstpass store prune --before 2026-01-01   # delete rows with ts < 2026-01-01
```

After deletion the remaining chain is verified from the last-pruned row's hash. If verification
fails, the error message describes the break.

**Post-prune:** re-publish a checkpoint:

```
firstpass checkpoint
```

The first surviving row's `prev_hash` is the new verification anchor for auditors.

**Chain safety:** pruning only removes a leading prefix. The first surviving row's `prev_hash`
still links to the last pruned row's hash. An auditor with that hash (from a published checkpoint)
can verify the remaining chain with `firstpass verify --checkpoint <hash>`.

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

## Verify after prune

```sh
# Publish a checkpoint before pruning:
firstpass checkpoint | tee checkpoint.txt

# Prune:
firstpass store prune --before 90d

# Verify from the saved checkpoint:
firstpass verify --checkpoint checkpoint.txt
```

`firstpass verify --checkpoint` accepts either a raw hash string or a file containing the output
of `firstpass checkpoint`. It verifies the remaining chain starting from that hash as the genesis,
and exits 0 (chain intact) or 1 (broken).

## Tampering detection

Altering any row's `body`, `hash`, `prev_hash`, `tenant`, `session`, or `ts` field breaks every
hash after it. `firstpass verify` detects this. Deleting a row from the middle of the chain
similarly breaks the linkage. Pruning the **leading prefix** only (oldest rows) is the only safe
deletion and is what `firstpass store prune` performs.

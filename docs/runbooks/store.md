# Trace store runbook

The trace store is a local SQLite database (`firstpass.db` by default, or `FIRSTPASS_DB`).
Every routing decision is a row in a hash-chained append-only log. The chain is re-derivable by
an external auditor; see `firstpass verify` and `firstpass checkpoint`.

## Schema version

The database carries a `PRAGMA user_version` stamped by the binary that wrote it. The current
version is `SCHEMA_VERSION = 2`. Opening a database whose version is **higher** than the binary
supports fails at startup with:

```
trace store schema version N is newer than this binary's schema version M; upgrade the firstpass binary
```

Migrations are additive (new columns with defaults): opening an older version runs the migration
and bumps the version. Version 2 adds the `budget_day` table: what each caller key (by
a hash salted with `FIRSTPASS_PROMPT_SALT`) or tenant has spent today, so `per_day_usd` holds across
restarts. It is not part of the hash chain. A new salt starts every caller key's day again.

**Going back to v0.11.0:** stop the proxy and run `sqlite3 firstpass.db 'PRAGMA user_version = 1'`. That
version does not write `budget_day`, so what it spends is missing when you come forward again on the same
day, and `per_day_usd` can be passed by that much. Come forward after 00:00 UTC if the cap matters.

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

**Several replicas:** each replica must use its own database file, on its own local or
`ReadWriteOnce` volume. Shared databases are not supported; two writers fork the hash chain. Do not put
the store on a network filesystem to get around this: the lock is advisory, and how it behaves there is
not something to rest an audit chain on. See "Replicas" below.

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

## Replicas

With `FIRSTPASS_REPLICA_ID` and `FIRSTPASS_REPLICAS` set, each replica writes its own chain, and every
receipt says which replica wrote it and how many there were (ADR 0022). Audit all of them together.

1. On each replica, export and take a checkpoint:

   ```sh
   firstpass export --out fp-0.jsonl
   firstpass checkpoint                # firstpass-checkpoint v1 traces@fp-0 <records> <head_hash>
   ```

2. Put the checkpoint lines in one file, the manifest, and publish it where you do not control it alone.
3. Verify the set:

   ```sh
   firstpass verify --file fp-0.jsonl --file fp-1.jsonl --file fp-2.jsonl --checkpoint manifest.txt
   ```

| Exit | Meaning |
|---|---|
| 0 | every chain is intact, and every replica is present |
| 1 | a chain is broken, was given twice, or mixes two replicas |
| 2 | could not check (a bad manifest line, for example) |
| 3 | a chain is shorter than its checkpoint |
| 4 | a chain was rewritten since its checkpoint |
| 5 | a replica's chain is missing; the message names it |

A replica that served nothing has an empty export, which cannot say whose it is: pass
`--file fp-2=fp-2.jsonl`. `firstpass verify` on one replica's own store checks that chain and then exits
5, because the others were not given.

After scaling from 3 to 2, `fp-2` is still expected: its receipts exist, and older receipts say there
were 3. Keep its volume or its export. Rotation (below) is per replica; verify an archived set and the
new set separately, since both hold a chain for the same replica.

Without published checkpoints, a replica whose volume was lost cannot be told apart from one that you
say had no traffic.

**A store belongs to one replica.** The proxy refuses to start on a store written by another one, or
when the replica settings are missing: `this store belongs to replica fp-0`. Set `FIRSTPASS_REPLICA_ID`
to the id it names, and `FIRSTPASS_REPLICAS` to the present number, 1 if it now runs alone.

**Change the number of replicas at 00:00 UTC,** in either direction, or accept that up to twice
`per_day_usd` is spent that day: no replica knows what another spent before the change. The proxy logs a
warning when it starts on a store that has spend today under another number. A pod on a new, empty volume
cannot know, and does not warn.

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
re-seeded from the store at boot, and so is the day cap, so both restart at zero in the new file. Rotate at the day boundary if caps matter. Everything else kept in that file starts over too: feedback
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
"Schema version" above). From 2 to 1 you can keep the receipts: stop the proxy and run
`sqlite3 firstpass.db 'PRAGMA user_version = 1'`. Version 1 ignores the extra table. Otherwise restore
from backup.

## Tampering detection

Editing a receipt body breaks the link at the next row, and `firstpass verify` reports it. It does
not catch an edit to the newest row, removal of rows from the end, or a rewrite of the whole
chain; `verify --checkpoint` covers those up to the checkpoint. Deleting a row from the middle or
the start also breaks verification.

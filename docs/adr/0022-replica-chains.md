# ADR 0022 — One receipt chain per replica

- **Status:** Accepted (2026-12-23).
- **Relates:** ADR 0004 (multi-tenant plane), ADR 0011 (anytime-valid risk control), ADR 0014
  (certified selection), ADR 0017 (virtual keys), ADR 0018 (MCP gateway).

## Context

Receipts form one hash chain, written by one process to one SQLite file. A second process on the same
file is refused, because two writers would fork the chain. Running several proxies with separate files
works, and each chain verifies, but nothing says how many chains there should be: leave one out of an
audit and every check still passes.

`verify_chain` proves that a chain is internally consistent. Truncation and whole-chain rewrites are
caught by a checkpoint published elsewhere (SPEC §9.5). Whatever we choose must not weaken either.

| | One chain per replica | One chain in Postgres | A single writer service |
|---|---|---|---|
| Auditor needs | every chain's export, and published checkpoints | one export and checkpoints | one export and checkpoints |
| A whole chain withheld | detected: other receipts say how many there were | not applicable; a replica that never writes is invisible | as Postgres; receipts lost in transit are invisible |
| Append path | unchanged | every append serialises on the head row | one process is the ceiling |
| New dependencies | none | a database and its client | a service, a protocol, a trust boundary |

## Decision

Each replica keeps its own receipt store and its own hash chain. We do not share a chain between
replicas.

1. A replica is identified by `FIRSTPASS_REPLICA_ID`, a stable name ending in an ordinal, and
   `FIRSTPASS_REPLICAS`, the number configured. A process whose ordinal is not below that number
   refuses to start.
2. Every receipt written under these settings carries `replica: {id, of}`, inside the hash. The field
   is absent otherwise, so earlier and single-replica receipts keep their hashes.
3. The unit of audit is the set of chains. `of` commits, in every receipt, to how many chains exist. A
   set with a missing, duplicated or mixed chain does not verify.
4. A checkpoint names its chain as `traces@<id>`. The manifest is a file with one line per replica.
   Publishing it outside the operator's control detects truncation, rewriting or loss of a chain up to
   that point. Nothing detects truncation after that point, as with a single chain.
5. Scaling down does not delete a chain. Its volume is retained and it stays in the expected set.
6. There is no total order across replicas. Receipts carry timestamps from different clocks; ordering
   is proven only within a chain.

Details that follow from these:

- A chain is named after its **first** receipt, so its name never changes as it grows. A store that ran
  alone and later became replica 0 keeps the name `traces`; its unlabelled receipts may only come first.
- An export with no receipts cannot say whose it is. `--file fp-2=empty.jsonl` names it.
- A store keeps its identity. The proxy refuses to start on a store whose newest receipt names another
  replica, or names one when this process has no replica settings: one more receipt would make the chain
  mixed, and receipts cannot be taken back. A store whose receipts name none may become a replica's.
- The number of replicas may change under the same id, in either direction, because that is what scaling
  does. The set check takes the highest `of` in any receipt of the supplied chains, so after going from
  3 to 2, `fp-2` is still expected. It cannot tell a rightful change of N from a wrong setting, and it
  does not say when N changed other than by the receipts' own `of`.
- Exit codes: a missing chain is **5**. A chain given twice, or one that mixes replicas, is **1**: like a
  broken chain, it means these receipts are not what they are presented as.
- `firstpass verify` on one replica's own store exits 5 when more than one was configured. That store is
  one chain of several, and saying "OK" would claim more than was checked.

## Consequences

No new dependency, and no change to the append path beyond the stamp. Auditors collect N exports. They
need a `firstpass` at least as new as the receipts: an older one drops the field it does not know before
hashing, and reports the chain as tampered. That holds for every optional field.

Reports that read one store describe one replica and must say so. Features needing one shared view
(virtual keys, the MCP gateway, unshared challengers) refuse to start with more than one replica.
**Since ADR 0025** virtual keys and the MCP gateway do start when the replicas share a Redis.

**What stays undetectable without published checkpoints:** a volume lost before its first checkpoint, if
the operator then presents it as a replica with no traffic. In best-effort mode a receipt dropped before
it is appended leaves no gap in any chain; the signal is `firstpass_traces_dropped_total`.

## Rejected

**One chain in Postgres.** It serialises every append, adds a database to a single-binary product, and
still cannot show that a replica failed to write. It remains the later step for a hosted plane.

**A writer service.** Similar cost, plus a singleton and a new trust boundary.

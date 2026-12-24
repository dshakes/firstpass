# ADR 0023 — Virtual keys and the MCP gateway on several replicas

- **Status:** Accepted (2026-12-23). Virtual keys and the MCP gateway stay **experimental and off by
  default** (ADR 0017, ADR 0018).
- **Relates:** ADR 0017 (virtual keys), ADR 0018 (MCP gateway), ADR 0022 (one receipt chain per replica).

## Context

A virtual key spends the operator's money. ADR 0017 keeps keys, revocations, budgets, rates and
in-flight counts in one process and its SQLite file. With two replicas that means a key revoked on one
works on the other, and each allows the whole of every budget. The MCP gateway keeps its tool pins and
sessions in memory, so a tool blocked by one replica is served by the other. Until now both refused to
start with more than one replica.

## Decision

With more than one replica, both need a Redis that all replicas share, named by `FIRSTPASS_REDIS_URL`.
Without it they still refuse to start. One replica without it works as before and needs nothing new.

1. **Redis is the source of truth** for keys, revocations, team caps, spend, open reservations, rates,
   in-flight counts, tool pins and MCP sessions. No replica answers from a cache.
2. **Fail closed.** If Redis does not answer within one second, a virtual key gets `503`
   (`key_store_unavailable`) and an MCP call gets `503`. Nothing is forwarded.
3. **Shared counters, not leases.** A lease per replica needs no call per request, but strands budget
   on idle replicas, and a cap could not be spent to the end. One Lua script checks both caps and the
   in-flight bound and reserves the request's worst case, before any upstream call. The receipt's cost
   replaces it afterwards. Amounts are whole nano-dollars; a reservation rounds up, a cap down.
4. **Redis is not trusted to remember.** It may restart empty, from an old snapshot, or fail over to a
   replica that lags. Every script compares the server's `run_id` with the one the state was confirmed
   under. If they differ, virtual keys are refused until **every** replica has written back its part: its
   own spend and open reservations from memory, and keys and revocations from its SQLite store, which
   each replica keeps as a copy. A revocation held by any of them wins, as does the lowest team cap.
5. **One process per replica identity.** The later one wins; the earlier one stops honouring keys.
   Otherwise a write-back of one would erase the other's spend.
6. **Receipts stay per replica** (ADR 0022). `firstpass key list` reads the total from Redis.
   `firstpass spend --by key` reads one store and says so.
7. **The division by N of ADR 0022 does not apply** to key and team caps. They are exact, so they are not
   divided. `[budget]` caps still are.

### Flow of a request

| Step | Where | Refusal |
|---|---|---|
| Look up the key; compare one hash in constant time; revoked, expired | Redis read, compared in the proxy | 401 |
| Rate | Redis script | 429 |
| Model allow-list | proxy | 403 |
| Revoked again; in-flight bound; key cap; team cap; reserve | one Redis script | 401, 402 |
| Upstream call | | |
| Settle: replace the reservation with the receipt's cost | Redis script, in the background, repeated until acknowledged | |

A reservation script carries a deadline and does nothing after it, so a request that gave up waiting is
not reserved later. Settling twice changes nothing: the second finds no open reservation. Day and time
are Redis's, so replicas with different clocks agree.

### Bounds

- **Revocation: the next request.** Once `firstpass key revoke` has returned, no replica admits the key.
  Requests already reserved finish. Expiry is checked at the lookup, by Redis's clock.
- **A revocation can be lost** only if Redis loses its data before any replica has copied it (about a
  second). The command waits up to 4 seconds and says how many running replicas have it.
- **Budget: no overshoot from running several replicas.** What ADR 0017 says of one process still holds:
  the reservation is an estimate of the worst case, and a provider that bills more than it is charged in
  full afterwards.
- **A replica that is killed forfeits its open reservations.** Their cost is unknown, so they stay
  charged for the day. This over-counts, never under-counts. In-flight slots return when the replica
  does, or after 15 seconds of silence.
- **Redis wiped while a replica is also lost:** that replica returns with what its receipts add up to.
  Its open reservations, and any charge that never reached a receipt, are not counted.

### Availability

Redis becomes a hard dependency of virtual-key and MCP traffic. While it is down, all of that traffic is
refused. With virtual keys on, the model routes accept nothing else, so that is **all model traffic**;
receipts, feedback and the other tenant-key routes go on. After it restarts, keys are
refused until all replicas have reported, so a replica that is away at that moment keeps them refused
until it returns. One replica away while Redis keeps running changes nothing. We chose this over a grace
period: with one, a revoked key works for that long whenever Redis is cut off.

### MCP gateway

Tool lists, pins and blocks of a `(tenant, server)` pair are one versioned value in Redis. A replica
reads it before a list or a call, applies the ADR 0018 rules unchanged, and writes back only if nobody
else has; otherwise it starts over from the newer value. So the same tool gets the same answer on both.
Sessions are bound to a tenant by a hash of the session id. `max_streams_per_tenant` is divided by the
number of replicas, rounded down, and the gateway refuses to start if that leaves none.

Pins used to be cleared by restarting the proxy. With shared state they outlive a restart, so an operator
accepts a changed tool with `firstpass mcp-repin <server_id>`.

### What Redis holds

| Key | Content |
|---|---|
| `fp:vk:keys` | key id; tenant, caps, limits, allow-list, label, dates; **SHA-256 of the secret** |
| `fp:vk:revoked`, `fp:vk:teams` | key id and time; team and daily cap |
| `fp:vk:use:<day>` | nano-dollars per key and team, and each replica's part |
| `fp:vk:open:<n>`, `fp:vk:inflight`, `fp:vk:rate` | open reservations, slots, next request due |
| `fp:vk:run`, `ready`, `owner`, `beat`, `ver` | replica bookkeeping |
| `fp:mcp:*` | tool names, input schemas and definition hashes; SHA-256 of session ids and their tenant |

Never: a key's secret, a provider or MCP credential, a prompt, an answer, or tool arguments. Whoever can
**write** to this Redis can create keys and raise caps. It needs a password, a private network and a
database number of its own.

## Limits

- No TLS: `rediss://` is refused, since it needs another crate. Use a private network or a TLS sidecar.
- Redis Cluster is not supported: scripts touch keys in several slots. Sentinel is not supported either;
  a failover behind one address is handled as a restart, but has not been tested.
- A Redis that may evict any key (`allkeys-*` with a memory limit) is refused at startup.
- The binary needs the `redis-cache` feature. The container image has it; the release binaries do not.
- Every virtual-key request costs three round trips to Redis.
- The replicas that must report after Redis lost its state are those configured now. If one was scaled away
  earlier that day, what it spent that day is forgotten then.
- Tool-call receipts do not name their replica, so an audit cannot tell that one replica's tool chain is
  missing. Requests refused because Redis is away are counted and logged, not receipted.
- Redis losing its data clears tool pins, as a restart does with one replica.

## Rejected

**Redis as a cache over SQLite with polling.** A revocation would take a poll interval, and nothing would
hold the budget.

**Postgres.** A new dependency, for state that is small and mostly counters.

**Trusting Redis persistence.** `appendfsync everysec` loses up to a second, and nothing would report it.

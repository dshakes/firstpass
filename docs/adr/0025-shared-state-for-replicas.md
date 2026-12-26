# ADR 0025 — Virtual keys and the MCP gateway on several replicas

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
in-flight counts, tool pins and MCP sessions. No replica answers from a cache. 2. **Fail closed.** If
Redis does not answer within one second, a virtual key gets `503` (`key_store_unavailable`) and an MCP
call gets `503`. Nothing is forwarded. 3. **Shared counters, not leases.** A lease per replica needs no
call per request, but strands budget on idle replicas, and a cap could not be spent to the end. One Lua
script checks both caps and the in-flight bound and reserves the request's worst case, before any upstream
call. The receipt's cost replaces it afterwards. Amounts are whole nano-dollars; a reservation rounds up,
a cap down. 4. **Redis is not trusted to remember.** It may restart empty or from an old snapshot, or
another server may take its address with a copy that lags. Every script compares the server's `run_id`,
which a restart changes, and its `master_replid`, which a promotion changes, with those the state was
confirmed under. If they differ, virtual keys are refused until **every**
replica has written back its part: its own spend and open reservations from memory, and keys and
revocations from its SQLite store, which each replica keeps as a copy. A revocation held by any of them
wins, as does the lowest team cap. 5. **One process per replica identity.** The later one wins; the
earlier one stops honouring keys. Otherwise a write-back of one would erase the other's spend. 6.
**Receipts stay per replica** (ADR 0022). `firstpass key list` reads the total from Redis. `firstpass
spend --by key` reads one store and says so. 7. **The division by N of ADR 0022 does not apply** to key
and team caps. They are exact, so they are not divided. `[budget]` caps still are.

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
not reserved later. Settling twice changes nothing: the second finds no open reservation. A write-back
carries a deadline too, and applies once per replica and run, so a late or repeated one cannot erase newer
reservations. Processes are named by when they joined, so a late start of an earlier one cannot shut out
its successor. Day and time are Redis's, so replicas with different clocks agree.

### Bounds

- **Revocation: the next request.** Once `firstpass key revoke` has returned, no replica admits the key.
  Requests already reserved finish. Expiry is checked at the lookup, by Redis's clock.
- **A revocation, or a new key, can be lost** if Redis loses its data before any replica has copied it (about
  a second), or if there are two primaries (below). `key revoke` waits up to 8 seconds and says how many
  running replicas have it.
- **Budget: no overshoot from running several replicas.** What ADR 0017 says of one process still holds:
  the reservation is an estimate of the worst case, and a provider that bills more than it is charged in
  full afterwards. The next request of that key then reserves at least what the last one cost, on
  whichever replica it ended: Redis keeps that number for the day.
- **An amount is at most $9,007,199** (2^53 − 1 nano-dollars, which Lua counts exactly). A request that could
  cost that much, or more than either cap, is refused by the replica itself, also while Redis is away. A
  higher cap means this one. The scripts refuse an amount outside the range, and no counter goes below zero.
- **A replica that is killed forfeits its open reservations.** Their cost is unknown, so the reservation
  stays charged for the day. That is more than the call cost if it cost less, and less if the provider
  billed more than the estimate.
- **Fifteen seconds of silence give back slots, not money.** The in-flight slots of a silent replica are
  released and its reservations stay open, marked as released. If it was only cut off, it takes the slots
  back when it reports again, and each call is settled at its cost, also on the next day. Until then
  a key can have more calls in flight than `--max-inflight`. After an outage of Redis every replica looks
  silent, so one that was itself silent releases nobody's slots.
- **Redis wiped while a replica is also lost:** that replica returns with what its receipts add up to.
  Its open reservations, and any charge that never reached a receipt, are not counted.

### Availability

Redis becomes a hard dependency of virtual-key and MCP traffic. While it is down, all of that traffic is
refused. With virtual keys on, the model routes accept nothing else, so that is **all model traffic**;
receipts, feedback and the other tenant-key routes go on. After it restarts, keys are refused until all
replicas have reported, so a replica that is away at that moment keeps them refused until it returns. The
gauge `firstpass_shared_store_up` is 0 for that time and the log names the replicas that are missing; the
[runbook](../runbooks/shared-redis.md) says what to do if one is gone for good. One replica away while
Redis keeps running changes nothing. We chose this over a grace period: with one, a revoked key works for
that long whenever Redis is cut off.

**Readiness.** With virtual keys, `/readyz` answers 503 while Redis gives no answer, while a state that was
confirmed before is not confirmed again, and for good once another process has taken this replica's identity.
`/healthz` stays 200, so Kubernetes takes such a pod out of the Service and does not restart it. A restart
would not help: Redis waits for the replica to report, and a process that lost its identity would take it back
and shut out the other one, in turn, for ever. That is why it does not exit either.

- **A new process that waits for the others for the first time says ready.** A StatefulSet update replaces one
  pod, waits until it is ready and goes on to the next. If the new one were not ready until the old ones had
  reported, turning virtual keys on would never finish.
- **While Redis is down no pod is ready.** So the Service has no address, and receipts, feedback and
  tenant-key MCP calls cannot be reached through it either, though each pod still answers them.
- Only virtual keys count. With the MCP gateway alone, `/readyz` does not look at Redis.

### MCP gateway

Tool lists, pins and blocks of a `(tenant, server)` pair are one versioned value in Redis. A replica
reads it before a list or a call, applies the ADR 0018 rules unchanged, and writes back only if nobody
else has; otherwise it starts over from the newer value. So the same tool gets the same answer on both.
The value may take 1 MiB and 4,096 pins; beyond that the list is refused with an error that says so.
Sessions are bound to a tenant by a hash of the session id. `max_streams_per_tenant` is divided by the
number of replicas, rounded down, and the gateway refuses to start if that leaves none.

Pins used to be cleared by restarting the proxy. With shared state they outlive a restart, so an operator
accepts a changed tool with `firstpass mcp-repin <server_id>`.

### What Redis holds

| Key | Content |
|---|---|
| `fp:vk:keys` | key id; tenant, caps, limits, allow-list, label, dates; **SHA-256 of the secret** |
| `fp:vk:revoked`, `fp:vk:teams` | key id and time; team and daily cap |
| `fp:vk:use:<day>` | nano-dollars per key and team, each replica's part, and what each key's last request cost |
| `fp:vk:open:<n>`, `fp:vk:inflight`, `fp:vk:rate` | open reservations, slots, next request due |
| `fp:vk:run`, `ready`, `owner`, `beat`, `ver` | replica bookkeeping |
| `fp:mcp:*` | tool names, input schemas and definition hashes; SHA-256 of session ids and their tenant |

Never: a key's secret, a provider or MCP credential, a prompt, an answer, or tool arguments. Whoever can
**write** to this Redis can create keys and raise caps, and what they write outlives a cleanup of Redis: every
replica copies it into its own store. It needs a password, a private network, a database number of its own and
a user limited to `fp:*` and the commands used. The [runbook](../runbooks/shared-redis.md) has that user and
the steps after a break-in.

### The connection

Use `rediss://`. The server's certificate is checked against the system's CA certificates, or those in the
file `SSL_CERT_FILE` names; the check cannot be turned off. **Without TLS the password and all state cross
the network in clear, and anyone on the path can take over virtual keys.** If Redis cannot do TLS, reach it
over loopback through a TLS sidecar, or over an encrypted network. The proxy warns when a plain connection
leaves the machine.

TLS uses `tokio-rustls` and `rustls-native-certs`, which other dependencies already bring in. The TLS
feature of the `redis` crate would add `rustls-pemfile`, which is unmaintained (RUSTSEC-2025-0134).

A connection that times out, breaks or answers that its server is a replica (`READONLY`) is dropped, and
the next call opens a new one to the same address. So a Redis that died without closing its connections, or
was demoted, is left for the one that now answers there. Scripts that only read refuse a replica as well.

### Two primaries: a server that was left behind

`run_id` and `master_replid` show that a server is not the one the state was confirmed under, or that it was
demoted and promoted since. They cannot show that there are **two**: a primary that is cut off from the
others but still reachable by a Firstpass replica, and never demoted, looks exactly as it did.

So a write-back counts only in a **round**, and a round has a generation that exists on one server only.

- A replica that finds no round open on the server it reaches opens one. Its generation is the next
  number above every generation the replica or the server has seen, and above the server's clock in
  milliseconds, of those only this replica makes (`1024 * n + ordinal`). No two replicas open a round
  with the same number, and a number is sent to one server once: the clock keeps that true for a replica
  that lost its store and counts from nothing again.
- A replica that finds a round open joins it.
- Either way the replica first commits to the generation, in memory and in its own store, and sends it
  with every script from then on. Only then does its write-back count.
- A server that holds an earlier generation than its caller was left behind. From that call on its state
  is unconfirmed, no earlier write-back counts there, and it no longer knows which process is which
  replica. Virtual keys are refused there until **every** replica has written back in a new round.
- The round is named by the server as it is now (`run_id`, `master_replid`), so one copied to a Redis
  replica, or kept over a restart, is no round.

Two servers can therefore not both be confirmed by replicas that still believe both. If one is confirmed
at a later generation, every replica has committed to it, and the first call any of them makes to the
other server ends that server's round.

Measured with two local servers and two replicas, each case as a test that fails without its part of this:

- a replica whose address led back to the old primary was served 15 more $0.10 calls on a key with $0.50
  left; it is now refused, and so is a new process in its place;
- two replicas that visited the old primary one after the other, never together, confirmed it with the
  first one's books: $4 billed on a $2 key, and a key revoked on the other server answered 200. Now the
  first visitor's write-back does not count when the second arrives;
- a replica that was replaced by a new process on the new server, and then returned to the old one with
  the others, was shut out there for good. It is served;
- a replica that lost its volume opened, on an empty second server, a round with the number it had used
  on the first. The replica that kept its store then took both servers for current: a revoked key
  answered 200 and $4.10 was billed on a $2 key. The number is now above the clock, and it is refused.

Three more rules close what the round alone left open:

- **A process that remembers no generation believes no round it finds.** A lost volume, a first start and
  `persistence` off all look the same: the store holds no generation. Such a process asks for a round of
  its own (`fresh`), above every generation the server has seen and above its clock. On the server the
  others are on, they join it within a report or two, and until then every virtual key is refused there:
  up to about a second, each time such a process starts. **If another replica is down at that moment,
  every key is refused on all of them until it is back**, as after a Redis that lost its data. With
  `persistence` on that takes a lost volume and a second fault; with it off, any restart while another
  pod is down. On a server the others have left, they never come, and it serves nothing. A generation
  the store could not take is written again on every report.

  Letting such a process join a round in which it sees another replica report was built and withdrawn.
  It kept the others serving, but the process's lost predecessor may have written back on another
  server, and a replica that later moved there completed that server's round: $3.60 was billed on a $2
  key and a revoked key answered 200. Only a later generation, which every replica commits to before the
  state is confirmed, rules that out.
- **A replica follows its address.** Every 3 seconds it dials the address again. If another primary
  answers there than the one it is connected to, it leaves its connection, although that server still
  answers. So after a failover that moved the address, every replica is on the new server within seconds,
  and a revocation made there holds. A copy behind the address is not followed.
- **Every replica that was heard of counts, for a while.** The state is confirmed by as many replicas
  as the largest number that one in the round counts. A replica counts its own `FIRSTPASS_REPLICAS`, or
  the larger number that another one was told. It hears that number for as long as that one's last
  report is under 15 seconds old, and keeps it 15 seconds more: up to about 30 seconds after the last
  report, not counting time the server was away. While the number is being raised, the replicas still
  told the smaller one therefore wait, after Redis lost its data, for the new one they heard of:
  without this, $1.80 was billed on a $1 key. While it is being lowered, they wait that long for the one
  that is gone and then go on (measured: refused for 15.8 seconds when Redis lost its data 1 or 5
  seconds after the replica stopped, 10.8 seconds at 20, 1.8 seconds at 32; without the limit, for
  ever).
- **A replica that joined later is counted for two minutes.** Process names are ordered by when
  they joined. A larger number heard from a replica whose process joined after this one is kept for
  two minutes after that process stopped counting as reporting (so up to 2 minutes 15 seconds after
  its last report), not for 30 seconds. Time that Redis is away counts, unlike for the 30 seconds:
  after an outage of two minutes only those are left. The reason for keeping it: it was started with a newer
  number, so the number is being raised and it is not one that was scaled away. It is dropped
  sooner when that process says it is stopping (after SIGTERM, once its open requests are done) or
  when another process reports as that replica. Run: the new replica spent $1 of a $1 key, hung for
  35 seconds, and Redis came back empty; the two still told the smaller number refused the key until
  it returned. Before, they served it 10 more times. With two servers, the two told 2 moving and the
  one told 3 (joined last) staying: $2.00 billed on a $2 key, where it was $4.00.
  The cost: a new replica that is gone without having said so is waited for, when the state has to
  be confirmed again within those two minutes, until they are over. Without saying so go one that
  exits at start, one that is killed, one whose open requests outlast its grace period, and one
  stopped while Redis was away. Run: a new replica joined and exited at once, Redis lost its data 45
  seconds later, and the key was refused for 90 seconds, where it was 1.3. The longest measured,
  from Redis coming back: 122 seconds, where it was 17.

Run against Redis Sentinel on one machine: a primary and its copy, the primary frozen, the copy promoted
by Sentinel, the address moved, the old primary woken up as a second primary. $2.00 was billed on a $2
key and a key revoked after the failover was refused by both replicas.

What this does not cover:

- **Until a replica has followed its address** (up to 3 seconds, longer if the address cannot be dialed),
  it serves from the server it is on. Where every replica was told the same `FIRSTPASS_REPLICAS`,
  nothing is spent twice, because the new server is not confirmed without it, and a revocation holds
  from the moment `firstpass key revoke` exits 0: it waits up to 8 seconds for every replica to arrive
  and save it, and exits 1 if not all have.
- **Two primaries while `FIRSTPASS_REPLICAS` differs between replicas.** Replicas told the smaller
  number that move to a new server forget, after the time above, a replica told the larger number that
  stayed on the old one. The new server is then confirmed without it and both serve. Measured: $4.00
  billed on a $2 key, and `key revoke` exited 0 while the replica on the old server answered 200. Do not
  change `FIRSTPASS_REPLICAS` during a failover, and finish the rollout before the next one. (A
  replica that joined after the ones that moved is counted for two minutes, see above: $2.00 in that
  time. One that joined before them, or that has been silent for longer, is forgotten: $4.00, and
  `key revoke` exits 0 while it answers 200.)
- **A new replica that the others have not heard of yet.** While `FIRSTPASS_REPLICAS` is being
  raised, a replica told the larger number that has not yet written back, or that the others have
  not heard of in a report (they report every second), is not waited for by the ones still told
  the smaller number if Redis loses its data in that moment. Nor is it by a process that has
  restarted, still told the smaller number, after the new one joined: to that process the new one
  is the older, and is kept only for the 30 seconds above (run: both older replicas restarted, the
  new one hung for 35 seconds, Redis came back empty, $1.80 billed on a $1 key, as before this
  change). Nor is one that is down for an ordinary restart for longer than that, or silent for more
  than two minutes. What it spent today is missing until it writes back.
- **Two replicas that leave, with Redis losing its data in between.** Not new, and not changed by
  the above. One of them writes back in the new round and is then stopped; its number stays in the
  round, which then waits for the other, which never comes. Run: a scale-up from 2 to 4 rolled
  back, and a scale-down from 4 to 2, with the loss between the two stops: every key was still
  refused after 170 seconds and more. Restarting the replicas that stayed did not end it. The
  window is the time between the two stops. It is ended by an operator, not automatically:
  `firstpass key forget-replica <ordinal>...` takes replicas that are gone out of the round
  (all or none; refused if one of them has reported in the last 15 seconds, which after a data
  loss says nothing about a replica that has not written back). It is the operator who then vouches
  that no other replica hangs: run with one that did, a $1 key was billed $1.60. Two automatic rules were built and
  withdrawn after being run: counting a replica's number only while it reports, and skipping one
  that said it was stopping. Each billed $1.60 on a $1 key where waiting billed $1.00, because a
  replica that left cannot be told from one that hangs, nor a restart from a rollback.
- **Clocks.** A new generation is above the clock of the server it is made on. A server whose clock is
  far ahead of the others' makes generations that a later round elsewhere does not exceed, and is then
  not seen as left behind. Keep the Redis servers' clocks synchronized.
- **A revocation is reported as in force only by replicas that report to the server it reached.**
  `firstpass key revoke` exits 1 when that server is not confirmed, when no replica reports to it, and
  when not all that report have saved it within 8 seconds. A server that everyone left still calls
  itself confirmed, and said "refused everywhere" before.
- **An address that leads to two primaries in turn** (a load balancer over both) has the replicas change
  sides and refuse keys. One address, one primary.
- **A call that was already reserved** on the old server ends there. Its replica carries the reservation
  and the cost to wherever it writes back next.
- **MCP tool lists, pins and sessions** have no generation: a server that was left behind answers with the
  ones it had.
- **Whoever can write to Redis** can set `fp:vk:gen`. A value that is no whole number counts as none. A
  very high one is believed and remembered by the replicas: see the runbook.

**Still: fence the old primary on failover** (stop it, make it a replica, or set `min-replicas-to-write 1`
so that a primary without a replica refuses writes). Tested with local servers and a local Sentinel
behind one address, not with a managed service.

## Limits

- Redis Cluster is not supported: scripts touch keys in several slots. Sentinel is not spoken to: the
  address has to move with the primary (a virtual IP, a Service, DNS), and the replicas follow it. Client certificates are not supported.
- `rediss://` is for `FIRSTPASS_REDIS_URL`. The `redis_url` of a challenger and of the caches takes
  `redis://` only.
- A Redis that may evict any key (`allkeys-*` with a memory limit) is refused, at startup and by every script,
  so also when it is reconfigured while it runs.
- Redis changes its `master_replid` also when it gets its first replica, and an hour after it lost its last one
  (`repl-backlog-ttl`). The proxies then write their part back as after a restart: keys are refused for a few
  seconds, or until a replica that is away returns.
- The binary needs the `redis-cache` feature. The container image has it; the release binaries do not.
- Every virtual-key request costs three round trips to Redis. Each may take up to a second, so one that gets
  slow answers can take three before it is sent or refused.
- The replicas that must report after Redis lost its state are those configured now. If one was scaled away
  earlier that day, what it spent that day is forgotten then. So is what a replica spent that was lost
  with its store and replaced, unless the snapshot has it.
- Tool-call receipts do not name their replica, so an audit cannot tell that one replica's tool chain is
  missing. Requests refused because Redis is away are counted and logged, not receipted.
- Redis losing its data clears tool pins, as a restart does with one replica.

## Rejected

**Redis as a cache over SQLite with polling.** A revocation would take a poll interval, and nothing would
hold the budget.

**Postgres.** A new dependency, for state that is small and mostly counters.

**Trusting Redis persistence.** `appendfsync everysec` loses up to a second, and nothing would report it.

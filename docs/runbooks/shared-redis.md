# Shared Redis runbook

For several replicas with virtual keys or the MCP gateway ([ADR 0025](../adr/0025-shared-state-for-replicas.md)).
`firstpass_shared_store_up` is 0 while virtual keys are refused. The log says which of two cases it is. The
replicas are then not ready (`/readyz` is 503), so a Service sends nothing to them. Leave them running: they
recover by themselves, and Redis needs them to report.

## "every virtual key is refused until these replicas have restored their part"

Redis restarted, or another server took its address. Each replica writes back its spend, keys and
revocations, and until all have, every virtual key gets a 503. With all replicas running this takes a few
seconds. The line lists the replica numbers that are missing (`replicas=1` is the pod `...-1`).

1. **If the replica can come back, start it.** With its own store, only spend that never reached a receipt
   is missing.
2. **If it is gone for good,** let go of it in one of two ways:
   - **Replace it:** start a replica with the same `FIRSTPASS_REPLICA_ID` and an empty store. On Kubernetes,
     delete the pod and its volume claim; the StatefulSet makes both again. **This deletes that replica's
     receipts**, so export them first if the volume can still be read.
   - **Run fewer:** lower `replicaCount` (or `FIRSTPASS_REPLICAS` on every replica, and restart them). This
     drops the highest numbers, so it helps only if the lost one is among them.

What is forgotten: what the lost replica spent on that UTC day, unless Redis came back with a snapshot that
has it. Key and team budgets can be passed by that much until 00:00 UTC. To stay under them, lower the caps
for the rest of the day (`firstpass key team-budget`). Keys and revocations are kept if any other replica
had copied them; check `firstpass key list`, and revoke again what `key revoke` had not reported as
saved by all replicas.

## "shared store: virtual keys are refused"

The line ends with the error. Redis gives no answer, or answers that it is a replica. Bring it back at the
same address. The proxies reconnect by themselves; restarting them is not needed. If the error says to
set `noeviction`, set `maxmemory-policy` to that.

If it says that another process registered as this replica, two processes have one `FIRSTPASS_REPLICA_ID`, or
two deployments share one Redis database. The earlier one stays not ready until you stop it. Do not restart
it as it is: it would shut out the other.

If you move to another server by hand, stop the old one or make it a replica (`REPLICAOF`) before the
new one takes the address, and do the same before moving back. If you do not, a replica that has written
back on the new server no longer believes the old one: it logs that redis "was left behind" and refuses every
virtual key there until **all** replicas have written their part back to it. So a replica that stays not
ready, waiting for the others, while the others serve, is talking to a different Redis than they are: fix its
address.

A replica dials its address again every 3 seconds and leaves a server that is no longer behind it, even one
that still answers. `firstpass key revoke` waits for that; if it still exits 1 with "NOT known to be in
force", run it again. If it keeps saying so, a replica's address still leads to the old server, or a
replica is down: every key is refused on the new server until it is back.

A pod that starts with an empty store (a lost volume, or `persistence` off) remembers no generation, so it
believes nothing it finds and asks every replica to write back again. Every virtual key is refused for up to
about a second each time such a pod starts, and **until every replica is up if one is down at that moment**.
If that one is gone for good, see "A replica is gone for good" below. With `persistence` on this takes a
lost volume; with it off, every restart does it. On a Redis with replicas, set `min-replicas-to-write 1`:
a primary that has lost its replicas then refuses writes by itself.

While `FIRSTPASS_REPLICAS` is being changed, each pod counts the largest number another pod was told, for
up to about 30 seconds after that pod last reported (time Redis was away does not count). So if Redis loses
its data during a scale-up, the old pods wait that long for the new one; during a scale-down, keys are
refused for up to about 16 seconds and then served. A new pod that had not reported yet, or that stays
silent longer, used to be forgotten after about 30 seconds. A pod that started after the ones that heard of
it is now counted for about two minutes after its last report (up to 2 minutes 15 seconds, and here time
Redis was away does count), unless it said it was stopping or was replaced.
What is left: a new pod the others have not yet heard of (they report every second), one they heard of
before they were themselves restarted with the old number, one that is down for a restart, and one silent
for more than two minutes are not waited for, and a spend cap can then be exceeded by what that pod had spent.

The other side of it: if a new pod is gone without having said so (it failed at start, was killed, had
requests open for longer than its grace period, or was stopped while Redis was away) and the state has to
be confirmed again within those two minutes (Redis lost its data, or a pod started with an empty store),
every virtual key is refused until they are over: 122 seconds at the longest, measured from Redis coming
back.

One case does not end by itself, and is older than this: two pods leave (a scale-down by two, or a scale-up
by two that is rolled back) and Redis loses its data between the two stops. The one that stopped last has
written back and is still counted, and the round waits for the other. Restarting the pods that stayed does
not help. It is not ended automatically, on purpose: from Redis, a pod that left cannot be told from one
that hangs and has spent, and two attempts to guess let a $1 key be billed $1.60.

When you know the pods are gone, say so, naming **every** ordinal that left, not only the one the log
names (the log names the one that never wrote back; the one that holds the round open is the one that did):

```
firstpass key forget-replica 2 3
```

Before you run it, check that every pod that is meant to exist is `Running` and ready. This is the step
that replaces the wait, and the wait is what protects a spend cap: if another pod hangs with spend it has
not written back, keys are served without it once it has been silent for two minutes. Run: a $1 key was
billed $1.60 that way. After Redis lost its data the command cannot see whether a pod is alive (the
heartbeats went with the data), so a pod you name is taken at your word.

It changes nothing and names the pod if one of them has reported in the last 15 seconds; a pod that was
just stopped is refused for that long. Keys are then served about 30 seconds after the last pod stopped if
the others read its goodbye, and up to about two minutes after the command if a pod was killed or its
goodbye was lost (measured: 15 s, 101 s and 120 s after the command). What a forgotten pod had spent today
is not restored, so a daily cap can be exceeded by that much: the same as for a replica that is gone for
good.
The log names the replica that is waited for; `/readyz` says only that the shared store waits for another
replica.
**Do not change `FIRSTPASS_REPLICAS` while Redis is failing over or restarting**, and let the rollout
finish first: with two primaries and pods told different numbers, both servers can serve and
`firstpass key revoke` can exit 0 while a pod on the old server still admits the key.

Keep the clocks of the Redis servers synchronized: a server whose clock is far ahead is not recognised as
left behind.

`firstpass key revoke` waits up to 8 seconds and exits 1 unless every replica that reports to the Redis it
reached has saved the revocation. Once it exits 0 the key is refused everywhere, provided every pod was told the same `FIRSTPASS_REPLICAS`. With no replica running that is expected: the revocation is in Redis and holds when they start.

Keys made about a second before Redis lost its data can be gone. Check `firstpass key list`.

## The Redis user

Give Firstpass a user of its own, limited to its keys and to the commands it sends. Put a long random
password in place of `PASSWORD`, and the same one in `FIRSTPASS_REDIS_URL` (`rediss://firstpass:...@host:6379/0`).

```
ACL SETUSER firstpass reset on >PASSWORD ~fp:* -@all +eval +info +time +select +get +set +del +incr +hget +hset +hsetnx +hincrby +hdel +hexists +hgetall +hkeys +hvals +zadd +zcard +zpopmin +zremrangebyscore +pexpire
```

Keep it across a restart (`ACL SAVE`, or the same line as `user firstpass ...` in the configuration). `INFO` is
needed: every script reads `run_id`, `master_replid`, the role and `maxmemory_policy` from it. The user limits what
a leaked URL can do to the rest of that Redis. It does not limit what it can do to virtual keys.

## Someone else could write to this Redis

Deleting what they wrote from Redis is not enough. Every replica copies keys and team caps into its own SQLite
store within a second or so, and writes them back after Redis loses its data. So a forged key comes back.

1. Change the password, and find out how they got in.
2. `firstpass key list`, and `firstpass key revoke` for every key you did not create. A revocation is copied
   too, and wins over any copy without one. Run it until it says that all running replicas have saved it.
   Revoke your own old keys again as well: someone may have removed their revocation.
3. A key can also have been altered (its caps, expiry, model list or secret hash). If you cannot rule it out,
   revoke them all and create new ones.
4. Set every team's cap again with `firstpass key team-budget`. Today's spend may have been lowered: until
   00:00 UTC, count on up to the whole cap being spent once more.
5. With the MCP gateway, run `firstpass mcp-repin <server_id>` and look at the tools that are listed next.
6. `GET fp:vk:gen` should be a few thousand times the number of failovers and restarts you have had. If it is
   near 9007199254740991, it was set: the replicas have remembered it, and once the numbers run out they
   refuse every virtual key with "unreadable value in redis: generation". Stop all replicas, run
   `DELETE FROM shared_store_seen` on each replica's store (`sqlite3 $FIRSTPASS_DB`), `DEL fp:vk:gen
   fp:vk:round` in Redis, and start them again.

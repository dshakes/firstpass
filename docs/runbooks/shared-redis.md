# Shared Redis runbook

For several replicas with virtual keys or the MCP gateway ([ADR 0025](../adr/0025-shared-state-for-replicas.md)).
`firstpass_shared_store_up` is 0 while virtual keys are refused. The log says which of two cases it is.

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

The line ends with the error. Redis gives no answer, or answers that it is a replica. Bring it back at the same address. The proxies
reconnect by themselves; restarting them is not needed.

If you move to another server by hand, stop the old one or make it a replica (`REPLICAOF`) before the
new one takes the address. Two primaries admit a key that was revoked on only one of them.

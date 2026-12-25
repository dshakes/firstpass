# Threat model

STRIDE analysis of Firstpass's trust boundaries, as the code actually
implements them today. Scope matches [`SECURITY.md`](../SECURITY.md): the
`firstpass-proxy` crate (proxy, gates, trace store, feedback/MCP/CLI), the
`firstpass-bench` code-execution sandbox, and `firstpass-core`. Firstpass is
**single-operator** today — no hosted multi-tenant plane exists (see
[ADR 0001](adr/0001-hosted-ga-architecture.md), which is `Proposed`, not
built).

## Assets

- **Provider API keys** (BYOK) — Anthropic/OpenAI credentials the operator's
  agent supplies per request.
- **The tamper-evident trace** — the SQLite hash chain that is Firstpass's
  audit product; its integrity is the thing customers are meant to be able to
  trust.
- **The served model output** — what actually reaches the caller; an attacker
  who can force a bad answer to pass a gate defeats the entire product thesis.
- **Host resources** — CPU/memory/disk on the machine running the proxy or
  bench harness, and (for the sandbox) the host OS itself.

## Entry points

| Entry point | Code | Who talks to it |
| --- | --- | --- |
| `POST /v1/messages` | `crates/firstpass-proxy/src/proxy.rs:82` | The operator's own agent (BYOK key on the request) |
| `GET /v1/capabilities`, `GET /healthz` | `proxy.rs:83-91` | Operator tooling, health checks |
| Feedback API (deferred verdicts) | `proxy.rs` (`append_deferred`) | Operator, post-hoc |
| `firstpass` CLI (`doctor`, `trace`, `calibrate`, `mcp`) | `crates/firstpass-proxy/src/bin/firstpass.rs` | Local operator / MCP client |
| Gate subprocess stdin | `crates/firstpass-proxy/src/subprocess.rs` | Proxy → operator-supplied gate binary |
| Sandbox exec | `crates/firstpass-bench/src/sandbox.rs` | Bench harness → `runsc`/`runc` running **model-generated code** |
| Outbound provider calls | `crates/firstpass-proxy/src/provider.rs` | Proxy → Anthropic/OpenAI, carrying the forwarded BYOK key |
| On-disk trace DB | `crates/firstpass-proxy/src/store.rs` | Background writer thread; anyone with filesystem access to the `.db` file |

## Trust boundaries × STRIDE

### 1. BYOK provider keys (per-request, in-flight)

The proxy reads `x-api-key` (Anthropic) / `Authorization: Bearer` (OpenAI)
straight off the inbound request (`provider.rs:117,218`) or an env var
fallback for local single-operator use (`config.rs:61-70`) and forwards it
to the built-in provider of that vendor, never to a `[[provider]]` unless it sets
`forward_caller_key`. An un-gated relay carries only the credential of the vendor it goes to
(`upstream.rs`). One case cannot be told apart: a bearer sent to `/v1/messages` with no `x-api-key`
is relayed to Anthropic, because that is how Claude OAuth authenticates. It is never written to the trace store, and a gate
subprocess never receives it (`subprocess.rs:11`: "A gate never gets the API
keys or anything beyond the candidate + request metadata it needs.").

| STRIDE | Risk | Mitigation in place | Residual risk |
| --- | --- | --- | --- |
| Spoofing | A caller impersonates a legitimate agent to spend the operator's provider budget | Opt-in tenant API-key auth (`FIRSTPASS_REQUIRE_AUTH=true`, ADR 0004 §D1); virtual-key mode (`FIRSTPASS_VIRTUAL_KEYS`) adds per-key budgets. Without auth, it trusts whatever key arrives on the request, same as calling the provider directly | Deploy Firstpass behind the same network boundary you'd put a raw provider call behind; auth defaults to off for single-operator installs |
| Information disclosure | Key leaks via logs, error responses, or the trace | Structured `tracing` logs never log the key; error responses are opaque (`error.rs:101`, "operators keep the diagnostic while clients get an opaque message"); trace records carry routing metadata and a salted prompt hash, not prompt text or credentials | A `Debug` derive added carelessly to a struct that transiently holds the key could leak it into a log line — no automated secret-scanning in CI today (tracked as a GA gap in ADR 0003) |
| Tampering | Key modified in flight | TLS is the operator's responsibility (ingress), not provided by Firstpass itself | Operator must terminate TLS in front of Firstpass; plaintext HTTP exposes the key on the wire |
| Repudiation | N/A — keys aren't tied to trace entries | — | — |

### 2. The on-disk SQLite trace store

Beside receipts, the store holds `budget_day`: per UTC day, tenant and payer, the USD spent. The payer is
`anon:{tenant}`, `nokey:{tenant}` or `key:<hash>`, a SHA-256 of `FIRSTPASS_PROMPT_SALT` and the caller's
provider key. The key itself is never stored. Someone who reads the file but not the salt cannot check
whether a key they hold was used; with the salt left unset they can, since the default is public. Rows of
past days go when the next day's spend is written.

Every decision is written as a link in a hash chain (`store.rs`): each row's
hash is `H(prev_hash || trace fields)`, starting from `GENESIS_HASH`, so
altering or deleting a row breaks every hash after it. The writer runs off a
**bounded** channel (`proxy.rs:66-69`) — the hot request path `try_send`s and
never blocks; a full or gone writer causes traces to be dropped with a
warning, not an OOM.

| STRIDE | Risk | Mitigation in place | Residual risk |
| --- | --- | --- | --- |
| Tampering | Operator (or an attacker with disk access) edits a past trace row | `firstpass verify` detects an edit by anyone who does not recompute the later hashes; `verify --checkpoint` also detects rewrites and truncation up to a published checkpoint | Detection, not prevention. Without a checkpoint held elsewhere, whoever controls the file can rewrite or truncate the chain undetected (see below) |
| Repudiation | Operator denies a decision was made | Hash-chained trace is designed to make this costly to fake | Anchoring is manual (`firstpass checkpoint`, published by the operator); records after the last checkpoint can still be forged |
| Denial of service | Trace writer starved (disk full, DB locked) blocks or crashes request serving | Bounded channel + load-shedding (`proxy.rs:66-69`) decouples the hot path; writer failures are logged, not fatal to serving | If the writer thread dies (`store.rs:107`, "trace writer: failed to load chain head, stopping"), traces stop being written until restart; each one lost is counted in `firstpass_traces_dropped_total`, which the shipped `FirstpassReceiptsLost` alert rule watches |
| Information disclosure | Trace DB contains request metadata (a prompt salt-keyed hash, not raw prompt text; token counts; routing decisions; costs). Full prompt/response content is **not** stored. | File lives on the operator's own disk under the operator's own permissions — no network exposure by Firstpass; prompt text is hashed with an operator-controlled salt (`prompt_salt`) before storage | No at-rest encryption of the trace DB; operator must supply disk-level encryption if required. The `/metrics` and `/panel` endpoints are unauthenticated by default (opt-in auth via `FIRSTPASS_REQUIRE_METRICS_AUTH` / `FIRSTPASS_REQUIRE_PANEL_AUTH`) — `/metrics` leaks route-shape and cost metadata but no prompt content |

#### What the chain proves and what it does not

- The chain alone detects accidental corruption, and edits by anyone who cannot
  (or did not) recompute the hashes after them. It does not cover an edit to the
  newest record, because nothing links to it yet.
- It does **not** stop the database holder from rewriting or truncating everything.
  Such a chain still verifies.
- A checkpoint (`firstpass checkpoint`) published somewhere the operator does not
  control alone closes that gap for everything up to the checkpoint. Check it with
  `firstpass verify --checkpoint '<line>'`. Nothing after it is covered.
- A receipt proves what Firstpass observed and what the provider **reported**
  serving, not which model the provider actually ran.
- With more than one replica there is one chain per replica, and each receipt names its
  replica and how many there are. `firstpass verify` over the set of exports names a chain
  that is missing, duplicated or mixed. It trusts the count the receipts state: a replica
  left out of every export, with the others stating a smaller count, passes unless a
  published manifest names it. A store does not start under another replica's identity.

### 3. Untrusted model-generated code (bench sandbox)

The coding-with-tests benchmark executes **model-generated code**, the
highest-risk input class in the system. [ADR 0002](adr/0002-bench-code-execution-sandbox.md)
governs this boundary explicitly.

| STRIDE | Risk | Mitigation in place | Residual risk |
| --- | --- | --- | --- |
| Elevation of privilege | Candidate code escapes its container to the host | Prefers `runsc` (gVisor, syscall-filtering user-space kernel); falls back to `runc` **only with a printed warning naming the weaker isolation** (ADR 0002 D2) | `runc`-only hosts (no gVisor available) run with process-namespace isolation only, not a security boundary against a determined kernel-exploit attacker — the ADR treats this as an accepted, disclosed gap, not a silent one |
| Denial of service | Candidate code spins forever or exhausts host resources | `--network none`, capability drop, resource caps (CPU/mem/pids), no host mounts (ADR 0002 D1); `TimedOut`/`Killed` outcomes are counted as gate fails, not silently dropped (ADR 0002 D3) | Resource caps are per-container; no cluster-wide concurrency cap on the bench harness itself |
| Tampering / spoofing of results | Candidate code tries to fake a passing test result | Sandbox is fail-**closed**: if the runtime is missing, the image is unavailable, or the fail-closed preflight doesn't demonstrate isolation, the harness **aborts** rather than falling back to running on the host (ADR 0002 D3) | Preflight only checks isolation, not that the specific test harness inside the container is itself uncompromised — trusts the container image build |

### 4. Operator-supplied gate code (subprocess / judge)

Gates are the second execution surface, but the trust direction is inverted
from the sandbox: the **gate program is operator-trusted**, and only the
**candidate** (model output) it evaluates is untrusted.

| STRIDE | Risk | Mitigation in place | Residual risk |
| --- | --- | --- | --- |
| Tampering (command/argument injection) | Model output crafted to be interpreted as shell/CLI flags by the gate process | Candidate is passed as JSON **on stdin, never as an argv element** (`subprocess.rs:6-11`) — no shell string interpolation of model output | If an operator's *own* gate script naively `eval`s or shells out with stdin content, that's outside Firstpass's control surface |
| Denial of service | A gate hangs or errors repeatedly, stalling every request behind it | Per-gate timeout kills the child (`abstain`, reason `timeout`); an **error budget** auto-disables a gate that errors past its threshold and logs an ALARM (`gate.rs:143-192`) | `gate_health` is shared mutable state across all requests process-wide — flagged in ADR 0003 as a hosted/multi-tenant risk (one tenant's flaky gate could trip another's budget); not a concern in today's single-operator model |
| Elevation of privilege | Gate subprocess itself is malicious or compromised | None beyond OS process isolation — the gate runs with the same privileges as the proxy process | The gate command is 100% operator-configured and operator-trusted by design (SPEC §8); Firstpass does not sandbox gate *processes* the way it sandboxes bench *candidates* |

### 5. Multi-tenant / hosted plane (future)

There is no hosted, multi-tenant deployment mode today. [ADR 0001](adr/0001-hosted-ga-architecture.md)
proposes one (cloud + KMS-backed envelope encryption for keys, per-tenant
isolation) but it is **not implemented** — encryption-at-rest via KMS is a
documented gap, not a shipped control (see
[`docs/compliance/soc2-controls.md`](compliance/soc2-controls.md)). Anyone
running Firstpass today is running it single-tenant, on their own
infrastructure, under their own trust.

### 6. Request capacity and spend caps

Anyone who can reach the listener can try to hold its capacity or spend its budget.

| STRIDE | Risk | Mitigation in place | Residual risk |
| --- | --- | --- | --- |
| Denial of service | Clients that leave, or a vendor that hangs, hold every request slot | A call whose client left ends after `FIRSTPASS_DISCONNECT_GRACE_SECS` (default 30); a request body must arrive within `FIRSTPASS_BODY_TIMEOUT_SECS` (default 60) or gets a 408; buffered relays end after 600 s; `/metrics` has its own limit; `/readyz` answers 503 once every slot has been held for the stuck threshold | With authentication off, clients that send headers and no body can occupy slots for one body time limit at a time, and repeat. A front proxy or a per-client connection limit is the control |
| Denial of service | One caller uses up a cap others share | The day cap is reserved before each call and settled after; calls with no credential are metered in their own `nokey:{tenant}` bucket, so they cannot refuse paid traffic | Reservations are worst-case, so abandoned or lost calls are charged in full to the bucket they share. Gate spend is charged after the fact and can pass a cap. Caps are per process: N replicas each enforce cap/N, and changing N during a day can allow up to twice `per_day_usd` that day |
| Tampering | A restart or crash resets the day cap | Settled spend is stored and read back at start; open reservations are not stored | A kill can lose the last moments of settled spend and any call still in flight |

### 7. The Redis that replicas share (ADR 0025)

With virtual keys or the MCP gateway on several replicas, `FIRSTPASS_REDIS_URL` names a Redis that
decides who may spend how much. It is part of the trusted base.

It holds: key ids with their team, caps, limits, model list, label and dates; the **SHA-256 of each
key's secret** (256 random bits, so not guessable from the hash); revocations and team caps; amounts
spent and reserved per key and team; MCP tool names, input schemas and definition hashes; and the
SHA-256 of MCP session ids with their tenant. It never holds a key's secret, a provider or MCP
credential, a prompt, an answer or tool arguments.

| STRIDE | Risk | Mitigation in place | Residual risk |
| --- | --- | --- | --- |
| Elevation of privilege | Someone who can write to it creates a key, raises a cap, undoes a revocation or clears a tool pin | None in Firstpass: values are not signed | Full control of virtual keys. **It outlives Redis:** each replica copies forged keys and team caps into its own SQLite store within about a second, and writes them back when Redis loses its data. Clearing Redis is not a cleanup; the forged keys have to be revoked ([steps](runbooks/shared-redis.md#someone-else-could-write-to-this-redis)). A password, TLS, a private network, a database of its own and a [Redis user](runbooks/shared-redis.md#the-redis-user) limited to `fp:*` and the commands used are the operator's job. The chart adds a NetworkPolicy for a Redis in the same namespace only if `redis.networkPolicy.podLabels` is set |
| Tampering | It restarts empty or from an old snapshot, reviving a revoked key or forgetting spend | The server's `run_id` and `master_replid` are checked by every script; after a change keys are refused until every replica has written back its spend, reservations, keys and revocations | A revocation or a new key made less than about a second before the loss, and not yet copied by any replica, is gone: `key revoke` says how many have it. A replica lost at the same moment returns with its receipts and any reservation still in the snapshot |
| Elevation of privilege | A failover leaves two primaries: one that is cut off from the others but reachable by a replica keeps admitting a key revoked on the other, and allows the budget twice | A write-back counts only in a round whose generation exists on one server; a replica commits to it in memory and in its store before it counts, and sends it with every script. A server with an earlier generation is unconfirmed from that call on, with every earlier write-back void, until every replica has written back in a new round. A demoted or dead server is left, also for reads, and one that was demoted and promoted again is not believed until every replica has written back | A process with an empty store believes no round it finds and asks for a new one. The servers' clocks must be synchronized. A replica dials its address again every 3 seconds and follows it; until it has, a key revoked through the new primary still works on the old one. Fence the old primary (stop, demote, or `min-replicas-to-write 1`) |
| Information disclosure | Someone reads it, or the connection to it | Hashes only, no request content. The URL is read from the environment and never logged with its credentials. `rediss://` encrypts the connection and always checks the certificate; the proxy warns when a plain one leaves the machine | Whoever can read Redis sees team names, labels, spend and tool schemas. **Without TLS the password and all state cross the network in clear, and anyone on the path can take over virtual keys**: use `rediss://`, loopback plus a TLS sidecar, or an encrypted network |
| Elevation of privilege | A key holder asks for an amount no counter can hold, timed for a Redis outage, so that a cap is lost with it | Refused before anything is counted if it exceeds a cap; counters saturate, never go below zero, and spend is kept apart from reservations | None known |
| Tampering | It is told to evict (`allkeys-*`) and deletes spend, revocations or tool pins | Every script refuses to run on it | What it evicted under a policy that was set and reverted between two requests is not noticed |
| Denial of service | It is down or slow | A call is given up after a second, and a request makes up to three; nothing reaches a provider. `firstpass_shared_store_up` and, with virtual keys, `/readyz` show it. What one MCP server can store per tenant is limited to 1 MiB | All virtual-key and MCP traffic stops until it is back. After a restart, one missing replica keeps keys refused; the log names it ([runbook](runbooks/shared-redis.md)) |

### 8. Text shown before it is verified (`stream = "window"`)

In window mode a client reads the first rung's answer while it is produced, and the gates run at the
end. A failure after text was released ends the stream with an error event and is recorded and counted
as a served failure. The mode is off by default and is refused on a route with a blocking guard gate.
The residual risk is the point of the mode: a client can act on text that then fails its gates.

### 9. Release artifacts

Release files and the container image are configured to carry GitHub artifact attestations and an
SBOM. No release has been cut with that configuration yet, so the attestations are **unproven** until
one is, and a user who does not verify them gets no protection from them.

## Summary table

| Trust boundary | Primary risk | Status |
| --- | --- | --- |
| BYOK keys in flight | Leak via logs/errors | Mitigated (opaque errors, no key in trace); TLS is operator's job |
| Trace store on disk | Silent tamper / silent writer death | Tamper *detected* via hash chain (within the limits above); lost receipts are counted and have an alert rule |
| Bench sandbox | Container escape | Fail-closed + gVisor-preferred; `runc` fallback is a disclosed, not eliminated, gap |
| Gate subprocess | Injection via candidate | Stdin-only contract closes the injection vector; gate binary itself is operator-trusted |
| Gate error budget | Cross-tenant DoS | Not a live risk single-tenant; would need per-tenant budgets before multi-tenant GA |
| Request capacity | Slots held by absent clients | Bounded by grace and body time limits; headers-only clients still need a front proxy when authentication is off |
| Spend caps | A shared cap used up, or passed | Reserved before each call; per process (virtual-key caps are shared through Redis), and gate spend is charged afterwards |
| Redis shared by replicas | Whoever writes to it controls virtual keys | Fails closed when unreachable, restarted or set to evict; access control is operator's job |
| Window streaming | Text read before its gates ran | Opt-in; failures are recorded and counted, not prevented |
| Release artifacts | A tampered binary or image | Attestations and SBOM configured, not yet proven by a release |
| Multi-tenant / hosted plane | Everything above, at higher stakes | Does not exist — ADR 0001 proposed, not built |

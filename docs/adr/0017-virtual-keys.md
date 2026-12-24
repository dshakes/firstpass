# ADR 0017 — Virtual keys: per-key, per-team budgeted access to the operator's provider keys

- **Status:** Accepted (2026-12-15). Implemented in #294 and #297 as an experimental, default-off
  feature; the implementation notes at the end record what was built and override this text where
  they differ.
- **Extended by:** ADR 0023, for more than one replica. What this ADR says of one process holds without it.
- **Amends:** ADR 0004 §D1 (a second key kind on the same middleware) and §D5 (stated: nothing new is
  stored). **Relates:** ADR 0004 §D2/§D3/§D4/§D6/§D7, ADR 0006 (dialect-scoped credentials), ADR 0014
  (challenger ladders).
- **Gate:** default-off (`FIRSTPASS_VIRTUAL_KEYS=1`). Experimental until the ADR 0004 §D7 external
  review covers it. It is built on `tenant_auth`, which has not had that review yet
  (`tenant_auth.rs:3-8`).

## Trust boundary (read first)

A virtual key (VK) lets a caller spend the **operator's** provider accounts. The server's environment
keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, every `[[provider]] api_key_env`) are
the asset. With VK mode on, operator credentials enter a request at **exactly one place**: the auth
middleware. They are injected after the VK is verified, its models are checked and its budget is
admitted. Every credential the caller sent is removed at the same point, before any handler runs.
Nothing new is secret at rest: the store holds a hash of each VK secret, never a provider key.

```
caller --(vk_<id>.<secret>)--> auth_middleware ── verify ─ revoked/expired ─ rps ─ budget admit
                                    │ strip: authorization, x-api-key, x-goog-api-key,
                                    │        x-firstpass-key, ?key=
                                    │ inject: operator key for this inbound path only
                                    ▼
                    handlers (observe + enforce, unchanged credential logic) ──> upstream
                                    │
                    emit_trace(): stamp Trace.key_id, debit key + team ledgers, offer_trace
```

## Context

- Tenant auth exists and is default-off. `<tenant>.<secret>` keys are verified with Argon2id inside
  `spawn_blocking`. An unknown tenant still costs one decoy verify. A Bearer credential is removed
  once it has been used as the tenant key (`tenant_auth.rs:116-132`, `156-194`, `185-189`). There is
  **no verification cache**: every request pays a full Argon2 verify. ADR 0004 §D1's "failed lookups
  are rate-limited" is **not implemented**. I found no code for it.
- Provider credentials come from the caller (BYOK), scoped by dialect. `Auth::from_headers`
  (`provider.rs:267-350`) reads `x-api-key`, Bearer and `x-goog-api-key` from the request. It also
  **falls back to the server's `OPENAI_API_KEY`** (`provider.rs:287,292,299`), and Anthropic rungs fall
  back to an ambient `ANTHROPIC_API_KEY` (`provider.rs:529,761`). So today, enforce traffic with auth
  on can already spend the operator's OpenAI and Anthropic keys, with no budget. Observe passthrough
  forwards only the caller's allow-listed headers (`upstream.rs:14-40`, `134-166`).
- `[[provider]]` blocks without `api_key_env` receive the caller's key (`resolve_api_key`,
  `provider.rs:505-513`; `anthropic_credential`, `provider.rs:537-558`). Built-in OpenAI-compatible
  hosts always use their own environment key (`provider.rs:2076-2086`). There is **no built-in Gemini
  provider** (`provider.rs:2056-2126`).
- Spend metering exists only for observe-mode BYOK. `ByokMeter` (`byok.rs:137-221`) keeps a per-key
  daily ledger in memory with reservations and a receipt chain per key per day. It is wired at
  `proxy.rs:3963`, `5669` and `6555`, and debits at `4185` and `4485`. It is reset by a restart
  (`byok.rs:133-135`). Enforce paths have only a per-request cap (`router.rs:514-520`).
  `[budget] per_session_usd` is parsed (`core/config.rs:627`) but **used nowhere**.
- Every trace goes through `offer_trace` (`proxy.rs:452`). It is called from 4 places: cache hit
  `3074`, enforce `3350`, observe stream `4188`, observe buffered `4488`. Optional trace fields that
  are absent are left out of serialization, so earlier hashes do not change
  (`Trace.experiment`, `trace.rs:239-242`; `route_ix`, `trace.rs:212-213`).
- The owner has decided: VKs map onto the server's existing provider keys, no provider secrets are
  stored, per-key and per-team daily USD caps are mandatory, and a team is a tenant.

## Decision

### D1 — Key format, storage, verification

- **Format:** `vk_<16 lowercase hex>.<64 lowercase hex>`. The id is 64 bits and not secret. The
  secret is 256 bits from `OsRng` (already used at `tenant_auth.rs:141`).
- **Storage:** two new tables in the existing SQLite store. They are created in `store::migrate`
  (`store.rs:151-240`) with the same `CREATE … IF NOT EXISTS` / checked `ALTER` pattern.

```sql
CREATE TABLE IF NOT EXISTS virtual_keys (
  key_id        TEXT PRIMARY KEY,          -- "vk_<16hex>"
  tenant        TEXT NOT NULL,             -- the team
  secret_hash   TEXT NOT NULL,             -- see OQ1
  daily_usd     REAL NOT NULL CHECK (daily_usd > 0),
  rps           INTEGER,                   -- NULL = the serving default (20 rps; see implementation notes)
  max_inflight  INTEGER NOT NULL DEFAULT 8 CHECK (max_inflight > 0),
  allowed_models TEXT NOT NULL DEFAULT '[]', -- JSON array; [] = any
  label         TEXT,
  created_at    TEXT NOT NULL,
  expires_at    TEXT,                      -- RFC 3339 UTC, NULL = never
  revoked_at    TEXT
);
CREATE TABLE IF NOT EXISTS virtual_key_teams (
  tenant    TEXT PRIMARY KEY,
  daily_usd REAL NOT NULL CHECK (daily_usd > 0)
);
-- traces gain an indexed copy of Trace.key_id for the boot re-seed (D4):
ALTER TABLE traces ADD COLUMN key_id TEXT;   -- guarded by PRAGMA table_info, as store.rs:209-238
CREATE INDEX IF NOT EXISTS traces_key_ts_idx ON traces(key_id, ts) WHERE key_id IS NOT NULL;
```

- **Verification:** a new module `vk.rs` provides `VkStore::lookup(key_id)`. It runs one indexed
  `SELECT` over a long-lived read connection behind `spawn_blocking`. **Every request does the lookup,
  whether the id exists or not**, then one hash comparison: against the stored hash, or against a
  fixed decoy when the id is unknown. This keeps the existence-timing rule of `tenant_auth.rs:127-131`.
  Because the row is read on every request, revocation and expiry take effect on the next request.
  Unknown id, wrong secret, revoked and expired all return the same opaque `401`
  (`ProxyError::Unauthorized`, `error.rs:39`).
- **Open question OQ1, hash function. Recommendation: SHA-256 plus a constant-time compare (`subtle`,
  already vetted in ADR 0004), not Argon2id.** Argon2 slows down guessing of *low-entropy, human-chosen*
  secrets. A VK secret is 256 random bits, so a stolen hash cannot be brute-forced either way. Each
  Argon2 verify takes milliseconds of CPU and about 19 MiB, and there is no cache. That makes
  `vk_`-prefixed garbage a cheap way to burn the server's CPU and blocking pool, and the only limit
  today is the global concurrency cap (`proxy.rs:721`). SHA-256 removes both the DoS and the need for a
  cache. If the owner keeps Argon2id to match §D1, add two things: (a) a positive-only cache keyed by
  `sha256(presented key)` whose entries still re-read the row on every request, and (b) a semaphore
  sized to the CPU count around verifies. Do not cache failures, because that is an unbounded memory
  map.
- **Where the key is read:** in VK mode the middleware looks at `x-firstpass-key`, then
  `Authorization: Bearer`, then `x-api-key`, then `x-goog-api-key`, then `?key=`, and takes the first
  value that starts with `vk_`. This lets an unmodified SDK use a VK as its `*_API_KEY`. Two different
  `vk_` values in one request → `401`. If VK mode is on, any tenant id in `FIRSTPASS_TENANT_KEYS` that
  starts with `vk_` is a startup error, because it would collide with the VK prefix.
- **OQ2. Recommendation: in VK mode, the model-call routes accept only VKs.** Those routes are
  `/v1/messages`, `/v1/messages/count_tokens`, `/v1/chat/completions`, `/v1/responses` and
  `/v1beta/models/*`. A legacy `<tenant>.<secret>` key gets `401` there and keeps working on
  `/v1/feedback`, `/v1/receipts`, `/v1/experiments`, `/v1/capabilities` and `/v1/models`. Without this,
  the environment-key fallbacks in Context let unbudgeted tenant-key traffic spend the operator's keys,
  and the "budgets are mandatory" decision is void.

### D2 — Credential strip and inject (question 1)

This is one function, `vk::rewrite_credentials(path, &mut Request, &OperatorKeys)`. It is called from
`auth_middleware` (`tenant_auth.rs:156`) after verification, before `next.run`.

1. **Strip, always and unconditionally:** the `authorization`, `x-api-key`, `x-goog-api-key` and
   `x-firstpass-key` headers, plus the `key` query parameter (the URI is rewritten). The query
   parameter matters: `gemini_generate_content` later copies `?key=` into `x-goog-api-key`
   (`proxy.rs:6285-6302`). With the parameter gone, that copy has nothing to copy.
2. **Inject by inbound path.** The operator keys are read once at config load into
   `ProxyConfig.operator_keys` via `from_lookup` (`config.rs:167`), so tests never touch process env.
   `Debug` redacts them.

| Inbound path | Header injected | Source env |
|---|---|---|
| `/v1/messages`, `/v1/messages/count_tokens` | `x-api-key` | `ANTHROPIC_API_KEY` |
| `/v1/chat/completions`, `/v1/responses` | `authorization: Bearer …` | `OPENAI_API_KEY` |
| `/v1beta/models/{model_action}` | `x-goog-api-key` | `GEMINI_API_KEY` |
| any other path | nothing | — |

3. **Missing key → `503 {"error":{"type":"upstream_credential_unavailable"}}`** before any upstream
   call. This needs a new `ProxyError` variant. The request is not forwarded.

Every code path downstream then sees the operator key as the "caller" credential, so no handler
changes are needed for credentials:

- **Observe:** `forward_anthropic` / `forward_anthropic_streaming` (`proxy.rs:3972,4034`),
  `forward_openai_path` / `forward_openai_streaming_path` (`proxy.rs:5678`; `upstream.rs:239-273`),
  `forward_gemini_path` / `forward_gemini_streaming_path` (`proxy.rs:6566,6611`),
  `count_tokens_passthrough` (`proxy.rs:1925`), and the Gemini non-generate relay
  (`proxy.rs:6321`). All of them forward only the allow-listed headers (`upstream.rs:14-20,134`), and
  those now hold the injected key.
- **Enforce:** `Auth::from_headers` in `enforce_pipeline` (`proxy.rs:3379`),
  `enforce_pipeline_openai_as` (`3475`), `enforce_pipeline_responses_native` (`6162`),
  `enforce_pipeline_gemini_as` (`6696`), and shadow (`2016`). Each reads the injected header. Gates
  that call models get the same `Auth` (`resolve_gates`, `proxy.rs:2685-2692`).
- **Cross-dialect rungs:**
  - OpenAI rungs on Anthropic or Gemini inbound read `OPENAI_API_KEY` from env (`provider.rs:287,299`).
  - Anthropic rungs on OpenAI inbound use the ambient key (`provider.rs:761`).
  - `[[provider]]` rungs with `api_key_env` always use their own key (`provider.rs:505-509,544-547`).
- **New startup rules in VK mode (fail closed, `ConfigError`):**
  - (a) `FIRSTPASS_REQUIRE_AUTH` must be on.
  - (b) every `[[provider]]` with `auth = api_key` must set `api_key_env`. Otherwise the injected
    operator key would be forwarded to a third-party `base_url` by the BYOK path
    (`provider.rs:511`, `552-555`).
  - (c) every rung of every enforce ladder and challenger ladder must resolve to a credential that is
    present: built-in `anthropic` → `ANTHROPIC_API_KEY`, built-in `openai` → `OPENAI_API_KEY`, else
    the provider's `api_key_env`. Bedrock and Vertex use their own credential chains and are exempt.
  - With (a)–(c), **no VK request can reach an upstream with the caller's credential, or with none.**

### D3 — Model allow-list (question 3)

`allowed_models` holds fully qualified ids (`anthropic/claude-haiku-4-5`). An entry may end in `*` as a
prefix glob. An empty list means any model. Before matching, both sides are normalised with
`firstpass_core::cost::split_rung` (drops `@effort` / `@batch`). The inbound `model` is qualified by
its dialect: `anthropic/` for `/v1/messages`, `openai/` for chat and responses, `gemini/` for the path
parameter.

**What is checked:** the set `{inbound model} ∪ matched_route.ladder ∪ matched_route.challenger.ladder`.
It is checked once per request, right after `route_for` and before any branch, in `messages`
(`proxy.rs:1956`), `chat_completions` (`5784`), `responses` (`5861`) and `gemini_generate_content`
(`6277`). A failure returns `403 model_not_allowed` and nothing is forwarded.

**Why that is enough:** whatever is served is a member of that set.

- Every observe fallback serves the inbound model:
  - `x-firstpass-mode: observe` (`proxy.rs:1978-1980`; the header wins per `1881-1883`)
  - guardrail demotion (`1984-1989`)
  - the rollout control arm (`2011-2042`)
  - the native-Responses fallback (`6079-6088`)
- Enforce serves ladder rungs.
- ADR 0014 serves challenger rungs. Paired mode and shadow run the same two ladders.

Checking the ladder matters because callers can steer which route matches through request features.
The **operator's own gate, prior and judge models are not checked**: the caller cannot choose them.
`count_tokens` is not checked and not budgeted, because it costs $0.

### D4 — Budgets: admission, debit, re-seed (question 2)

- **Ledger.** `vk::SpendMeter` is one `Mutex` holding the day number (UTC, `shadow::day_of`,
  `shadow.rs:19`), `keys: HashMap<key_id, Entry>` and `teams: HashMap<tenant, Entry>`. `Entry` is
  byok's `{spent, reserved, last_cost}` (`byok.rs:88-93`). Extract byok's `Ledger` admit/record
  arithmetic (`byok.rs:152-220`) into a shared struct instead of copying it. The roll is monotonic,
  as in `byok.rs:106-111`.
- **Admission** happens in the middleware, on model paths except count_tokens, under one lock for both
  ledgers. Refuse if any of these hold:
  - for either the key or the team, `committed >= cap`;
  - for either, `committed > 0 && committed + est > cap`;
  - the key's in-flight count is already `max_inflight`;
  - the team has no `virtual_key_teams` row. Fail closed: the team cap is mandatory.

  `committed = spent + reserved`. `est` is the key's last cost, else the team's, else the global last
  cost (byok's rule, `byok.rs:165-171`). A refusal is `402 budget_exceeded`, the same body shape as
  `byok.rs:256-259`, and nothing is forwarded. On success, the middleware reserves `est` on both
  ledgers and puts `Extension(Arc<vk::Grant>)` (key_id, tenant, reservation) into the request.
  Dropping the last `Arc` releases the reservation and decrements the in-flight count.
- **Debit.** A new `emit_trace(meter: &Meter, …, trace)` replaces the four direct `offer_trace` calls
  (`proxy.rs:3074,3350,4188,4488`). It sets `trace.key_id`, debits `trace.final_.total_cost_usd` to the
  key and the team, then calls `offer_trace`. `Meter` is
  `enum { None, Byok(byok::Admit), Vk(Arc<Grant>) }`. It replaces the existing
  `key: Option<byok::Admit>` parameter on the observe functions (`proxy.rs:4031,4096,4456`, and the
  OpenAI and Gemini variants). On enforce it is passed into `handle_enforce*` → `enforce_pipeline*` →
  `enforce_pipeline_inner`. It is moved into the spawned streaming task (`proxy.rs:2624`) and into the
  `SseTap` `on_done` closure (`proxy.rs:4045-4057`). That keeps the reservation alive until the stream's
  trace is written. **VK requests skip `byok_gate`** (`proxy.rs:4493-4504`); otherwise the injected
  operator key would be metered as a single BYOK key under `[budget] per_day_usd`.

| Case | Behaviour |
|---|---|
| Streaming (cost known at end) | Reservation held by the `Grant` inside the stream closure. Debit when `SseTap` fires `on_done`, including partial streams and client drops (`proxy.rs:4134-4155`). |
| Observe vs enforce | Same admission and the same `emit_trace`. |
| Upstream error | The error trace still goes through `emit_trace`. Its cost is 0 unless usage was billed before the failure (`proxy.rs:4116-4133`). The reservation is released on drop. |
| Error before any trace (bad body, `proxy.rs:3374-3378`) | No debit; the reservation is released on drop. |
| Native-Responses shape fallback | Enforce skips the trace (`proxy.rs:3348`). The passthrough it falls back to emits it with the same `Grant`, so it is debited exactly once. |
| Verified-cache hit | Admitted as usual. Debit $0 (`proxy.rs:188`). |
| Shadow, paired challenger, probe | **Not charged to the key.** These are operator-initiated and capped by their own ledgers (`ShadowLedger`; ADR 0014 `max_usd_per_day`). Documented. |

- **Day:** the UTC day of `trace.ts`. A stream that crosses midnight is debited to the current day.
- **Re-seed at boot** runs in `run::serve` before the listener starts, using the same builder the
  tests use:

```sql
SELECT key_id, tenant, total(json_extract(body,'$.final.total_cost_usd'))
FROM traces WHERE key_id IS NOT NULL AND ts >= ?1      -- ?1 = 'YYYY-MM-DD' of today, UTC
GROUP BY key_id, tenant;
```

  `json_extract` is already used in `store.rs:558`. The team total is the sum of its keys' totals.
- **OQ3. Recommendation: VK mode requires `FIRSTPASS_RECEIPTS=durable`.** In best-effort mode a full
  channel drops traces (`proxy.rs:467-470`). Their spend is then missing after a restart.
- **Bounded overshoot.** Let `c_max` be the largest cost one request can reach:
  - enforce: `per_request_usd` plus one rung, plus speculation (the check runs *before* the next rung,
    `router.rs:514-520`);
  - observe: `max_tokens × output price + input`.

  Then:
  - **key overshoot < `max_inflight × c_max`**;
  - **team overshoot < `Σ_active keys max_inflight × c_max`**;
  - after a crash, under-count ≤ in-flight at the crash × `c_max`.

  **OQ4. Recommendation: `max_inflight` default 8.** It is what turns the bound into a number.
- **Single replica only.** The ledger lives in process memory, so N replicas allow up to N× the cap. A
  shared ledger (Redis, as in ADR 0014 stage 2) is a follow-on. `firstpass doctor` states this.

### D5 — Rate limit, revocation, expiry, rotation, plaintext (question 4)

- **`rps`:** `Mutex<HashMap<key_id, (u32, Arc<governor::DefaultDirectRateLimiter>)>>`. It is rebuilt
  when a key's `rps` changes and checked in the middleware → `429` (`error.rs:48`). The tenant limiter
  (`proxy.rs:414-426`) still applies on top.
- **Revocation and expiry** are checked on every request against the row (D1). **A request already
  admitted runs to completion and is debited**; that includes a stream or an enforce escalation. The
  exposure after a revoke is at most `max_inflight × c_max` for that key.
- **Rotation:** `key create` a replacement, switch the caller over, `key revoke` the old one. Both keys
  are valid in between. Each key has its own cap, so a rotation loop multiplies per-key budget. The
  mandatory team cap is what bounds that.
- **Plaintext:** printed once to stdout by `firstpass key create`, and never stored, logged or
  returned again. The middleware logs `key_id` only. Tests capture `tracing` output and assert the
  secret never appears (T15).
- **DoS:** see OQ1. Malformed `vk_` values skip the database when their syntax is wrong; they get one
  decoy compare and a `401`.

### D6 — CLI (operator-only; filesystem access to `FIRSTPASS_DB` is the authorisation)

- `firstpass key team-budget <tenant> <usd>`
- `firstpass key create --tenant T --daily-usd X [--rps N] [--max-inflight N] [--models a,b*] [--expires 30d] [--label s]`
  — refuses if the team has no budget row; prints `vk_<id>.<secret>` once.
- `firstpass key revoke <key_id>`
- `firstpass key list [--tenant T] [--json]` — shows id, tenant, label, caps, today's spend (D4
  query), expiry and revoked state. Never shows a hash.

These are added to the dispatch table in `bin/firstpass.rs:96-117`.

### D7 — Receipt and hash chain (question 6)

- Add `Trace.key_id: Option<String>` with `#[serde(default, skip_serializing_if = "Option::is_none")]`,
  following `experiment` (`trace.rs:239-242`).
- Absent means the field is absent from the JSON, so every non-VK trace hashes byte-identically and
  the chain stays re-derivable (`hashchain.rs:37-69`). No `FEATURE_VERSION` bump: this is the
  established additive pattern. `store::insert` (`store.rs:377-393`) also writes the new `key_id`
  column.
- `key_id` is an identifier, not a secret: it alone does not authenticate. It is inside the hash, so
  an auditor can see which key spent. It is added to the `/v1/receipts` projection (`proxy.rs:777-826`).

### D8 — ADR 0004 invariants (question 5)

| ADR 0004 item | Preserved? | Mechanism |
|---|---|---|
| A never reads, influences or spends for B | Yes | A VK's tenant comes only from its stored row. Ledgers are keyed by key and by tenant. Every read stays tenant-scoped. |
| §D1 hashed at rest, constant-time, one verify, decoy, opaque 401 | Yes (hash function: OQ1) | D1. Failed-lookup rate limiting is still **not implemented**, as before this ADR. |
| §D2 tenant only from auth | Yes | Set from the `virtual_keys.tenant` row. Nothing is taken from the body or headers. |
| §D3 tenant-scoped reads, one global chain | Yes | No new cross-tenant read. The re-seed query is operator-scoped at boot. The chain is unchanged. |
| §D4 feedback ownership | Yes, at team granularity | The ownership check is per tenant. |
| §D5 store no provider keys | Yes | Operator keys stay in env. Only secret hashes are stored. Key custody (`key_custody.rs:1-8`) stays unwired. |
| §D6 per-tenant rate limit and spend; gate health per (tenant, gate) | Strengthened | Adds per-key rps, per-key and per-team daily caps. |
| §D7 isolation tests and external review | Required | T12 and T13 are added to the isolation suite. The experimental label stays until review. |

**New risks, accepted and named:**
- **(R1) A team can now spend the operator's provider accounts.** The only limits are the team and
  key caps plus the overshoot bound in D4, which grows N× with replicas.
- **(R2) Keys within a team are not isolated from each other.** They can read each other's receipts
  (`/v1/receipts` is tenant-scoped, `proxy.rs:763-764`), attach feedback to each other's traces, and
  move the team's calibration and experiments. A key is a spending principal, not an isolation
  boundary. Teams that need isolation use separate tenants.
- **(R3) The operator's keys now reach upstreams on behalf of many callers.** A provider-side ban or
  rate-limit caused by one team hits every team.

## Non-goals (question 7)

SSO; RBAC; admin UI or HTTP admin API; org hierarchy or nested teams; monthly or rolling budgets;
stored provider keys or per-key provider credentials; charging shadow or paired spend to keys;
multi-replica shared ledgers; key-scoped receipt reads.

## Test plan (question 8)

All tests go through `app(state)` with `tower::ServiceExt::oneshot` against in-process mock upstreams
(the pattern of `proxy.rs:12368`). `AppState` is built through the same builder as `run::serve`.

| # | Property | Mutation that must make it fail |
|---|---|---|
| T1 | For each of messages, count_tokens, chat, responses and Gemini generate/stream/countTokens, in both observe and enforce: the mock sees only the operator key, never caller decoys sent in `authorization`, `x-api-key`, `x-goog-api-key` or `?key=` | Drop any single header from the strip list; drop the `?key=` removal |
| T2 | Operator key missing for the path → `503`, mock receives zero requests | Inject an empty value instead of failing |
| T3 | Unknown id, wrong secret, revoked, expired → identical `401` body. A cfg(test) counter shows exactly one compare on each path | Early-return on unknown id; skip the revoked check |
| T4 | Revoked between two requests → second request `401` | Cache rows in memory |
| T5 | Key at cap → `402`, nothing forwarded | Skip key admission |
| T6 | Two keys of one team exhaust the team cap → third key `402` | Check only the key ledger |
| T7 | 32 concurrent requests on a key with `max_inflight=4` → ≤ 4 reach the mock | Remove the in-flight count |
| T8 | Restart: seeded traces at the cap → first request `402` | Skip the re-seed |
| T9 | Observe stream: reservation held until the stream ends; debit equals trace cost | Pass `Meter` by value to the handler only (drop before the stream ends) |
| T10 | Cache hit admitted, debit 0, `key_id` stamped | Stamp only on the `route_enforce` path |
| T11 | `allowed_models` denies a disallowed inbound model; an allowed inbound with a disallowed ladder or challenger rung; `x-firstpass-mode: observe` with a disallowed inbound → all `403`, mock untouched | Check only the inbound model; check only the ladder |
| T12 | VK of team A cannot read B's receipts or attach feedback to B's trace | Take the tenant from the request |
| T13 | VK mode: legacy tenant key on `/v1/messages` → `401`; on `/v1/receipts` → `200` (if OQ2 accepted) | Remove the route class check |
| T14 | Traces without VK hash identically to a golden pre-change trace; with VK the chain verifies | Serialize `key_id: null` |
| T15 | `key create` plus a request: captured logs never contain the secret | Log the presented key |
| T16 | Startup fails: VK without `REQUIRE_AUTH`; `[[provider]]` without `api_key_env`; a ladder rung with no credential | Remove any one validation |
| T17 | VK traffic is not refused by `byok_gate` under a low `[budget] per_day_usd` | Leave `byok_gate` on VK requests |
| T18 | Per-key `rps` → `429` | Skip the per-key limiter |

Run each mutation by hand once (repo habit 2) and note the result in the PR.

## Phasing (question 9) — each PR default-off and shippable

1. **PR 1 — data and CLI (no serving change).**
   - `firstpass-core/src/trace.rs`: `key_id`.
   - `store.rs`: tables, the `key_id` column and index, the insert column, the seed query.
   - New `vk.rs`: id/secret generation, hash, `VkStore`, team budgets.
   - `bin/firstpass.rs` and `cli.rs`: `key` subcommands.
   - `config.rs`: parse `FIRSTPASS_VIRTUAL_KEYS` and `operator_keys`. If the flag is set, refuse to
     start with "not yet enabled".
   - Tests T14, T15 (CLI half) and store unit tests.
2. **PR 2 — serving.**
   - `tenant_auth.rs`: VK branch, strip/inject, admission, `Grant`.
   - `vk.rs`: `SpendMeter`, rate limiters, `rewrite_credentials`, `check_models`.
   - `byok.rs`: extract the shared ledger.
   - `proxy.rs`:
     - `Meter` and `emit_trace` replace the 4 `offer_trace` sites;
     - thread `Meter` through observe and enforce;
     - model check in the 4 handlers;
     - skip `byok_gate` for VKs;
     - new `AppState.vk` field. Every hand-built test `AppState` gains `vk: None`, about 20 sites, for
       example `tenant_auth.rs:418-438`.
   - `error.rs`: `BudgetExceeded`, `ModelNotAllowed` and `CredentialUnavailable` variants.
   - `run.rs`: re-seed and the startup validations.
   - Tests T1–T13, T16–T18.
3. **PR 3 — operability.**
   - `cli.rs` `doctor`: VK requires auth; every provider has `api_key_env`; per-path operator keys;
     receipts durable; a single-replica warning; teams without a budget.
   - `key list` spend; `/v1/receipts` `key_id`; docs.

## Consequences

- **Positive:** a team can be given a key that works with an unmodified SDK and cannot exceed a daily
  dollar figure. Nothing secret is added at rest, and the audit trail attributes spend to a key.
- **Cost:** about 20 `proxy.rs` signatures gain a `Meter` parameter. A new hot-path SQLite read
  (indexed, about 0.1 ms) on every VK request.
- **Behaviour change only when the flag is on:** legacy tenant keys stop working on model routes
  (OQ2); custom providers must declare `api_key_env`.

## Alternatives considered

- **Admit and debit in `offer_trace` only, with no reservation.** Rejected: concurrent requests all
  pass a check nobody has paid for yet, so overshoot is unbounded.
- **Swap credentials per handler instead of once in the middleware.** Rejected: about 12 forwarding
  sites, and one missed path would leak or fail open. One choke point can be tested exhaustively (T1).
- **Stored per-key provider keys (ADR 0004 §D5).** Excluded by the owner's decision.
- **Reuse `ByokMeter` keyed by `vk:<id>`.** Rejected: it has no team composition, no re-seed and no
  in-flight bound. Its arithmetic is reused instead.
- **An in-memory key snapshot refreshed on a timer.** Rejected: revocation would lag by up to one
  refresh period.

## Implementation notes (PR 2)

Deviations and choices made while building the serving half. Each is fail-closed.

- **No ambient env keys in VK mode (design-review correction 4, overrides D2 "cross-dialect
  rungs").** `Auth.no_ambient` switches off the Anthropic provider's `ANTHROPIC_API_KEY` fallback,
  and `scoped_auth` drops the env-derived `openai_key` on Anthropic/Gemini inbound. Operator keys
  reach a rung only as the key injected for the inbound path, or through a provider's own
  `api_key_env` (incl. the built-in OpenAI-compatible hosts). A route with a built-in
  `anthropic`/`openai` rung on the other dialect's inbound is refused with `503
  upstream_credential_unavailable` before any upstream call (`enforce_auth`). Gemini-inbound
  enforce therefore needs `[[provider]]` rungs with `api_key_env`. Shadow, paired challenger and
  model-calling gates get the same scoped `Auth`: a cross-dialect one runs with no credential
  (it fails/abstains; it never borrows an ambient key).
- **Query scrub.** On model routes only `alt` survives (Gemini streaming needs `alt=sse`); every
  other parameter, including encoded spellings of `key` and `access_token`, is dropped. Other
  routes lose only `key`.
- **Gemini actions other than generate / countTokens** are relayed with no receipt today, so
  they would be unmetered spend: refused for VK requests with `400`.
- **Handler-level fail-closed.** In VK mode a model handler without an admitted `Grant` returns
  `401` (guards a path-classification drift between the middleware and the router).
- **D3 inbound model** is the body's `model` (Anthropic, Chat, Responses) or the path model
  (Gemini). A restricted key with an unparseable body is refused (`403`). `matched_route` is
  `route_for`'s result regardless of its mode.
- **D4.** The in-flight refusal shares the `402 budget_exceeded` body with both caps (one
  message, no figures). The boot re-seed adds spend only; it never sets an admission estimate.
  It also reads the durable spill file and runs before the trace writer starts draining it.
  OQ3 is enforced: VK mode requires `FIRSTPASS_RECEIPTS=durable`. `run::serve` warns that budgets
  are per process.
- **Grant threading.** `Option<Arc<vk::Grant>>` is passed through the observe entry points and
  every enforce pipeline; `vk::Meter` replaces the observe-side `Option<byok::Admit>`.
  `rewrite_credentials(&mut Request, &OperatorKeys)` derives the path from the request.
- **T3's compare counter** is thread-local and the middleware verifies in `spawn_blocking`, so
  the test calls `VkState::verify` on the test thread for the count and checks the HTTP bodies
  separately.
- **Not built here (PR 3):** `doctor` checks, `key_id` in the `/v1/receipts`
  projection, docs. Failed-lookup rate limiting is still not implemented (D8).

### Security-review fixes (PR 2, second pass)

- **Gemini path (finding 1).** The middleware class, the handler and the upstream URL all use the
  percent-DECODED `{model_action}`, through one validator (`gemini::split_model_action`): exactly
  `<model>:<action>`, each `[A-Za-z0-9._-]+`, else `400`. The URL appends it as one encoded path
  segment (`upstream::gemini_url`). This applies with VK mode off too.
- **No $0 streams (findings 2, 3).** A Responses stream is priced from `response.completed` /
  `response.incomplete` usage (also with VK mode off, where those receipts were $0). VK chat
  streams are sent `stream_options.include_usage = true`. The extra final chunk (empty `choices`
  plus `usage`) reaches the caller, because stripping it would break the byte-identical relay.
  Each VK request records a floor: body bytes as input tokens, plus the output cap
  (`max_tokens` / `max_completion_tokens` / `max_output_tokens` /
  `generationConfig.maxOutputTokens`, else `DEFAULT_MAX_OUTPUT_TOKENS` = 32 768) at the output
  rate. The floor is summed over the inbound model and every rung the request can reach; an
  unpriced model uses the table's top rates.
  - A served response without usable usage is debited `max(receipt + output-cap cost, floor,
    reservation)`. That covers a drop or cut before the final usage, a terminal event with no
    usage, and a $0 answer.
  - Upstream error responses and cache hits are debited what the receipt says.
  - The receipt keeps the measured cost; only the ledger uses the floor. A restart re-seeds from
    receipts, so it forgets the surcharge.
  - With no spend history the floor is reserved before forwarding, and a request it does not fit
    gets `402`.
  - `x-firstpass-mode: observe` stays honoured for VKs and is metered like any observe request.
- **Mixed built-in ladders (C1).** The enforce `Auth` in VK mode carries each built-in
  dialect's operator key from `config.operator_keys`, so the earlier "cross-dialect rung is a 503"
  note above no longer holds. Each provider client reads only its own field. Observe still
  forwards only the inbound dialect's injected key. Startup and request time share
  `vk::uncredentialed_rung`. An inbound path whose own operator key is unset is still a `503`,
  even if the ladder never calls that provider.
- **Server-side tools (finding 4).** These are refused with `400` before admission spend, using
  per-API allow-lists of client-executed tools (`vk::client_tools_only`). `mcp_servers`,
  `container` and `web_search_options` are refused too. `anthropic-beta` keeps only
  `vk::ALLOWED_ANTHROPIC_BETAS`.
- **Verification (finding 5).** Four pooled SQLite connections (the first free one wins) replace
  the single mutex. At most 64 verifications run at once; the excess gets `429` before any store
  read. There is no cache, so revocation is still seen by the next request.
- **Team names (finding 6).** Startup refuses a store team, whether it has a budget row or only
  keys, that is also a `FIRSTPASS_TENANT_KEYS` tenant. `key team-budget` / `key create` refuse
  such a name when the roster is readable from the same env vars.
- **Rate limit (finding 7).** The per-key limiter already covered count-tokens. A key with
  `rps` NULL now gets `DEFAULT_RPS` = 20, with no schema change.
- **Not covered by the floor:** judge-gate cost on enforce routes, a body that tokenizes above
  one token per byte, and shadow / paired-challenger evaluations. Those are budgeted per
  deployment (`[shadow]` / `max_usd_per_day`) and not debited to the key.

### Second review (PR 2, third pass)

One settlement rule replaces the "partial" and "$0 answer" special cases. Each upstream call is
recorded on the grant just before it is sent: `Meter::dispatch` at the observe forward sites,
and `router::call_rung` through `Auth.grant`. The call carries its model's floor. Settlement
charges the receipt plus the largest floors of dispatches that reported usage does not prove;
a cut stream proves none. "Unknown" is never $0.

- **Cancellation (A).** VK model handlers run on a spawned task (`tenant_auth::vk_auth`), so a
  disconnect cannot cancel the upstream call. The call completes and its receipt is written. A
  grant dropped without a receipt (a forgotten path) charges every floor it dispatched. A panic
  does not: release builds set `panic = "abort"` (`Cargo.toml`), so a panic ends the process and
  dispatched-but-unreceipted calls are forgotten when the ledger re-seeds from receipts
  (corrected in the third review; only unwinding debug/test builds run the drop).
  One that never dispatched (a 400/403/402 refusal) releases at $0, still without a receipt.
- **Errors count.** A rung that errored or timed out after dispatch is charged its floor. This
  includes a 4xx/5xx answer and a refused connection, because a provider may still bill a call
  it received.
- **Admission (C, D).** Each admission reserves `max(this key's last cost, Σ floors)`. The VK
  ledger refuses a reservation that does not fit what is left, even with nothing committed
  (`vk::overdraws`; BYOK's `Tally::refuses` is unchanged). A request whose worst case exceeds the
  whole daily cap can never be admitted. The 402 body says to send a smaller `max_tokens` or
  have the operator raise the cap.
- **Day roll (J).** A reservation remembers its UTC day. If it settles after the roll, today's
  ledger is charged the cost and keeps its own reservations.
- **Bodies (B).** A VK model body must be one JSON object with no duplicate key at any depth,
  also after unescaping, checked in the middleware before anything else. `vk::inspect` and
  `vk::floors` fail closed on anything they cannot read.
- **Off-path calls (E).** Skipped for VK requests: the probe, shadow evaluations and paired
  challengers. `shadow.rs` `may_spend` is unchanged, so its race remains for non-VK traffic.
- **Unpriceable (F).** Refused with 400:
  - a model the table cannot price, checked when the call is made (an observe inbound model
    included; a dated snapshot needs its own `[[price]]`);
  - a `service_tier` other than `auto` / `default` / `standard_only`;
  - Responses `previous_response_id`, `conversation` and `prompt`;
  - Gemini `cachedContent`;
  - any `file_id`, `file_url`, `fileData` or `fileUri`, a `url`/`file` `source`, or a non-`data:`
    `image_url`;
  - a `cache_control.ttl` other than `5m` (only the 5-minute write premium is priced).

  Inline base64 media is allowed. Schemas and tool arguments are not inspected.
- **Redirects (G).** `upstream::client_builder` (observe relay and enforce providers) follows no
  redirects. This applies with VK mode off too.
- **Verification (H).** A request waits up to `VERIFY_SLOT_WAIT` (50 ms) for one of the 64 slots
  before 429. The slot covers only the blocking lookup. Per-IP limiting is out of scope.
- **Team names (I).** The boot check runs on every start, against every store team.
- **Overshoot.** Per key and per team, admitted spend plus reservations never exceeds the cap,
  and a request costs at most its reservation, assuming:
  - input tokens ≤ body bytes;
  - output ≤ the declared cap, or `DEFAULT_MAX_OUTPUT_TOKENS` when none is sent (an OpenAI
    model's own maximum can be higher);
  - each model is called at most once per request;
  - judge and consistency gate calls are excluded (their known cost is in the receipt; a failed
    one is not floored).

  Beyond these assumptions the overshoot is at most `max_inflight` × the excess per request (per
  team: summed over its keys). A restart re-seeds from receipts, so floor surcharges are
  forgotten across restarts.
- **4xx and surcharge visibility.** A complete upstream 4xx answer, on observe (stream or not) or
  on an enforce rung, proves that call free, so its floor is dropped (`Grant::rejected`). 5xx,
  transport errors, timeouts and cut streams keep the floor. A 4xx is not failover-eligible, so
  an enforce request ends at the rejected rung. The daily ledger can exceed the sum of receipts
  by the floor surcharges. `firstpass_vk_floor_surcharge_usd_total` (a USD gauge, no labels) and
  a `warn!` naming the key id, receipt cost and surcharge are the reconciliation, and a restart
  re-seeds from receipts only.

### Third review (PR 2, fourth pass)

The request inspection is now allow-lists that fail closed (`vk::inspect`). This mode trades
compatibility for a hard cap: traffic it has not reviewed is refused, not metered. A softer
metering-only mode (admit everything, charge receipts, accept overshoot) is a possible follow-up
and is not built.

- **Top-level fields per inbound API.** Anything else is a 400 naming the field ("`x`: not
  available with virtual keys"). JSON `null` counts as absent. This closes the raw-carry path to
  OpenAI-compatible rungs (`provider::openai_wire_body` forwards the body as received).
  - Messages: `model messages system max_tokens temperature top_p top_k stop_sequences stream
    tools tool_choice metadata thinking service_tier`.
  - Chat: `model messages max_tokens max_completion_tokens temperature top_p stop seed
    frequency_penalty presence_penalty n stream stream_options tools tool_choice
    parallel_tool_calls response_format metadata user reasoning_effort service_tier store
    prompt_cache_key`.
  - Responses: `model input instructions max_output_tokens temperature top_p stream
    stream_options tools tool_choice parallel_tool_calls text reasoning metadata client_metadata
    user service_tier store include prompt_cache_key`.
  - Gemini: `contents systemInstruction generationConfig tools toolConfig safetySettings`.
  - One level down: `stream_options` {`include_usage include_obfuscation
    reasoning_summary_delivery`}, `reasoning` {`effort summary generate_summary`}, `thinking`
    {`type budget_tokens`}, `text` {`format verbosity`}, `generationConfig` {`temperature topP
    topK maxOutputTokens stopSequences candidateCount seed presencePenalty frequencyPenalty
    responseMimeType responseSchema responseJsonSchema thinkingConfig`}, `thinkingConfig`
    {`thinkingBudget includeThoughts thinkingLevel`}.
  - Values: `n` and `candidateCount` absent or 1; `store` absent or false; `include` only
    `reasoning.encrypted_content`; `service_tier` absent or `default` (Messages: `standard_only`,
    Anthropic's name for the standard tier; `auto` is refused because it may select priority).
    Responses `item_reference` input items are refused.
- **Gemini snake_case.** The Gemini API also accepts proto field names (`cached_content`,
  `file_data.file_uri`, `generation_config.max_output_tokens`, `candidate_count`). A VK Gemini
  body with any snake_case key is refused, except inside opaque subtrees (`args`, `response`,
  `parameters`, `parametersJsonSchema`, `responseSchema`, `responseJsonSchema`). The exemption is
  by key name at any depth; a misplaced opaque key is not a Gemini field and the API rejects it.
- **Thinking budgets in the floor.** Anthropic's `budget_tokens` is billed inside `max_tokens`;
  the floor uses the larger of the two, which covers interleaved thinking. Gemini's
  `thinkingBudget` is added to the output cap (`-1`, dynamic, adds 32,768), because nothing in the
  repo shows that Gemini counts thoughts inside `maxOutputTokens`.
- **Batch.** On an `@batch` rung only a refused submit is free. A 4xx while polling, fetching
  results, or an `errored` result comes after the provider accepted the batch, so the floor is
  kept (`AnthropicProvider::complete_batch`; `call_rung` no longer frees batch rejections).
- **MCP gateway.** A virtual key on `/mcp/*` gets the opaque 401 that a legacy key gets on a model
  route. It is refused before verification, so a valid and an unknown key look the same. Without
  a VK the request takes the tenant-key path as before.
- **Inline media.** Inline audio and video are refused on every dialect: part types `input_audio`,
  `audio`, `input_video`, `video`, `video_url`, and Gemini `inlineData` other than `image/*`,
  `application/pdf`, or `text/*`. Inline images stay. Each one adds 2,000 input tokens to the
  floor (`vk::IMAGE_INPUT_TOKENS`). This value was chosen, not derived: the repo has no
  image-token table. It is above Anthropic's ~1,600-token cap for a resized image.

#### Known limits

- Input-tier pricing above 200k prompt tokens is priced flat (the price table has one input rate
  per model).
- The 32,768-token default output cap, used when a request names none, can be exceeded by models
  whose default output limit is higher. Gemini's dynamic thinking, with no `thinkingConfig`, is
  not added.
- Provider-side client tools (`bash_*`, `text_editor_*`, Responses `shell`/`apply_patch`) add a
  hidden system prompt that the body bytes do not show.
- At shutdown, spawned VK request tasks are dropped and their grants are not settled. Re-seed at
  start uses receipts only, as with a panic.
- The floor counts body bytes as input tokens. Text is ~4 bytes per token, so it over-reserves
  input about 4x. Worked example: a 500 KB body with `max_tokens` 65,536 on a three-rung ladder
  of haiku-4-5 ($1/$5) → sonnet-5 ($3/$15) → opus-4-8 ($15/$75) reserves about $16
  (0.84 + 2.52 + 12.60). Running every rung would actually cost at most about $8.70. Against a $20
  daily cap, that leaves room for no second such request in flight.
- Ordinary agent traffic that is refused:
  - Codex default turns (hosted `web_search` tool; `service_tier: "priority"`);
  - Claude Code turns with web search, or with fields or beta flags outside the allow-lists
    (e.g. `context_management`);
  - Gemini CLI turns with Google Search grounding or URL context.

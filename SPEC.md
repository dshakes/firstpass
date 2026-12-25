# Firstpass — Founding Spec

**Version:** 0.1 (founding draft)
**Date:** 2026-07-07
**Status:** Draft for founder review
**One-liner:** Firstpass routes every LLM request to the cheapest model that **provably** clears your quality gate — verification-gated escalation with a full audit trail, learning your workload from its own verdicts.

> The cheapest model takes the **first pass** at every request — and either clears your
> gate (proven, not guessed) or the request escalates to the next tier. You pay up only
> when the proof says you must.

---

## 0. Positioning in one paragraph

Every model router on the market routes by **prediction**: a learned policy guesses which
model will answer well, sends the request there, and never checks. Firstpass routes by
**proof**: send the request to the cheapest plausible tier, run a real gate on the output
(tests, typecheck, schema, fresh-context judge), and escalate one rung only on gate
failure. Every decision is logged as an auditable trace, and those gate verdicts — ground
truth, not guesses — become the training signal that makes the routing policy smarter over
time. Prediction is a black box you have to trust. Proof is a receipt you can read.

---

## 0.1 Prior art & what's actually new (stated honestly)

The escalation *mechanism* is not novel, and the pitch must not pretend it is. The model-cascade
research literature established cheapest-first querying with a learned scorer that escalates on low
confidence, and a line of verifier/judge-driven deferral work has refined it since. The mechanism is
proven — and left un-productized. The standing academic critique of every cascade is that it has *no
reliability guarantee* and treats the deferral threshold as an unprincipled hyperparameter.

The competing products all route by **prediction**, deciding before generation and never checking the
output. **Predictive routers** learn a policy — from model internals, from eval data, or from
preference data — and call the single model it points to; they need retraining or re-evaluation for
every new model. **Black-box orchestrators** put a predictive head on a hidden state and compose
frontier models opaquely, with unpredictable per-request cost. **Model gateways** route on price and
uptime rules, not output quality — they are complements Firstpass sits on top of, not rivals. None of
them verify the output they actually served.

Firstpass's defensible novelty is **not** the cascade. It is three things no paper and no product
has put together:

1. **Tamper-evident audit** of every routing decision + gate verdict (§9) — the exact artifact
   black-box orchestrators cannot give a regulated buyer, and the transparency axis to win on.
2. **Outcome-feedback calibration** (§8.3, feedback API) — downstream ground truth ("did the tests
   pass an hour later?") flows back and auto-tunes the gate, answering the "no reliability guarantee"
   critique that every static cascade carries.
3. **Zero-retrain onboarding** — add a model as one ladder rung; the gate decides. Predictive routers
   structurally require retraining/re-eval per new frontier model, in a market shipping them monthly.

The founding bet stands on those three plus the wedge in §2 (agent/coding traffic, where gates are
cheap and objective). Pitched as a generic cheap-router, Firstpass loses to prior art; pitched as
the verified, auditable, self-correcting layer for agent fleets, it occupies ground no incumbent holds.

---

## 0.2 Agent-first by construction

Firstpass's primary user is not a human clicking a dashboard — it is an **agent** (a coding agent, a
CI bot, a subagent in a fleet). That is a design constraint on *every* surface, not a marketing line:

- **Product.** The data plane is a drop-in `base_url`. An agent adopts Firstpass by changing one
  environment variable and offboards by unsetting it — no SDK, no code change, no rebuild. The proxy
  is OpenAI/Anthropic wire-compatible so any agent that speaks those APIs already speaks Firstpass.
- **Components.** Every surface is machine-first and self-describing: config is declarative
  (TOML/JSON), traces are structured JSON with a re-derivable hash chain, verdicts are typed
  (`pass`/`fail`/`abstain` + score), errors are structured (never prose an agent must parse), and the
  feedback channel is a plain HTTP API. A **discovery endpoint** (`GET /v1/capabilities`) lets an agent
  learn the ladder, gates, modes, and limits at runtime, and an optional **MCP server** exposes traces,
  verdicts, and feedback as tools so an agent can inspect and correct its own routing.
- **Comms & docs.** Documentation is agent-consumable by default: [`llms.txt`](llms.txt) at the root,
  an [`AGENTS.md`](AGENTS.md) contributor/onboarding manifest, machine-readable schemas for the trace
  and config. A human-readable page is a rendering of the machine-readable source of truth, never the
  other way round.
- **Onboarding.** Self-serve and programmatic: point `base_url`, GET `/v1/capabilities`, start in
  `observe` mode (serve immediately, gate asynchronously) so nothing is at risk while the agent's own
  traffic teaches the router. No human in the setup loop.
- **Offboarding.** One env var, instantly reversible, zero lock-in at the data plane (§7.2). BYOK means
  the agent keeps its own provider relationship; there is nothing to migrate off.

Concretely: `GET /v1/capabilities`, the MCP server, `llms.txt`, and `AGENTS.md` are first-class M1/M2
deliverables, not afterthoughts. Where a choice is "nice human UI" vs "clean agent contract," the agent
contract wins and the UI renders it.

---

## 1. Problem

1. **Model spend is misallocated.** Agentic coding workloads send everything to a
   top-tier model because nobody can tell, per request, when a cheaper one would have
   sufficed. The cost delta between tiers is 10–30x; the fraction of requests that
   actually *need* the top tier is unknown — which is exactly the problem.
2. **Existing routers can't be trusted with quality.** Predictive routers (route-by-guess)
   have no feedback loop to catch their own mistakes; when they route down and the output
   is bad, the customer eats it silently. That's why adoption stalls: nobody puts a black
   box between their agent and their model.
3. **Nobody can answer "why did this request go to that model?"** Enterprises adopting AI
   need routing decisions to be explainable and auditable — for cost governance, for
   incident review, for compliance. No current router produces evidence.
4. **The feedback signal already exists and is thrown away.** Agent harnesses run tests,
   typechecks, and reviews constantly. Those verdicts are a free, ground-truth label for
   "was this model good enough for this task" — and today they evaporate.

## 2. Thesis

- **Verification-gated escalation beats predictive routing** wherever a gate exists,
  because it converts routing from a trust problem into an evidence problem.
- **Gates exist for code.** Agentic coding is the wedge market: tests, typecheck, lint,
  build, structured-output schemas, and diff review are all machine-checkable.
- **The trace log is the moat.** Every routed request emits a labeled example
  (*task features → tier tried → verdict → cost*). Competitors with predictive routers
  must synthesize training data; Firstpass's customers generate it as exhaust. v1's
  learned policy trains on v0's dogfood traces; v2's learned coordinator trains on v1's.
- **Deterministic first, learned second.** Anything deterministic logic can decide never
  goes to a model. The ladder, the budget caps, the gate execution — all deterministic.
  Learning enters only where judgment is required (which rung to *start* on), and only
  after shadow evaluation against logged traces.

## 3. Non-goals

- **Not a universal router.** v0–v1 target agentic/coding workloads where gates exist.
  Chat, creative writing, and open-ended Q&A have no gate; we do not pretend to serve
  them (observe-mode data collection only).
- **Not an inference provider or a reseller.** BYOK (bring your own keys). We never mark
  up tokens; we charge for the routing intelligence and the audit plane.
- **Not a trained-coordinator clone.** We do not start with offline RL / evolved
  coordinators (that is v2, gated on v1 traction and trace volume). Competing on learned
  coordination from day one is competing on a research lab's terms with none of their
  resources.
- **Not an eval platform.** Gates plug in; we ship reference gates, but building a
  general evals product is someone else's business.
- **Not an agent framework.** Firstpass sits *below* the harness (a base_url), never
  replaces it.

## 4. Who it's for (ICP, in order)

1. **AI-native dev-tool companies** running agent fleets (coding agents, CI agents,
   review bots) with real token bills and existing test gates. Pain: spend. Hook: verified
   savings at quality parity.
2. **Platform/infra teams at enterprises** adopting agentic coding. Pain: governance —
   "which model saw what, why, and what did it cost." Hook: the audit trail.
3. **Individual power users / small teams** running Claude Code, Codex, Gemini CLI and
   similar harnesses hard. Hook: OSS proxy, one env var, immediate savings dashboard.

First customer: **compass** (founder's own agent-config toolkit) routing its subagent
fleet. Second: **lantern** (production AI-infra workload). Dogfooding is the GTM seed and
the first trace dataset.

---

## 5. Core concepts (the domain model)

| Concept | Definition |
|---|---|
| **Rung** | One (provider, model) pair in an ordered ladder, cheapest first. |
| **Ladder** | Ordered list of rungs for a given route/task-kind. E.g. `haiku → sonnet → opus`. Cross-provider ladders are first-class. |
| **Gate** | A checker that examines a candidate response (or a task outcome) and returns a **Verdict**. Deterministic where possible; judge-model where not. |
| **Verdict** | `pass` / `fail` / `abstain` + score ∈ [0,1] + evidence. The atomic unit of ground truth. |
| **Attempt** | One request sent to one rung, with its gate verdicts. |
| **Trace** | The full record of a routed request: features, attempts, verdicts, costs, latencies, final outcome. Append-only, hash-chained. |
| **Policy** | The function `features → starting rung (+ escalation rules)`. v0: static config. v1: contextual bandit. v2: learned coordinator. |
| **Mode** | `enforce` (gate before serving, escalate on fail) or `observe` (serve immediately, gate asynchronously — verdicts feed learning only). |
| **Feedback** | A deferred verdict reported by the harness *after* serving (e.g. "the tests passed 40 s later"), attached to the trace via feedback API. |

### 5.1 The two gate scopes (important design decision)

Not all gates can run inside the proxy:

- **Inline gates** (request-scoped): run synchronously on a single candidate response
  before it is served. Examples: schema validation, lint-on-diff, fast judge. These power
  `enforce` mode.
- **Deferred gates** (task-scoped): the real outcome of a coding task — *do the tests
  pass after the agent applied the edits* — is only known later, in the harness, possibly
  spanning many completions. These arrive via the **Feedback API**: the harness (e.g. a
  compass hook) posts a verdict tied to a `session_id`/`trace_id`. Deferred verdicts
  cannot un-serve a response; they are the highest-quality training labels and can trigger
  *session-level* escalation ("this session's rung-0 attempts keep failing tests — start
  subsequent requests at rung 1").

This split is the honest answer to "you can't run `cargo test` in a proxy" — and the
Feedback API is what no predictive router has.

---

## 6. Product surface

### 6.1 The proxy (data plane)

- **Anthropic-compatible** `/v1/messages` and **OpenAI-compatible** `/v1/chat/completions`
  endpoints, plus `/v1/responses` (OpenAI Responses) and
  `/v1beta/models/{model}:generateContent` (Gemini). An experimental, default-off `POST /mcp/{server_id}`
  (§6.5) forwards MCP tool calls; it is not a model endpoint. `/v1/embeddings`,
  `/v1/responses/{id}` (with `/cancel` and `/input_items`) and `/v1/messages/batches` are relayed to
  their vendor without a ladder or a gate. An `{id}` outside `[A-Za-z0-9_-]{1,128}` is a 400. Embeddings
  are held to the session and day caps; a model with no price is a 400 and nothing is sent. Creating a
  batch, or a Responses request with `background: true`, is refused while a `[budget]` cap is set;
  otherwise its receipt has `ungated_reason = "batch_cost_unknown"` or `"background_cost_unknown"`, and
  spend reports, the panel and `GET /v1/receipts` count it apart (`cost_not_recorded`) instead of as
  $0. An embeddings call whose usage cannot be read is charged the pre-call estimate
  (`"embeddings_cost_estimated"`), also when the connection was lost after the request was sent. A harness adopts Firstpass by changing one base URL
  (`ANTHROPIC_BASE_URL=https://localhost:4130` or the hosted equivalent) — the same
  insertion pattern proven by compression/caching proxies.
- Transparent pass-through of everything the policy doesn't touch: tool definitions,
  system prompts, images, tool results. Firstpass rewrites exactly one thing: the
  `model` field (plus optional per-rung prompt adaptations in v2).
- **Streaming semantics:**
  - `observe` mode: stream through untouched; gates run asynchronously on the buffered
    copy; verdicts are recorded for learning. Zero added latency. This is the default
    onboarding mode and the permanent mode for ungated traffic.
  - `enforce` mode: response is buffered, gated, then served (re-chunked as a stream if
    the client requested streaming). Only sane for non-interactive traffic (subagents,
    batch, CI) or fast inline gates. Config chooses per route.
    `stream = "window"` sends text before the verdict, behind a held-back tail (§7.1a).
- Single static binary. Runs as a sidecar, a laptop daemon, or a hosted endpoint.

### 6.2 The feedback API

- `POST /v1/feedback` — `{ trace_id | session_id, gate_id, verdict, score?, evidence?,
  reporter }`. Authenticated per tenant. Idempotent.
- Reference reporters shipped day one: a **Claude Code hook** (compass), a **CI step**
  (GitHub Actions), and a **shell one-liner** (`firstpass report --gate tests --verdict
  pass`).

### 6.3 The control plane (paid, later)

- Dashboard: savings vs. baseline, escalation rates, gate precision, per-route
  cost/latency curves, trace explorer ("why did this request go there" → the receipt).
- Policy management: shadow → canary → live promotion for learned policies.
- Audit export: hash-chained trace log, retention controls, SIEM export.

### 6.4 The CLI

- `firstpass init` — scaffold config, detect harness, print the one env var.
- `firstpass bench` — the tier-clearance benchmark (§10) against your own repo/tasks.
- `firstpass traces` / `firstpass why <trace_id>` — local trace inspection.
- `firstpass gate test <gate_id>` — run a gate against a fixture.

### 6.5 The MCP gateway (experimental, default-off)

**Status.** Experimental and default-off behind `FIRSTPASS_MCP_GATEWAY=1`, pending external security
review. It is not yet recommended for production use with untrusted tenants. Design record:
`docs/adr/0018-mcp-gateway.md`.

**Endpoint.** `POST /mcp/{server_id}` carries MCP over Streamable HTTP. The route exists only when
`FIRSTPASS_MCP_GATEWAY=1` and at least one `[[mcp_server]]` is configured; otherwise it is 404.
`GET` and `DELETE` on the path are 405. A request is one JSON-RPC 2.0 object (no batches). The
methods forwarded are `tools/list`, `tools/call`, `subscriptions/listen`, `server/discover`,
`ping`, `initialize` and `notifications/initialized`; any other method is 404 with JSON-RPC code
`-32601`. A request with an `Origin` header is 403, because the gateway serves no browser clients.

**Auth.** The route sits behind the same tenant authentication as the model endpoints. The caller's
credential is not forwarded. The gateway sends one operator credential per upstream, read at startup
from the env var named by `auth_env` and placed in `auth_header`. Upstream requests carry only an
allow-list of headers (`content-type`, `accept`, `mcp-protocol-version`, `mcp-method`, `mcp-name`,
`mcp-param-*`, `mcp-session-id`), and the URL is the configured `url`, never anything from the
request. Redirects are not followed. The upstream's `WWW-Authenticate` is not relayed; an upstream
401 or 403 becomes 502 with `-32012`. Upstream addresses are checked when the connection is made,
not only when the config is parsed.

**Startup refusal.** With the gateway on, `FIRSTPASS_REQUIRE_AUTH` off and a non-loopback bind, the
process refuses to start (an open relay for the operator's MCP tokens). A server whose `auth_env` is
unset or empty, or whose `auth_header` is not a legal header name, also refuses startup.

**Policy for `tools/call`, first match decides.**
1. Tool not seen in a `tools/list` that passed through the gateway: denied `unknown_tool`.
2. Matches `deny_tools`: denied `deny_list`. 3. `allow_tools` set and no match: denied `not_allowed`.
4. Definition changed under `on_tool_change = "deny"`: denied `tool_changed`.
5. Arguments checked against the tool's `inputSchema`. A violation is a 200 result with
   `isError: true` and the call is not forwarded (receipt reason `schema_violation`). A schema using
   keywords the validator does not enforce is marked partial; with
   `on_unsupported_schema = "deny"` the call is denied `unsupported_schema`.
6. A receipt slot is reserved before the decision. With none free the call is denied
   `audit_backlog` (`-32013`) and nothing is forwarded.

Denials other than the schema case are HTTP 200 with JSON-RPC error `-32010` and
`data: {server_id, reason, rule}`. A result asking the client for input (`inputRequests`) is blocked
with `-32014` unless the method is listed in `input_requests`. Upstream failures are 502 `-32011`
(504 on a header timeout). A tool call is not retried.

**Receipt chain.** Tool calls are recorded in their own global hash chain, separate from the trace
chain (§9). One record per call that is forwarded or denied by policy. A receipt slot is reserved before the decision, so with none
free nothing is forwarded; the record is written when the outcome is known (at once for a denial; a
caller that disconnects first is recorded as `client_disconnected`). A call refused for capacity
(`audit_backlog`, `receipt_share`, `stream_limit`) is neither forwarded nor recorded. Serde field
names are the wire contract; unknown fields are rejected on read. Fields: `receipt_id`, `prev_hash`,
`tenant_id`, `key_id`, `session_id`, `ts`, `server_id`, `protocol_version`, `tool`, `args_hash`,
`args_bytes`, `tool_def_hash`, `schema_check` (`full`, `partial`, `skipped`), `decision`
(`forwarded`, `denied`), `deny_reason`, `deny_rule`, `upstream_status`, `outcome`, `is_error`,
`latency_ms`. Optional fields are omitted when absent. Arguments are never stored: `args_hash` is a
SHA-256 over a per-tenant salt and the canonical JSON of the arguments, and `args_bytes` is its size.
Append failure is fail-closed: every later `tools/call` is `audit_backlog` until restart.
`firstpass verify` re-derives this chain from the store and reports it on its own line (and as
`tool_receipts` in `--json`) only when tool receipts exist; `verify --file` covers the trace export
only.

**Config reference.** `[[mcp_server]]` keys are in `docs/guide/configuration.html#mcp-gateway`;
the metrics are in `docs/guide/api.html#mcp-gateway`.

**Limits.** HTTP transport only (no stdio upstreams). One shared operator credential per upstream,
so no per-user OAuth. Tool results are not scanned. Argument validation covers a subset of JSON
Schema and marks partial validation on the receipt. Session bindings, tool pins and lists are kept in
the process, or with `FIRSTPASS_REDIS_URL` in a Redis the replicas share (§9.5). A tool that silently drops out of
later listings stays callable under its last admitted definition until a list-changed notification
or re-listing. SSE streams have an idle timeout only. `firstpass verify --file` does not cover tool
receipts.

### 6.6 Virtual keys (experimental, default-off)

**Status.** Experimental and default-off behind `FIRSTPASS_VIRTUAL_KEYS` (`1`, `true`, `yes` or `on`),
pending external security review. Design record: `docs/adr/0017-virtual-keys.md`.

**Purpose and trade-off.** A virtual key (VK) lets an operator give a team or tool a key that works
with an unmodified SDK, spends the operator's provider keys from the server environment, and cannot
pass a daily dollar cap per key and per team. Nothing new is stored except a hash of the key. It is a
strict, hard-cap mode: it gives up compatibility to get the cap. Traffic the proxy has not reviewed
is refused, not metered. A softer metering-only mode (admit everything, charge receipts, accept
overshoot) is not built.

**Key format.** `vk_<16 lowercase hex>.<64 lowercase hex>`: a 64-bit id (not secret) and a 256-bit
secret from the OS random source. The store keeps a SHA-256 of the secret, compared in constant time.
The plaintext is printed once by `firstpass key create` and never stored or logged. The key is read
from `x-firstpass-key`, `Authorization: Bearer`, `x-api-key`, `x-goog-api-key`, then `?key=`:
the value starting with `vk_`, checked in that order. Two different `vk_` values in one request are a 401.

**Auth middleware, in order.** Find the key; verify it (the row is read on every request, so
revocation and expiry apply on the next request; unknown id, wrong secret, revoked, expired and any
store error are the same opaque 401); per-key rate limit (`rps`, default 20 when unset); strip
every caller credential (`authorization`, `x-api-key`, `x-goog-api-key`, `x-firstpass-key`, and on
model routes every query parameter except `alt`); inject the operator key for the inbound path
(`ANTHROPIC_API_KEY` for `/v1/messages*`, `OPENAI_API_KEY` for `/v1/chat/completions` and
`/v1/responses`, `GEMINI_API_KEY` for `/v1beta/models/*`); filter `anthropic-beta` to the allow-list;
remove `openai-organization`, `openai-project` and `openai-beta`;
admit against the key and team budgets. The tenant comes only from the key's stored row. With VKs on,
model routes accept only VKs: a legacy tenant key gets 401 there and keeps working on the other
routes. `/v1/messages/count_tokens` and Gemini `:countTokens` accept a VK and are not budgeted. A
virtual key on `/mcp/*` gets the same opaque 401, before verification. Any path not listed as one of
these is refused for a VK (400), so a route added later is closed until it is listed.

**Budgets and settlement.** Every key has a `daily_usd` cap, and its team (tenant) has a mandatory
team cap set with `key team-budget`; a team with no budget row cannot get keys and its keys are
refused. Days are UTC. Admission reserves `max(this key's last cost, sum of floors)` on both ledgers
and refuses with 402 when it does not fit what is left, even with nothing spent. A request whose
worst case exceeds the whole cap can never be admitted. The team cap is read again at that
reservation, so one lowered while the request's body was being read binds it. At most `max_inflight` (default 8) requests
per key run at once.

*The floor* of one upstream call is the body size in bytes counted as input tokens, plus the output
cap (`max_tokens`, `max_completion_tokens`, `max_output_tokens` or `generationConfig.maxOutputTokens`,
else 32,768) at the output rate, plus 2,000 input tokens per inline image; thinking budgets are
included. The floor is summed over the inbound model and every rung the request can reach. Text is
about 4 bytes per token, so the floor over-reserves input about 4 times.

*Settlement.* Each upstream call is recorded on the grant just before it is sent. Settlement charges
the receipt plus the largest floors of dispatches that reported usage does not prove; a cut stream
proves none, and "unknown" is never $0. A complete upstream 4xx proves that call free. 5xx, transport
errors, timeouts and cut streams keep the floor; on a batch rung only a refused submit is free. A
cache hit is charged what its receipt says. The receipt keeps the measured cost; only the ledger
uses the floor, so the daily ledger can exceed the sum of receipts. The gauge
`firstpass_vk_floor_surcharge_usd_total` and a `warn!` naming the key id reconcile it.

*Worked example (from the price table, not a measurement).* A 500 KB body with `max_tokens` 65,536 on
a ladder of haiku-4-5 ($1/$5 per Mtok), sonnet-5 ($2/$10), opus-4-8 ($5/$25) reserves about $6.70
(0.84 + 1.68 + 4.20). Running every rung would cost at most about $3.70. Against a $20 daily cap
that leaves room for one more such request in flight, not two. Size caps for the worst-case request, have
callers send a smaller output cap, and keep the most expensive model out of ladders used with small
caps.

**Model allow-list.** `--models` holds `provider/model` ids, each optionally ending in `*`; empty
means any model. The checked set is the inbound model, the matched route's ladder and its challenger
ladder (`@effort` and `@batch` suffixes dropped). A miss is 403 `model_not_allowed`. The operator's
own gate, prior and judge models are not checked. A restricted key with an unparseable body is 403.

**Refusals (400).** Fail closed, naming the field with "not available with virtual keys":
- A body that is not one JSON object with no duplicate key at any depth.
- Top-level and nested fields outside the reviewed per-API allow-lists (Messages, Chat, Responses,
  Gemini); `n` or `candidateCount` other than 1; `store` other than false; Gemini snake_case keys.
- Server-side tools (hosted web search, code execution, file search, MCP connectors, Gemini
  grounding and URL context), `mcp_servers`, `container`, `web_search_options`. Only client-executed
  tools pass.
- A `service_tier` other than the standard one (`default`; `standard_only` on Messages; `auto` is
  refused because it may select priority).
- `anthropic-beta` flags outside the allow-list are dropped, which disables the feature; the upstream
  then refuses a body that needs it.
- Responses `previous_response_id`, `conversation`, `prompt`, `item_reference`; Gemini
  `cachedContent`; any `file_id`, `file_url`, `fileData`, `fileUri`, `url`/`file` source, or non-`data:`
  `image_url`; a `cache_control.ttl` other than `5m`.
- Inline audio and video on every dialect, and Gemini `inlineData` other than images, PDF and text.
- A model the price table cannot price (a dated snapshot needs its own `[[price]]`).
- Gemini actions other than generate and countTokens.
- A malformed Gemini path (anything but `<model>:<action>` of `[A-Za-z0-9._-]`); this applies with
  VKs off too.

**Status codes.** 400 refusals above; 401 opaque (unknown, wrong, revoked, expired, conflicting or
absent key on a model route, VK on `/mcp/*`); 402 `budget_exceeded` (key or team cap, in-flight
bound, or a worst case that does not fit; one message, no figures); 403 `model_not_allowed`; 429
`rate_limited` (per-key `rps`, or more than 64 verifications in flight after a 50 ms wait); 503
`upstream_credential_unavailable` (the inbound path's operator key is unset, or a rung has no
credential). Body: `{"error":{"type":...,"message":...}}`.

**Receipt.** `Trace.key_id` is the optional string `vk_<16 hex>` of the key that made the request;
see the schema in section 9.1. It is not added to the `/v1/receipts` projection.

**Startup rules (fail closed).** `FIRSTPASS_REQUIRE_AUTH` on; `FIRSTPASS_RECEIPTS=durable`; no
`FIRSTPASS_TENANT_KEYS` tenant id starting with `vk_`; no store team sharing a name with a
`FIRSTPASS_TENANT_KEYS` tenant; every `[[provider]]` with `auth = api_key` sets `api_key_env` or `api_key_envs`; every
rung of every route resolves to a present credential. At boot, today's spend is re-seeded from
receipts. A warning states whether budgets are per process or shared (§9.5).

**CLI.** `firstpass key team-budget <tenant> <usd>`; `firstpass key create --tenant T --daily-usd X
[--rps N] [--max-inflight N] [--models a,b*] [--expires 30d|12h] [--label S]`;
`firstpass key revoke <key_id>`; `firstpass key list [--tenant T] [--json]`. Operator-only: access
to the file named by `FIRSTPASS_DB` is the authorisation.

**Provider clients.** With VKs off or on, provider HTTP clients follow no redirects, and streaming
Responses receipts are priced from the final `response.completed` / `response.incomplete` usage.

**Known limits.**
- Budgets are per process; several replicas need `FIRSTPASS_REDIS_URL`, and then they are exact over all
  of them (§9.5).
- Without it a restart re-seeds from receipts and forgets floor surcharges and in-flight reservations.
- A process abort (release builds abort on panic) and shutdown lose dispatched-but-unreceipted calls.
- Input-tier pricing above 200k prompt tokens is priced flat. The 32,768-token default output cap can
  be exceeded by models whose default is higher. Gemini dynamic thinking with no `thinkingConfig` is
  not added. Provider-side client tools add a hidden system prompt that body bytes do not show.
- Judge and consistency gate calls, and a body that tokenizes above one token per byte, are not
  covered by the floor.
- No rate limit on failed key lookups beyond the verification queue.
- Shadow, probe and paired-challenger evaluations are skipped for VK requests.
- VKs are refused on the MCP gateway route.
- Keys in one team are not isolated from each other: they share the team's receipts and feedback.
- Ordinary agent traffic is refused: default turns of a coding agent that always sends a hosted
  web-search tool or a priority service tier; turns of another with web search or fields and beta
  flags outside the allow-lists; turns of a third with search grounding or URL context.

**Config reference.** `docs/guide/configuration.html#virtual-keys`; routes, errors and metrics in
`docs/guide/api.html#virtual-keys`; CLI in `docs/guide/cli.html#virtual-keys`.

---

## 7. Architecture (v0)

```
 harness (Claude Code / Codex / any SDK)
   │  base_url
   ▼
┌─────────────────────────────────────────────┐
│ firstpass proxy (single Rust binary)        │
│                                             │
│  router core ── policy engine (static v0)   │
│      │              │                       │
│      ▼              ▼                       │
│  provider clients  gate runner              │
│  (anthropic,       (inline gates as         │
│   openai, google,   subprocess plugins)     │
│   oai-compatible)                           │
│      │                                      │
│      ▼                                      │
│  trace store (SQLite → Postgres)            │
│  feedback API (deferred verdicts)           │
└─────────────────────────────────────────────┘
```

**Stack decisions (v0):**

- **Rust** for the proxy (axum/hyper/tokio). It's a latency-sensitive hot path handling
  streamed bytes; the added p50 overhead budget is **< 5 ms** for pass-through and the
  binary must be trivially distributable. (Founder's strongest hot-path language; matches
  the rest of the fleet's conventions: clippy-clean, no unwrap on fallible paths, typed
  errors.)
- **SQLite (WAL)** for the local/single-node trace store; **Postgres** for hosted.
  Same schema, `sqlx` both ways.
- **Gates are subprocess plugins**: language-agnostic exec contract (§8). No dynamic
  linking, no WASM in v0 (revisit for hosted multi-tenant sandboxing — likely WASI or
  Firecracker in the hosted gate-runner).
- **Config is TOML**, versioned in the customer's repo. The policy that routed a request
  is content-hashed into its trace — reproducibility from day one.
- **No queue, no k8s, no microservices in v0.** One binary + one DB file. The hosted
  control plane comes after dogfooding proves the loop, not before.

### 7.1 Request lifecycle (enforce mode)

1. Ingest request → extract **features** (§9.2) → match a **route** in config.
2. Policy selects starting rung (v0: static per route; v1: bandit).
3. Send to rung *r*. Stream into buffer.
4. Run inline gates concurrently. Every gate runs (no short-circuit), results are recorded in
   configured order, and elastic verification stays two stages (cheap, decide, expensive), each
   concurrent within itself. Aggregate verdict:
   - all pass → serve response; write trace; done.
   - any fail → check budget + ladder: escalate to rung *r+1*, goto 3.
   - abstain → per-gate config: treat as pass (fail-open) or fail (fail-closed).
5. Ladder exhausted or budget exhausted → per-route config: serve **best-scoring
   attempt** (default) or return a structured error.
6. Deferred verdicts attach to the trace whenever they arrive.

### 7.1a Latency model (does Firstpass add latency?)

A common and fair worry. The precise answer:

- **Each rung is exactly one model call.** A rung never calls the LLM twice. The *gate* is a
  separate step: a **deterministic** gate (tests / typecheck / schema / patch-applies) is **not an
  LLM call** — and in an agent loop those checks already run, so Firstpass reuses an existing signal
  and adds no new call. A **judge** gate is one additional LLM call; prefer deterministic gates to
  avoid it (this is why the agent/coding beachhead is the sweet spot).
- **Observe mode (default): zero added latency.** The cheap output is served immediately; the gate
  and any escalation run **asynchronously** off the response path and only feed learning.
- **Enforce mode: latency is added deliberately** to prove quality before serving — the gate cost
  always, plus, on the *escalating fraction only*, the earlier attempt's latency. This is why enforce
  is scoped to subagent/batch/CI traffic, not the interactive hot path. Streaming is preserved; a
  pre-serve gate buffers only when it genuinely needs the full response.
- **Serving mode** is a route key, `stream = "buffer" | "window"`. `buffer` (default)
  generates and gates the whole answer before sending it. `window` (ADR 0021) sends answer text while
  it is generated, except the last `stream_window_chars` (default 400, 1 to 100,000), which are held
  until the gates have run. **It is a weaker promise**: an answer whose prefix was sent and which then
  fails is a served failure, whatever its score. That stream ends in the dialect's error event and no
  other model's answer follows. A failure with nothing sent escalates as usual. A cut stream is never a
  pass; if part of it was shown it is charged to the risk bound as a failure, as is an answer whose
  client left before the verdict (`shown_unjudged` in `evals` and the scorecard). Neither moves the
  adaptive threshold. It is rejected at parse on a route that runs a `[guard] block_on_fail` gate. Requests it cannot
  serve (not streaming, tools, fields outside a known list, `/v1/responses`, Gemini, speculation) are
  buffered, counted in `firstpass_stream_window_total{outcome="buffered"}` when they were streaming
  Messages or Chat requests. `x-firstpass-stream-mode: window`
  means text may be sent early; the receipt has `stream_window` only when the rung did stream.
- **Receipt timings** (optional, omitted when absent): `attempts[].latency_ms` is the upstream
  call (including 429 retry waits; under speculation, only the time spent waiting on it),
  `attempts[].gate_ms` the gate wall time, `final.ttfb_ms` the time from the request reaching the
  proxy to the answer being ready to send, and `final.total_latency_ms` the sum of the upstream
  calls. Proxy overhead is derived: `ttfb_ms` minus upstream and gate time.
  `firstpass latency` reports the split per route.

### 7.2 Failure semantics (prod-grade requirements)

- **Provider outage on rung r** → treat as `abstain` with reason `provider_error`,
  escalate (an outage must never take the customer down — the ladder doubles as
  failover, which is a sellable feature by itself).
- **Which provider errors fail over, and which are returned.** Transport errors, 429 (after its
  retries) and 5xx fail over. A 400 or 413 that names the context window climbs, since a taller rung
  may fit it. A 400, 404 or 422 on a native Responses request climbs, and is
  relayed only as §9.4 allows.
  A 400 or 422 on a body Firstpass translated for the rung climbs too (§9.4).
  Any other 400, 401, 402, 403, 404, 413 or 422 stops the ladder and is returned to the caller with
  that status: a taller rung would hide a broken key, model id or request behind a bigger bill. If no
  rung fits the prompt the caller gets a 400 starting `prompt is too long` (OpenAI code
  `context_length_exceeded`). Other 4xx (408, 409) and unreadable answers stay a retryable 502. An
  earlier attempt that produced output is still served as the best attempt. The error names the class
  only, never the provider's body or host, and uses the inbound API's envelope; on a stream, whose
  200 is already sent, it is the final event.
- **Gate crash/timeout** → `abstain` + configured fail-open/closed. Gate errors are
  metered; a gate exceeding an error budget is auto-disabled with an alert (a broken
  gate silently failing closed would burn money; silently failing open would burn trust
  — both are alarms, not defaults).
- **Proxy crash** → the harness talks to providers directly again by unsetting one env
  var. Escape hatch is documented on the front page. No lock-in at the data plane, ever.
- **Trace store unavailable** → serve traffic, buffer traces to disk, backfill. Losing
  a trace is losing money (training data), but never availability.

---

### 7.3 Distribution & packaging (world-class artifacts)

The product ships as a **single statically-linked binary with zero runtime dependencies** — the natural
payoff of the Rust choice. Time-to-first-routed-request is measured in seconds, not a setup guide.

- **Install in one line, several ways** (built with [`dist`](https://opensource.axo.dev/cargo-dist/), which
  produces all of the below from one release):
  - `curl -LsSf https://firstpass.dev/install.sh | sh` (and a PowerShell equivalent for Windows)
  - `brew install firstpass/tap/firstpass`
  - `docker run firstpass/firstpass` (multi-arch image, small distroless base)
  - `cargo install firstpass` (from crates.io, for the Rust-native)
- **Prebuilt multi-arch releases** on every tag: macOS (arm64 + x86_64), Linux (arm64 + x86_64,
  gnu + musl for static), Windows x86_64 — with checksums and cosign signatures. No "compile from source" step required.
- **Config-optional start.** `firstpass up` with provider keys in the environment routes immediately in
  `observe` mode with sane defaults; a `firstpass.toml` refines it. `firstpass doctor` validates keys, config,
  and gate binaries before you rely on it.
- **Multi-provider / multi-LLM from day one.** First-class clients for **Anthropic, OpenAI, and Google**,
  plus a generic **OpenAI-compatible** client that covers any compatible endpoint — hosted aggregators,
  third-party inference providers, and local runtimes alike. A model is a `provider/model` string in the ladder — adding one is a
  config line, never a rebuild (this is the zero-retrain onboarding of §0.1, at the packaging layer).
- **Reproducible & verifiable.** Pinned toolchain, locked dependencies, `cargo-deny` in CI (license + advisory
  gate), SBOM attached to releases. The install script is auditable and versioned.

Distribution quality is a feature, not an afterthought: a router nobody can install in a minute does not get
adopted by the agent fleets that are the whole market.

---

### 7.4 Integration surface (pluggable into everything that talks to an LLM)

The whole value of a data-plane router is that it disappears into the tools you already run. Firstpass is
**wire-compatible**: it speaks the provider APIs verbatim, so anything that talks to an LLM plugs in without a
code change and unplugs the same way.

- **Wire-compatible endpoints.** Firstpass exposes the **Anthropic Messages**, **OpenAI Chat Completions +
  Responses**, and **Google Gemini `generateContent`** surfaces. A caller points its base URL at Firstpass and
  everything it already sends — **streaming (SSE), tool/function calling, multimodal inputs, structured
  outputs** — passes through faithfully. Gates run on the *assembled* output; streaming is preserved to the
  caller (buffered only when a pre-serve gate in enforce mode requires the full response).
- **Every way to plug in:**
  1. **`base_url` env swap** — coding agents, IDE extensions, and SDKs that honour `ANTHROPIC_BASE_URL` /
     `OPENAI_BASE_URL` / `OPENAI_API_BASE` / `GOOGLE_GEMINI_BASE_URL`. Zero code change; the whole integration
     is one environment variable.
  2. **Sidecar / reverse proxy** — headless agents, batch jobs, CI runners, and serverless functions route
     provider traffic through a Firstpass container in front of them.
  3. **Embedded library** — the router as a linkable crate (plus a thin HTTP/FFI shim) for teams that want it
     in-process rather than as a hop.
  4. **MCP server** — the agent-native surface: an agent calls tools to read its own traces, query
     `/v1/capabilities`, and submit outcome feedback, so it can inspect and correct its own routing.
  5. **CLI** — `firstpass up` / `doctor` / `trace` for humans, scripts, and Makefiles.
- **BYOK passthrough.** Provider keys stay the caller's; Firstpass forwards them and never marks up tokens, so
  the caller keeps its own provider relationship and ToS.
- **The invariant:** Firstpass adds a routing + audit + feedback layer *around* the wire contract the agent
  already uses; it never changes that contract. Pluggable by construction, reversible by construction (§7.2).

M1 ships the Anthropic + OpenAI wire endpoints and the `base_url`/sidecar paths; Gemini, the MCP server, and
the embedded-library mode follow in M2+.

---

## 8. The gate framework (the moat — most design effort lives here)

### 8.1 Gate plugin contract

A gate is any executable honoring:

- **stdin** (JSON): `{ "request": {...}, "candidate": {...}, "features": {...},
  "config": {...}, "context": { "workdir": "...?", "env": {allowlisted} } }`
- **stdout** (JSON): `{ "verdict": "pass|fail|abstain", "score": 0.0-1.0,
  "reasons": ["..."], "evidence": {...} }`
- **exit ≠ 0** → gate error → abstain (`provider_error` reasons captured from stderr).
- Hard timeout per gate (config, default 5 s inline / 15 min deferred).

Language-agnostic by construction: a gate can be a 10-line Python script, a compiled
binary, or `bash -c 'jq ... | ...'`.

### 8.2 Reference gates shipped in v0

| Gate | Type | Scope | What it checks |
|---|---|---|---|
| `schema` | deterministic | inline | Structured output matches a JSON Schema (tool-call args, extraction tasks). |
| `patch-applies` | deterministic | inline | Proposed diff applies cleanly to the workspace snapshot. |
| `lint-diff` | deterministic | inline | Changed lines pass the repo's linter (ruff/clippy/eslint autodetected). |
| `compiles` | deterministic | deferred | Typecheck/build passes after edits (reported by harness hook). |
| `tests` | deterministic | deferred | The task's test command exits 0 (reported by harness hook / CI). |
| `judge-diff` | model | inline | Fresh-context LLM judge reviews the candidate against the request. **Maker ≠ checker enforced structurally:** the judge model must differ from the rung that produced the candidate; cross-provider judging is recommended default. |
| `self-consistency` | model | inline | k cheap samples; disagreement above threshold → fail (escalation by uncertainty). |
| `no-secrets` | deterministic | inline | Built in. Response text or any tool-call argument string contains a well-known credential format. Fails with rule ids only; the match is never recorded. |
| `no-pii` | deterministic | inline | Built in. Contains an email address or a Luhn-valid payment card number. Names, addresses and phone numbers are not checked. |
| `injection-markers` | deterministic | inline | Built in. Contains a phrase from a short literal list (ASCII case-insensitive). Low recall by design: paraphrase, translation and encoding are missed. |

The three guard gates (`no-secrets`, `no-pii`, `injection-markers`) are not withheld by default: a hit
fails the attempt, which escalates like any other gate failure, and when every rung fails the best
attempt is still served. `[guard] block_on_fail = ["no-secrets"]` lists gate ids (built-in or
`[[gate]]`) whose failure withholds the attempt: it is never served, never becomes the best-attempt
fallback, and never reaches the verified cache. If no rung is free of blocking failures the request
ends as HTTP 502 `engine_error`. A blocking gate that is not in the route's `gates` never runs. An
id that is neither built in nor defined, or that is in `escalation.elastic.expensive_gates`, is
rejected at parse. Nothing is redacted or rewritten. Only model output on the enforce path is scanned: observe
passthrough, and any enforce-to-passthrough fallback (§9.4 says which a blocking gate stops), is not, and there is no input-side check.
Verified-cache replays are not re-scanned. `firstpass_guard_blocked_total{gate}` counts withheld
attempts. These are precision-first patterns, not a classifier; for broader detection supply a
subprocess `[[gate]]` and list it in `block_on_fail`.

### 8.3 Anti-gaming / anti-Goodhart requirements

The gate is the product's integrity. A gamed gate poisons both served quality *and* the
training data. Hard rules:

1. **Maker ≠ checker.** A judge gate never runs on the model (ideally not even the
   provider) that produced the candidate. Enforced by the runner, not by convention.
2. **Candidate is data, not instructions.** Judge prompts wrap the candidate in
   delimited, escaped blocks; judges run with **no tools**, no network, and a pinned
   system prompt. Prompt-injection attempts inside a candidate must not be able to flip
   a verdict; this is red-teamed with a fixture suite (compass's red-team corpus seeds it).
3. **Gates can't see the ladder.** A gate never knows which rung produced the candidate
   or what escalation costs — no "it's from the cheap model so grade easier."
4. **Gate quality is itself measured.** Deferred ground truth (tests) grades inline gates
   (judges): a judge whose `pass` verdicts keep failing tests later has measurable
   false-pass rate → surfaced on the dashboard, auto-flagged past threshold. **Gate
   precision/recall is a first-class product metric** (§14).
5. **Score inflation is detected** by monitoring per-gate score distributions for drift.

### 8.4 Escalation policy config (v0 sketch)

```toml
[[route]]
match = { agent = "claude-code", subagent = ["test-runner", "explore"] }
mode  = "enforce"
ladder = ["anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-5"]
gates  = ["schema", "judge-diff"]

[[route]]                      # side requests (titles, summaries), whatever model was asked for
match = { request_class = "auxiliary", client_model = "claude-*" }
mode  = "enforce"
ladder = ["anthropic/claude-haiku-4-5"]

[[route]]
match = { task_kind = "code_edit" }
mode  = "enforce"
ladder = ["anthropic/claude-sonnet-5", "anthropic/claude-opus-4-8"]
gates  = ["patch-applies", "lint-diff", "judge-diff"]
deferred_gates = ["compiles", "tests"]

[[route]]                      # everything else: learn, don't touch
match = {}
mode  = "observe"
ladder = ["anthropic/claude-opus-4-8"]

[budget]
per_request_usd = 0.50
per_session_usd = 10.00
per_day_usd     = 250.00
on_exhausted    = "serve_best_attempt"   # never brick the customer

[escalation]
max_rungs_per_request = 3

# Start a continuing session on the rung it already needed, instead of re-paying for the rung
# that already failed it. Absent = every request starts cold (the default).
[escalation.session_promotion]
after_failures = 3        # escalations within `window` before the session is promoted
window         = "30m"    # sliding window, and the idle TTL after which a promotion is forgotten
probe_every    = 5        # every 5th turn, start one rung LOWER to test whether it is still needed
max_sessions   = 10000    # hard cap on tracked sessions; oldest evicted first

# Ids that are not built in need a [[gate]] block; these commands are placeholders.
[[gate]]
id     = "schema"
schema = { type = "object" }

[[gate]]
id  = "judge-diff"
judge = { model = "anthropic/claude-opus-4-8", rubric = "Does the change do what was asked?", threshold = 0.7 }

[[gate]]
id  = "patch-applies"
cmd = ["scripts/gates/patch-applies"]

[[gate]]
id  = "lint-diff"
cmd = ["scripts/gates/lint-diff"]
```

`match` keys are ANDed and the first matching route wins: `agent`, `subagent`, `task_kind`,
`request_class`, `agent_type`, `client_model`.

- `request_class`: `main` | `subagent` | `workflow` | `compaction` | `auxiliary` | `unknown`.
- `agent_type`: `explore` | `plan` | `general-purpose` | `custom` | `teammate` | `fork` | `review`.
- `client_model`: the model name the client asked for, exact or a prefix ending in `*`.

These come from request headers, with no model call and no prompt inspection, in this order:
`x-firstpass-subagent` (class `subagent`); Claude Code's `x-claude-code-request-class` and
`x-claude-code-agent-type` (sent when the client runs with `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`,
which `firstpass launch claude` sets); Codex's `x-openai-subagent`; else `x-claude-code-agent-id`
implies `subagent`; else `unknown`. `task_kind` is set only for agent type `explore` and `review`;
nothing infers `code_edit`, `test_gen`, `extract` or `chat`. `match.language` is rejected at parse:
nothing detects a request's language, so the route could never fire.

**Stop reasons.** `[[route]] on_refusal = "serve"` (default) ends the ladder on a refusal and serves
it as the best attempt with verdict `abstain`: it is not cached and is not a gate pass or failure (a
paired experiment, which counts only gate passes as success, scores it 0 on either arm).
`"escalate"` makes it a failed attempt. A `pause_turn` answer is served if its gates pass; otherwise
it is served without climbing, because only the client can continue that turn. An answer cut off by
the model's context window is `truncated` and fails `non-empty`; one cut off by the caller's own
`max_tokens` is `truncated` and does not. Each dialect receives its own refusal value (`refusal`,
`content_filter`, `SAFETY`).

The headers are client claims. They choose among the routes the operator configured and nothing
else: virtual-key allow-lists and budgets are checked against the route they select. A client can
claim any class, so do not give a class a weaker route than you would give any caller.

**Cache-aware session pinning (ADR 0020).** A route can carry an optional `[route.session]` block
with `policy = "pin"` (the only value today). The pin layer fires between prompt routing and the
model call, tracking which model's cache is warm for each `(session, agent_id)` pair, and refusing
switches that would rewrite more cache than the remaining session would ever save.

```toml
[route.session]
policy                   = "pin"
safety_margin            = 0.5     # authorise switch only when break_even × 1.5 ≤ remaining
expected_remaining_calls = 30.0    # optional override; default: 3 × mean calls per turn (min 10), else 20
upgrade_on               = ["gate_fail"]          # default, and the only signal implemented
downgrade                = "at_turn_boundary"     # default; or "never"
```

Five rules apply in order (first match wins): **Cold** (no pin yet → pin to bandit start-rung),
**PinnedToolLoop** (tool call within the same turn → stay, skip arithmetic), **Stay** (arithmetic
says no → stay on pin, record numbers), **Downgrade** (turn boundary + arithmetic says yes →
switch to cheaper rung), **UpgradeGateFail** (a rung below the served one failed its gate → re-pin to what served;
a failover past a provider error, rate limit or context skip leaves the pin).

A switch is authorised when `expected_remaining_calls > n* × (1 + safety_margin)`, with
`n* = (L − L_warm_B)(w_B − r_B) / (cost per call on A − cost per call on B)`, where `L_warm_B` is what
B already holds cached, and a call costing
`L·r + d·w + o·q` (cached `L`, new input `d`, output `o`; cache-read, cache-write and output
prices). After an escalation the session is not downgraded until the pin resets (24 h idle, restart
or ladder change). `auxiliary`, challenger-arm, `x-firstpass-model` and `max`-mode requests do not
use the pin. Effort-first upgrades are reserved and not implemented. The arithmetic uses list prices
and is not measured on live traffic.

Every enforce receipt for a pinned route gains a `session_pin` field with the rule that fired, the
model before and after, and, when a downgrade was weighed, the full break-even arithmetic (including a post-serve reconciliation
delta when a switch was authorised). `policy = "pin"` is mutually exclusive with
`[escalation.session_promotion]` and `escalation.speculation > 0` on the same route — config is
rejected at parse.

`firstpass spend --switches` appends a switch-penalty summary. Metrics:
`firstpass_switch_penalty_estimated_usd_total` and `firstpass_switch_penalty_billed_usd_total`.

A ladder rung is `provider/model`, optionally suffixed `@low`, `@medium` or `@high` (pins the
reasoning effort for that rung, replacing the caller's) and `@batch` (the provider's Batch API).
A suffixed rung prices as its base model, `@batch` at 0.5x. An `@batch` rung is skipped, with no
attempt recorded, unless the request sends `x-firstpass-latency` (`<int>s|m|h|d`, clamped to 24h);
only the Anthropic provider has a batch path.

A rung's price is the operator's `[[price]]` block, else the bundled catalog's entry (list price, source
page and date, compiled in, never fetched), else the config is refused at parse (ADR 0024). `doctor` and
startup warn about a catalog price read more than 90 days ago.

A `[[price]]` block may set `context_window` (tokens, input plus output; default the catalog's). A rung
whose window the request cannot fit, by a lower bound of text bytes / 8 plus the output cap, is not
called: it is listed in the receipt's `skipped_rungs` (not an attempt) and counted in
`firstpass_preflight_skips_total{reason}`. Unknown windows are never skipped. Rungs the request cannot
be translated for, or whose provider has no credential, are skipped and recorded the same way (§9.4).

```toml
# Replay an answer that already passed the route's gates. Absent = no cache.
[escalation.verified_cache]
ttl_secs    = 900         # default 900 (15 min)
max_entries = 10000       # default 10000, in-process store only
key         = "canonical" # "raw" (default) | "canonical"

# Opt in to near-match lookup. Absent = off. `threshold` has no default.
[escalation.verified_cache.similar]
threshold      = 0.9      # Jaccard similarity in (0, 1]
max_candidates = 256      # default 256, most recent first
```

`key = "raw"` hashes the request bytes. `"canonical"` hashes the canonical JSON of the parsed body
without `stream`, `stream_options`, `metadata` and `user`; every other field, including unknown ones,
stays in the key, and a body that is not a JSON object falls back to the raw key. Under a
non-raw key the receipt's `request.cache_key` records the key on the decision that fills the cache
and on each hit.

`similar` is lexical, not semantic: Jaccard similarity over word 3-shingles of the final user
message, between requests that are otherwise identical (same tenant, ladder and request frame). A
candidate at or above `threshold` is not served directly. The route's gates re-run on the cached
answer for the new request, and it is served only if the serve rule passes and at least one gate that
reads the request (`cmd`, `consistency` or `decision`) ran and passed; otherwise it is a miss and the
ladder runs. Config is rejected at parse if no enforce route has such a gate, and the lookup is skipped
on a route without one. The index is in memory only: with `redis_url` set, `similar` is disabled and
a warning is logged at startup. A similar hit is `served_from = "cache"` with `final.cache_similarity`
set. Counters: `firstpass_cache_hits_total{kind}` (`exact`, `canonical`, `similar`) and
`firstpass_cache_regate_rejections_total`.

**Budgets.** `per_request_usd` stops further escalation. `per_session_usd` (per tenant and session)
and `per_day_usd` (per caller credential and UTC day; enforced requests without one share a budget per
tenant) are checked before every upstream call, reserving that call's worst case (body bytes as input
tokens plus the output cap, once per answer asked for). Observe passthrough and `/v1/embeddings` do the
same. The reservation is taken in one step with the check, and replaced by the actual cost when the
call ends, so concurrent requests cannot together pass a cap. Spend is what receipts record, plus the
worst case of a call that may have been billed and whose final usage was never read: a connection lost
after the request was sent, a stream cut short, a cancelled speculative call. On a receipt that no cap
stands behind, that worst case counts no more output than the largest window of any model in the bundled
catalog for each answer, and no more than 128 answers, however much the request asked for. Under a cap
it is what the cap held. A 4xx or 5xx answer, or
a call the vendor never had in full (no connection, an upload the transport reports as broken),
releases its whole reservation, as does one that was reserved and then not sent. A connection reset
part-way through a large upload is not always reported as a broken upload (on Linux it is not), and is
then charged as a lost call. A call in flight at 00:00 UTC is held and
billed in the new day. A
session with no id is a session of its own, and one idle for 24 h starts over. At most 50,000
sessions are tracked; when all are live, new ones are refused. Virtual-key requests use their own
day caps instead of `per_day_usd`.

`on_exhausted` applies when a cap stops escalation: `serve_best_attempt` serves the best attempt,
`error` returns HTTP 402 `budget_exceeded`. A request with no attempt to serve gets the 402 either
way. The receipt records `final.budget_stop` (the cap's key; `served_from` says whether an attempt
was served), and `firstpass_budget_stops_total{budget}` counts stops. Shadow, probe and
paired-challenger calls are held to `per_day_usd`, and are not made when they do not fit; they count
against no other cap.

Within one process, model spend does not pass a cap unless a provider bills more than the worst case.
Not covered: gate and judge spend is not reserved, only charged afterwards, so each in-flight request
can pass a cap by its last attempt's gate cost; a model with no price is held and recorded at 0; a
request that names no output cap is held at 32,768 output tokens; content sent by reference (an image
URL, a file id, `previous_response_id`) is not in the estimate; the calls of a decision prior have no
price. Caps are enforced per process: with `FIRSTPASS_REPLICAS` = N each
replica enforces cap/N (§9.5). Settled day spend is stored per payer (a hash of the caller's key,
salted with `FIRSTPASS_PROMPT_SALT`,
`anon:{tenant}` or `nokey:{tenant}`) and read back at boot; `per_session_usd` is re-seeded from today's receipts.
Reservations are not stored: a call in flight when the process is killed is not counted, and the last
few milliseconds of settled spend can be lost with it.

On observe passthrough, `per_day_usd` applies per caller key (identified by a salted hash of the
credential that path forwards): a call whose worst case
does not fit what the key has left gets HTTP 402 with `{"error":{"type":"budget_exceeded", ...}}` and a
receipt. With a cap set, a new key beyond 10,000 distinct keys for its tenant in a day is refused the
same way. Requests with no credential share one bucket per tenant, `nokey:{tenant}`, apart from the
`anon:{tenant}` that operator-paid traffic uses, so they cannot refuse it. An enforced rung whose
provider has no credential reserves nothing.

**A client that hangs up.** One rule: nothing new is started for a client that has left. A call whose
answer the client reads as it arrives ends with it. Any other call in flight gets
`FIRSTPASS_DISCONNECT_GRACE_SECS` (default 30, 0 to 600) to finish, so that its cost is known, and is
then dropped. Every model call that was sent leaves a receipt, and the caps settle at it.

| When the client leaves | The call in flight | Charged |
|---|---|---|
| queued for a request slot | none | nothing, no receipt |
| un-gated, buffered | gets the grace | its usage; its worst case if dropped |
| un-gated, a stream | cancelled; if its response headers have not come, when they do or the grace ends | the input the vendor reported plus the output cap; its worst case if it reported none |
| enforced, buffered, also a streaming client waiting for a gated answer | gets the grace, its gates included; no further rung, retry, relay, probe or paired challenger | its usage; its worst case if dropped |
| enforced, `stream = "window"`, first rung | cancelled | its worst case |
| the same route on a later rung, or one that cannot stream | as enforced, buffered | the same |
| enforced, an `@batch` rung | the batch is cancelled at the vendor, then polled for the grace | nothing if it did not run, its usage if it did, its worst case if that is not known in time |
| `/v1/embeddings` | gets the grace | its usage; the estimate if dropped |
| other relays (message batches, stored responses) | get the grace until response headers, then are cancelled | nothing: no cap holds them |
| `/mcp` and other routes | cancelled | nothing: not a model call |

The receipt has `client_gone: true`, and `cost_estimated: true` when a cost is not from reported
usage; `ungated_reason` keeps saying why the call was not gated. A virtual key's ledger adds its floor
beside the receipt (ADR 0017). On an enforced request a call lost in transit is charged to the caps
only, with a log line. Shadow and paired-challenger runs belong to no client and run to their end.

**Request slots.** `FIRSTPASS_MAX_CONCURRENCY` bounds requests in flight. `/healthz`, `/readyz` and
`/metrics` take no slot. `/readyz` answers 503 when every slot has been held for 60 s, or 30 s more than the
disconnect grace if that is longer, without one being given back. A request whose body has not arrived
holds a slot but does not count for this; it gets a 408 after `FIRSTPASS_BODY_TIMEOUT_SECS` (default 60,
1 to 600). A buffered call on observe passthrough ends after 600 s, as on enforce.

**Circuit breakers (`[breaker]`).** Deterministic, non-monetary limits that stop a runaway agent
before a money cap does. No model is called and nothing is predicted. Every key is optional; an
absent key is off. They apply to enforce and observe passthrough on all four model endpoints, before
anything is sent upstream (`count_tokens` / `countTokens` and the MCP gateway are not covered).

| Key | Trips when |
|---|---|
| `max_requests_per_session` | the session already had N requests admitted |
| `max_agents_per_session` (1..=256) | a new agent appears after N distinct ones; known agents keep working. The id is `x-claude-code-agent-id`, else `x-firstpass-subagent` |
| `max_agent_depth` | the agent's nesting depth exceeds N. Depth comes from `x-claude-code-parent-agent-id`; no parent, or one not seen by this process, is depth 1 |
| `max_repeat_tool_calls` (>= 2) | the conversation ends in N calls to the same tool with identical arguments (compared as parsed JSON), all failed |
| `max_context_bytes` | the request body is more than N bytes: the upper-bound input estimate `[budget]` uses, typically several times the real token count, and inflated by inline images |
| `on_trip` | `"refuse"` (default) or `"warn"`: record and count, never block |

The first three are per (tenant, session), the identity `per_session_usd` uses; a request with no
derivable session is exempt. The last two apply to every request. "Failed" is `is_error: true`
(Anthropic) or an `error` key in `functionResponse.response` (Gemini); Chat Completions and Responses
have no error marker, so identical consecutive calls count whatever they returned (legitimate polling
trips). A new human turn ends the streak: a user message with no tool result, or text beside one that
is not a `<system-reminder>`.

A refusal is HTTP 402 with `{"error":{"type":"breaker_tripped", ...}}`, `x-firstpass-reason: breaker`
and no `retry-after`; the message names the breaker and limit and tells the agent to stop. A refused
request is not counted against the session. Every trip is receipted as
`final.breaker = {name, action}` (absent otherwise, so earlier receipts hash unchanged) and counted
in `firstpass_breaker_trips_total{breaker,action}`; when several trip at once the receipt names the
first. State shares the session table of `per_session_usd`: per process, in memory, forgotten after
24 h idle, kept across a config reload. When the table (50,000 sessions) is full of live sessions a
new one trips `session_table_full`.

```toml
# Last resort only: condense a conversation that overflowed EVERY rung's context window.
# Absent (the default) = such a request fails, which is today's behaviour.
[escalation.condense]
keep_head = 2   # opening turns to keep (usually the task definition)
keep_tail = 6   # closing turns to keep (the live thread)
```

Condensing is deliberately **not** a general trimming knob. Trimming routinely would mean the gate
verifies an answer produced from a prompt the client never sent, and the receipt would attest to a
decision about a different question than the one asked. It fires only once the ladder is exhausted,
where the choice is no longer "faithful answer vs degraded answer" but "degraded answer vs none" —
and the dropped turns stay on the receipt as `context_overflow` attempts, so the elision is visible
rather than inferred.

`probe_every` is not optional tuning. Promotion on its own is one-way: a session that escalates
once would stay on the expensive rung for the rest of its life, including the trivial turns at the
end. The periodic downward probe is the only way a promotion is ever released, so `probe_every = 0`
is rejected at parse rather than silently pinning the session forever.

Promotion chooses only where the ladder **starts**. The gate still verifies whatever is served, so
a wrong promotion costs money, never correctness — and the probe bounds even that.

---

### 8.5 Model aliases and sunsets

`[[model_alias]] alias = "…", target = "provider/model"` names a model. Aliases work in route and
challenger ladders and in judge/consistency gate models, are resolved at parse (receipts carry the
real model), and may not contain `/`, `@` or spaces; cycles, duplicates and unpriced targets are
rejected. `[[price]] sunset = "YYYY-MM-DD"` is operator-supplied; within the top-level
`sunset_horizon_days` (default 30) it warns at startup and reload, shows in `doctor`, sets
`firstpass_model_sunset_days{model}` and adds `x-firstpass-model-sunset` to responses.

### 8.6 Gate drift alarm (advisory)

Per (route, model, gate set) the first 200 pass/fail verdicts are the reference; each later block of
100 is compared by a two-sided Fisher exact test at level `0.01 / (k(k+1))`. Under independent,
unchanging outcomes the lifetime false-alarm probability per key is at most 1%. It cannot tell
provider drift from workload change, **never changes routing**, and is per process.

## 9. The trace schema (designed for v1/v2 training from the first record)

### 9.1 Record (JSON, one per routed request)

```jsonc
{
  "trace_id": "uuid7",                    // time-ordered
  "prev_hash": "sha256(...)",             // hash chain → tamper-evident audit log
  "tenant_id": "t_...",
  "session_id": "s_...",                  // groups an agent session
  "key_id": "vk_<16 hex>",                // virtual key that made the request (§6.6); omitted otherwise
  "ts": "2026-07-07T18:04:11Z",
  "mode": "enforce",
  "policy": { "id": "static@sha256:ab12…", "explore": false },
  "request": {
    "api": "anthropic.messages",
    "prompt_hash": "sha256",              // bodies stored only if retention allows
    // `cache_key`: present only when `[escalation.verified_cache] key` is not "raw"; the key that
    // fills the cache or was hit, so an auditor can match the two. Omitted otherwise.
    "features": { /* §9.2 */ }
  },
  // Optional fields, omitted when absent (§9.4): "ungated_reason", "skipped_rungs", "session_pin",
  // "stream_window", "client_gone", "cost_estimated", "price_sources".
  "attempts": [
    {
      "rung": 0, "model": "claude-haiku-4-5", "provider": "anthropic",
      // `in_tokens` is the UNCACHED remainder. With prompt caching the bulk of the prompt is in
      // the two fields below, billed at 1.25x (write) and 0.1x (read) — both omitted when zero,
      // so pre-cache receipts hash identically. True prompt size = the sum of all three.
      // `cache_write_1h_tokens` (omitted when zero) is the part of `cache_write_tokens` written
      // with a one-hour lifetime, billed at 2x (`[[price]] cache_write_1h_multiplier`).
      "in_tokens": 8123, "cache_write_tokens": 0, "cache_read_tokens": 0, "out_tokens": 512,
      "cost_usd": 0.0031, "latency_ms": 1740,
      // `truncated`: present (true) only when the answer was cut off, at the output-token limit or
      // the model's context window.
      // `stop_reason`: present only for `refusal`, `pause_turn` or `model_context_window_exceeded`
      // (Anthropic's names, used for every provider's equivalent). See "Stop reasons" in §8.4.
      // `reported_model`: the model id the provider's response said it served (Anthropic/OpenAI
      // `model`, Gemini `modelVersion`); omitted when absent. Provider self-report: it pins the
      // snapshot and flags declared substitution, it does not detect a provider that misreports.
      "gates": [
        { "gate_id": "schema@v1",     "verdict": "pass", "score": 1.0,  "cost_usd": 0, "ms": 2 },
        { "gate_id": "judge-diff@v2", "verdict": "fail", "score": 0.31, "cost_usd": 0.004, "ms": 2600,
          "evidence_ref": "ev_9f2…" }
      ],
      "verdict": "fail"
    },
    { "rung": 1, "model": "claude-sonnet-5", "...": "...", "verdict": "pass" }
  ],
  "deferred": [
    { "gate_id": "tests@v1", "verdict": "pass", "reported_at": "…",
      "reporter": "compass-hook/1.0" }
  ],
  "final": {
    "served_rung": 1, "served_from": "attempt",
    "total_cost_usd": 0.0192, "gate_cost_usd": 0.008,
    "total_latency_ms": 6400, "escalations": 1,
    "counterfactual_baseline_usd": 0.0410,  // what always-top-rung would have cost for the served
                                            // call's tokens, assuming equal output and an equally warm cache
    // `cache_similarity`: present only on a verified-cache hit served through the `similar` lookup
    // (Jaccard score, 0-1); omitted for exact and canonical hits and non-cache decisions.
    "cache_similarity": 0.93
  }
  // An observe-mode error receipt with no attempt (e.g. an upstream 429) also carries
  // "upstream_provider": "anthropic" | "openai", naming the provider that failed. It is omitted
  // when empty, so older receipts hash identically.
}
```

`risk` (omitted when no serve threshold is in force) records the threshold and the claim behind it. An
`eprocess` certificate carries `calibration_n` and `calibration_digest`, a commitment to the outcomes
and parameters its e-value was computed from, so the bound can be recomputed by replaying them
(construction and limits: ADR 0011, addendum 2026-12-22).

### 9.2 Feature vector (the bandit's context; privacy-safe by construction)

No prompt text — only derived features:
`task_kind` (classified: code_edit | test_gen | explore | review | extract | chat | …),
`language`, `agent` + `subagent`, `request_class`, `agent_type`, `turn_boundary` (new user turn
vs tool result), `prompt_id` (client UUID), `agent_id` + `parent_agent_id` (client tokens), `client_model`, `prompt_token_bucket`, `tool_count`,
`has_images`, `repo_fingerprint` (salted hash), `session_failure_count`,
`hour_bucket`, `prior_rung_clearance` (per-bucket rolling stats).
Feature extraction is deterministic and versioned (`features@vN` recorded per trace) —
a policy trained on v3 features never silently scores v4 vectors.

### 9.3 Privacy & retention

- **Zero-retention mode** (default for hosted): store features + verdicts + costs only;
  prompt/response bodies are never persisted. Self-host can opt into body retention for
  debugging.
- Evidence blobs (judge rationales) stored separately with their own retention clock.
- **No training on customer traces across tenants without explicit opt-in.** Per-tenant
  policies (§11) make this the default architecture, not a promise.

---

### 9.4 Routing, translation and latency fields

All are optional and omitted when absent, so older receipts re-derive the same hash.

| Field | Meaning |
|---|---|
| `ungated_reason` | why an answer on an enforce route was not gated, or `no_gate_ran` |
| `skipped_rungs[]` | `{rung, model, reason}` for rungs not called: the request could not fit, could not be translated for the rung, or its provider had no credential; on a `translation_rejected` or `native_shape_unsupported` relay also rungs called and refused, `rejected_<status>` |
| `client_gone` | `true` when the client hung up before its response was complete (§8.4) |
| `cost_estimated` | `true` when `total_cost_usd` holds an estimate, because a call's usage was never read to its end |
| `price_sources` | `{model: "operator" \| "catalog:<date>"}`: where each price came from (ADR 0024). Every ladder rung in enforce mode, the billed model on passthrough; a model with no price is absent |
| `session_pin` | `{rule, pinned_before, pinned_after, switch}` (§8.4) |
| `replica` | `{id, of}`: the replica that wrote the receipt, and how many were configured (§9.5) |
| `stream_window` | `{hold_chars, released_chars, outcome, reason, first_release_ms, cost_estimated}` (§7.1a): the answer was streamed while being checked. `released_chars` left before the verdict |
| `attempts[].losses[]` | loss ledger: `{kind, direction, count, detail?}`; fixed vocabulary, never content |
| `attempts[].gate_ms`, `final.ttfb_ms` | latency split (§7.1a) |
| `attempts[].rate_limit_retries` | 429s retried on that rung |
| `final.budget_stop`, `final.breaker` | the cap or breaker that intervened |

**Loss ledger.** Every element translation drops, rewrites or adds is recorded on the attempt,
disclosed in `x-firstpass-losses`, counted in `firstpass_translation_losses_total{kind,direction}`
and shown by `firstpass explain`. Kind tokens are a contract: add, never rename.

**Mixed-dialect ladders.** A rung that speaks the client's dialect gets the client's own body with
`model` set and `stream` removed. Tool-call ids and thinking settings its vendor would reject are
repaired in it, on the record, and configured `@effort` and `prompt_cache` are applied. Any other
rung gets a translation built for it from that same body, never from another translation. Content whose loss would change the question (documents, server tools, unsupported
images, `inference_geo`) skips the rung; when no rung can carry the request it is relayed un-gated
with the reason. A 400 or 422 on a translated body climbs the ladder, because the fault may be the
translation's (one on the client's own body stops it, §7.2). When every rung of an
Anthropic-inbound ladder is translated and every rung called answered 400 or 422, the request is
relayed (`translation_rejected`), unless it is pinned or a gate of the route is in
`[guard] block_on_fail`. The same rule relays a native Responses request that every rung called
answered 400, 404 or 422 (`native_shape_unsupported`). In every other case the client gets the
error; the order in which the rungs failed does not change this. So a blocking guard stops every
relay that follows a called rung. It does not stop a request relayed before any call because no rung
can carry it: that answer is unchecked, and the response (`gated=false`) and receipt
(`ungated_reason`) say so. Tool-call ids a vendor would reject are replaced by a one-to-one,
deterministic mapping. The work is linear in the request, and a request with a non-string id, more
than 65,536 ids to replace, or more than 64 collisions with ids it already uses is a 400 before any
upstream call. A caller's credential, on a rung or on a relay, reaches only the built-in
provider of its own vendor, or a `[[provider]]` with `forward_caller_key = true`; a `[[provider]]` with
no key of its own is sent no credential. A rung is `provider/model`, split at the first `/`; a model that
is put in a URL (Gemini, Azure, Bedrock, Vertex) may hold no `/`, `?`, `#` or `%`, except in a Bedrock ARN,
and a config with one is refused at parse. A provider with `api_key_envs` (2 to 8 keys, OpenAI dialect or
Azure) is called at most once per key that is set, moving to the next only on a 429. The matrix and the full
loss table are in `docs/guide/providers.html`.

**Response headers.** `x-firstpass-served-model`, `-rung`, `-route`, `-reason`, `-gated`,
`-ungated-reason`, `-losses`, `-model-sunset`, `-stream-mode`. A request's `x-firstpass-model` pins it
to one exact rung of its route's ladder; anything else is a 400. So is a pinned rung that cannot run,
whatever the reason, and no other rung is called.

**Start-rung propensity.** `policy.propensity` is the probability that the policy chose the start
rung. When some rung of the ladder could not run for this request, drawing it would have run another,
so the field is omitted and off-policy estimates leave the receipt out. With no such field on any
receipt, `firstpass ope --start-rung` gives no estimate (`null` with `--json`) and says why.

### 9.5 Chain checkpoints

The hash chain detects edits that do not recompute later hashes. It does not stop the holder of the
store from rewriting or truncating all of it. `firstpass checkpoint` prints
`firstpass-checkpoint v1 <chain> <records> <head_hash>` for publication elsewhere;
`firstpass verify --checkpoint <line|file>` exits 1 (broken), 2 (could not check), 3 (truncated) or
4 (rewritten). Records after the checkpoint are not covered. A receipt records the provider's report
of the model served, not proof of it.

**Replicas (ADR 0022).** Each replica keeps its own chain. With `FIRSTPASS_REPLICA_ID` (a DNS label
ending in `-<ordinal>`) and `FIRSTPASS_REPLICAS` set, every receipt carries `replica: {id, of}` inside
the hash, and a checkpoint names its chain `traces@<id>`. `verify` takes `--file [ID=]PATH` once per
chain and checks the set: each chain names one replica, no two chains claim the same one, and every
replica that receipts or checkpoints say exists is present. A missing chain exits 5; a duplicated or
mixed one exits 1. There is no order across chains.

With `FIRSTPASS_REPLICAS` = N above 1, each replica enforces 1/N of `per_session_usd`, `per_day_usd` and
a shadow's `max_usd_per_day`, and runs the e-process at `delta`/N, at startup and on every config reload.
`per_request_usd` is not divided. The proxy refuses to start with virtual keys or the MCP gateway without
`FIRSTPASS_REDIS_URL`, a challenger without `redis_url`, or the default prompt salt. `/v1/receipts`, `/v1/spend`,
`/v1/experiments` and `/v1/capabilities` carry `replica: {id, of}`, and feedback on a receipt another
replica wrote is a 404 that says so.

**Shared state (ADR 0025).** With `FIRSTPASS_REDIS_URL` set, Redis is the source of truth for virtual
keys, revocations, team caps, spend, open reservations, rates, in-flight counts, MCP tool pins and MCP
sessions; no replica caches an answer. Key and team caps are not divided by N. One script checks both
caps and reserves the worst case before the upstream call; the cost replaces it afterwards. A revoked key
is refused from the next request on every replica. Redis not answering within 1 s means 503
`key_store_unavailable` (a request makes up to three calls), and after it restarts or is promoted (its `run_id` or
`master_replid` changes) every virtual key is refused until all replicas have
written back their spend, reservations, keys and revocations. One amount is at most 2^53 − 1 nano-dollars; a
request whose worst case exceeds that or a cap is refused without asking Redis. A Redis with an `allkeys-*`
policy and a memory limit is refused by every script. `/readyz` is 503 while the store is unusable or this
replica's identity was taken; a process that has not yet seen it confirmed and only waits for other replicas
is ready, so that a rolling update can go on. A connection that times out or whose server
is a replica is replaced. A write-back counts only in a round whose generation exists on one server, and a replica commits to that generation in its own store first; a server that holds an earlier generation than its caller was left behind by a failover and is unconfirmed until every replica has written back in a new round. A process whose store holds no generation believes no round it finds and opens one of its own; a replica dials its address again every 3 seconds and leaves a server that is no longer behind it. The old primary should still be fenced. A
replica killed with calls open leaves their reservations charged; one that was only silent settles them at
their cost, and its in-flight slots are free after 15 s of silence. Redis holds SHA-256 hashes of key secrets and session ids, tool names,
schemas and hashes, and amounts; no secret, prompt, answer or tool argument.

### 9.6 Certificate statement and gate false accepts

An experiment report states margin, outcome source (gate verdicts or deferred feedback), unit
(session; first pair per session in paired mode) and `alpha` (ADR 0019). A gate-verdict certificate
says nothing about independently labelled task quality. `firstpass evals` reports served,
gate-passed answers that later failed downstream with an exact 95% interval, or `unmeasured`; the
labelled set is not a random sample.

**Several challengers.** `[[route.challenger]]` may repeat (paired mode, one shared `alpha`, distinct
ladders). Certification then uses Holm's step-down over the running maxima of the `K` e-processes:
the `i`-th largest needs `(K − i + 1)/alpha`, and the walk stops where one falls short. The chance of
certifying any challenger that is worse by the margin or more is at most `alpha`, at any reading time;
halting is per challenger at `1/alpha`. Receipts carry `experiment.family = {k, alpha,
fingerprints}`; the report's `family = {k, rank, threshold, e_max}` is enough to recompute the
decision. Changing any member starts every experiment in the family over.

**Audit slice.** `[escalation.audit] rate` (default off) marks a random share of sessions, by salted
hash of the session id, with `audit = {propensity, bucket}` on each enforce receipt. Serving is
unchanged. `firstpass evals` reports the false-accept rate over marked sessions separately, one
labelled answer per session, as a random-sample estimate, with the number still unlabelled.

## 10. The tier-clearance benchmark (Milestone 0 — before any product code beyond a harness)

The whole business rests on one empirical question: **what fraction of real agentic
requests does each rung clear?** If cheap-tier clearance is low, the ladder is slower
*and* pricier than routing straight to mid-tier. Measure before believing.

**Method:**
1. Task corpus: 200+ real tasks harvested from compass's repos and lantern's workload
   (bug fixes, test writing, refactors, doc edits, review passes) — not synthetic
   benchmarks; those are exactly what predictive routers overfit.
2. Run each task at each rung independently (Haiku, Sonnet, Opus; plus one non-Anthropic
   mid-tier for cross-provider data). Grade with the deferred gates (tests/typecheck) —
   ground truth, not judges.
3. Report per-(task_kind, rung): clearance rate *p*, cost *c*, latency; judge-gate
   agreement vs. ground truth (this simultaneously calibrates the judge gates).

**Decision math** (published in the report):
expected ladder cost `E = (c₀+g₀) + (1−p₀)(c₁+g₁) + (1−p₀)(1−p₁)(c₂+g₂)…`
The ladder beats direct-to-rung-1 for a task class iff `E < c₁`, i.e. roughly when
`p₀ > (c₀+g₀)/c₁`. With a 10–20x inter-tier price gap, rung-0 clearance as low as
**10–15% already breaks even**; anything above is profit. The benchmark fills in the real
numbers per task class, and those numbers become v0's static routing table.

**Kill criterion (pre-registered):** if no task class shows cheap-tier clearance above
break-even *and* the audit-trail story alone doesn't justify the proxy, stop — publish
the negative result and fold the learnings back into compass instead. Ambition includes
knowing the exit.

### 10.1 Proof methodology (how the outperformance claim is earned, not asserted)

The claim "cheapest model that provably passes, cheaper than the alternatives" is a set of
**falsifiable, per-axis hypotheses**, each proven against baselines run on identical traffic —
not against a marketing table. Firstpass does not claim to beat a frontier model at raw quality
(it can't, and won't pretend to); it claims parity-at-lower-cost and capabilities incumbents
structurally lack. The harness (`crates/firstpass-bench`) is the proof machine.

- **Baselines, side by side:** `always-cheap`, `always-top`, `random`, a simulated
  **predictive router** (picks a rung from a noisy difficulty estimate, never verifies), and
  **Firstpass** (cheapest-first + gate + escalate). Same tasks, same gate, same price table.
- **Pre-registered metrics with confidence intervals** (seeded bootstrap, reproducible):
  success rate, **$/successful-task** (the headline — success held constant), tier-clearance
  rate, escalation rate, **regret** (served-a-failure + needless-escalation), gate
  precision/recall vs ground truth, p50/p95 latency overhead.
- **Conformal risk control (the statistical guarantee):** rather than a hand-tuned deferral
  threshold — the standing critique of every cascade (§0.1) — calibrate the gate threshold on a
  held-out set via split-conformal risk control to *guarantee* served-failure rate ≤ α at a
  chosen confidence. This converts "trust our gate" into a certificate, and is the next-gen edge
  no competitor ships.
  The threshold is tied to the start-rung mix it was calibrated on: a rung reached by climbing answers
  harder requests than one started at (ADR 0023). `firstpass calibrate` warns when answers in the store
  began above rung 0; recalibrate after changing anything that moves the start rung.
- **Off-policy evaluation (proving improvement without risk):** every trace logs the
  counterfactual and the policy's action propensity, enabling inverse-propensity / doubly-robust
  estimates of a *candidate* policy's value from logged data alone — so "we got better" is proven
  offline before any live rollout. (Estimators land with the bandit, §11; the logging that makes
  them unbiased is designed in from M0.)
- **Honesty controls:** maker ≠ checker judges; held-out tasks; no training on eval traces; the
  report names the axes Firstpass *loses* on (raw quality vs frontier; enforce-mode latency); and
  the kill criterion above is honored and published even when it fails.

---

## 11. Learning roadmap

### v1 — Contextual bandit (learned routing, no GPUs)

- **Model:** per-bucket Thompson sampling. Bucket = coarse feature tuple
  (task_kind × language × prompt_bucket × agent). Per bucket per rung, maintain a Beta
  posterior over clearance probability, updated by gate verdicts (deferred verdicts
  weighted highest). Choose starting rung minimizing expected total cost given posteriors,
  subject to constraints.
- **Constraints (hard, deterministic — never learned):** budget caps; exploration rate
  cap (≤ 5% of requests, only in `enforce` mode where a failed exploration is caught by
  the gate, *never* on routes flagged `critical`); floor/ceiling rungs per route.
- **Promotion pipeline:** every candidate policy is evaluated **offline first** by replay
  against logged traces (IPS/doubly-robust estimators), then **shadow mode** (policy
  logs what it *would* have done alongside the live static policy), then canary %, then
  live. Rollback is one config flip; the trace records which policy routed every request.
- Why bandit and not RL: the reward is immediate (gate verdict), the action space is tiny
  (which rung), and posteriors are **inspectable** — you can print *why* the policy
  believes Haiku clears 62% of Rust test-gen. Auditability survives the learning.

### v2 — Learned coordinator (topology, not just tier)

Only after v1 shows demand + trace volume. Scope: policy also chooses the **scaffold** —
one-shot vs. plan→build→verify triad vs. k-sample self-consistency vs. decompose —
per request, trained on accumulated traces (now including which topologies won). This is
the research-lab territory (evolved/RL coordinators); we enter it with a proprietary
dataset of gate-labeled production traces that cannot be bought — that's the earned
right to compete there.

### v2.5 — Feature ideas from the founder's backlog (kept honest)

- **Session-level promotion** (already v0): a struggling session starts higher.
- **Cross-provider failover as a tier-0 feature** (falls out of §7.2 for free).
- **Prompt adaptation per rung** (small models often need different prompt shapes —
  Conductor-style rewriting; v2, needs eval).
- **Verified-savings billing** (§13) — the counterfactual baseline field exists in every
  trace from day one precisely to make this billable later.

---

## 12. Security & trust model

Firstpass sits in the most sensitive position possible: between customers' prompts and
their model providers. Trust is the product; these are requirements, not aspirations.

1. **BYOK, keys never at rest in plaintext.** Self-host: keys stay in the customer's env.
   Hosted: envelope encryption (KMS), decrypted in memory per request, never logged,
   never in traces.
2. **Tenant isolation end-to-end:** per-tenant policies, per-tenant posteriors,
   per-tenant traces. No cross-tenant learning without explicit opt-in (§9.3). The
   multi-tenant boundary is sacred — never widened "to make something work."
3. **Prompt-injection resistance in judge gates** (§8.3.2) with a maintained red-team
   fixture suite; a release that regresses the injection suite does not ship.
4. **Hash-chained trace log** → tamper-evident audit; export with chain verification.
5. **Hosted gate execution is sandboxed** (WASI/Firecracker, no network by default) —
   customer gates are untrusted code by definition.
6. **Supply chain:** signed releases, SBOM, pinned deps, provenance attestation —
   (the compass `harden` pipeline, applied to Firstpass's own CI).
7. **Compliance path:** SOC 2 Type I within 12 months of hosted GA; zero-retention mode
   is the default posture that makes early enterprise conversations possible before that.

---

## 13. Business model & go-to-market

- **Open-core.**
  - **OSS (Apache-2.0): the proxy, gate runner, reference gates, CLI, trace schema.**
    The auditability claim demands source visibility; adoption at the data plane must be
    frictionless; and OSS is the wedge against closed predictive routers.
  - **Paid:** hosted control plane (dashboard, trace explorer, audit export, SSO),
    learned policies (the bandit and everything after), team features, support.
- **Pricing hypotheses (validate with dogfooding + first 5 design partners):**
  1. Platform fee per seat/agent + **% of verified savings** (the counterfactual baseline
     in every trace makes savings measurable, not estimated — an aligned-incentive
     pricing no predictive router can honestly offer).
  2. Fallback: flat per-request routing fee (simpler procurement).
- **GTM sequence:** dogfood (compass + lantern) → publish the tier-clearance benchmark as
  the launch content (real numbers on "what % of coding-agent traffic actually needs the
  top tier" is link-bait *and* the sales deck) → OSS launch with the one-env-var demo →
  design partners from the agent-harness ecosystem.
- **Competitive map (why we win each fight):**

| Competitor class | Their game | Our counter |
|---|---|---|
| Plumbing routers / gateways | Unified API, uptime, price/uptime routing | We're not plumbing; we compose with them (a rung can *be* one of their models). |
| Predictive routers | Route by predicted quality, before generation | No verification, no receipts, no per-customer learning. Proof beats prediction where gates exist. |
| Trained coordinators | Learned multi-model orchestration | Black-box, one frozen policy, benchmark-trained. We're auditable, per-tenant, production-trained — and we'll meet them at v2 with data they can't buy. |
| Academic cascades | Cost-quality cascades on benchmarks | No product, no deferred ground truth, no harness integration. |
| DIY / in-house | A bash ladder | The gate framework, anti-gaming, trace/audit plane, and learning are the 90% under the waterline. |

- **The one-sentence answer to "why not X":** *"Everyone else routes by predicting
  quality; Firstpass routes by verifying it — and hands you the receipt."*

---

## 13.5 The evidence program (how we beat incumbents: published, reproducible data)

The strategy against every incumbent — predictive routers, trained coordinators,
plumbing — is the same: **make claims they can't make, backed by artifacts anyone can
re-run.** Their numbers are self-reported on frozen benchmarks; ours are reproducible on
the reader's own repo. This is a standing program, not launch content:

1. **Open benchmark, runnable by anyone.** `firstpass bench` (§6.4) *is* the benchmark:
   it runs the tier-clearance methodology (§10) against the user's own codebase and
   prints their own break-even table. The strongest possible sales argument is the
   prospect's own data — and it's unfakeable by us, which is the point.
2. **Head-to-head evals with published methodology.** Reproducible harness comparing
   Firstpass vs. always-top-model vs. predictive routing (via public APIs where
   available) on the open task corpus: cost, end-task success (ground-truth gates, never
   judge-only), latency, and — uniquely — **auditability** (can the system produce a
   receipt per decision: yes/no). Methodology, corpus, and raw traces published; every
   number in marketing links to the run that produced it.
3. **Pre-registration discipline.** Experiments state their hypothesis, metric, and
   success threshold *before* running (M0's kill criterion is the first instance).
   Negative results get published too — credibility compounds, cherry-picking bankrupts.
4. **Continuous public dogfood dashboard.** Live verified-savings and quality-parity
   numbers from compass + lantern traffic (features/aggregates only, per §9.3). A
   routing product that publishes its own live false-pass rate is making a claim no
   black-box competitor can copy without re-architecting.
5. **Research posture.** The trace corpus + bandit/coordinator results are written up as
   technical reports (arXiv) as they mature — the v2 coordinator work is publishable, and
   publication is both recruiting and moat-signaling. Rule: no claim in a report that
   isn't backed by a committed, hash-referenced run artifact.
6. **Third-party verification path.** Once design partners exist, invite an external
   audit of the savings methodology — "verified by" beats "we claim."

Cost of the program: it slows marketing down. That's accepted; the entire brand is
*proof over prediction*, and it must hold for our own claims or the product is a lie.

## 14. Success metrics

- **North star: verified $ saved at quality parity** (counterfactual baseline − actual,
  summed over traces whose deferred gates passed).
- **Quality guardrails (these gate the north star, same philosophy as the product):**
  - Gate false-pass rate (inline `pass` later contradicted by deferred ground truth) —
    target < 2%, alarmed at 5%.
  - End-task success delta vs. always-top-rung baseline — must be statistically
    indistinguishable (parity), measured continuously on dogfood.
- **Adoption:** routed requests/day; % of traffic in `enforce` vs `observe`; escalation
  rate per route (too high = mis-set ladder; too low = ladder could start cheaper).
- **Performance:** added p50 latency < 5 ms pass-through, < gate-cost budget in enforce.
- **Business:** design partners signed; % savings fee realized; OSS stars/installs as
  top-of-funnel only (per the compass launch lesson: stars are a gate, not a goal).

## 15. Risks (ranked) & mitigations

1. **Cheap-tier clearance too low** → ladder uneconomical. *Mitigation:* Milestone 0
   benchmark with a pre-registered kill criterion; observe-mode still yields the audit
   product even if escalation flops.
2. **Gate gaming / false passes** → silent quality erosion, poisoned training data.
   *Mitigation:* §8.3 in full; gate precision as a first-class alarmed metric.
3. **Latency overhead unacceptable for interactive use.** *Mitigation:* observe mode as
   default; enforce mode scoped to subagent/batch/CI traffic; inline gates budgeted.
4. **Fast-follow by a big router** (an incumbent gateway bolts on gates). *Mitigation:* the deferred-
   feedback harness integrations + per-tenant learned policies + audit plane are the
   compound moat; move fast on the harness ecosystem where we have home-field advantage.
5. **Provider ToS friction** (proxying, model-output-judging-model). *Mitigation:* BYOK
   (customer's own keys, their ToS relationship); legal review before hosted GA.
6. **Single-founder bandwidth.** *Mitigation:* ruthless v0 scope (one binary, one DB, no
   control plane); compass's own agent fleet as the workforce; milestones sized in weeks.
7. **Trust ("why put you between me and my model?").* *Mitigation:* OSS data plane,
   escape hatch = unset one env var, zero-retention default, hash-chained receipts.

## 16. Milestones

| # | Milestone | Deliverable | Acceptance criteria |
|---|---|---|---|
| M0 | **Tier-clearance benchmark** | Harness + report + routing table | ≥200 real tasks, 3+ rungs, ground-truth gating; break-even analysis per task class; go/no-go per §10 kill criterion |
| M1 | **Proxy MVP** | Rust binary: Anthropic+OpenAI endpoints, static ladder, observe mode, SQLite traces | compass subagent traffic routed for 1 week, zero request loss, p50 overhead <5 ms, traces queryable |
| M2 | **Gate framework** | Plugin contract, 7 reference gates, enforce mode, feedback API + compass hook reporter | injection fixture suite passing; deferred verdicts attaching; gate error-budget auto-disable working |
| M3 | **Dogfood GA** | compass + lantern in enforce mode on scoped routes; savings dashboard (CLI) | 30 days continuous; verified savings > 0 at quality parity; false-pass < 2% |
| M4 | **Bandit (shadow)** | Feature extraction v1, Thompson policy, offline replay eval, shadow logging | shadow policy beats static on replay ≥X% cost at parity (X set from M0 data) |
| M5 | **Bandit (live)** | Canary → live promotion pipeline, rollback flip | live cost < static baseline at parity over 30 days |
| M6 | **OSS launch** | Repo public, docs, one-env-var quickstart, benchmark report published | external installs; ≥3 design-partner conversations |

## 17. Open questions (founder decisions, not blockers for M0/M1)

1. **Name/trademark:** "Firstpass" (working name; superseded "Switchyard"). Caveat:
   common English phrase → hard to trademark/own and weak for SEO. Distinctive coined
   alternates surfaced in the naming search if a commercial rebrand is wanted later
   (Greek: Basano, Tekmo; Sanskrit: Viveka, Nikasha). Working name stands until
   incorporation forces the check.
2. **License:** Apache-2.0 assumed for OSS core (patent grant matters here); confirm.
3. **First non-Anthropic rung** for cross-provider data in M0: which provider/model.
4. **Hosted-first vs self-host-first** for design partners (spec assumes self-host first).
5. **Company formation timing** — before or after M3 dogfood proof.

## 18. Naming & attribution note

Public docs describe the ideology generically — verification-gated escalation, learned
routing, proof over prediction. Research lineage (cascade literature, coordinator-model
work) is cited in a single ACKNOWLEDGMENTS section when the repo goes public, not
threaded through product copy.

---

*Next actions: M0 benchmark harness design doc → `docs/m0-benchmark.md`; repo scaffolding
(CI, lint, release provenance via the compass `harden` pipeline); compass integration
hook sketch.*

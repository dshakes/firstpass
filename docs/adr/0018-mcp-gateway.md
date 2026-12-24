# ADR 0018 — MCP gateway: policy-enforced, receipted forwarding of MCP tool calls over Streamable HTTP

- **Status:** Accepted (2026-12-15); pass 1 implemented in #293 and #296. Pass 1 is **experimental and default-off**
  (`FIRSTPASS_MCP_GATEWAY=1`) pending external security review.
- **Extended by:** ADR 0023, for more than one replica. What this ADR says of one process holds without it.
- **Relates:** ADR 0004 §D2. Its note says a shared MCP surface "must gain the same per-connection
  auth as the HTTP plane"; this ADR does that. Also ADR 0004 §D3 (global chain, tenant-scoped reads),
  ADR 0017 (virtual keys authenticate here too).
- **Spec baseline:** MCP **2026-07-28**, which the site marks "(latest)"
  (https://modelcontextprotocol.io/specification/2026-07-28). The gateway also relays 2025-11-25-era
  traffic (D2).

## Trust boundary (read first)

```
MCP client ──Authorization: Bearer <firstpass key | vk>──> POST /mcp/{server_id}
   (untrusted)                                │ auth_middleware: tenant/VK; caller credential DROPPED
                                              │ tenant ∈ server.tenants?  method allowed?  policy
                                              │ receipt slot reserved
                                              ▼
                              upstream MCP server (URL from config ONLY)
                              header: <auth_header>: value of env[auth_env]   (never caller's)
                              redirects: never followed; response headers: allow-list
```

There are three principals. **The caller** authenticates to Firstpass only. **The gateway**
authenticates to the upstream with one static, operator-held token per server, shared by every
caller the server's `tenants` list admits. **The upstream** is trusted only as far as the operator
configured it: its tool descriptions, schemas and results are **untrusted data**. The caller's token
is never forwarded. The spec states this outright: *"The MCP server **MUST NOT** pass through the
token it received from the MCP client."*
(https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization/security-considerations.md,
§Access Token Privilege Restriction). Token passthrough is *"explicitly forbidden"*
(https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices.md#token-passthrough).

## Context

**What exists.**
- `mcp.rs` is a stdio MCP *server* for Firstpass's own tools. It is hand-rolled JSON-RPC, protocol
  `2024-11-05` (`mcp.rs:1-15`, `handle_rpc` `mcp.rs:103`), and gets its tenant from the CLI
  (`bin/firstpass.rs:109-117`). It is unrelated to this gateway and stays as it is.
- Tool-argument validation: `schema_violation` (`gate.rs:102`) supports `type`, `required`,
  `properties`, `items`, `enum` and `additionalProperties`, and ignores every other keyword
  (`gate.rs:229-235`). **`validate_tool_args_against_tools` returns `None` (pass) for an unknown
  tool** (`gate.rs:387`), so the gateway must not use it for membership checks.
- Hash chains: canonical sorted-key JSON plus SHA-256 (`hashchain.rs:37-69`), with a generic
  `verify_chain<T: Chained>` (`hashchain.rs:86-101`). The BYOK receipt is the precedent for a second
  chained record type (`byok.rs:52-77`). The trace chain is global with a single writer
  (`store.rs:244-258`, `326-366`).
- Header allow-lists: `upstream.rs:14-20` (request) and `47-55` (response). Auth middleware with
  Bearer stripping: `tenant_auth.rs:156-194`. Session hashing: `header_session` (`proxy.rs:2263-2279`).
- `firstpass verify` checks only the trace chain (`bin/firstpass.rs:599-633`, `cli.rs:592-613`).
- The server's shared `reqwest` client uses the default redirect policy, which follows redirects
  (`run.rs:255-257`).

**What the 2026-07-28 spec says** (quotes come from the linked pages):

- **Transport.** *"The server exposes a single HTTP endpoint … that accepts POST."* The response is a
  single JSON object or an SSE stream scoped to that request, *"carrying request-related notifications
  followed by the final response"*. The body *"**MUST** be a single JSON-RPC request or notification.
  The client **MUST NOT** send JSON-RPC responses."* That means no batching; 2025-11-25 also required
  a single message. On a request stream the server *"**MUST NOT** send independent JSON-RPC
  requests"*. *"Resumable SSE streams via `Last-Event-ID` are not supported."* Closing the SSE
  response stream *"**MUST** be treated by the server as cancellation."* Servers SHOULD send
  `X-Accel-Buffering: no` on SSE. Source:
  https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http.md
- **No GET stream.** It is replaced by `subscriptions/listen`, a long-lived POST-response stream for
  `toolsListChanged` and similar notifications. Source: changelog, Major 4,
  https://modelcontextprotocol.io/specification/2026-07-28/changelog.md
- **Sessions removed.** *"Remove protocol-level sessions and the `Mcp-Session-Id` header"*
  (changelog, Major 1). The `initialize` handshake is removed too: version and capabilities travel in
  every request's `_meta` (Major 2), and `server/discover` is mandatory (Major 3). A modern-only
  server answers GET and DELETE with `405` and ignores `Mcp-Session-Id` (streamable-http,
  §Earlier Streamable HTTP Revisions).
- **Headers.** Every POST **MUST** carry `MCP-Protocol-Version`. `Mcp-Method` is required on all
  requests, and `Mcp-Name` on `tools/call`, `resources/read` and `prompts/get`. Values may use the
  `=?base64?…?=` sentinel. *"Any server that processes the message body **MUST** validate that
  encoded header values … match the corresponding values in the request body"* → `400` with code
  `-32020` (HeaderMismatch). *"Intermediate servers that do not recognize an `Mcp-Param-{Name}` header
  **MUST** forward it."* (streamable-http, §Request Metadata)
- **Server→client requests** (sampling, elicitation, roots) now come back as an `InputRequiredResult`
  (`resultType: "input_required"`, `inputRequests`). The client retries the original request with
  `inputResponses` (changelog, Major 7–8; tools page §Input Required Tool Results). Roots, Sampling
  and Logging are **Deprecated** (changelog, Deprecated 1).
- **Origin and binding.** Servers *"**MUST** validate the `Origin` header … If the `Origin` header is
  present and invalid, servers **MUST** respond with HTTP 403"*. Local servers *"**SHOULD** bind only
  to localhost"*. (streamable-http, §Security & Endpoint)
- **Authorization** is *"**OPTIONAL**"*; HTTP implementations *"**SHOULD** conform"*. Servers **MUST**
  implement RFC 9728 Protected Resource Metadata. Clients **MUST** use RFC 8707 resource indicators.
  *"MCP servers **MUST NOT** accept or transit any other tokens."* Source:
  https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization/index.md
- **Tools.**
  - `tools/list` returns `tools[]` with `name`, `title`, `description`, `inputSchema` (JSON Schema,
    2020-12 by default), an optional `outputSchema` and `annotations`, plus `nextCursor` (cursor
    pagination), `ttlMs` and `cacheScope`.
  - `tools/call` returns `content[]`, an optional `structuredContent`, and `isError`.
  - Input-validation failures are *tool execution errors* (`isError: true`). An unknown tool is a
    protocol error, `-32602`.
  - `notifications/tools/list_changed` arrives only on a `subscriptions/listen` stream.
  - *"clients **MUST** consider tool annotations to be untrusted unless they come from trusted
    servers."* The list **MAY** vary by the authorization presented.

  Source: https://modelcontextprotocol.io/specification/2026-07-28/server/tools.md.
  `inputSchema` may now use *any* 2020-12 keyword. Implementations *"**MUST NOT** automatically
  dereference `$ref` values that resolve to a network URI"* and SHOULD bound composition keywords
  (https://modelcontextprotocol.io/specification/2026-07-28/basic/index.md §`$ref` Resolution).
- **Caching.** `cacheScope: "private"` means caches *"**MUST NOT** be shared across authorization
  contexts"*. A `listChanged` notification invalidates a cached list.
  https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching.md
- **Trust.** *"descriptions of tool behavior such as annotations should be considered untrusted,
  unless obtained from a trusted server."*
  (https://modelcontextprotocol.io/specification/2026-07-28/index.md §Tool Safety).
  The security best-practices page covers confused-deputy, token-passthrough, SSRF, "State Handle
  Hijacking" and stdio-proxy attacks. **It does not use the terms "tool poisoning" or "rug pull"**;
  D3's pinning addresses that threat on our own judgement, not on a spec requirement.

## Decision

### D1 — Route, switch, scope

- `POST /mcp/{server_id}` is registered in `app()` inside the `business` router (`proxy.rs:680-708`),
  so tenant/VK auth and the tenant rate limit apply. It exists only when `FIRSTPASS_MCP_GATEWAY=1`
  **and** at least one `[[mcp_server]]` is configured. Otherwise the path is `404`.
- `GET` and `DELETE` on the path → `405`, as the spec advises modern servers.
- All code lives in a new `mcp_gateway.rs`. `proxy.rs` gets only the route registration and one
  `AppState.mcp_gateway: Option<Arc<McpGateway>>` field (hand-built test states gain `: None`).
- **Startup refuses** to enable the gateway if `require_auth` is off and `bind` is not a loopback
  address. Otherwise it would be an open relay for the operator's MCP tokens.

### D2 — Transport handling (question 1)

**Inbound checks, in order. Each failure is final, and nothing is forwarded.**
1. `Origin` header present → `403`. Pass 1 serves no browser clients; non-browser MCP clients send no
   `Origin`.
2. Body longer than `max_request_bytes` → `413`.
3. Not a single JSON object (an array means a batch) or `jsonrpc != "2.0"` → `400` with `-32600`.
4. `server_id` is unknown, **or** the caller's tenant is not in its `tenants` → the same `404` body
   in both cases. This avoids an existence oracle across tenants.
5. Header/body consistency:
   - If present, `Mcp-Method` must equal the body's `method`, and `Mcp-Name` (sentinel-decoded) must
     equal `params.name`.
   - If `MCP-Protocol-Version >= 2026-07-28`, the headers are required.
   - Mismatch or missing → `400` with `-32020`. This stops a header-routing upstream or WAF from seeing
     a different tool than the policy checked.
6. Method allow-list. A method outside it → `404` with `-32601` (the spec's status for an
   unimplemented method).

| Method / message | Pass 1 |
|---|---|
| `tools/list` | forward; filter the result (D3) |
| `tools/call` | policy (D3), then forward |
| `server/discover`, `ping` | forward |
| `initialize`, `notifications/initialized` (legacy era) | forward |
| `subscriptions/listen` | forward as a long-lived stream; watch for `notifications/tools/list_changed` (D3) |
| client JSON-RPC *responses* (legacy answers to server→client requests) | `400` unless `input_requests` allows that kind (D3) |
| `resources/*`, `prompts/*`, `completion/*`, `tasks/*`, `logging/*`, everything else | `-32601`. Pass 2 adds policy for these. |

**Upstream request.**
- A **dedicated `reqwest::Client`** with `redirect(Policy::none())` and `connect_timeout(10s)`. It is
  not the shared client (`run.rs:255-257`), which follows redirects.
- URL: exactly `server.url`.
- Request headers: allow-list only — `content-type`, `accept`, `mcp-protocol-version`, `mcp-method`,
  `mcp-name`, `mcp-param-*` (forwarded unparsed, as the spec requires), and `mcp-session-id` (legacy;
  bound per D2-S below). Then `server.auth_header: <credential>`.
- Everything else is dropped: `authorization`, `x-firstpass-key`, `cookie`, `origin`, and so on.
- The body is forwarded byte-for-byte. Policy reads the body; it never rewrites it.

**Upstream response.**
- Response headers: allow-list only — `content-type`, `mcp-session-id` (legacy), `retry-after`,
  `x-request-id`. Add `X-Accel-Buffering: no` on SSE.
- **`WWW-Authenticate` is never relayed.** Upstream `401`/`403` → `502` with JSON-RPC
  `-32012 "upstream rejected the gateway credential"`. Relaying it would start the client's OAuth
  discovery against the upstream's authorization server.
- Other non-2xx statuses relay their status and a JSON body of up to `max_response_bytes`. This keeps
  `UnsupportedProtocolVersionError` and the `404`/`405` era-detection behaviour working.

**SSE relay without buffering.**
- An `SseTap`-style wrapper (the pattern of `proxy.rs:4239-4311`, with its own parser in
  `mcp_gateway.rs`) passes every byte through as it arrives.
- It parses each `data:` event of up to `max_response_bytes`:
  - **Notifications** (`method`, no `id`) are forwarded unchanged.
  - **The response whose `id` equals the request `id`** is the one event that gets held. It is
    parsed, the result policy is applied (tools/list filtering, input_required blocking), `is_error`
    and the outcome are extracted for the receipt, and then it is forwarded.
  - **A server-initiated request** (`method` + `id`; legacy era only) is dropped unless allowed by
    `input_requests`, and counted in a metric.
- An event larger than the cap terminates the stream (fail closed) with outcome `result_too_large`.
- Keep-alive comment lines are forwarded.

**Sessions (legacy era), D2-S.** The gateway records `(server_id, mcp-session-id) → tenant` the first
time an upstream response mints a session id (bounded map, 24 h TTL). A request presenting a session
id minted for a different tenant, or one never seen, is `404`, which the legacy spec defines as
"session expired". This closes cross-tenant session hijack through the shared upstream credential.
There are no modern-era sessions to bind.

**Timeouts.**
- `response_timeout_secs` (default 60) until upstream response headers arrive.
- `idle_timeout_secs` (default 300) for the longest gap between SSE bytes; keep-alives reset it.
- **No total timeout**, so `subscriptions/listen` and long tool calls are never cut off.

**Cancellation.** When the client disconnects, the tap is dropped, which drops the upstream response
and closes the upstream connection. In the 2026 era that closed connection *is* the cancellation.
The receipt records `client_disconnected`.

**Not supported in pass 1:**
- Resumability (removed in the spec anyway);
- legacy GET standalone streams (legacy `listChanged` and server requests that travel only on GET are
  lost);
- stdio servers;
- OAuth to the upstream;
- resources, prompts and tasks;
- output-schema validation of `structuredContent`;
- deprecated HTTP+SSE (2024-11-05) upstreams.

### D3 — Policy engine (question 2)

**Tool cache.** `HashMap<(tenant, server_id), HashMap<tool_name, CachedTool>>`, where `CachedTool` is
`{input_schema, def_hash, unsupported_keywords: bool}`.
- `def_hash = sha256(canonical_json(tool object without "icons"))`. That covers name, title,
  description, annotations, inputSchema and outputSchema.
- Every `tools/list` page that passes through **merges** into the cache. Pages are additive and the
  cursor is opaque. The cache is per tenant because pin state (below) is per tenant.
- **Invalidation:** a `notifications/tools/list_changed` seen on a relayed `subscriptions/listen`
  stream marks the (tenant, server) cache stale. The next `tools/list` replaces entries it returns.
  `ttlMs` is **not** used to expire entries: a missing entry only causes a deny, while a changed entry
  is caught by pinning when the tool is next listed.
- Bounds: 1024 tools per server and 256 KiB per schema. Tools over the bound are dropped from the
  list.

**`tools/list` result policy.**
- Remove tools that `deny_tools` matches, that `allow_tools` (if set) does not match, or that are
  pin-blocked.
- Rewrite `cacheScope` to `"private"`, because the filtered list differs per authorization context.
- Leave `nextCursor` and `ttlMs` untouched.

**`tools/call` evaluation order. The first match decides.**
1. Tool not in the cache → **deny `unknown_tool`**: `-32602`, message "unknown to gateway; call
   tools/list". **OQ1:** deny, the recommended option, versus having the gateway fetch `tools/list`
   itself. Self-fetch needs era-aware client logic, including the legacy `initialize` and session;
   that is deferred to pass 2. Caching guidance lets clients re-list after unexpected errors
   (caching.md, §Freshness).
2. `deny_tools` match → deny `deny_list`, recording the rule.
3. `allow_tools` set and no match → deny `not_allowed`.
4. Pin check: under `on_tool_change = "deny"`, a tool whose `def_hash` changed since first seen in
   this process is **filtered from lists and denied** (`tool_changed`) until restart. Under `"warn"`
   (the default) the cache updates, a warn log and `firstpass_mcp_tool_changed_total` fire, and the
   next receipt carries the new `tool_def_hash`.
5. Arguments: `params.arguments` (absent means `{}`) checked with `schema_violation(args, schema,
   "args")`. **Make `gate.rs:102` `pub(crate)`.** A violation → `200` result
   `{"resultType":"complete","isError":true,"content":[{"type":"text","text":"firstpass gateway: <violation>"}]}`.
   This follows the spec's tool-execution-error model so the model can correct itself; the call is
   not forwarded. A schema containing keywords the validator ignores (`$ref`, `anyOf`, `oneOf`,
   `allOf`, `not`, `if`/`then`/`else`, `$defs`, `patternProperties`, …) is marked `partial`.
   **OQ2:** `on_unsupported_schema = "allow"` (recommended default; the receipt records
   `schema_check: "partial"`) or `"deny"`. A network `$ref` is never dereferenced: the validator
   ignores `$ref`, which complies with the spec's MUST NOT.
6. Receipt slot: `try_reserve()` on the receipt channel. If it fails → deny `audit_backlog`
   (`-32013`). **OQ6:** no receipt slot means no forward (recommended), versus best-effort drop like
   traces.

**Result policy for `input_required`.** If the result carries `inputRequests` whose methods are not
all in `input_requests` → replace it with `-32014 "input request blocked by gateway policy"`. The
receipt outcome is `input_request_blocked`. **OQ3:** default `input_requests = []` (block all) is
recommended.
- Sampling makes the *client* run an LLM for the server, which costs the client money and can be used
  to exfiltrate.
- Roots reveals the client's filesystem layout.
- Elicitation puts the server in front of the user.

Operators opt in per server; `"elicitation"` is the likely one. A retry that carries `inputResponses`
re-runs the full `tools/call` policy.

**Policy denials** other than the schema case → `200` with JSON-RPC error `-32010` and
`data: {server_id, reason, rule}`. Codes `-32010` to `-32014` sit in the implementation-defined range
`-32000`…`-32019` (basic/index.md §Error Codes).

**Upstream error or timeout** → JSON-RPC `-32011` with status `502` (transport) or `504` (header
timeout). The receipt records it. **No retry**: a tool call is not assumed idempotent.

### D4 — Authentication (question 3)

- **Caller → gateway:** the existing middleware. MCP clients send `Authorization: Bearer <key>`,
  which is accepted and stripped when used as the credential (`tenant_auth.rs:185-189`). Virtual keys
  (ADR 0017) work the same way; ADR 0017's provider-credential injection does not apply to `/mcp/*`.
  The gateway drops `Authorization` regardless (D2 allow-list).
- **Not spec authorization.** Firstpass keys are static API keys. The gateway does not serve RFC 9728
  metadata and does not validate OAuth audiences. That is permitted because MCP authorization is
  OPTIONAL, but clients that only speak the OAuth flow cannot authenticate.
- **Gateway → upstream:** a static credential read from env `auth_env` at request time and sent as
  `auth_header`. `Authorization` gets a `Bearer ` prefix; any other header name gets the raw value.
- **This is not the spec's OAuth flow.** The upstream sees **one identity, the operator's, for every
  caller**:
  - per-user consent, scopes, and lists that "vary by the authorization presented" all collapse to
    the operator's grant;
  - servers that require per-user OAuth are unsupported in pass 1;
  - pass 2 OAuth would need stored per-user tokens, which means ADR 0004 §D5 key custody.

### D5 — Threat model (STRIDE, question 4)

| Threat | Vector | Mitigation in pass 1 | Residual |
|---|---|---|---|
| **S**poofing — a caller impersonates another tenant | forged headers | Tenant comes only from auth (ADR 0004 §D2). Legacy session ids are bound to a tenant (D2-S). | 2026 server-minted *state handles* inside tool args/results cannot be bound (spec, State Handle Hijacking). The upstream sees one identity, so tenants sharing a server can use each other's handles. **Give one-tenant `tenants` lists to servers that issue handles.** |
| **T**ampering — receipts | edit rows | Global hash chain (D6) verified by `firstpass verify` | Truncating the tail is undetectable without an anchor (same as traces) |
| **R**epudiation | "I never called that tool" | Receipt per call including denials: tenant, key_id, args hash, decision | Args hashed, not stored (D6) |
| **I**nfo disclosure — **token leakage** | caller token to upstream; upstream token to another server or to a model provider | Caller credentials never forwarded (allow-list). Token looked up by `server_id` and sent only to that server's configured URL. Never placed in traces, receipts or logs. **No redirects followed.** `WWW-Authenticate` not relayed. MCP tokens live in different env vars from provider keys and never enter `Auth` (`provider.rs:196-230`). | Operator mistakes in `auth_env` naming |
| **I** — **SSRF** | server URL | URL comes **only from config**, never the request. `https` required unless the host is loopback. Literal link-local / cloud-metadata hosts (`169.254.0.0/16`, `fe80::/10`) rejected at parse. Private and loopback targets need `allow_private_network = true` (**OQ5**: explicit opt-in, since local MCP servers are common). Redirects off. | DNS rebinding of an operator-named hostname: the operator trusts their own DNS; documented |
| **I** — **confused deputy** | any caller uses the operator's upstream token | Required `tenants` list per server (**OQ4**: no default, so a missing list is a parse error; `["*"]` is explicit). Allow/deny lists. ADR 0004 rate limits. | Every admitted tenant acts with the operator's full upstream privileges |
| **I** — receipt contents | secret argument values | Only `args_hash = sha256(tenant_salt ‖ canonical_json(arguments))` and the size are stored, with `tenant_salt = sha256("firstpass-mcp-args\0" ‖ FIRSTPASS_PROMPT_SALT ‖ "\0" ‖ tenant)` | A **low-entropy argument is guessable by anyone holding the salt**, i.e. the operator, by hashing candidates. Tenants without the salt cannot. Accepted: the hash exists to prove equality and content to a party that already has the args, not to hide them from the operator. |
| **I/E** — **tool-result injection** | upstream result text steers the agent | **Out of scope in pass 1**; named. The gateway already parses the terminal response, so pass 2 can scan `content[].text` / `structuredContent` (instruction-like patterns, URLs and secrets, oversized base64) and attach a verdict to the receipt | Full residual |
| **E** — **tool definition changes after approval** (description or schema "rug pull") | upstream changes a tool | `def_hash` pin with `warn`/`deny` (D3). Descriptions are treated as untrusted data and passed through unmodified. | First-seen definition is trusted on first use; operator pins in config come in pass 2 |
| **D**oS | large or slow streams, many streams | `max_request_bytes`, `max_response_bytes` per event, `response_timeout_secs`, `idle_timeout_secs`, **`max_streams_per_tenant`** (default 4), because `subscriptions/listen` holds a slot of the global concurrency cap (`proxy.rs:721`) indefinitely. Tenant rps (`proxy.rs:414-426`). No blanket total timeout. | A tenant with its full stream quota |

### D6 — Receipt (question 5)

A new `firstpass-core/src/tool_receipt.rs` (pure, no I/O) implements `Chained`. **The serde names are
the wire contract.**

| Field | Type | Notes |
|---|---|---|
| `receipt_id` | UUIDv7 | |
| `prev_hash` | hex | genesis = `GENESIS_HASH` |
| `tenant_id` | string | |
| `key_id` | string, omitted if none | ADR 0017 |
| `session_id` | string, omitted if none | `header_session` (`proxy.rs:2263`), same salt |
| `ts` | RFC 3339 | |
| `server_id` | string | |
| `protocol_version` | string, omitted if none | from the `MCP-Protocol-Version` header |
| `tool` | string | |
| `args_hash` | hex | D5 |
| `args_bytes` | u64 | |
| `tool_def_hash` | hex, omitted if none | none when `unknown_tool` |
| `schema_check` | `"full"`, `"partial"` or `"skipped"` | |
| `decision` | `"forwarded"` or `"denied"` | |
| `deny_reason` | omitted if none; one of `unknown_tool`, `deny_list`, `not_allowed`, `tool_changed`, `schema_violation`, `unsupported_schema`, `audit_backlog` | |
| `deny_rule` | string, omitted if none | the matching pattern |
| `upstream_status` | u16, omitted if none | |
| `outcome` | `complete`, `tool_error`, `input_required`, `input_request_blocked`, `rpc_error`, `upstream_http_error`, `upstream_auth_rejected`, `timeout`, `transport_error`, `client_disconnected`, `result_too_large` or `not_forwarded` | |
| `is_error` | bool, omitted if none | raw `result.isError` |
| `latency_ms` | u64 | |

- **Canonical form:** `record_hash` = SHA-256 over `canonical_json` (`hashchain.rs:37-69`). The hash
  covers `prev_hash` but not the record's own hash. There are no floats, which avoids the round-trip
  problem noted at `hashchain.rs:107-119`.
- **Chain scope: one global chain, separate from the trace chain.** It mirrors ADR 0004 §D3: a single
  writer, cross-tenant tamper evidence, and each tenant sees only its slice. It is kept separate so
  the trace chain and the existing verify stay byte-identical; that is invariant 1.
- **Storage:** `tool_call_receipts(seq INTEGER PRIMARY KEY AUTOINCREMENT, receipt_id, ts, prev_hash,
  hash, tenant, server_id, body)` with a `(tenant, seq)` index, created in `store::migrate`. Writes go
  through a second background writer task that copies `writer_loop` (`store.rs:326-366`) with its own
  bounded channel. The slot is reserved before forwarding (D3, step 6).
- **Verify:**
  - `firstpass verify` also loads `tool_call_receipts` in `seq` order and runs
    `verify_chain::<ToolCallReceipt>` (`hashchain.rs:86`).
  - The text output gains a second OK/TAMPERED line, and `--json` gains `tool_receipts: {count, valid,
    broken_at}`.
  - The exit code is non-zero if either chain is broken.
- **External audit:** an auditor needs only the `body` column. Parse each row, recompute
  `record_hash`, and check the `prev_hash` links from genesis. The `hash` column is a convenience.
- **Retention:** none in pass 1. The table is append-only like traces; deleting rows breaks
  re-derivation from genesis.
- **Correlation with model receipts:** `session_id` uses the same function and salt as traces. Tool
  receipts and model traces line up **only when the agent sends the same session header**
  (`x-firstpass-session`, or one of the agent session headers at `proxy.rs:2240`) on both its model
  traffic and its MCP traffic. **There is no other reliable link.** A legacy `Mcp-Session-Id` is
  minted by the upstream and means nothing to model traces. Tenant, key and time are a heuristic, not
  a join. Nothing more is claimed.

### D7 — Config surface (question 6)

The switch is `FIRSTPASS_MCP_GATEWAY=1`. Servers go in `FIRSTPASS_CONFIG` as `[[mcp_server]]`, added
to `Config` (`core/config.rs:161-197`) as `#[serde(rename = "mcp_server", default)] mcp_servers:
Vec<McpServerDef>`, with `#[serde(deny_unknown_fields)]`.

```toml
[[mcp_server]]
id                     = "github"            # required; ^[a-z0-9_-]{1,64}$; unique
url                    = "https://mcp.example.com/mcp"  # required; absolute; https unless host is loopback;
                                             #   169.254.0.0/16 / fe80::/10 literals rejected;
                                             #   private/loopback hosts need allow_private_network
tenants                = ["acme"]            # required (no default); ["*"] = every tenant; non-empty
auth_env               = "GITHUB_MCP_TOKEN"  # optional; env var NAME (never the value); absent = no upstream auth
auth_header            = "authorization"     # default "authorization" ("Bearer " prefixed); else raw value
allow_tools            = ["search_*", "get_issue"]  # optional; exact or trailing-* prefix; absent = all
deny_tools             = ["delete_*"]        # default []; deny wins over allow
on_tool_change         = "warn"              # "warn" (default) | "deny"
on_unsupported_schema  = "allow"             # "allow" (default) | "deny"
input_requests         = []                  # subset of ["elicitation","sampling","roots"]; default []
allow_private_network  = false               # default false
max_request_bytes      = 1048576             # default 1 MiB; 1..=16 MiB (MAX_BODY_BYTES, proxy.rs:624)
max_response_bytes     = 8388608             # default 8 MiB; per JSON body or per SSE event
response_timeout_secs  = 60                  # default 60; 1..=600
idle_timeout_secs      = 300                 # default 300; 1..=86400
max_streams_per_tenant = 4                   # default 4; >= 1
```

Rules checked in `Config::parse`:
- ids are unique;
- `allow_tools` and `deny_tools` patterns are non-empty, with `*` only at the end;
- `input_requests` values come from the allowed set;
- all numeric ranges as above.

An unknown key is a hard error.

**`firstpass doctor`** (`cli.rs:79`) checks:
- the gateway is on but no servers are configured → warn;
- `auth_env` is set but empty or missing → fail;
- `tenants = ["*"]` with `require_auth` on → warn (shared upstream identity);
- gateway on, auth off and a non-loopback bind → fail (startup refuses too);
- `on_unsupported_schema = "allow"` → info line saying validation can be partial.

No network probe in pass 1.

### D8 — Test plan (question 7)

All tests go through `app(state)` → `/mcp/{id}` against an in-process axum mock MCP server that
records the headers and bodies it receives and can answer with JSON, SSE, redirects, `401` plus
`WWW-Authenticate`, `input_required` results and legacy session headers.

| # | Property | Mutation that must make it fail |
|---|---|---|
| M1 | Mock never receives the caller's `Authorization` or `x-firstpass-key`; receives `auth_env` value | Add `authorization` to the forward list |
| M2 | Two servers: each mock sees only its own token | Look up the token from the first server |
| M3 | `deny_tools` match → `-32010`, mock got no `tools/call` | Skip the deny check |
| M4 | `allow_tools` set, tool not in it → denied | Treat the allow list as advisory |
| M5 | `tools/list` result filtered and `cacheScope` set to `private` | Relay the result unchanged |
| M6 | `tools/call` before any `tools/list` → `unknown_tool` | Fail open on cache miss, as `gate.rs:387` does |
| M7 | Schema violation → `isError` result, not forwarded | Skip `schema_violation` |
| M8 | JSON array body → `400`, nothing forwarded | Forward each element |
| M9 | `Mcp-Name` ≠ body `name` → `400` / `-32020` | Check the header only |
| M10 | `Origin` present → `403` | Remove the Origin check |
| M11 | Tenant not in `tenants` → `404` identical to an unknown server | Skip the tenant check |
| M12 | Upstream `307` to a second mock → second mock receives nothing | Use the shared client |
| M13 | Upstream `401` + `WWW-Authenticate` → `502`, header absent | Relay all headers |
| M14 | SSE: the first progress notification reaches the client before the mock sends the final response; the receipt has `is_error` | Buffer the whole stream |
| M15 | `input_required` with `sampling/createMessage` → blocked by default | Pass results through |
| M16 | Legacy session minted for tenant A, presented by tenant B → `404` | Drop session binding |
| M17 | Receipt chain verifies; editing one row breaks `firstpass verify`; the raw argument string is absent from the DB file | Store `arguments` |
| M18 | Oversize body → `413`; oversize SSE event → stream ends, `result_too_large` | Remove the size checks |
| M19 | `on_tool_change = "deny"`: changed schema → filtered and denied | Overwrite the cache entry |
| M20 | Client disconnect mid-stream → mock sees its connection close; outcome `client_disconnected` | Detach the upstream read from the client stream |
| M21 | Stalled stream closed at idle timeout; a 10-minute stream with keep-alives survives | Apply a total timeout |
| M22 | Flag off → `404`; gateway on with auth off and a `0.0.0.0` bind → startup error | Register the route unconditionally |
| M23 | Receipt channel full → `audit_backlog`, nothing forwarded | `try_send` after forwarding |

### D9 — Phasing (question 8)

- **Pass 1, PR 1 — config and receipts (inert).**
  - `firstpass-core/src/config.rs`: `McpServerDef` plus validation.
  - New `firstpass-core/src/tool_receipt.rs`.
  - `store.rs`: table, writer, loader.
  - `bin/firstpass.rs` `cmd_verify` and `cli.rs`: second chain.
  - `cli.rs` `doctor`.
  - Tests: M17 (store half), config parse tests.
- **Pass 1, PR 2 — gateway.**
  - New `mcp_gateway.rs`: transport, policy, cache, SSE tap, session binding, upstream client.
  - `gate.rs`: `schema_violation` becomes `pub(crate)`.
  - `proxy.rs`: route registration and the `AppState` field only.
  - `run.rs`: build the gateway and the receipt writer; the startup refusal.
  - Tests M1–M23.
- **Pass 2:**
  - `firstpass mcp wrap -- <cmd>` (stdio upstreams, sandboxed per the spec's stdio-proxy guidance);
  - per-user OAuth to upstreams (needs ADR 0004 §D5);
  - result scanning;
  - resources and prompts policy;
  - self-fetch of `tools/list`;
  - full 2020-12 validation (a `jsonschema` dependency decision);
  - operator pins in config;
  - per-VK server allow-lists;
  - `outputSchema` checks;
  - retention with signed checkpoints;
  - browser clients via an `Origin` allow-list.
- **External review is required before the experimental label comes off.** Scope:
  - credential scoping and both header allow-lists (D2, M1, M2, M12, M13);
  - tenant→server authorization and session binding (M11, M16);
  - the SSE parser's bounds and the id-matching logic (M14, M18);
  - schema-validator fail-open surfaces (OQ2, M6);
  - SSRF validation of `url` (D5);
  - receipt canonical form and verify (D6);
  - DoS limits under a long-lived `subscriptions/listen` (M21).

## Consequences

- **Positive:** tool calls go through one authenticated, tenant-scoped choke point with allow/deny,
  argument validation and a tamper-evident receipt for every call, including denials. Upstream
  credentials stay with the operator.
- **Cost:** a second chain and writer, and an SSE parser on the tool path. The policy is only as
  strong as `schema_violation` (partial for composition keywords) and the first-seen pin.
- **Limits:** one shared upstream identity per server (confused-deputy residual); no per-user OAuth;
  no defence against result injection in pass 1.

## Alternatives considered

- **Forward the caller's token to the upstream.** Rejected: forbidden by the spec (token passthrough),
  and it would make Firstpass a relay for credentials it cannot validate.
- **Extend `mcp.rs` (stdio) into the gateway.** Rejected: that is a different trust model
  (tenant from a local CLI argument, ADR 0004 §D2) on a legacy protocol version.
- **Buffer whole SSE responses and then apply policy.** Rejected: breaks progress notifications and
  `subscriptions/listen`, and costs memory per stream.
- **Fold tool receipts into the trace chain.** Rejected: it changes the trace writer, the channel
  type and the spill format, and risks invariant 1 for no audit gain.
- **Adopt the `jsonschema` crate now.** Deferred: it is a supply-chain decision (ADR 0006 precedent),
  and pass 1's `partial` marking makes the gap visible on every receipt.

## Implementation notes (PR 2)

Deviations from, and choices within, the decision above. Code: `crates/firstpass-proxy/src/mcp_gateway.rs`.

- **Check order (D2).** Origin → server/tenant `404` → per-server `max_request_bytes` `413` → JSON
  shape → headers → method. The `404` runs before the size check so a size probe cannot reveal a
  server the caller is not admitted to. Bodies over the global 16 MiB limit get axum's `413` first.
- **Receipt slot (D3 step 6).** The slot is reserved *before* evaluating policy, not after, so
  every denial is receipted. No slot ⇒ `-32013 audit_backlog`, which cannot be receipted itself. A
  failed append marks the writer unhealthy and every later `tools/call` is `audit_backlog` until
  restart.
- **Credential (D4).** Read once at startup, not per request. The process environment does not
  change after start, so behaviour is the same. A missing or empty `auth_env`, or a value that is
  not a legal header value, **refuses startup**. `auth_header` must be a legal header name that is
  not hop-by-hop/framing/`host` and not a header the gateway forwards from the caller.
- **Connect-time address policy (D5 residual closed).** Each server gets its own client with
  `redirect(none)`, `no_proxy()` (a proxy would resolve the target itself), and a DNS resolver that
  drops every forbidden resolved address. The connector dials only what the resolver returns, so
  there is no check-then-connect gap. Never allowed: link-local, `100.100.100.200`,
  `fd00:ec2::254`, multicast, broadcast, `240/4`, `::`. Allowed only with
  `allow_private_network`: loopback, RFC 1918, CGNAT, `198.18/15`, ULA, `0/8`. IPv4-mapped, NAT64
  and 6to4 addresses are classified by their embedded IPv4 address. IP-literal URLs never reach a
  resolver, so they are checked once at startup with the same classifier.
- **`max_streams_per_tenant`.** Counts every in-flight upstream exchange per (tenant, server), not
  only SSE, because the gateway cannot know a response will stream until after it has forwarded.
  Over the cap ⇒ `429` `-32010` `reason: "stream_limit"` with no receipt, like a rate limit.
- **Tool cache.** A listed tool without an object `inputSchema`, or with a name over 128 bytes, is
  dropped from the list (no schema means it cannot be checked). `list_changed` marks the cache
  stale; the next first-page `tools/list` (no `cursor`) clears entries but keeps pins.
- **Unsupported-schema detection.** `schema_violation` also enforces `pattern` and an
  `additionalProperties` subschema, so those count as checked. `title`, `description`, `default`,
  `examples`, `$schema`, `$id`, `$comment`, `format`, `deprecated`, `readOnly` and `writeOnly` are
  treated as annotations. Anything else is `partial`, and so is a non-object subschema, an unknown
  `type` name, or a `pattern` that does not compile.
- **`inputRequests`.** Accepted as an array or an object of `{method, …}`. Any other shape, or a
  method not in `input_requests`, is blocked.
- **SSE.** Relayed per event, as each event completes; comment lines outside an event are relayed
  immediately. Bare-CR line endings are not recognised. An oversize line/event, idle timeout or
  upstream error ends the relayed stream with a body error (the client sees an aborted stream).
- **Upstream JSON bodies.** A 2xx JSON body that does not parse, or whose `id` is not the request's,
  becomes `502` `-32011` (`transport_error`). It is never relayed unfiltered. A `3xx` is relayed as a
  status without `Location`.
- **`key_id`** is always absent until ADR 0017 lands. The tenant comes from the same `TenantId`
  extension that virtual keys will set.

**Not built in PR 2:**
- Legacy server→client requests are always dropped, even if `input_requests` allows the kind.
  Client JSON-RPC responses are always `400`. Relaying them needs id tracking per session.
- `Mcp-Param-*` headers are forwarded unparsed but **not validated against the body**.
- The `firstpass_mcp_*` metrics are counters only: `tool_changed_total`,
  `server_requests_dropped_total`, `sse_events_dropped_total`.
- M21's 10-minute keep-alive case is tested on the tap directly with a paused clock, not through
  `app()`. The stalled-stream case does go through `app()`.

**ADR vs code:** line references in Context have drifted: `schema_violation` is now `gate.rs:120`,
`app()` is `proxy.rs:695`, `SseTap` is `proxy.rs:4395`, `header_session` is `proxy.rs:2306` and the
shared client is `run.rs:260`. The Context list of keywords `schema_violation` supports omits
`pattern`.

**Security review fixes (PR 2, second pass):**
- **SSE parsing** follows the WHATWG event-stream rules that clients use. A line ends at `\r\n`,
  `\n` or a bare `\r` (also across chunk boundaries), and one leading BOM is dropped. The tap
  relays only events it **re-serializes** from parsed fields: `event`, `id`, and `data` rebuilt
  from the parsed JSON. Upstream lines are never relayed raw. `retry`, unknown fields and comment
  text are dropped; a comment is relayed as a bare `:`. This supersedes the earlier "bare-CR line
  endings are not recognised" note.
- **Receipt share per tenant.** One tenant may hold at most a quarter of the receipt channel in
  reserved-but-unwritten slots. Past that it gets `429` `-32013` `reason: "receipt_share"`, so it
  cannot push other tenants into `audit_backlog`.
- **Legacy sessions** are capped at 1,000 per tenant, and eviction is oldest-first within the
  requesting tenant only (O(1)).
- **`list_changed`** seen on any tenant's stream drops that server's cached tools for every tenant.
  Calls are then `unknown_tool` until the caller re-lists. Pins are kept. A known tool that is
  re-listed with an inadmissible definition is removed from the cache, so it is never called under
  a stale schema.
- `input_required` without `inputRequests` is blocked.
- **Forwarded body:** the gateway forwards the re-serialized validated JSON, not the raw bytes.
  Duplicate keys resolve once, last-wins, and the args hash covers exactly what was forwarded.
- **Address policy.** Never allowed: `0/8`, `192.0.0.0/24`, `168.63.129.16`, the documentation
  ranges, and Teredo (its target is obfuscated). SIIT, IPv4-compatible and well-known NAT64
  addresses are classified by their embedded IPv4 address; local-use NAT64 is never better than
  Private. An `http` upstream accepts loopback peers only.
- **Receipt append failure** is fail-closed on purpose: a gap in the chain cannot be repaired later.
  Every later `tools/call` is `audit_backlog` until restart. It shows up as an error log,
  `firstpass_mcp_receipt_append_failures_total`, and the `firstpass_mcp_receipts_healthy` gauge
  dropping to 0.
- **Timeouts.** A non-streaming JSON body must arrive in full within `response_timeout_secs` (a
  total cap), on top of the idle gap. **Known limit:** SSE has only the idle timeout, because
  `subscriptions/listen` is long-lived by design. A stream that keeps sending keep-alives holds
  its slot for as long as it runs.
- **Switch with no servers.** `FIRSTPASS_MCP_GATEWAY=1` still applies the open-relay refusal when
  no `[[mcp_server]]` is configured. The switch states intent, and doctor reports the same failure.
  With a safe bind and no servers, the gateway is not built and `/mcp/*` is `404`.
- Still unhandled: a tool that drops out of later listings, with no `list_changed`, stays callable
  under its last admitted definition. Listing pages are additive, so the gateway cannot tell an
  absent tool from one on an unseen page.

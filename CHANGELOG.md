# Changelog

## [Unreleased]

### Added

- **`firstpass key forget-replica <ordinal>...`** for shared Redis. If two pods leave (a scale-down by two,
  or a rolled-back scale-up) and Redis loses its data between the two stops, every virtual key is refused
  until someone says those pods are gone; this says it, for every ordinal that left. It refuses if one of
  them still reports. Check first that the pods that remain are all ready: it replaces the wait that
  protects a spend cap. Not automatic
  on purpose: the two automatic rules that were tried billed $1.60 on a $1 key
  (`docs/runbooks/shared-redis.md`).
- **`firstpass scorecard` measures the saving when it can.** Add the route's top rung alone as a paired
  challenger and the headline and a new `always-top, measured` row use what the top model actually cost
  on the sampled requests (`measured_top` in `--json`). Checked live on 40 requests: the estimate said
  71% saved, the measurement 50%.

### Fixed
- **Shared Redis: a new replica is counted for two minutes after its last report, not 30 seconds.** While
  `FIRSTPASS_REPLICAS` is being raised, the replicas still told the smaller number wait that long for one
  that joined after them, unless it said it was stopping or was replaced. Before, a new replica that hung
  for 35 seconds and a Redis that then lost its data let a $1 key be served 10 more times; and with two
  Redis primaries during a scale-up, $4.00 was billed on a $2 key where it is now $2.00. The cost: a new
  pod that is gone without saying so can have keys refused for up to two minutes if Redis loses its data
  in that time (`docs/runbooks/shared-redis.md`).
- **`scripts/gates/run-tests.py --docker` left a container running for ever when the tests timed out.**
  The timeout killed the docker client, not the container, and a test at PID 1 ignored the signal. The
  container is now named, started with `--init`, and killed on timeout.

### Changed
- **A saving is now called an estimate wherever it is printed** (`scorecard`, `savings`, `demo`, `kiosk`).
  The always-top figure prices the served tokens at the top model's rate. In a paired live run it was 42%
  and 45% above what the top model actually cost, and a printed saving of 27% to 31% was really none
  (`docs/benchmarks/mbpp-live-paired-hidden-v0.13.0.txt`). The scorecard
  names the way to measure it: a paired challenger. Receipt fields and `--json` output are unchanged.
- `firstpass scorecard`: the row "served by cheapest rung" is "served by bottom rung", and a route with
  nothing to compare no longer says "-0% more".

## [0.13.0] - 2026-12-25

### Upgrading
- **Auditors upgrade before the proxy does.** Nearly every new receipt has `price_sources`. An older
  `firstpass verify` drops fields it does not know before hashing, so it reports the chain as tampered.
- **Other costs change,** because these built-in prices did not match the vendor's page on 2026-12-23:
  `openai/gpt-5.5` output is $30, not $15, per million tokens, and prompts over 272,000 tokens bill at
  $10 / $45; `openai/gpt-4.1-mini` cached input is 0.25x the input rate, not 0.1x; `google/gemini-2.5-pro`
  is retired and Google bills it as `gemini-3.8-flash`. Spend caps count the new amounts.
- **Two built-in prices were too high.** `anthropic/claude-sonnet-5` was $3 / $15 per million tokens and is
  $2 / $10 (1.5 times too high); `anthropic/claude-opus-4-8` was $15 / $75 and is $5 / $25 (3 times too
  high). **Receipts written before this release overstate cost for those two models**, and overstate
  savings when either is the top rung. They are not rewritten: the chain is append-only. Spend caps now
  count the lower amounts, so a cap admits more calls.
- **Published benchmark figures changed for the same reason.** The simulated cost per success against
  always-top goes from -65% to -47%, and the simulation's go/no-go test from PROCEED to STOP. On 974
  recorded MBPP tasks, gating against always-opus goes from 57% less to 20% less per success; against
  always-sonnet, from 12% less to 11% **more**. Old and new figures, by artifact: `docs/benchmarks/README.md`,
  Corrections.
- **A rung can now be skipped as too small without `context_window` being set:** the catalog has the
  window. If no rung fits, the caller gets the vendor-style "prompt is too long" error without a call
  being made. A `[[price]]` `context_window` overrides the catalog's.
- **With virtual keys, a model that was refused for having no price may now be served.** Key model lists
  and caps apply as before.
- **Nothing changes with one replica.** `FIRSTPASS_REDIS_URL` is read only with virtual keys or the MCP
  gateway on.
- **From one replica to several with virtual keys:** run `firstpass key import` with `FIRSTPASS_DB` naming
  the old store and `FIRSTPASS_REDIS_URL` the shared one, then start the replicas. What the old store
  spent that day is not carried over, so do it at 00:00 UTC or accept up to twice each cap that day.
- **Back to one replica:** each replica keeps a copy of the keys, so any of the stores works on its own
  with `FIRSTPASS_REDIS_URL` unset. It knows only its own spend of that day.
- The container image is now built with the `redis-cache` feature. The release binaries are not.

### Added
- **A bundled model catalog (ADR 0024).** 463 models can be named in a ladder with no `[[price]]` block:
  127 at 9 vendors and 336 through OpenRouter. Each has its list price, the page it was read from and the
  date. A `[[price]]` block wins over it, and a model in neither is still refused.
- `firstpass models [--provider NAME] [--json]` and `firstpass models check <provider/model>`.
- `price_sources` on receipts: whether each price was the operator's or the catalog's, and of what date.
- `firstpass doctor` and startup warn about a catalog price that is over 90 days old or has a known
  problem.
- **`firstpass calibrate` warns when answers began above rung 0** (`ltt` and `conformal`). A rung reached by
  climbing answers harder requests than one started at, so the threshold holds only for the start-rung mix
  it was learned on. Recalibrate after changing the bandit, the prior, promotion, pinning or max mode.
- **Study: choosing the start rung per traffic class** (`docs/benchmarks/first-pick-replay.md`, ADR 0023).
  It missed three of its five pre-registered criteria, so no default changed and the proxy still starts at
  the cheapest rung. The scorecard has a new section that compares start rules.
- **Virtual keys and the MCP gateway on several replicas** (experimental, off by default, ADR 0025). They
  share a Redis named by `FIRSTPASS_REDIS_URL`; without it they still refuse to start.
  - Key and team budgets, `--rps` and `--max-inflight` hold over all replicas, and budgets are not divided
    by their number. A revoked key is refused from the next request everywhere.
  - While Redis gives no answer, virtual keys and MCP calls get a 503 and nothing is sent. After it
    restarts, keys are refused until every replica has written back its spend and revocations.
  - MCP tool lists, pins and sessions are shared. `max_streams_per_tenant` is divided by the number of
    replicas.
  - `firstpass key` works on the shared store when `FIRSTPASS_REDIS_URL` is set. New: `firstpass key
    import` and `firstpass mcp-repin <server_id>`.
  - Helm: `redis.url` and `redis.existingSecret`. The chart refuses either feature without them above one
    replica, and with an image up to v0.12.0.
  - Use `rediss://`: without TLS, anyone on the network path can take over virtual keys. The certificate is
    checked against the system's CA certificates or `SSL_CERT_FILE`.
  - Run one Redis, or fence the old primary on failover. A replica that has seen a later confirmed state
    refuses a Redis that was left behind, until every replica has written back to it; that memory is in the
    replica's store, so keep `persistence` on. New runbook: `docs/runbooks/shared-redis.md`.
  - A team cap is read again when a request's worst case is reserved, with one replica or several: a cap
    lowered while the request's body was being read binds that request.
  - With virtual keys, `/readyz` answers 503 while the shared store cannot be used, and for good on a process
    whose identity another one took. While Redis is down no pod is ready, so the Service has no address.
  - Optional Helm `redis.networkPolicy`: only the proxy's pods may connect to a Redis in the same namespace.
    Off by default. The runbook has a Redis user limited to `fp:*` and the commands used, and the steps after
    someone else could write to that Redis: clearing it is not enough.
  - Tested with local processes and Redis servers, not on a cluster.
- Metrics `firstpass_shared_store_up`, `firstpass_vk_store_unavailable_total` and
  `firstpass_mcp_store_unavailable_total`.

### Fixed
- **A receipt could say a call may have cost trillions of dollars.** With no cap set, a relayed request that
  asked for an absurd `max_tokens` and whose client left before the answer was receipted at that many
  output tokens: $92 trillion for `u64::MAX` on a $5 model. So was an enforced one on a model whose
  context window is not known. The estimate now counts no more output than the largest window of any
  model in the bundled catalog for each answer, and no more than 128 answers. Caps are unchanged: under a
  cap such a request was, and is, refused, and a receipt is what the cap held.
- **`firstpass key revoke` exits 1 when the Redis it reached is not confirmed by every replica**, and says
  the key may still be served. It printed "revoked" and exited 0.
- **`deploy/helm/tests/kind-team.sh`** runs two pods, virtual keys and a Redis on a kind cluster: a budget
  over both pods, a revocation, Redis replaced by an empty one, a pod replaced. Run once, on a local
  kind cluster with a Redis that has a password and no TLS; not on a managed Redis.

### Security
These were found by review in the shared store above and **existed only on unreleased `main`**. No release,
v0.12.0 included, has that code. If you run several replicas from a `main` build with virtual keys, update.
- **A key holder could remove their key's and team's daily cap.** A request with a huge `max_tokens`, finished
  while Redis was away or restoring, made the replica write back a wrong spend. After that every request was
  admitted. Such a request is now refused before it is counted, amounts are bounded, and spend is kept apart
  from reservations, so no end of a request can lower it.
- A key revoked on another server worked again when a Redis that had been demoted became primary once more. It
  is now treated like a restart (`master_replid`).
- A Redis set to `allkeys-*` eviction while it ran was still used. Every script now refuses it.
- What a key's last request cost, which the next one reserves at least, was known only to the replica that
  served it. It is now shared.
- A steady stream of finished requests could hold up a replica's report, so that others took it for silent and
  released its in-flight slots.
- **A Redis that was left behind by a failover and never demoted was believed again** by a replica whose
  address led back to it: with two local servers, that replica was served 15 more $0.10 calls on a key with
  $0.50 left, and replicas that went there one after the other spent a $2 cap twice. A write-back now counts
  only in a round that exists on one server, and a replica commits to it on disk first; a server with an
  earlier one is refused until every replica has written back. Still fence the old primary.
- **A pod with an empty store believed whichever Redis it reached.** It now asks every replica to write
  back again, so a server the others have left serves nothing. Each start of such a pod refuses virtual
  keys for up to about a second, and until every replica is up if one is down then: keep `persistence` on.
- **A replica stayed on an old primary that still answered** after the address had moved, and served keys
  revoked on the new one. It dials its address again every 3 seconds and follows it.
- **`firstpass key revoke` said "refused everywhere" on a Redis that every replica had left**, and exited
  0 while the key was served. It exits 1 unless every replica that reports to that Redis has saved the
  revocation, which includes the case that none is running.
- **A replica told a smaller `FIRSTPASS_REPLICAS` during a rollout confirmed the state without the new
  one** after Redis lost its data: $1.80 billed on a $1 key. Each replica now counts the largest number
  another one was told, for up to about 30 seconds after that one last reported. Still open: a new
  replica silent for longer than that, and two primaries while the number differs between replicas
  (ADR 0025).
- `firstpass key revoke` waits up to 8 seconds, so that replicas which have yet to follow their address
  are counted. Once it exits 0 the key is refused everywhere, if every replica was told the same
  `FIRSTPASS_REPLICAS`.
- Run against a local Redis Sentinel failover with the old primary left running: $2.00 billed on a $2 key.
  Not run on a managed Redis.

## [0.12.0] - 2026-12-23

### Upgrading
- **The proxy does not start if a config has one of these.** Run `firstpass doctor` with your config
  first. Each error names the rung or gate.
  - **A ladder or challenger rung with no provider** (`"claude-haiku-4-5"`), also on an `observe` route.
    It could never be served. Write `provider/model`: `"anthropic/claude-haiku-4-5"`.
  - **A rung with a space, a control character, or an empty, `.` or `..` part** (`"local/my model"`).
    Rename the model on your server, or serve it under another name.
  - **On a Gemini, Bedrock or Vertex provider, a model name with anything but** letters, digits, `.`, `_`
    and `-` (also `:` on Bedrock, `@` on Vertex), or not starting with a letter or digit: in a ladder, a
    challenger, a judge or a consistency gate. The name becomes part of the URL. A Bedrock ARN is
    accepted, raw or with `:` and `/` percent-encoded; no other percent-encoding is.
  - **A judge or consistency model with a control character.**
- A judge or consistency model with no provider still loads and works as it did: `"qwen"` calls the
  provider `qwen` with the model `qwen`, and a name that is no provider skips the gate with a warning.
- **The receipt store moves to schema 2 on first start**, and an older binary then refuses to open it.
  The change only adds a table: to go back, stop the proxy and run
  `sqlite3 firstpass.db 'PRAGMA user_version = 1'`. What the older binary then spends is not in that
  table, so going back and forward again on one day can pass `per_day_usd`.
- **From one replica to more:** publish a checkpoint first. The old volume claim is kept, with its chain,
  to archive and verify on its own. The new pods start new chains.
- **Change `replicaCount` at 00:00 UTC, up or down,** or accept up to twice `per_day_usd` that day: a
  replica does not know what others spent before the change. It logs a warning when its own store shows it.
- **A store that names a replica starts only as that replica.** Keep `FIRSTPASS_REPLICA_ID` set, with
  `FIRSTPASS_REPLICAS=1` when it runs alone again.
- **A blank `FIRSTPASS_PROMPT_SALT` is now the same as none.** It used to hash with no secret at all. If
  yours was blank, prompt hashes and derived session ids change.
- **The `byok receipt` log event names the caller's key by a salted hash,** `key:<hash>`, not by its plain
  SHA-256. The day ledger does the same. A build of `main` from before this change stored plain hashes;
  its caller-key rows for today are dropped on first start, so those keys start the day again.
- **A client has 60 s to send its whole request body,** then gets a 408. `FIRSTPASS_BODY_TIMEOUT_SECS`
  (1 to 600) changes it for slow links.
- **Auditors upgrade before the proxy does.** An older `firstpass verify` drops fields it does not know
  before hashing, so it reports a chain with `replica`, `stream_window`, `client_gone` or
  `cost_estimated` in it as tampered. The last two need no new setting to appear.
- **More 402s under bursts with `[budget] per_day_usd`.** On observe passthrough and embeddings the cap
  now reserves each call's worst case, where it used to reserve the key's last cost. Send a realistic
  `max_tokens` or raise a tight cap. Requests with no credential now share one capped budget per tenant
  (they were not capped), and a refusal writes a receipt.
- **Agents that disconnect on a timeout and retry:** a buffered call whose client has left goes on for
  up to 30 s and is billed if it finishes. `FIRSTPASS_DISCONNECT_GRACE_SECS = 0` drops it at once; it is
  then recorded at its worst case.
- **An enforced request whose client left while the vendor was silent ends as an error receipt**
  (`served_from = "error"`, `client_gone`), with no further rung.
- **`/readyz` can answer 503 on a full proxy.** A balancer that uses it stops sending requests there.
- A rung whose model holds a `/` used to fail and pass the request to the next rung. It is now served,
  so traffic and spend can move to it.

### Security
- **Release provenance and SBOM.** Releases cut from here on get GitHub artifact attestations for every
  file on the release page and a CycloneDX SBOM asset (`firstpass-proxy.cdx.xml`); the container image
  gets a signed attestation plus BuildKit provenance and SBOM records. README, "Verify a release", has
  the commands. No release has been cut with this yet.
- **A caller's key no longer reaches a custom provider.** A `[[provider]]` without `api_key_env` was
  sent the caller's credential for its dialect (or the server's ambient one), so a keyless local or
  third-party host received an OpenAI or Anthropic key. Now the caller's key goes to the built-in
  provider of its own vendor only, and a keyless `[[provider]]` gets no credential header at all.
  **Behaviour change:** if you relied on this (an `openai` override pointing at your own gateway, or
  a Gemini rung using the client's `x-goog-api-key`), set `api_key_env`, or the new
  `forward_caller_key = true`, on that block.
- **A relay carries only its own vendor's credential.** The un-gated relays shared one header list, so
  a client that sent both an Anthropic and an OpenAI key had both forwarded to whichever vendor the
  request was relayed to. Each relay now sends its own vendor's credential and version headers. On
  `/v1/messages`, `Authorization` is dropped when `x-api-key` is present; sent alone (Claude OAuth)
  it is relayed to Anthropic as before.
- **Repairing tool-call ids takes bounded time.** A request could choose ids that made the repair
  quadratic and hold a worker thread. It is now linear, and a request with a non-string id, more than
  65,536 ids to replace, or more than 64 collisions is a 400 before any provider is called.
- **A route nobody has listed is refused for virtual keys.** The default was to accept the key there
  without metering it, so a route added later would have been open. `/v1/feedback`, `/v1/capabilities`, `/v1/models`, `/v1/receipts`,
  `/v1/experiments` and `/v1/spend` work as before.

### Added
- **Streaming while verifying: `stream = "window"`** on an enforce route (ADR 0021). A streaming
  `/v1/messages` or `/v1/chat/completions` client gets the answer's text while it is generated, except
  the last `stream_window_chars` characters (default 400), which wait for the gates. **This is a weaker
  promise than the default**, which is unchanged: a client can be shown part of an answer that then
  fails. That stream ends in an error, never in another model's answer, and is recorded and counted as a
  served failure; one the client abandoned after seeing part of it is charged as a failure too. An answer
  that fails before anything was sent escalates as before. Rejected at parse
  on a route with a `[guard] block_on_fail` gate. Requests it cannot serve are buffered. New receipt
  field `stream_window` and metric `firstpass_stream_window_total`. Tested against local mock
  upstreams, not a live provider.
- **Receipts can name their replica.** With `FIRSTPASS_REPLICA_ID` (a name ending in a number, `fp-1`)
  and `FIRSTPASS_REPLICAS` set, every receipt carries `replica: {id, of}` inside the hash, and
  `firstpass checkpoint` names the chain `traces@fp-1`. `firstpass verify` takes `--file` more than once
  and checks the set: exit 5 names a replica whose chain is missing, and a chain given twice or mixing
  replicas exits 1. With neither variable set, receipts and their hashes do not change
  ([ADR 0022](docs/adr/0022-replica-chains.md)).
- **More than one replica, with limits.** The Helm chart takes `replicaCount`. Above 1 it needs an image tag that is a full version from v0.11.1 on, a digest, or
  `image.supportsReplicas=true` for your own build. At 1 it renders what it
  did before. Above 1 it is a StatefulSet with a volume per pod, kept on scale-down and uninstall. The
  replicas share no counter, so each enforces 1/N of the session, day and shadow caps and runs the risk
  controller at `delta`/N: together they stay under the cap, but a caller whose requests all reach one
  replica is refused at cap/N. Virtual keys, the MCP gateway, a challenger without `redis_url` and the
  default prompt salt stop such a proxy from starting. Reports, the panel and the read endpoints name
  their replica, and `calibrate` refuses a store that holds one replica's share of the traffic. No
  autoscaling. Tested as local processes; not run on a cluster
  ([guide](docs/guide/quickstart.html#replicas)).
- **`firstpass provider list`, `add` and `test`.** `add` prints the config blocks for Ollama, LM Studio,
  vLLM, llama.cpp or Azure OpenAI and writes nothing; `test` asks a host for its model list and exits 1
  if it does not answer. Only a provider of your config is sent a key, and only its own.
- **Azure OpenAI** as `auth = "azure_api_key"` with a required `api_version`. A rung names the
  deployment. Tested against a local mock, not against Azure.
- **Several keys for one host:** `api_key_envs` (2 to 8) on an OpenAI-dialect or Azure `[[provider]]`.
  The next key is used only on a 429, one request makes at most one call per key that is set, and the
  usual 429 retries do not run on top.
- **`OpenAI-Organization`, `OpenAI-Project` and `OpenAI-Beta`** go to the built-in `openai` provider
  beside the caller's own key, and to the OpenAI relays. No other provider gets them, and they are
  removed from virtual-key requests.
- **Relays for calls that used to be a 404:** `POST /v1/embeddings`; `GET` and `DELETE
  /v1/responses/{id}`, `/cancel` and `/input_items`; Anthropic message batches (create, get, cancel,
  results). Not gated.
  - Embeddings are held to `per_day_usd` and `per_session_usd`. A model with no `[[price]]` is a 400 that
    prints the block to add, and nothing is sent.
  - Creating a batch is a 400 while any `[budget]` cap is set, since its cost is not known then.
    Otherwise its receipt says `ungated_reason = "batch_cost_unknown"`. `firstpass spend`, `savings` and
    `scorecard` report such batches and background responses as "N batch or background submissions,
    cost not recorded" (`cost_not_recorded` in `--json`).
  - An embeddings answer that is over 64 MB, breaks off or reports no usage is charged an estimate, one
    input token per byte of the request, and the receipt says `embeddings_cost_estimated`.
- **`anthropic-beta` is passed to Vertex.** It is not passed to Bedrock. Tested on the request that is
  built, not against Vertex.
- **`firstpass launch aider`** sets `ANTHROPIC_BASE_URL` and `OPENAI_BASE_URL`.
- **Tool turns and images on mixed-vendor ladders:** each rung is sent the request in its own
  dialect, so a Claude Code turn can be gated on OpenAI-compatible, local or Gemini rungs and
  escalate to Anthropic within one request, and OpenAI-inbound tool turns can be gated on a mixed
  ladder. The client always gets its own dialect back, streams included.
  - Requests that used to be relayed on such ladders are now answered by the ladder's models, which
    is a behaviour change for existing mixed or cross-vendor configs. `enforce_structured = false`
    restores the relay.
  - A rung that cannot carry a request (server tools, documents, some images) or whose provider has
    no key is skipped and listed in the receipt's `skipped_rungs`.
  - A 400/422 on a translated body climbs the ladder, while one on your own body still stops it; if
    every rung called on an Anthropic client's all-translated ladder rejects it, the request is
    relayed (`translation_rejected`) to the client's own vendor with the client's own key, even when
    every rung is local. Not when a rung failed another way, or a gate of the route is in
    `[guard] block_on_fail`. The receipt lists each refusal (`skipped_rungs`, `rejected_<status>`).
  - Tool-call ids another vendor would reject are mapped one-to-one per request, so a session can
    change vendor mid-conversation.
  - `xhigh`, `max` and `output_config.effort` cross dialects; a lowered level is recorded as
    `effort_rewritten` with detail `clamped`.
  - Chat `tool_choice`, `parallel_tool_calls`, `stop`, `temperature` and `top_p` now reach Anthropic
    and Gemini rungs where the model takes them.
  - New loss kinds `image_relocated` and `upstream_transformed` (input edits the provider reports).
    **A receipt with either cannot be read by an older Firstpass binary**, so read receipts written by
    this version with this version or later. Older receipts read and verify as before.
  - Limits: translation is tested against local mock servers, not live providers; Responses hosted
    tools and Gemini inline images are still relayed; a same-dialect rung gets
    your own body with `model` set, `stream` removed and tool-call ids repaired, so an effort field
    an older Claude model rejects is still a 400.
- **Row 4 — Session spend re-seeded at boot:** A restarted proxy now reads today's
  receipts from the SQLite store and re-seeds in-memory session spend (`SessionMeter`) before the first
  request arrives. Day spend is stored (see `per_day_usd` under Fixed). Agent and request
  counters reset on restart (table in `budget.rs`).

- **Row 7 — Long-context price tiers:** `[[price]]` and `ModelPrice` gain three optional fields:
  `long_context_threshold` (total input tokens), `long_context_input_per_mtok`, and
  `long_context_output_per_mtok`. When total input tokens exceed the threshold the whole request
  flips to the higher rates (step function, matching Google Gemini Pro's >200k pricing). Built-in
  prices are unchanged. Parse errors for unpriced rungs now show the new commented-out optional
  fields in the suggested `[[price]]` block.

- **Row 8 — Trace store schema version and exclusive-writer lock:**
  - `PRAGMA user_version` is set to `SCHEMA_VERSION = 1` on every migration. Opening a database
    with a newer version fails with a clear message directing the operator to upgrade the binary.
  - A PID lock file (`<db_path>.writer.pid`) prevents two proxy processes from forking the hash
    chain on the same database. A stale lock (dead process) is silently overwritten; an alive
    competing process returns a named error.
  - `firstpass store stats` — prints schema version, row counts, oldest/newest timestamp, chain
    head, and approximate DB size.
  - See `docs/runbooks/store.md` for backup, restore, rotation, and upgrade procedures.

- **Row 22 — GitHub artifact attestations:** `dist-workspace.toml` sets `github-attestations = true`.
  UNVERIFIED against the live release workflow — does not trigger a release; the attestation
  workflow requires `id-token: write` permission which cargo-dist should configure automatically.

- **`/readyz` endpoint:** A `GET /readyz` probe distinct from `/healthz`. Returns `200 {"status":
  "ready"}` only when the trace store is reachable with a quick read; returns `503` on store error.
  The Helm chart now wires `readinessProbe` to `/readyz` (liveness stays at `/healthz`).

- **Opt-in auth on `/metrics` and `/panel`:** Two new env vars restrict access:
  - `FIRSTPASS_REQUIRE_METRICS_AUTH=true` — `/metrics` requires a valid tenant API key.
  - `FIRSTPASS_REQUIRE_PANEL_AUTH=true` — `/panel` requires a valid tenant API key.
  Both default to open (no auth). See the threat model for the tradeoff.
- **Onboarding UX improvements (round 2):**
  - `firstpass onboard --help` (and `-h`) now prints the subcommand's own usage and exits 0
    without running anything. All subcommands answer `--help` before dispatch.
  - `firstpass` with no arguments shows a short ~8-line "start here" instead of the full help wall.
    `firstpass --help` shows the full grouped help with section headings (START / RUN / SEE / PROVE / ADVANCED).
  - Auto-detect: when `claude` or `codex` is on PATH, `firstpass onboard` selects the coding-agent
    preset without asking. No flag required. Any explicit ladder flag (`--provider`, `--shape`, etc.)
    still wins over auto-detect.
  - Non-interactive with no coding CLI and no flags: a minimal observe config (gate: `non-empty`)
    is generated instead of the JSON-extraction example with `id`/`total` schema. The
    JSON-extraction example config still appears when `--shape json` is explicitly passed.
  - After `firstpass onboard --apply`, a keyless self-test runs in-process (same path as
    `firstpass handshake`), prints `trace_id` and `chain_verified`, and says `firstpass doctor`
    if it fails. In `--json` mode, the self-test result appears as `selftest` in the output object.
  - Step wording is now plain English stating what changes on disk or in the environment.
    Dry-run ends with the single next command (`Run: firstpass onboard --apply`).
  - `Environment` now exposes `has_codex_cli` (codex CLI on PATH detection).
  - `kiosk::selftest` is now `pub` for use by `cmd_onboard`.

- **`firstpass scorecard`:** one screen, or `--json`, from your own receipts: saving, wrong answers with
  an exact interval or "unmeasured", escalation, gate results, overhead and stops.
- **One evaluation suite:** `firstpass-bench --suite` scores every offline scenario on the same metrics
  with intervals and provenance, and `--check` fails on a regression. CI runs both. See
  `docs/benchmarks/scorecard.md`. Limit: simulations and replays only, no live calls.
- **Metrics reference, dashboard and alerts:** `docs/observability/metrics.md` is checked against the
  code by a test. The dashboard and 19 alert rules moved from `docs/observability/` to
  `deploy/observability/`. **Breaking for rule files you loaded by path**, and
  `FirstpassFalsePassSLOBreach`, `FirstpassTracesDropped` and others were renamed. New metrics:
  `firstpass_gate_auto_disabled_total` and `firstpass_served_failure_target`.
- **Agent-first onboarding UX:** `firstpass onboard --json` emits a stable JSON plan (steps,
  config TOML, activate command, offboard command, next_command) so an agent can complete setup
  without scraping prose. `firstpass doctor --json` serializes the health report to `{"healthy":
  bool, "checks": [...]}` with a `fix_cmd` field on every failed check naming the exact shell
  command to fix it. Exit codes are 0/1 throughout. All commands suppress interactive prompts when
  stdin is not a TTY. `firstpass handshake` now adapts `route_your_agent.env` to the detected
  provider (OpenAI → `OPENAI_BASE_URL`, Google → `GOOGLE_GEMINI_BASE_URL`) and adds `export_cmd`
  and `offboard.cmd` fields. Key values never appear in any output. Quickstart docs extended with
  an agent-interface section documenting all three JSON shapes.
- **Session and day budgets with worst-case reservation:** `[budget] per_session_usd` and enforce-mode
  `per_day_usd` reserve each call's worst case before it is sent; receipts gain `final.budget_stop`.
  Limit: in memory per process, gate spend is not reserved, and a client that rotates session ids
  escapes the session cap.
- **429 handling:** `[escalation] rate_limit_retries` (default 2) and `rate_limit_max_wait_ms`
  (default 3000) retry the same rung, then fail over; `@batch` rungs are not retried.
- **Response disclosure and request pin:** `x-firstpass-served-model`, `-rung`, `-route`, `-reason`,
  `-gated`, `-ungated-reason`; `x-firstpass-model` pins a request to one rung of its route's ladder
  (ignored in observe); receipts gain `ungated_reason`. Streams report these in an SSE comment.
- **Circuit breakers (`[breaker]`):** per-session request, agent and depth limits, repeated failed
  tool calls and body size, with `on_trip = "refuse"|"warn"`; trips are receipted as `final.breaker`.
  Limit: per process, and session limits key on client-supplied headers.
- **Context-window pre-flight:** `[[price]] context_window` skips rungs a request cannot fit
  (receipt `skipped_rungs`); no windows are built in.
- **Concurrent gates and latency fields:** gates run concurrently; receipts gain
  `attempts[].gate_ms` and `final.ttfb_ms`, and `firstpass latency` splits proxy overhead, gate
  time, time to first byte and escalation tax. Route key `stream = "buffer"` is the only mode;
  `"window"` is rejected. A [mock-upstream micro-benchmark](docs/benchmarks/proxy-overhead.md)
  records proxy overhead; it is not a provider measurement.
- **Certificate v2 (ADR 0019):** paired experiments count the first pair per session, and
  `firstpass experiment` prints what each certificate covers. `firstpass evals` reports gate false
  accepts from downstream outcomes with an exact interval, or "unmeasured". Limit: those labelled
  answers are not a random sample (see the audit slice below).
- **Several challengers per route (ADR 0019 §A):** repeat `[[route.challenger]]` (paired mode).
  Certification uses Holm's step-down, so the chance of certifying any challenger that is worse by
  the margin is at most `alpha` across all of them; reports state K, rank and threshold. Halts are
  not corrected. Limit: each challenger is a full extra model call on sampled requests.
- **Randomized audit slice (ADR 0019 §D):** `[escalation.audit] rate` marks a random share of
  sessions on their receipts without changing how they are served; `firstpass evals` reports the
  gate's false-accept rate on them as a random-sample estimate. Limit: you must label every marked
  session, and the report counts the ones you have not.
- **`firstpass onboard --preset coding-agent`:** one commented `firstpass.toml` for Claude Code or
  Codex with request-class routes, session pinning on the main loop, breakers in warn mode and
  budgets left commented out. `firstpass doctor` now reports the share of recent requests that
  carried no request class. Proxy defaults are unchanged.
- **Gate pass-rate drift alarm (advisory):** flags a (route, model) whose gate pass rate has moved
  from its own reference, with a 1% lifetime false-alarm bound per key and no model calls. See
  `docs/observability/gate-drift.md`.
- **Model aliases and sunset warnings:** `[[model_alias]]` names a model so one line retargets
  every ladder; `[[price]] sunset` (operator-supplied) drives startup/reload warnings,
  `firstpass doctor`, `firstpass_model_sunset_days` and an `x-firstpass-model-sunset` response header.
- **Chain checkpoints:** `firstpass checkpoint` prints each receipt chain's head, and
  `firstpass verify --checkpoint` detects truncation (exit 3) and whole-chain rewrites (exit 4)
  against a published line. Plain `verify` detects neither.
- **Helm chart** (`deploy/helm/firstpass`): single-replica Deployment with a persistent receipt
  store, non-root read-only-root security context, referenced (never templated) key Secret and an
  optional ServiceMonitor.
- **OpenTelemetry trace export (opt-in):** set `OTEL_EXPORTER_OTLP_ENDPOINT` to send each finished
  request as OTLP/HTTP JSON spans (model, tokens, cost, routing decision), continuing an inbound
  `traceparent`. No prompt or completion content, credentials or raw session ids are exported, and
  export never blocks a request. New metrics `firstpass_otel_spans_dropped_total` and
  `firstpass_otel_export_failures_total`. See `docs/observability/opentelemetry.md`.
- **Loss ledger:** every element translation drops, rewrites or adds is recorded on the receipt
  attempt (`losses`; omitted when empty, older receipts verify unchanged), disclosed in the
  `x-firstpass-losses` response header (SSE comment when streaming), counted in
  `firstpass_translation_losses_total{kind,direction}` and shown by `firstpass explain`.
- **Cache-aware session pinning (ADR 0020):** routes with `[route.session] policy = "pin"` pin each
  `(session, agent)` to one model and move down only when list-price break-even arithmetic says it
  pays. A session that escalated is not sent back down on cost alone, and auxiliary calls neither
  read nor move the pin. Five rules (Cold, PinnedToolLoop, Stay, Downgrade,
  UpgradeGateFail) are recorded on every trace receipt under `session_pin`, including, when a downgrade
  was weighed, the break-even calculation and a post-serve reconciliation delta. Limit: list-price arithmetic, not
  measured on live traffic; effort-first upgrades are reserved and not implemented. Config rejects
  `policy = "pin"` + `speculation > 0` or `session_promotion` on the same route.
  `firstpass spend --switches` adds a switch-penalty summary. Metrics:
  `firstpass_switch_penalty_estimated_usd_total` and `firstpass_switch_penalty_billed_usd_total`.
- Per-session cache ledger (which provider cache is warm, and how large) and the switch
  break-even arithmetic. Recorded only; routing is unchanged.
- `[[price]] cache_write_multiplier` (default 1.25) and `[cache_ttl_secs]` (default 300 per
  provider).
- Routes can match `request_class`, `agent_type` and `client_model`, read from the headers Claude
  Code and Codex already send. `task_kind` is now set for `explore` and `review` agents, so those
  routes match. `firstpass launch claude` sets `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`.
  `FEATURE_VERSION` 3 -> 4; older receipts verify unchanged.
- `firstpass spend`: cost and the fresh/cache-read/cache-write/output token split by session, agent,
  subagent, request class, agent type, model or key, with a per-session agent tree and a
  growth-over-baseline drain alert. Also `GET /v1/spend`, two `/panel` tables and
  `firstpass_spend_*` metrics.
- Receipts record Claude Code's `agent_id` and `parent_agent_id`; observe receipts now carry
  `agent` and `subagent`.
- `kill -HUP <pid>` reloads `FIRSTPASS_CONFIG` without a restart (unix). In-flight requests finish
  on the old config; a refused file changes nothing. Logged and counted in `/metrics`.

### Changed
- An enforced OpenAI Chat request no longer forwards `stream_options` to a rung it calls without
  streaming; OpenAI documents the field as valid only with `stream: true`.

- **`firstpass calibrate` defaults to `--method ltt`** (was `conformal`). On the held-out replays
  in `docs/benchmarks/scorecard.md` the exact-binomial method certifies a threshold where the
  Hoeffding-based one certifies none. Scripts that relied on the old default must pass
  `--method conformal`; the two can choose different thresholds from the same data.
- **An upstream 4xx is returned as that 4xx, not a 502.** When a provider refuses a request (400,
  401, 402, 403, 404, 413, 422) the client gets the same status, an error type its SDK does not
  retry and a message naming the class; a prompt that fits no rung is a 400 `prompt is too long`.
  The provider's own body and host are never echoed. 429, 5xx, 408 and 409 behave as before.
- **Errors use the inbound API's envelope:** Anthropic gets the top-level `"type": "error"`, OpenAI
  `code` and `param`, Gemini `code` and `status`. `error.type` and `error.message` keep their place.
- **Refused, paused and window-limited answers are recognised.** Receipts gain
  `attempts[].stop_reason`. A refusal is served without climbing by default (new route key
  `on_refusal = "escalate"` climbs instead) and is no longer cached as a pass; an answer cut off by
  the model's context window is `truncated` and fails `non-empty`. Translated clients now see
  `refusal` / `content_filter` / `SAFETY` where they saw a normal stop, and a Gemini answer blocked
  before any output is no longer an engine error.
- **Risk certificates can be recomputed:** an e-process certificate on a receipt gains
  `calibration_n` and `calibration_digest`, a commitment to the outcomes and parameters behind its
  e-value (ADR 0011 addendum). `aci` and `fixed` thresholds carry neither.
- **Shutdown waits for the receipt writer,** up to 5 seconds, and warns if receipts are still queued.
- **Two config keys that did nothing are now rejected at parse:** `match.language` (nothing detects a
  request's language, so the route never fired) and `upgrade_on = ["repeat_tool_errors"]`. A config
  that has either no longer starts; remove the key.
- The proxy shuts down gracefully on SIGTERM as well as Ctrl-C. It used to ignore SIGTERM, so
  `docker stop` and Kubernetes waited out the grace period and killed it.
- With `FIRSTPASS_CONFIG` set, SIGHUP no longer terminates the proxy.

### Fixed
- **A window stream always says so in its headers.** `x-firstpass-stream-mode: window` was missing when
  a Messages client was served by another vendor's rung.
- **`deploy/helm/tests/kind-replicas.sh` runs with kubectl older than 1.31.** It has now been run on a
  local kind cluster.
- **`per_day_usd` survives a restart.** The day's spend was in memory, so every restart lifted the cap
  back to its full amount. It is now stored, for each caller key (by a salted hash) and tenant, and read
  back at boot; if it cannot be read, the proxy does not start. A call in flight when
  the process is killed is not counted, though the vendor may bill it, and a killed process can lose
  the last few milliseconds of settled spend. Session caps were already re-seeded.
- **A burst can no longer pass `per_day_usd`.** On observe passthrough and embeddings, concurrent calls
  were let through on the strength of the last call's cost. Every path that calls a model now reserves
  the call's worst case first, refuses with a 402 when it does not fit, and settles to the actual cost.
  Shadow, probe and paired-challenger calls are held to the day cap too, and skipped when they do not
  fit. What the cap does not cover is listed under `[budget]` in the configuration guide.
- **A client that hangs up leaves a receipt.** The call was billed, but the request was dropped with
  its connection. Now nothing new is started for that client: no further rung, retry, probe or paired
  challenger. The call in flight gets `FIRSTPASS_DISCONNECT_GRACE_SECS` (default 30, 0 to 600) to finish
  and is then dropped, so a hung vendor cannot keep a request slot. A stream the client was reading is
  cancelled at once, an `@batch` rung is cancelled at the vendor, and a request still queued is dropped.
  The receipt says `client_gone`. SPEC §8.4 has the table for every path.
- **A call lost after it was sent is no longer receipted at $0.** The receipt has an estimate and
  `cost_estimated` (`embeddings_cost_estimated` as the reason for embeddings), and the caps are charged
  the same: the worst case, or the reported input plus the output cap for a relayed stream that broke
  off. On an enforced request a call lost in transit is charged to the caps only. A call the vendor
  refused, or never received a connection for, costs nothing. A connection reset part-way through a
  large upload is charged as a lost call unless the transport reports the upload itself as broken
  (it does not on Linux).
- **A call reserved and then not sent gives its reservation back**, and one in flight at 00:00 UTC is
  held and billed in the new day.
- **Requests with no credential cannot refuse paid ones.** Relayed ones have a day bucket of their own,
  and an enforced rung whose provider has no key reserves nothing.
- **Buffered observe calls end after 600 s.** They had no limit.
- **A client that sends headers and never a body gives its request slot back** after
  `FIRSTPASS_BODY_TIMEOUT_SECS`, and does not make `/readyz` fail.
- **`/metrics` answers while every request slot is taken, and `/readyz` turns 503** when every slot has
  been held for 60 s without one being given back (longer with a disconnect grace above 30 s). New gauges `firstpass_request_slots`,
  `firstpass_request_slots_in_use` and `firstpass_detached_calls`, and an alert rule.
- **`n` and `candidateCount` count in the estimate**, and so do Gemini's fields in snake_case. A request
  for eight answers was held at the cost of one, also on virtual keys.
- **The panel and `GET /v1/receipts` count batch and background submissions apart**, as
  `cost_not_recorded`, like the reports.
- **An embeddings model ending in `@batch`, `@low`, `@medium` or `@high` is a 400.** It was priced as a
  ladder rung.
- **A path with no route is a 404 for a virtual key**, not a 400.
- **`Auth`'s debug output leaves out the caller's OpenAI organization and project ids.**
- **Model names may contain `/`.** `openrouter/anthropic/claude-sonnet-5`, or a Together or Fireworks
  id, used to load as a rung and then fail on every request. The provider is now the text before the
  first `/` and the model is the rest. Names a request could not use are refused when the config is
  read (see Upgrading).
- **Bedrock ARNs work as rungs.** The `/` in one is encoded, so it stays one part of the URL. Not tried
  against AWS.
- **A `background: true` response can no longer pass a `[budget]` cap.** Its cost is not known when its
  receipt is written. **Behaviour change:** it is a 400 while any cap is set, as is a `/v1/responses`
  body Firstpass cannot parse. With no cap it works as before, and its receipt says
  `background_cost_unknown`.
- **With virtual keys, the credential check read the first of two `[[provider]]` blocks with one id.**
  Requests use the last; now the check does too.
- **The custom provider example in the docs had `/v1` in its base URL**, which sent calls to `/v1/v1/…`.
- **A blocking guard also stops the native Responses relay.** When every rung refused a Responses
  request's shape, or one did and another failed in passing, the request was relayed un-gated even
  with a gate of the route in `[guard] block_on_fail`. It now follows the `translation_rejected` rule:
  relayed only when every rung called refused it and nothing on the route blocks, with each refusal in
  `skipped_rungs`. **Behaviour change:** otherwise the client gets the error: 400 when every rung
  refused it (also when pinned, which was a 502) or the prompt fits none, 502 when a rung failed in
  passing.
- **`firstpass ope --start-rung` no longer prints $0 when no receipt has a propensity.** It says there
  is nothing to estimate and why; the new `--json` gives `"estimate": null` and `no_estimate_reason`.
- **A pinned request is never served by another model.** If the rung named by `x-firstpass-model`
  cannot run (no key, content it cannot carry, too small a window), the request is a 400 that says
  why and no other rung is called, also when `[escalation.condense]` is on.
- **A streamed relay's receipt hashes what the client sent**, like a buffered one, not the copy with
  `stream` removed.
- **No wrong propensity.** With `[escalation.exploration]` or Thompson sampling, a request that some
  rung could not run logs no `policy.propensity`, since the rung drawn may not be the one that ran.
- **A 400 from the proxy has the inbound API's own `error.type`** (`invalid_request_error`) on the
  Anthropic and OpenAI endpoints, and streamed Responses clients are told not to retry it.
- **Conformal calibration could certify part of a tied group.** When many answers share a gate score,
  `firstpass calibrate --method conformal` could stop partway through them and report a lower risk than
  the threshold really has. It now takes a tied score whole or not at all. **Recalibrate** if your gate
  gives few distinct scores, as test gates do. `ltt` was not affected. Published figures this changes
  are listed in `docs/benchmarks/README.md`.
- **Every lost receipt is counted.** `firstpass_traces_dropped_total` missed receipts lost to a dead
  writer or a refused database write.
- **Two latency queries never returned data.** The shipped alert and dashboard panel read histogram
  buckets the proxy does not export.
- An OpenAI-compatible host that ends a tool call with `finish_reason: "stop"` now reaches an
  Anthropic client as `stop_reason: "tool_use"`; it was `end_turn`, which stops an agent loop.
- A thinking budget is no longer sent to Haiku 4.5 and older over a tool call served by another
  vendor, which Anthropic answers with a 400.
- Chat audio, file and unknown content parts no longer reach an Anthropic or Gemini rung with the
  part removed: that rung is skipped.
- **`[route.rollout]`, guardrail demotion and `[route.shadow]` now apply to every inbound API.**
  Chat Completions and Responses ignored all three, so a 5% rollout enforced all of that traffic;
  Gemini ignored shadow. Expect less enforced traffic on those APIs if you run a rollout. Shadow no
  longer spends on requests the ladder could not have carried.
- **Savings on cached traffic.** The always-top baseline left out cached tokens while spend included
  them, so savings read low or negative with prompt caching. The baseline now prices the same cache
  reads and writes at the top rung's cache rates, assuming its cache would have been as warm. Stored
  receipts are unchanged, so totals that span the upgrade mix both.
- **One-hour cache writes are priced at their own rate.** Anthropic bills them at 2x input; they were
  priced at the 5-minute 1.25x, understating receipts, caps and pin arithmetic. Receipts gain
  `attempts[].cache_write_1h_tokens`, `[[price]]` gains `cache_write_1h_multiplier` (default 2.0).
- **Cancelled speculative calls count against caps.** With `speculation > 0`, a prefetch cancelled
  in flight is debited to `per_session_usd` / `per_day_usd` at its worst case. The receipt still
  records only known cost, so capped spend can exceed the sum of receipts.
- **The 10,000 distinct-keys-per-day limit is per tenant,** so one tenant cannot use it up for others.
- **OTel span names in observe mode** are the operation only (`chat`); the client's model string
  stays in `gen_ai.request.model`.
- **`firstpass evals` and `get_evals` never saw posted outcomes.** They read sealed receipts, which do
  not contain feedback, so gate false accepts always printed "unmeasured". Outcomes are now merged.
- **Paired experiments counted extra pairs per session after a restart.** The replay (also used by
  `firstpass experiment`) skipped the one-pair-per-session rule, so its e-values could exceed the
  live ones. Pairs now store a session hash; pairs stored before this still count singly.
- **Security: repeat-tool-call breaker.** Matching each tool result to its call scanned every earlier
  call, so one large request cost quadratic time on a worker thread. The search is now bounded.
- **Security: enforce-mode `per_day_usd`.** The cap was bucketed by the caller's credential header
  even when an operator key paid, so a new header value got a new cap. It is now bucketed by tenant
  unless every rung is paid with the caller's own key.
- **`/healthz` is outside the concurrency limit,** so a saturated proxy still answers its liveness probe.
- **Session pinning** no longer treats a failover past a provider error, rate limit or context skip
  as a gate failure.
- **Session pinning: overlapping requests.** A request that read the pin before another request
  escalated the session could write its older snapshot back and undo the escalation.
- **`final.total_latency_ms` doc comment corrected.** It is, and always was, the sum of the attempts'
  model-call latencies. The stored value is unchanged; the caller-facing figure is the new `final.ttfb_ms`.
- **Effort rungs on current Claude models.** An `@low|@medium|@high` rung, or an effort crossing
  from another dialect, was sent to Anthropic as `thinking.budget_tokens`, which Claude 4.7 and
  later reject with a 400. It is now `output_config.effort` with adaptive thinking; Haiku 4.5 and
  older keep the budget form. Not run against the live API.
- An Anthropic-inbound request served by an OpenAI rung sent `system` as an unknown top-level field;
  it is now a leading system message (and `stop_sequences` is sent as `stop`).
- A block-form `system` prompt was lost when the body was rebuilt (Gemini rung, condensed retry).
- The Anthropic stream renderer turned server-tool blocks into empty text and dropped citations.
- An `http(s)` image URL returned 400 on an all-OpenAI ladder that forwards the body verbatim.
- Verbatim carry re-ordered JSON object keys (`tools`, `messages`, `system`); key order is now the
  client's.
- Enforce receipts now record OpenAI-compatible `cached_tokens` (Chat and Responses) as cache reads
  instead of billing them as fresh input; observe does the same for non-streamed Responses bodies.

### Removed
- The startup warning and `firstpass doctor` line about ladders that can never gate tool traffic: no
  such ladder is left.

## [0.11.0] - 2026-12-18

Gateway features, each opt-in or default-off. Output guard gates, a canonical cache key with
re-gated similarity lookup, and the provider-reported model on every attempt. Two experimental,
default-off features pending external security review: an MCP gateway with its own receipt chain,
and virtual keys with per-key and per-team daily budgets. Plus Codex `apply_patch` grammar
checking, a native Responses enforce path, effort and batch-tier rungs, and security patches.

### Changed (behaviour with every new feature off)
- Provider HTTP clients no longer follow redirects (#297).
- A Gemini model path that is not `<model>:<action>` of `[A-Za-z0-9._-]` is refused with 400
  (#297).
- Streaming `/v1/responses` receipts are priced from the final `response.completed` /
  `response.incomplete` usage event; they were recorded at $0 (#297).

### Added
- Virtual keys (experimental, **default-off**): `FIRSTPASS_VIRTUAL_KEYS=1` lets an operator hand a
  team or tool a key (`vk_<16 hex>.<64 hex>`) that works with an unmodified SDK, spends the operator's
  provider keys from the server environment, and is held to a daily dollar cap per key and per team (within the limits listed below).
  Only a SHA-256 hash of each key is stored. It is pending external security review. Manage keys with
  `firstpass key team-budget | create | revoke | list`; receipts gain an optional `key_id`. This is a
  strict, hard-cap mode that gives up compatibility: requests are checked against allow-lists and
  anything not reviewed is refused with a 400 rather than metered, so ordinary agent turns fail:
  default turns of a coding agent that always sends a hosted web-search tool or a priority service
  tier, turns of another that use web search or beta flags outside the allow-list, and turns of a
  third that use search grounding or URL context. Admission reserves a
  worst-case floor (body bytes as input tokens plus the output cap, summed over every rung the request
  can reach), so a large request on a ladder that ends in the top-tier model can reserve most of a
  small daily cap; size caps for the worst-case request. Limits: budgets are per process (each replica
  enforces the cap separately); a restart re-seeds from receipts and forgets floor surcharges and
  in-flight reservations; a process abort loses dispatched-but-unreceipted calls; pricing tiers the
  table does not model (input above 200k tokens is priced flat); no rate limit on failed key lookups
  beyond the 64-slot verification queue; shadow, probe and paired-challenger evaluations are skipped
  for virtual-key requests; virtual keys are refused on `/mcp/*`; a softer metering-only mode is not
  built. The daily ledger can exceed the sum of receipts by the floor surcharges; the gauge
  `firstpass_vk_floor_surcharge_usd_total` reconciles it. Metrics `firstpass_vk_over_budget_total` and
  `firstpass_vk_verify_shed_total`. Three behaviour changes apply with the flag **off**: provider HTTP
  clients no longer follow redirects; streaming Responses receipts are priced from the final
  `response.completed` / `response.incomplete` usage event (they were recorded at $0); a malformed
  Gemini model path (anything but `<model>:<action>` of `[A-Za-z0-9._-]`) is refused with 400 (#294,
  #297, ADR 0017).
- MCP gateway (experimental, **default-off**): `POST /mcp/{server_id}` forwards MCP tool calls over
  Streamable HTTP to the upstream servers declared as `[[mcp_server]]`. It exists only when
  `FIRSTPASS_MCP_GATEWAY=1` and at least one server is configured; otherwise the path is 404. It is
  pending external security review and is not yet recommended for production use with untrusted
  tenants. The caller's credential is not forwarded (the gateway sends one operator credential per
  upstream, from `auth_env`), upstream addresses are checked at connect time, and every tool call
  that is forwarded or denied by policy gets a receipt in a second hash chain (a receipt slot is
  reserved before anything is forwarded; a call refused for capacity, with no slot free or the
  stream limit reached, is not forwarded and not receipted); arguments are stored as a hash and a size only. Per-server policy: `tenants`, `allow_tools` /
  `deny_tools`, `on_tool_change`, `on_unsupported_schema`, `input_requests`. `firstpass verify`
  reports the tool-receipt chain when it has records, and `firstpass doctor` checks the gateway
  settings. Limits: HTTP upstreams only (no stdio); one shared operator credential per upstream, no
  per-user OAuth; tool results are not scanned; argument validation covers a subset of JSON Schema
  and marks `schema_check: "partial"` on the receipt; session bindings, tool pins and caches are
  per process, so multiple replicas are not supported; a tool that silently drops out of later
  listings stays callable under its last admitted definition until a list-changed notification or
  re-listing; SSE streams have an idle timeout only; `firstpass verify --file` does not cover tool
  receipts (#293, #296, ADR 0018).
- Output guard gates: built-in `no-secrets`, `no-pii` and `injection-markers` scan the response text
  and every string in tool-call arguments with deterministic, precision-first patterns (credential
  formats, email addresses and Luhn-valid card numbers, a short literal phrase list). Not withheld by
  default: a hit fails the attempt like any gate failure (so it escalates) and the verdict and rule
  ids (never the matched text) land on the receipt, but the best attempt can still be served. `[guard] block_on_fail = [...]` makes the listed gates blocking: a failing attempt is
  never served, and if no rung is clean the request ends as a 502 `engine_error`. Nothing is
  redacted or rewritten. Observe passthrough is not scanned, there is no input-side check, and
  `injection-markers` is a low-recall heuristic, not a classifier. Withheld attempts increment
  `firstpass_guard_blocked_total{gate}` (#291, ADR 0015).
- Verified cache: `[escalation.verified_cache] key = "canonical"` (default `"raw"`) keys on the
  canonical JSON of the request minus `stream`, `stream_options`, `metadata` and `user`, so key
  order and transport-only fields no longer split identical requests. Opt-in
  `[escalation.verified_cache.similar]` (`threshold`, `max_candidates` default 256) offers a cached
  answer for a lexically close prompt (Jaccard over word 3-shingles of the final user message), but
  serves it only after the route's gates re-run for the new request and at least one gate that reads
  the request passes. It needs such a gate on the route, is not semantic, and is in-memory only
  (disabled with a startup warning under `redis_url`). Receipts gain `request.cache_key` and
  `final.cache_similarity`; `firstpass_cache_hits_total` gains a `kind` label
  (`exact`/`canonical`/`similar`) and `firstpass_cache_regate_rejections_total` is new (#292, ADR 0016).
- Each attempt on an enforce receipt records `reported_model`, the model id the provider's response
  says it served. It is the provider's own statement, not proof of which weights ran. When it
  disagrees with the requested model (version and date suffixes aside), the proxy logs a warning and
  increments `firstpass_reported_model_mismatch_total{provider}`; routing is unchanged (#289).
- Native Responses enforce path: on a route whose rungs all serve `/v1/responses`, a
  `store: false` request is forwarded to each rung as Responses with only `model` changed, so
  default Codex turns (hosted `web_search`) are gated instead of taking passthrough. A rung that
  rejects the request shape (400/404/422) is skipped; if every rung does, the request is relayed
  ungated with a single passthrough receipt. `previous_response_id`, `conversation`,
  `background: true` and any other `store` still take passthrough (#281).
- Agent routes match Claude Code, Codex and Gemini CLI with no client header: the agent is
  inferred from the User-Agent when `x-firstpass-agent` is absent or blank (#271).
- Gemini tool turns are gated. `thoughtSignature` on function calls is carried through enforce
  and replayed to Gemini rungs (an unsigned first call gets gemini-cli's synthetic signature);
  Gemini rungs now serve tool turns and `parametersJsonSchema` declarations are kept (#272).
- More real Codex turns are gated: reasoning items are dropped (no Chat rung can read
  `encrypted_content`), freeform `apply_patch` round-trips as a `custom_tool_call`, and
  Responses-only controls are stripped. Hosted `web_search` (on by default in Codex),
  MCP namespaces, compaction and explicit `store: true` still take passthrough (#273).
- `tool-args-valid` enforces JSON Schema `pattern`; Codex patches are checked against the
  patch envelope, so a malformed patch escalates (#273).
- `firstpass-bench --paired-replay`: $0 replay of ADR 0014 certified selection over recorded
  agent sessions. Verdict on all three recorded datasets: STOP (#274,
  `docs/benchmarks/agent-paired-replay.txt`).
- Ladder rungs can pin an effort level and a service tier: `provider/model[@low|@medium|@high][@batch]`.
  A rung prices as its base model, `@batch` at 0.5x. An `@batch` rung is skipped unless the request
  sends `x-firstpass-latency` (`<int>s|m|h|d`, clamped to 24h); only the Anthropic provider has a
  batch path, so on any other provider the rung abstains with nothing billed (#286).
- BYOK metering on observe passthrough (Anthropic, OpenAI-compatible, Gemini): spend is attributed
  per caller key (SHA-256; the key is never stored) and each response emits a receipt hash-chained
  per key per UTC day. `[budget] per_day_usd` caps each key; a key over its cap gets HTTP 402
  (`budget_exceeded`) and increments `firstpass_byok_over_budget_total`. When a cap is set, a new key
  beyond 10,000 distinct keys in a UTC day is refused (fail closed). State is in memory and resets on
  restart (#285).
- `tool-args-valid` checks Codex `apply_patch` against the full patch grammar, ported from Codex's own
  parser including its lenient `<<EOF` heredoc form. A patch with zero hunks fails (#278).
- Inbound Gemini `generationConfig.thinkingConfig` with a lone positive integer `thinkingBudget` is
  carried as reasoning effort and gated; `thinkingLevel`, both keys together, `0`, `-1`, a
  non-integer budget or any other key take observe passthrough (#279).
- `[[price]]` accepts `cache_read_multiplier` (default 0.1; `google/gemini-2.5-pro` is 0.25) (#279).

### Fixed
- OpenAI→Anthropic translation kept only the last `system` message and dropped `developer`
  ones, so gated Codex turns lost their base prompt; `max_tokens` default 1024 → 4096 and
  `max_completion_tokens` honoured (#275).
- Gemini rung receipts split cached prompt tokens out as cache reads (#272).
- A subprocess gate whose stderr was cut inside a multibyte character no longer panics (#287).

### Security
- Dependency updates for RustSec advisories: `serde_json` 1.0.157, `url` 2.5.9, `quinn-udp` 0.5.16,
  and `rusqlite` 0.44 (`libsqlite3-sys` 0.41) (#287).

## [0.10.0] - 2026-11-03

Coding agents. Claude Code, Codex, Gemini CLI and aider can be pointed at Firstpass and gated
per turn, with sessions grouped without a session header. A pre-registered granularity study
(#259) says where routing pays for agents and where it does not.

### Breaking
- An inline `gates` or `escalation.elastic.expensive_gates` id that is neither built in nor
  defined in a `[[gate]]` block is rejected at parse instead of silently skipped (#266).
  `deferred_gates` are exempt.

### Added
- **Gemini CLI inbound protocol** (#269): `/v1beta/models/{model}:generateContent`,
  `:streamGenerateContent` and `:countTokens`. Observe relays to Google, preserving the query
  string and SSE. Enforce translates, gates and re-streams requests that translate exactly;
  anything else (inline data, `thoughtSignature`, cached content, built-in Google tools,
  ambiguous tool pairing) is relayed ungated. With Gemini 2.5+/3, most tool turns after the
  first call carry `thoughtSignature` and are relayed, not gated. `firstpass launch gemini`
  sets `GOOGLE_GEMINI_BASE_URL`.
- **Streaming Responses API (Codex) is gated** on enforce routes and re-streamed as Responses
  SSE (#267). Requests with `previous_response_id`, `conversation`, reasoning items or
  hosted/custom tools are relayed, as before.
- Coding-agent sessions without a session header, from agent headers or the request body (#263).
- Built-in `tool-args-valid` gate; tool turns pass `non-empty`, `json-valid` and `schema` only
  when the request declared tools (#260).
- `count_tokens` passthrough and a real-CLI compatibility harness (#261); an enforce-mode
  harness that drives `claude -p` and aider against a fake upstream at $0 (#268).
- Observe relays `retry-after`, rate-limit and request-id headers so agents back off (#262).
- Paired challenger health persists across restarts; cluster-wide paired spend cap (#257).

### Fixed
- **`firstpass verify` reported freshly written chains as TAMPERED**: serde_json's default
  float parser read some stored costs one ulp off. `float_roundtrip` is on; hashes unchanged,
  chains written before the fix now verify (#268).
- Enforce for agents: tool steps, reply fidelity, `anthropic-beta`/OAuth headers, and a
  configured `api_key_env` always wins over client credentials (#260).
- `firstpass launch` points OpenAI-style agents at `<proxy>/v1` (#265).
- Observe receipts record real usage and cost for streamed and OpenAI traffic, and upstream
  errors, non-2xx replies and dated model names no longer produce false receipts (#256, #258).
- A challenger ladder accepts the built-in OpenAI-compatible providers (#254).

### Docs
- Coding-agent guide, README and site (#253, #255, #264). Granularity results: mid-session
  escalate-and-pin costs more than always-top at equal quality; per-session cheap/top loses
  quality; workload-level pool selection is far cheaper but not shown non-inferior (#259).

## [0.9.2] - 2026-11-01

Completes the 0.9.1 release on every channel. The 0.9.1 GitHub Release, Homebrew formula and npm
package never built, because GitHub's macOS 14 runner image is being retired (2026-11-02) and a
brownout cancelled the aarch64-apple-darwin job. 0.9.1 is on crates.io, PyPI and Docker only.

### Fixed
- Release builds aarch64-apple-darwin on `macos-15` (#251).

### Docs
- Live APPS result extended to 290 problems (65.2% vs 60.7%, undecided), and the APPS cost ratio
  corrected from 0.21 to 0.09 (#250).

## [0.9.1] - 2026-11-01

The first live paid run of certified model selection (sonnet-5 vs haiku-4-5, paired mode, real
Anthropic, sandboxed test gates) found defects no replay had. All are fixed here, and the
results are in `docs/benchmarks/live-certified-selection.md`.

### Fixed
- **Paired challenger graded on "served", not on a gate pass (#244).** A best attempt served after
  every rung failed counted as a pass, so a never-passing challenger could be certified. Shadow
  scoring had the same bug in `would_pass`.
- **A challenger error is a failed pair, not a skipped one (#248).** Errors cluster on hard
  requests; skipping them flattered the challenger toward certification.
- **A halted paired challenger kept running (#245)** and spending on every sampled request.
- **Enforce-path upstream timeout raised from 120 s to 600 s (#246).** Long generations returned
  502s, and in paired mode the dropped pairs biased the comparison.
- Paired challenger cost was never recorded, so paired mode could never recommend *adopt*. The
  paired daily cap reset on restart. With `redis_url`, a restart double-counted pairs (#243).

### Added
- Per-arm `health` on every experiment: errors and answers cut off at `max_tokens`, shown on
  `GET /v1/experiments`, `firstpass experiment` and the panel (#248).
- `truncated` on receipt attempts when the model stopped at the output-token limit (omitted when
  false, so existing receipts hash identically), plus a `truncated` count in the `/v1/receipts`
  summary (#248).
- Panel: Content-Security-Policy pinning its one inline script, paired-mode display (mode, sample
  rate, today's spend against the cap), and hash-routed views. `/v1/receipts` totals are now an
  incremental SQL aggregate: about 39 ms instead of about 4.3 s per poll at 164k receipts (#243).
- `scripts/live-paired/`: a reproducible live-run harness (spend-capped driver, sandboxed MBPP and
  APPS gates, seeded APPS fetcher) (#247).

## Earlier changes (shipped through v0.9.0, not yet split by release)

### Added: verified predictive routing prior + decision-model gate (both experimental, default-off)

`[escalation.prior]` — an optional pre-generation decision-model prior (TypeSafe's Jev) that answers
one cheap choice question per request and blends the result into the existing start-rung bandit as a
`P(pass | rung)` estimate, recorded on the receipt as `decision_prior`. **The gate still verifies
every output; a failed rung is never served.** Fail-open on any timeout/error/malformed reply.
Policy stamp `bandit@v3-prior`.

A new `decision = {...}` gate kind (`[[gate]]`) using the same Jev model as a cheap external
verifier (~$0.042/M input tokens) instead of a frontier LLM judge — errors ABSTAIN, never a
fabricated pass.

**Status, stated plainly:**
- `[escalation.prior]` — the original pre-registered *simulation* gate result was **PRIOR=STOP**
  (synthetic σ-sweep; ties plain Firstpass on $/success at σ=0, loses at higher noise). A second
  pre-registration replayed the same mechanism on 2,418 real recorded MBPP outcomes across three
  ladders, using **OpenJev** (Apache-2.0, run locally — not TypeSafe's hosted Jev) as the prior
  source: pooled $/success $0.01126 → $0.01075 (−4.6%, CI excludes 0), served-failure held.
  **Verdict: PROCEED** (real-data replay), ladder-dependent (0% win on the ~20x-price-ratio ladder).
  Block stays **default-off** — the replay is evidence about the prior mechanism, not about hosted
  Jev. See [`docs/benchmarks/openjev-prior-replay.md`](docs/benchmarks/openjev-prior-replay.md) and
  [ADR 0013](docs/adr/0013-verified-predictive-routing.md).
- A third pre-registration (`specs/prior-blend-and-decision-gate.md`) tested blending traffic-learned
  pass rates into the prior: pooled `prior+learned` $0.01094 vs `prior` $0.01075, paired diff
  +0.00019 [+0.00004, +0.00036] — excludes 0, the blend is worse. **Verdict: BLEND-NEUTRAL**, the
  prior alone stays the recommendation. That run also traced an earlier "cost-aware learned-p"
  savings claim (including any "~22% cheaper than first-pass" framing) to a hindsight leak — the
  arm decided and bucketed on each task's own realized (post-generation) cost — and withdraws it;
  the arm is now labeled `learned-p (hindsight)` in every report. See
  [`docs/benchmarks/prior-blend-replay.md`](docs/benchmarks/prior-blend-replay.md) and the
  correction addendum in [ADR 0013](docs/adr/0013-verified-predictive-routing.md).
- `decision` gate — measured as a second gate against 974 served MBPP answers (111 oracle-wrong)
  with **local OpenJev** as the verifier: catch rate 0.2162 [0.1441, 0.2973], collateral 0.1031
  [0.0834, 0.1228], AUC 0.6310 [0.5711, 0.6886] — below the pre-registered bar (catch ≥0.30 and
  collateral ≤0.05). **Verdict: NOT-RECOMMENDED** at τ=0.5. This measures OpenJev, not hosted Jev,
  which remains unmeasured. A live smoke test (not a measurement) separately found the gate reading
  the wrong wire field (`probability`/`p`/`value` instead of the real `noul`), which would have
  abstained on every real answer — fixed. See
  [`docs/benchmarks/decision-gate-study.md`](docs/benchmarks/decision-gate-study.md).
- Both are opt-in and off by default; the plumbing ships because it costs nothing unconfigured.
- Live, opt-in wire tests: `OPENJEV_URL=http://127.0.0.1:8080 cargo test -p firstpass-proxy -- --ignored live_`.
- `firstpass-bench --fetch-priors` now sends `TYPESAFE_API_KEY` as a bearer token when set, so a
  hosted-Jev prior replay can be run once the key is available. Not yet run — hosted Jev accuracy
  stays unmeasured above.

See [README.md#decision-model-routers-jev-vs-firstpass](README.md) and
[docs/related-work.md](docs/related-work.md) for how this compares to Jev-style unverified routers.

### Added: session promotion can be shared across replicas

`[escalation.session_promotion] redis_url`, behind the same `redis-cache` build feature as the
verified cache.

Without it, promotion fragments behind a load balancer: a session that escalated on one replica
starts cold on the next, so the escalation tax this feature exists to remove — measured at 18% of
first-pass spend — is paid again on roughly (N-1)/N of turns. The feature reports nothing wrong
while doing a fraction of its job.

- **Expiry is Redis's TTL**, set from `window`, for the same reason as the cache: two replicas
  comparing monotonic clocks would disagree about what is stale.
- **`Pin.seen` is `#[serde(skip)]`** — an `Instant` is meaningless in another process. The routing
  state (rung, failures, probe counter) is what crosses.
- **`max_sessions` is in-process only.** A per-replica cap on a shared store would have each
  replica evicting the others' sessions.
- **Concurrent turns of one session race.** `record` is a read-modify-write and last write wins, so
  two replicas can lose an increment. Deliberate: the cost is a promotion arriving one turn late —
  one extra cheap-rung call — and the gate still verifies whatever is served, so it cannot affect
  correctness. Removing the race would need a Lua script or WATCH loop, which is real complexity
  for an optimisation.
- **Startup fails loudly** on a `redis_url` without the feature, or a server that does not answer
  PING within 5s.

- **Verifier bake-off** (`specs/verifier-bakeoff.md`, `docs/benchmarks/verifier-bakeoff.md`,
  `firstpass-bench --verifier-bakeoff`): OpenJev with think/samples, a local Qwen3-Coder `judge`, and
  CodeT-style generated tests — none clears the second-gate bar on held-out data (best: generated tests,
  catch 0.094, collateral 0.067). **NOT-RECOMMENDED**; see ADR 0013.
- `--fetch-priors` resume now retries failed calls instead of skipping them.

## [0.7.0]

### Fixed: `onboard` accepted a foreign listener as the proxy

`firstpass onboard` treated **any** process holding the bind port as Firstpass. The environment
detector was a bare TCP connect that never issued an HTTP request, and `wait_healthz` matched
`"200"` inside a 64-byte read that could not reach the response body.

Found by running it: an unrelated dev server on `:8080` answered `/healthz` with its own JSON, and
onboard reported *"verified — proxy healthy"* while writing `ANTHROPIC_BASE_URL` into the shell rc.
That points an agent's **credentialed traffic** at an unidentified process, records no receipts, and
looks like it worked. The proxy already names itself in `/healthz` for exactly this reason and
`launch` already checked it; `onboard` now does too.

### Added: a working gate wrapper, so writing a gate is not a research project

`onboard` used to emit `cmd = ["your-test-runner", "--from-stdin"]` — honest, since a bare `pytest`
really does abstain on every request, but it left every user to implement the stdin/stdout contract
by hand. That was the single biggest piece of friction in adopting Firstpass for a code workload.

`scripts/gates/run-tests.py` implements the contract once, with recipes for pytest, jest and cargo
test. Two properties worth knowing:

- **The score is graded.** Where the runner reports counts, the score is the pass *fraction* — a
  candidate failing one of three tests scores `0.667`. Conformal calibration thresholds on that
  score, and a strictly binary one leaves it two operating points with no separable safe prefix.
- **A broken runner abstains, never fails.** `python3 -m pytest` with pytest uninstalled exits
  non-zero through a *present* interpreter, so there is no "command not found" to catch. A gate
  broken that way would fail every candidate, escalate every request, and bill the top rung
  indefinitely while looking healthy. Conversely a candidate's *own* missing import is a genuine
  failure and is reported as one — abstaining there would, under `on_abstain = "fail_open"`, serve
  code that cannot import.

### Added: dimensioned metrics and alert rules for the soak

Latency, cost and failures were emitted without labels, so none of them could answer "which
provider" or "which gate". Adds `firstpass_attempt_latency_ms{provider,rung}`,
`firstpass_attempt_cost_usd_total{provider,rung}`, `firstpass_gate_verdict_total{gate_id,verdict}`
and others, as new metric names so existing dashboard panels keep their meaning.

`docs/observability/firstpass-alerts.yml` adds 10 Prometheus rules — the false-pass SLO, dropped
receipts, guardrail trips, abstaining gates, per-provider upstream failures, escalation spikes and
spend above the counterfactual baseline. Every expression is checked against a series the proxy
actually emits; an alert on a non-existent metric is permanently green and reads as safety.

### Added: offline replay and the benchmark harness behind it

`firstpass-bench --replay <checkpoint>` re-studies a paid measurement with **no API key, no sandbox
and no spend**, so every published number is reproducible by someone with neither credentials nor
budget. Adds RouterBench's AIQ metric, an imperfect-gate threshold sweep, an AutoMix-style
meta-verifier, and a cost-aware start-rung study.

### Fixed: the start-rung decision was priced at a constant

The bandit's expected-cost argmin already implemented the right rule, but evaluated every ladder at
fixed nominal tokens — so the cheap/top cost ratio was identical for every request and the decision
collapsed onto the pass probability alone. Prices are now sized from the request's own prompt-token
band. No new data is retained: the band is already stored, the raw count deliberately is not.

### Measured

`docs/benchmarks/mbpp-974-opus.txt` — 974 MBPP tasks, real unit-test gates, haiku→opus, no judge:
first-pass serves at quality indistinguishable from always-top (0.93 [0.92, 0.95] vs
0.94 [0.93, 0.96]) for **58% less per success** ($0.0033 vs $0.0079), with 78% of escalations
converting a failure into a success. Under RouterBench's own metric, AIQ lift over its Zero Router
is **+0.0526** — 72% of the headroom to perfect foresight, and a bar RouterBench reports no learned
router cleared.

## [0.6.0]

One feature: the verified cache can be shared across replicas, which is what makes Firstpass
deployable behind a load balancer rather than on a single instance.

### Added: a Redis-backed verified cache

`[escalation.verified_cache] redis_url`, behind a `redis-cache` build feature that is off by
default.

In-process was a deliberate choice and it holds for one instance. Behind N replicas it does not:
the same answer is cached N times over, the hit rate drops roughly by N, and — the part that
actually matters — a **retraction reaches only the replica that received the feedback**, leaving
the other N-1 serving an answer the world has disproven.

```toml
[escalation.verified_cache]
ttl_secs  = 900
redis_url = "redis://cache:6379/0"
```

Design points that carry weight:

- **Expiry is Redis's own TTL**, not a timestamp comparison. Two replicas comparing monotonic
  clocks would disagree about what is stale.
- **A `fp:vc:src:<uuid>` index** maps a decision to the entries it proved, so a retraction naming a
  decision can find them. Given the same TTL, so the index cannot outlive what it points at.
- **No local caching of shared reads.** A stale local copy would survive a retraction issued
  elsewhere — precisely what this exists to prevent.
- **`is_cacheable` is the single place the pass-only rules live**, so an in-process and a shared
  store cannot disagree about what was proven. A disagreement there would be silent: an unverified
  answer served from cache looks exactly like a verified one.
- **Startup fails loudly.** A `redis_url` set without the feature, or a server that does not answer
  a PING within 5s, refuses to start. `ConnectionManager` connects lazily, so without the PING the
  proxy would announce "shared via redis" and serve a cache that never works.
- **Connection errors name the host, never the credentials.** A Redis URL carries
  `user:password@`, and every error path redacts it before it reaches a log line.

### Breaking for `firstpass-proxy` library consumers only — not for the proxy

Config, receipts, and wire APIs are unchanged; an existing `firstpass.toml` needs no edit and
existing receipts re-derive the same hash. But `AppState.verified_cache` is now
`Option<Arc<dyn CacheStore>>` rather than a concrete type, and `build_verified_cache` is `async`
and returns `Result`. Code constructing `AppState` directly or calling that builder must `.await?`
it.

## [0.5.0]

Three additions that each close a gap against the rest of the router category, plus one the category
cannot copy.

**Breaking for `firstpass-core` LIBRARY consumers only — not for the proxy.** Receipts, configs, and
the wire APIs are all unchanged, and existing receipts still deserialize and re-derive the same
hash. But `ServedFrom` gained a `Cache` variant and `FinalOutcome` gained `cache_source`, and
neither type is `#[non_exhaustive]` — so downstream Rust code that matches `ServedFrom` exhaustively
or builds a `FinalOutcome` by struct literal will stop compiling. Add a `ServedFrom::Cache` arm and
`cache_source: None`. If you run the proxy rather than depending on the crate, this release is
purely additive.

### Added: eight more providers work without a `[[provider]]` block

`groq`, `deepseek`, `together`, `fireworks`, `mistral`, `openrouter`, `xai`, and `cerebras` are
registered out of the box alongside `anthropic` and `openai`. Naming `groq/llama-3.3-70b-versatile`
in a ladder now just works, given the key. An explicit `[[provider]]` with the same id still wins —
an operator pointing `groq` at a gateway of their own must override the default, not be silently
routed to the public endpoint.

**Endpoints only — prices are deliberately NOT built in.** A base URL is a stable fact; a price is
not. These platforms change pricing without notice, and a stale built-in price would write a wrong
`cost_usd` into a tamper-evident receipt and mis-feed `[budget]` caps — the exact defect 0.4.0
shipped a breaking change to eliminate. A rung on one of these still requires an explicit
`[[price]]`, and `Config::parse` refuses to start without it, naming the model and printing the
block to paste.

Self-hosted runtimes (Ollama, vLLM, LM Studio) stay `[[provider]]` blocks: they have no key and no
fixed host, and guessing `localhost:11434` would be a default that silently points at the wrong
machine.

`firstpass doctor` now **fails** when a configured rung's provider key is missing, instead of
letting the first real request discover it. Only providers the ladder actually names are checked —
warning about all eight would be noise, and noise trains an operator to skip the report.


### Added: a response cache that can only replay a **proven** answer

`[escalation.verified_cache]`, absent by default. A hit skips the ladder entirely — but only for an
answer that previously passed a gate.

That restriction is the whole feature. A conventional cache stores whatever the model said, and at
a 40% hit rate a product claiming "nothing ships until a real check passes" would be serving 40% of
its traffic unchecked. So the gate is on **insertion**: an entry is written only when the finished
receipt shows the request was served on a passing verdict. Not cacheable — a `Fail`, an `Abstain`
("the gate could not tell" is the state that must never be frozen and replayed), a budget-exhausted
best-effort serve, a request whose deferred verdict later came back `Fail`, or a hit itself.

A hit's receipt does not say "cached". It carries `served_from: cache` and **`cache_source`**, the
trace id of the decision whose gate passed, so an auditor follows the link instead of taking the
claim. It carries **no attempts**: no model ran and no gate ran today, and synthesizing one would
claim a verification that did not happen and inflate every rate computed over receipts.

Exact-match on the salted prompt hash, keyed with the ladder — the same prompt under a different
ladder is a different question, since an answer proven against one gate configuration says nothing
about another. Deliberately **not** semantic: two prompts that merely look similar can want
different answers, and a verification product guessing that they don't is the one shortcut it
cannot take.

`cache_source` is omitted when absent, so existing receipts serialize byte-identically and
re-derive the same hash.

### Added: `firstpass latency` — the number this proxy could not previously state about itself

Every gateway in this category publishes an overhead figure. Firstpass recorded total request time
and per-attempt provider time on every receipt, and never subtracted one from the other — so it had
no answer to "what does the proxy itself cost me", which is the first question an evaluator asks.

`firstpass latency [--json]` reports p50/p95/p99 of the time Firstpass added beyond the provider
calls and gates it dispatched, computed from your own receipts. Derived rather than stored: an
auditor recomputes it from the same timings, and it cannot drift from the numbers beside it.

Two honesty properties, because a latency number is easy to flatter:

- **Concurrent receipts are excluded, not floored.** Under speculation, rungs overlap, so dispatched
  work legitimately exceeds wall-clock and the subtraction is meaningless. Those receipts are
  skipped and the skip count is reported — flooring them to 0 would quietly drag a p95 down.
- **Percentiles are observed values, nearest-rank.** Interpolation would invent a number between two
  real measurements and print it as fact.

## [0.4.1]

**npm only — no code change from 0.4.0.** The npm package is now the unscoped
`firstpass-proxy`, matching the crate on crates.io, the Homebrew formula, and the binary. It was
previously published under a scope.

```bash
npm i -g firstpass-proxy
```

It is **not** `firstpass`: that name on npm belongs to an unrelated CLI published before this
project existed. Anyone who guessed the obvious command was installing a stranger's package, which
is why the README and `llms.txt` now name the package explicitly.

Users of the old scoped package should switch — it stays at 0.4.0 and will not receive updates.

## [0.4.0]

Feature parity with the rest of the proxy-router category, reached mostly by **fixing silent wrong
numbers** rather than adding features. Three of the items below were bugs that produced a confident
wrong answer or a fabricated figure with no error to notice: a config block that parsed and did
nothing, cached prompts billed as free, and a long conversation failing outright when the rung above
would have served it.

Not breaking: every new config field is optional and every new receipt field is omitted when zero,
so existing receipts re-derive the same hash. **Reported costs will go up** on cached traffic —
that is the fix, not a regression.

### Fixed: cached prompts were billed as if they were free

Token usage was read as `usage.input_tokens` alone. Providers that support prompt caching do not
report the prompt there — they split it:

| field | what it is | billed at |
| --- | --- | --- |
| `input_tokens` | the uncached remainder | 1× |
| `cache_creation_input_tokens` | prompt written to cache | **1.25×** |
| `cache_read_input_tokens` | prompt served from cache | **0.1×** |

Firstpass counted only the first. A caller using prompt caching — which coding agents do by
default — sends a large stable prefix, so a turn with a 190k-token cached prompt arrives as an
`input_tokens` of about **20**. The receipt recorded roughly **$0.0001 for a call that cost about
$0.72**, and `[budget]` caps, which are fed by that same total, could not trip on it.

This is the same defect class as the unpriced-rung bug fixed in 0.3.0: not a missing number, a
**fabricated** one, in the record whose whole purpose is being auditable.

Cache traffic is now parsed, priced at its own multipliers, and recorded on the receipt as
`cache_write_tokens` / `cache_read_tokens`. Both the enforce path and observe-mode passthrough are
fixed — observe reads usage off the same response body and had the same gap.

**The hash chain is unaffected.** Both fields are omitted from canonical JSON when zero, so every
receipt written before this change serializes byte-identically and re-derives the same hash, and
older receipts still deserialize. Verified directly, not assumed.

`Attempt::billable_input()` returns the true prompt size (uncached + written + read); prefer it
over `in_tokens` for anything cost- or volume-shaped.

Every path that prices a real provider response is fixed, not only the gated ladder: speculative
calls that completed before cancellation, consistency samples, judge calls, and shadow probes.
Consistency and probes matter most — both re-send one prompt k times, which is exactly the shape
prompt caching is built for, so on a cached prompt nearly all of their spend lands in the cache
counters. `PriceTable::cost_usd` now documents that it is only correct with no cache traffic.

### Fixed: `[escalation.session_promotion]` parsed and did nothing

The block has been in the config schema — and exported from `firstpass-core` — since before this
release, and **nothing ever read it**. An operator could set `after_failures` and `window`, get no
parse error, and receive none of the behaviour. A config that parses and no-ops is the same class
of defect as a receipt that records `$0.00`: the file states one thing and the system does another,
with nothing to notice it by.

It is now implemented. A session that had to escalate starts its next turn on the rung it actually
needed, instead of re-paying for the rung that already failed it — aimed at the escalation tax
measured at 18% of first-pass spend.

Two additions keep it from becoming a cost regression:

- **`probe_every` (default 5)** — every 5th turn deliberately starts one rung *lower* to test
  whether the promotion is still earned. Without it, promotion is a ratchet: a conversation that
  escalates once stays expensive forever, including the trivial turns at the end. `probe_every = 0`
  is **rejected at parse** rather than silently pinning a session permanently.
- **`max_sessions` (default 10000)** — hard cap, oldest evicted first. A routing optimisation must
  not be able to exhaust memory on a proxy under load.

Promotion is per `(tenant, session)` and never crosses a tenant boundary. It chooses only where the
ladder starts; the gate still verifies whatever is served, so a wrong promotion costs money, never
correctness.

### Added

- **Tool calls translate both ways on `/v1/responses`**, so tool-using agentic requests are
  **gated** rather than passed through un-verified. A tool definition becomes Chat's nested
  `function` shape, a tool call becomes an `assistant` message with `tool_calls`, a result becomes a
  `tool` message, and a tool call in the reply returns as a `function_call` item. `tool_choice` is
  translated too — Responses spells it `{type, name}` and Chat `{type, function: {name}}`, and
  forwarding it unchanged does not error, it just lets the model ignore a tool the caller demanded.
  A response carrying a pending tool call is `status: "completed"` (generation finished — the agent
  loop being unfinished is not the same thing); `incomplete` is now reported for its real cause, a
  truncated reply, with `incomplete_details.reason`. Hosted tools (`web_search`, `file_search`,
  `computer_use`), reasoning items, and `previous_response_id` threading still take passthrough.
- **`POST /v1/responses`** — the OpenAI Responses API. Newer OpenAI-family agents speak Responses
  rather than Chat Completions, and without this they could not point at Firstpass at all. Served
  by translating to and from the Chat Completions path, so the gate, ladder, budget, and receipt are
  the **same** ones — not a parallel implementation that could drift on the parts that matter.
  Buffered only: `enforce` cannot stream, because the gate must see the whole candidate before it
  can judge it, so a streaming Responses request takes the same observe passthrough that Chat
  Completions already uses for a request it cannot gate faithfully.
- **`[escalation] prompt_cache`** — insert Anthropic prompt-cache breakpoints on the stable prefix
  (system prompt + tool definitions), the part of an agent request that repeats byte-for-byte every
  turn. **Off by default, and deliberately so**: a cache write costs 1.25× base input and a read
  0.1×, so roughly one reuse of the prefix covers the premium and everything after saves heavily —
  but single-shot traffic never reuses and would pay a 25% surcharge for nothing. Whether that
  trade pays is a fact about your traffic, not something this code can infer. A caller that already
  places its own `cache_control` is left untouched, and a prefix too small to qualify is never
  marked — Anthropic refuses to cache below a per-model minimum (1024 tokens; 2048 on Haiku), so
  marking a shorter one is a request the API can reject rather than merely wasted spend.
- **`[escalation.condense]`** — last-resort context condensing. When a conversation has overflowed
  the context window of *every* rung, the middle of the history is dropped (head and tail kept, with
  a marker turn telling the model its history is incomplete) and the top rung is retried **once**.
  Deliberately not a general trimming knob: condensing routinely would mean gating an answer
  produced from a prompt the client never sent. It fires only where the alternative is no answer at
  all, and the overflow attempts stay on the receipt so the elision is visible. Absent by default.
- **Context overflow now escalates instead of failing the request.** A prompt too large for a rung
  is a 400, and every 400 aborted the ladder — so a long agent conversation that outgrew the
  *cheapest* rung's context window failed outright, even with a larger rung configured directly
  above it. It now climbs, and records the attempt as `context_overflow` rather than a gate
  failure, so capacity-forced escalations are not pooled with quality ones in the statistics. An
  unrecognised 400 still aborts: escalating a genuinely malformed request only buys the same
  rejection at a higher price.
- **`GET /v1/models`** — OpenAI-shaped discovery so agent CLIs can populate a model picker.
  Reports distinct ladder rungs in ladder order (that order is the cost gradient) with the real
  per-1M prices from the table that bills the receipt.
- **`firstpass launch claude|codex|openai -- <cmd>`** — start a coding agent already pointed at the
  proxy. Refuses when nothing is listening, and refuses when something that is *not* Firstpass is.
- **`firstpass export --format rl`** — receipts reshaped as flat training rows (context, action,
  reward, propensity) for offline learning. The propensity is the part that matters: it is already
  logged for IPS/SNIPS/DR off-policy evaluation and is exactly what a routing log normally lacks.
  A deterministic decision exports `null` rather than a defaulted `1.0`, which would look like a
  uniformly-sampled row and quietly bias anything built on it.
- **`docs/parity.md`** — feature-parity audit against comparable routing proxies, and the order the
  remaining gaps get closed.

### Fixed

- **Cross-vendor reasoning effort.** A ladder is routinely cross-vendor, so an OpenAI client that
  set `reasoning_effort` got a **400 from Anthropic** the moment the router escalated it onto an
  Anthropic rung — a correct request broken by the ladder moving underneath it. The caller's
  request is now translated between `reasoning_effort`, `thinking.budget_tokens`, and
  `thinkingConfig.thinkingBudget`, honouring Anthropic's constraints (a budget `max_tokens` cannot
  fit is dropped rather than sent invalid; enabling thinking clears a now-invalid `temperature`).
  Same-dialect bodies are never rewritten — ADR 0005 promises verbatim passthrough, and that covers
  the caller's own mistakes.
- **`GET /healthz` now reports `service` and `version`.** A bare `{"status":"ok"}` cannot
  distinguish this proxy from anything else holding the port, which made it useless for the one
  check that needs it — `firstpass launch` pointed an agent at an unrelated dev server that answered
  200, which would have routed every request past the gate to a stranger that replies.

## [0.3.0]

**Breaking.** Two config changes can stop an existing deployment from starting. Both are cases
where the previous behaviour was silently producing a wrong number, so failing at startup with a
message is the intended upgrade path — read the two fixes below before upgrading.

### Breaking: an unpriced ladder rung is now rejected at parse

`cost_usd()` returns an error for a model with no price entry, and every call site was swallowing
it with `.unwrap_or(0.0)`. The built-in table knows only the seven first-party models, so on the
entire bring-your-own-provider path — Groq, DeepSeek, OpenRouter, a local Ollama rung — this had
two silent consequences:

- the **receipt recorded `cost_usd: 0.0`** for calls that really cost money. In a product whose
  claim is a tamper-evident audit record, that is a fabricated figure, not a missing one.
- **`[budget]` caps could never trip**, because they are fed by that same total. The budget
  guardrail was inert for exactly the operators who configured a provider by hand.

If your ladder names a model outside the built-in table, the proxy now refuses to start and prints
the block to paste:

```toml
[[price]]
model = "groq/llama-3.3-70b-versatile"
input_per_mtok = 0.59
output_per_mtok = 0.79
```

A model you host yourself really is free — declare it as an explicit `0.0`, so the `$0.00` in the
receipt is a stated fact rather than an inferred one.

### Breaking: two Google models were removed because they never existed

`google/gemini-3.1-flash` and `google/gemini-3.1-pro` were in the price table and in the ladder
`firstpass onboard` generated, and neither is a real model — `generateContent` answers
`models/gemini-3.1-flash is not found for API version v1beta`. Every Google user's first request
failed. Replaced with GA ids at Google's published rates:

| id | input / 1M | output / 1M |
| --- | --- | --- |
| `google/gemini-3.5-flash-lite` | $0.30 | $2.50 |
| `google/gemini-3.6-flash` | $1.50 | $7.50 |
| `google/gemini-2.5-pro` | $1.25 | $10.00 |

The generated Google ladder is now Flash-Lite → Flash. It was Flash → Pro, which at $1.50/$7.50
against $1.25/$10.00 is an ~8% price gradient — escalation bought nothing.

### Added

- **`firstpass kiosk`** — one press, no questions: finds the provider key already in your
  environment, writes a config, puts one real request through the ladder, prints the receipt. With
  no key it runs the keyless demo, so the button always produces a working receipt.
- **`firstpass handshake`** — the same for a caller with no terminal: one JSON document of keys
  found, the config that would run, and a **keyless** end-to-end self-test. Reports; never writes.
  Also an MCP tool.
- **`GET /panel`** — live receipts served by the binary itself, no CDN. Backed by
  `GET /v1/receipts`, which stays inside the authed group and is tenant-scoped.
- **Benchmarks**: `--coding-policy` compares routing policies on identical measurements;
  BigCodeBench and SWE-bench harnesses; `scripts/fetch-coding-dataset.py`.

### Fixed

- Provider HTTP errors log the upstream body server-side. `"upstream http 404"` alone hid the
  Gemini bug above for weeks; the body named the exact model that did not exist.
- `provider-smoke` jobs that skip for a missing secret no longer read as verified — each job
  writes its real state into the run summary.
- Judge model calls are metered and priced, so a judged policy can report a real `$/success`
  instead of one that omits the calls that produced it.

### Measured

On 974 real MBPP coding tasks (committed artifacts under `docs/benchmarks/`): gating recovered
**+15.2 points** of quality over serving the cheap model alone (paired, 95% CI [+12.9, +17.5]) and
made **zero of those 974 tasks worse**, at 12–57% lower cost per success **depending on the
ladder** — 12% against a `sonnet` ceiling, 57% against an `opus` one.

## [0.2.7]

Restored a dual-arch `latest` image: `latest` now tracks release tags rather than every push to
`main`, so it is built for amd64 and arm64.

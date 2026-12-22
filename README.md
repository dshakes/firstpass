<div align="center">

<img src="assets/hero.svg" alt="Firstpass: cheap until proven otherwise. The cheapest model answers first, your gate checks the real output, a pass is served and a fail escalates one rung. On 974 real MBPP tasks: +15.2 points of quality over always-cheap with 0 tasks made worse, and 12% to 57% lower cost per success than always-top depending on the top rung." width="900">

# Firstpass

### Use the cheap model. Prove the answer. Pay for the big one only when the proof fails.

<p>
<a href="https://github.com/dshakes/firstpass/actions/workflows/ci.yml"><img src="https://github.com/dshakes/firstpass/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="https://github.com/dshakes/firstpass/releases"><img src="https://img.shields.io/github/v/release/dshakes/firstpass?color=19E3B1&label=release" alt="release"></a>
<a href="https://pypi.org/project/firstpass/"><img src="https://img.shields.io/pypi/v/firstpass?color=19E3B1" alt="PyPI"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="license"></a>
<a href="https://github.com/dshakes/firstpass/stargazers"><img src="https://img.shields.io/github/stars/dshakes/firstpass?style=flat&color=19E3B1" alt="stars"></a>
</p>

**[Website](https://dshakes.github.io/firstpass/)** · **[Guide](https://dshakes.github.io/firstpass/guide/)** · [Coding agents](#coding-agents-in-one-command) · [Features](#feature-map) · [Install](#install) · [Proof](#the-proof) · [Limits](#not-verified-not-built)

</div>

---

## What it is

Firstpass is an open-source (Apache-2.0, Rust) proxy that sits between your agent and your LLM provider. Every request opens on the cheapest model in your ladder. **Your own check** (tests, a schema, a judge) runs on the real output. Pass, and it is served. Fail, and it escalates one rung and is checked again. Every decision leaves a hash-chained receipt anyone can re-derive.

Adopting it is one environment variable. Leaving is unsetting it.

## What is different

Task-based routing, live model switching and verify-before-serve exist in other routers ([research](docs/research/2026-12-agentic-routing.md)). What Firstpass adds is evidence you can check:

- **A statistical bound on served failures**, computed from your own gate and outcome data, with its assumptions stated ([guarantee](https://dshakes.github.io/firstpass/guide/guarantee.html)).
- **Receipts you can re-verify** offline, with published checkpoints against rewrite and truncation ([receipts](https://dshakes.github.io/firstpass/guide/receipts.html)).
- **Savings net of measured quality**: a cheaper model is certified or halted on your sessions, and the gate's own false accepts are measured from downstream outcomes ([experiments](https://dshakes.github.io/firstpass/guide/experiments.html)).
- **Cache-aware session pinning**, with the switch arithmetic on the receipt. It is list-price arithmetic, not yet measured on live traffic ([routing](https://dshakes.github.io/firstpass/guide/routing.html#pinning)).

## Coding agents in one command

```bash
firstpass onboard --preset coding-agent           # dry run: shows the config and steps
firstpass onboard --preset coding-agent --apply
firstpass launch claude                           # or: firstpass launch codex
```

Then read your own numbers:

```bash
firstpass spend      # cost and cache split by request class, session or agent
firstpass savings    # against the top rung of each ladder
firstpass evals      # gate outcomes, and gate false accepts once you post outcomes
```

The preset routes on the agent's own request labels, pins the main loop to one model per session, runs breakers in warn mode and leaves experimental features off. It **enforces**, so the ladder's model answers rather than the one you picked, and savings are not guaranteed. [The generated file and caveats](https://dshakes.github.io/firstpass/guide/quickstart.html#coding-agent).

## Feature map

| | Feature | What you get | Docs |
|---|---|---|---|
| **See** | Spend views | `firstpass spend --by …`, `GET /v1/spend` | [CLI](https://dshakes.github.io/firstpass/guide/cli.html#spend) |
| | Receipts | Every decision: rungs, verdicts, cost, pin, losses | [Receipts](https://dshakes.github.io/firstpass/guide/receipts.html#routing-fields) |
| | OpenTelemetry | Opt-in OTLP/HTTP spans | [OTel](docs/observability/opentelemetry.md) |
| | Latency split | `firstpass latency`: proxy, gates, first byte, escalation | [CLI](https://dshakes.github.io/firstpass/guide/cli.html#inspect) |
| | Drift alarm | Advisory gate pass-rate change per model | [Drift](docs/observability/gate-drift.md) |
| **Control** | Budgets | Per request, session, day; reserved before the call | [[budget]](https://dshakes.github.io/firstpass/guide/configuration.html#budget) |
| | Breakers | Stop looping or fanning-out agents | [[breaker]](https://dshakes.github.io/firstpass/guide/configuration.html#breaker) |
| | Class routes | Ladders per request class and agent type | [Routing](https://dshakes.github.io/firstpass/guide/routing.html#classes) |
| | Session pinning | Keep the warm cache; switch when it pays | [Routing](https://dshakes.github.io/firstpass/guide/routing.html#pinning) |
| | Aliases and sunsets | Retarget a model in one line; retirement warnings | [Config](https://dshakes.github.io/firstpass/guide/configuration.html#model-alias) |
| | Hot reload | `kill -HUP <pid>` | [Config](https://dshakes.github.io/firstpass/guide/configuration.html#reload) |
| **Prove** | Gates | Tests, schema, judge, consistency on the real output | [Gates](https://dshakes.github.io/firstpass/guide/gates.html) |
| | Served-failure bound | A serve threshold with a stated risk level | [Guarantee](https://dshakes.github.io/firstpass/guide/guarantee.html) |
| | Challenger experiments | Certified, halted or undecided, per session | [Experiments](https://dshakes.github.io/firstpass/guide/experiments.html#certificate) |
| | Gate false accepts | Measured from downstream outcomes, or "unmeasured" | [Guarantee](https://dshakes.github.io/firstpass/guide/guarantee.html#false-accept) |
| | Checkpoints | Detect truncation and whole-chain rewrites | [Receipts](https://dshakes.github.io/firstpass/guide/receipts.html#checkpoints) |
| | Loss ledger | What translation dropped or changed | [Providers](https://dshakes.github.io/firstpass/guide/providers.html#loss) |

Session budgets and session breakers key on client-supplied session and agent headers: they stop runaway cooperating agents and accidents, not a client that rotates session ids. Per-day and virtual-key budgets are the hard caps.

## The problem

Most model routing decides **before the output exists**: a classifier reads the prompt and guesses, or a gateway picks on price and availability. When the guess is wrong you find out in production, and nothing explains why.

## The insight

The only moment you can answer "is this good enough to serve?" is **after** the answer exists. So Firstpass does not predict. It checks. The cheap model handles what it can prove it handled; the expensive model is spent only when a real check says the cheap answer is not enough. The cost saving is the consequence of that, not the mechanism.

## How it works

<div align="center"><img src="assets/how.svg" alt="Four moves: 1 Route, open the cheapest rung of the ladder. 2 Prove, gate the real output with tests, a schema, or a judge. 3 Escalate, one rung up only on gate failure, budget-capped. 4 Learn, outcomes feed back so the serve threshold self-tunes. Learn loops back to Route." width="900"></div>

1. **Route.** The request opens on the cheapest rung. No per-prompt classifier picks the model.
2. **Prove.** A gate checks the actual output: your unit tests, a JSON schema, an LLM judge, or self-consistency. A gate that errors abstains; it never passes.
3. **Escalate.** Only on failure: one rung up, budget-capped, then gated again.
4. **The receipt.** Each decision is written to a hash-chained trace that an outside party can re-verify with no proxy and no database in the loop.

<details>
<summary><b>What a receipt looks like</b> (illustrative example, not a measured result)</summary>

```jsonc
{
  "trace_id": "0192f3a1-7c4e-7abc-9d21-4e8b1f0a2c33",
  "prev_hash": "9f2c…a1b7",                          // chains to the prior decision
  "attempts": [
    { "rung": 0, "model": "anthropic/claude-haiku-4-5", "cost_usd": 0.0007,
      "gates": [{ "gate_id": "cargo-test", "verdict": "fail" }] },   // cheap tried first, gate caught it
    { "rung": 1, "model": "anthropic/claude-sonnet-5", "cost_usd": 0.0121,
      "gates": [{ "gate_id": "cargo-test", "verdict": "pass" }] }    // escalated, proven, served
  ],
  "final": { "served_rung": 1, "total_cost_usd": 0.0128,
             "counterfactual_baseline_usd": 0.0630, "savings_usd": 0.0502 }
}
```

`firstpass export` writes the log as JSONL; `firstpass verify --file receipts.jsonl` re-derives the hash chain from genesis. A single altered or reordered receipt breaks the chain at its index and exits non-zero. Downstream outcomes arrive via `POST /v1/feedback` onto a side table that never alters the sealed record.
</details>

<div align="center"><img src="assets/receipt.svg" alt="An example Firstpass audit receipt: rung 0 haiku fails the cargo-test gate, rung 1 sonnet passes and is served, with the hash-chain fields and an illustrative saving versus always-top." width="620"></div>

## The proof

All numbers below are from committed artifacts in [`docs/benchmarks/`](docs/benchmarks/). Each one is tied to its dataset and ladder; none is a universal promise.

**Gated escalation beats serving the cheap model alone.** On 974 real MBPP coding tasks (haiku → opus ladder), gating lifted quality by **+15.2 points** over always-cheap (95% CI [+12.9, +17.5]) and made **0 of 974 tasks worse** ([artifact](docs/benchmarks/mbpp-policy-974-opus.txt)). Caveat: on this workload the gate runs asserts that are also shown in the prompt, so it is partly self-grading.

**…at lower cost per success than always-top, if you name the ladder.** **57% lower** with an opus top rung, **12% lower** with a sonnet top rung ([opus](docs/benchmarks/mbpp-policy-974-opus.txt) · [sonnet](docs/benchmarks/mbpp-policy-974.txt)). Always-top still wins on raw success by 1 to 2 points (−2.3 on the opus ladder). A saving without its ladder means nothing.

**A served-failure bound, earned on a real run.** Pre-registered target: at most 10% wrong answers served at 95% confidence (α=0.10, δ=0.05). On 974 MBPP tasks with real test gates the run realized **7.7%** served-failure (calibrated risk 5.5%) while serving **82%** of requests from the cheap tier. The gate's false-accept rate on that run was 14.7%, stated openly. This is one run on one dataset: it shows the bound is computed from your outcomes, not that any deployment is guaranteed 10% ([artifact](docs/benchmarks/mbpp-live-base.txt), [method](https://dshakes.github.io/firstpass/guide/guarantee.html)).

<div align="center"><img src="assets/guarantee.svg" alt="On 974 real MBPP tasks with real test gates: served-failure is 5.5% calibrated risk and 7.7% realized, both under the 10% target line at 95% confidence; 82% of requests are served from the cheap tier. Pre-registered alpha 0.10, delta 0.05. One run, one dataset." width="900"></div>

**Agent workloads: choose the model, not the request.** On 500 real SWE-bench Verified agent runs per model (public leaderboard trajectories), no per-request cascade beat always-top. Choosing one model for the workload by evidence did: 374 vs 384 resolved against always-opus (difference not significant) at **71% lower cost**. One recorded run per model, one scaffold ([numbers](docs/benchmarks/agentic-real-runs.md)).

**Decision-rule replay.** Replaying decision rules on recorded outcomes, the first-pass rule beat judge-escalate and conformal-cascade rules by +3.3 and +5.1 points ([artifact](docs/benchmarks/competitor-headtohead.md)).

Your savings depend on your workload, so every trace records the always-top counterfactual. You measure your number instead of trusting ours.

<details>
<summary><b>Reproduce it</b> (each command labels itself and states what it costs)</summary>

```bash
cargo run -p firstpass-bench                    # simulation harness (free, self-labeled SIMULATION)
cargo run -p firstpass-bench -- --live          # live benchmark (your key)

# the served-failure bound on real MBPP tasks (your key + Docker):
curl -sLO https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl
FIRSTPASS_CODING_DATASET=./mbpp.jsonl \
  cargo run --release -p firstpass-bench -- --coding-live
```

The harness recomputes the bound from your run's gate and oracle outcomes with the same pre-registered α and δ. Provenance rules: [`docs/benchmarks/README.md`](docs/benchmarks/README.md).
</details>

## It says no, too

A router that only ever says yes is not a router. Firstpass can test a cheaper model on your own traffic and refuse it. Add a `[route.challenger]`; an anytime-valid e-process, graded by your gates, decides **certified** (no worse than your margin) or **halted** (worse), with error at most alpha however often you look. It never switches models on its own: a halted challenger is stopped automatically, and adopting a certified one is a human config edit. ([ADR 0014](docs/adr/0014-certified-model-selection.md), [evidence](docs/benchmarks/live-certified-selection.md))

We ran it live on real Anthropic calls (about $29.70 total):

- **MBPP, 974 pairs: halted.** sonnet-5 95.4% vs haiku-4-5 84.6%, with haiku at 0.30× the cost per request. The router refused the cheaper model, **halting at pair 137**, and halted in 100 of 100 random orders.
- **APPS, 290 contest problems: undecided.** 65.2% vs 60.7%, with haiku at 0.09× the cost. Undecided in 194 of 200 random orders. That is the right answer: the gap is too close to the margin to call.
- **The live run caught three real bugs in Firstpass itself**, all fixed with tests: a challenger graded on "served" instead of "passed" had falsely certified haiku ([#244](https://github.com/dshakes/firstpass/pull/244)); a halted challenger kept spending ([#245](https://github.com/dshakes/firstpass/pull/245)); a 120 s timeout dropped the 33 longest problems and manufactured a halt ([#246](https://github.com/dshakes/firstpass/pull/246)).

Paired mode (`mode = "paired"`) re-runs the challenger off the hot path on the same request, under its own daily spend cap. In a replay of recorded paid calls it decided after about 76 to 127 requests, against 222 to 425 for live mode (about 3× fewer; [replay](docs/benchmarks/certified-selection.md)).

## Where it fits

Verification needs something to verify against. Firstpass is strongest where "correct" is checkable: code with tests, structured output against a schema, extraction. For open-ended prose the gates are a judge or self-consistency, which are weaker. **If your output has no check, Firstpass is the wrong tool.**

Related approaches and what is borrowed versus new (the verified cascade itself is prior art: FrugalGPT, AutoMix): [docs/related-work.md](docs/related-work.md).

## Not verified, not built

**Not verified against live traffic or real infrastructure:**

- Session-pinning savings. The arithmetic uses list prices and has only been tested in code.
- Effort rungs on current Claude models are sent as `output_config.effort` with adaptive thinking; not run against the live API.
- OpenTelemetry `gen_ai.*` names follow the semantic conventions as understood; not validated against the live registry.
- The Helm chart has not been verified on a real cluster.
- Proxy overhead figures are from a [mock-upstream micro-benchmark](docs/benchmarks/proxy-overhead.md), not a provider.

**Not built:**

- Streaming while verifying. Enforced answers are buffered and gated, then sent; `stream = "window"` is rejected.
- Multi-challenger certification (one challenger per route).
- A randomized audit slice, so gate false accepts are measured only on answers that happened to get an outcome.

---

## Install

```bash
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/dshakes/firstpass/releases/latest/download/firstpass-proxy-installer.sh | sh
```

| | |
|---|---|
| **pip / uvx** | `pip install firstpass` · `uvx --from firstpass firstpass-proxy` |
| **Homebrew** | `brew install dshakes/tap/firstpass-proxy` |
| **npm** | `npm i -g firstpass-proxy` <sub>(not `firstpass`: that npm name is an unrelated CLI)</sub> |
| **Docker** | `docker run -p 8080:8080 -e FIRSTPASS_BIND=0.0.0.0:8080 ghcr.io/dshakes/firstpass:latest` (published on release tags) |
| **Kubernetes** | [Helm chart](deploy/helm/firstpass), see [Deploying on Kubernetes](https://dshakes.github.io/firstpass/guide/quickstart.html#kubernetes) |
| **Cargo** | `cargo install firstpass-proxy` (crates.io; needs a Rust toolchain) |
| **Binaries** | macOS, Linux, Windows, checksummed — [Releases](https://github.com/dshakes/firstpass/releases) |


## Quickstart

Observe mode changes nothing:

```bash
firstpass-proxy                                     # watches your traffic, touches nothing
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"   # your agent now routes through firstpass
# use your agent normally; every call gets a receipt: what it would route, what you would save
```

Convinced by your own numbers? Switch on routing:

```bash
cp firstpass.example.toml firstpass.toml
FIRSTPASS_MODE=enforce FIRSTPASS_CONFIG=./firstpass.toml firstpass-proxy
```

Or let Firstpass start the agent already pointed at it (`firstpass launch claude`; also `codex`, `gemini`, or `openai -- <any OpenAI-compatible command>`). It refuses to start if no proxy is listening, or if something that is not Firstpass holds the port.

Leaving is `unset ANTHROPIC_BASE_URL`.

**Let an agent do it.** `firstpass onboard --apply` detects your shell, whether the proxy is running and which agents you have, then does only what is missing. It is idempotent, `firstpass onboard` alone is a dry run, and `firstpass offboard` reverses it. `firstpass kiosk` puts one real request through the ladder and prints the receipt (keyless demo if no key is found). `firstpass handshake` prints one JSON document for callers with no terminal and never writes. `GET /panel` is a live receipts view served by the binary itself. Machine-readable setup: [`llms.txt`](llms.txt), [`AGENTS.md`](AGENTS.md), `GET /v1/capabilities`, `firstpass mcp`.

## Works with coding agents

Point the agent at the proxy; nothing else about the agent changes.

For a one-command start see [Coding agents in one command](#coding-agents-in-one-command).

| Agent | Route it through Firstpass | Endpoint it hits |
|---|---|---|
| **Claude Code** | `export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"` or `firstpass launch claude` | `POST /v1/messages` |
| **Codex** | `firstpass launch codex` (sets `OPENAI_BASE_URL`) | `POST /v1/responses` |
| **Gemini CLI** | `firstpass launch gemini` (sets `GOOGLE_GEMINI_BASE_URL`) | `POST /v1beta/models/{m}:generateContent` |
| **aider** | `aider --openai-api-base=http://127.0.0.1:8080/v1 …` | `POST /v1/chat/completions` |
| **Cursor IDE** | Override OpenAI Base URL to a public tunnel; Cursor's servers call it, so `FIRSTPASS_REQUIRE_AUTH=true` is mandatory ([steps and limits](https://dshakes.github.io/firstpass/guide/agents.html#cursor)). cursor-agent CLI cannot be redirected. | `POST /v1/chat/completions` |

**Observe** (the default) forwards byte-identical, writes receipts, and relays the upstream's `retry-after`, `request-id`, `anthropic-ratelimit-*` and `x-ratelimit-*` headers so an agent backs off correctly on a 429. `POST /v1/messages/count_tokens` is passed through and writes no receipt (it is not a routing decision). **Enforce** adds gates, escalation and sessions:

- **Tool turns are gated, not misread as empty.** A reply that only calls a tool passes `non-empty` and `json-valid` when the request declared tools. The built-in **`tool-args-valid`** gate validates every tool call's arguments against the request's `input_schema` (Anthropic) / `parameters` (OpenAI) and fails on a tool the request never declared.
- **Sessions need no header.** Turns are grouped by, in order: `x-firstpass-session`, an agent session header (`x-claude-code-session-id`, `session_id`, `conversation_id`), Claude Code's `metadata.user_id` session, `prompt_cache_key`, then a salted hash of the conversation prefix plus tool names. Session promotion (a session that had to escalate starts there next turn) and per-session experiments therefore apply to Claude Code, Codex and aider without config. Derived ids are hashed; body-derived ids are computed only on enforce routes, so observe-only deployments never parse the body to derive a session.
- **Streaming fidelity.** `thinking` / `redacted_thinking` blocks and `tool_use` are streamed, and `stop_reason` is carried across providers.
- **Credentials stay scoped.** A rung's configured `api_key_env` always wins and never falls back to the client's key; a Claude Code OAuth Bearer is accepted on the Anthropic path only.

A route for an agent (validated with `firstpass doctor`):

```toml
[[route]]
match  = {}                                    # every request; agent = "claude-code"/"codex"/"gemini-cli" is detected from User-Agent, others send x-firstpass-agent
mode   = "enforce"
ladder = ["anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-5"]
gates  = ["non-empty", "json-valid", "tool-args-valid"]

[escalation]
max_rungs_per_request = 2
session_promotion = { after_failures = 2, window = "30m" }
```

`FIRSTPASS_MODE=enforce FIRSTPASS_CONFIG=./firstpass.toml firstpass-proxy`. These gates check structure, not whether the code is right. For that, add your tests as a `[[gate]]` ([Gates](#gates)).

**What the evidence says about granularity.** On 500 real SWE-bench agent runs ([full eval](docs/benchmarks/agent-granularity.md), $0, replay of public runs), switching models mid-session did not pay on either ladder tested. On haiku to opus: escalate-and-pin cost +$0.309 to +$0.316 per instance versus always-top at the same 384/500 resolved; per-session routing resolved 378/500 against 384/500; a run-level cascade (a proxy for per-call, which that data cannot identify) cost +$0.295 to +$0.340 per instance. Choosing the model per *workload* was far cheaper (374/500 at $0.219 per instance against 384/500 at $0.754), but non-inferiority at 1 point was **not shown**. So the practice is: route per workload or route (certified selection, above), keep a session sticky, and do not switch models mid-session. A per-repo pool selection arm scored better still, but it was a post-hoc arm and is **exploratory**; do not rely on it.

**Compatibility, as measured** ([matrix](docs/benchmarks/agent-compat.md); observe mode, fake upstream, firstpass 0.9.2): Claude Code and aider completed a turn; Codex is covered by a `/v1/responses` fixture request only (no standalone binary in the run); Gemini CLI is covered by a `/v1beta/models/{m}:generateContent` fixture request (no standalone binary in the run); cline and cursor-agent were skipped (interactive or cloud auth). Enforce mode with real CLIs is not in that matrix. More: [agent guide](https://dshakes.github.io/firstpass/guide/agents.html).

---

## Architecture

Firstpass is a proxy in front of your provider calls. Your agent keeps its endpoint; the response is byte-identical to the served rung.

<div align="center"><img src="assets/architecture.svg" alt="Architecture: your agent calls the proxy on POST /v1/messages (Anthropic), POST /v1/chat/completions (OpenAI Chat), POST /v1/responses (OpenAI Responses) or POST /v1beta/models/{m}:generateContent (Gemini). Inside, the request flows Route, Gate, Escalate, Serve; a ladder rung can carry an effort level (model@low to model@high). Rungs call providers with your own keys, with failover on 5xx. Every decision writes a SHA-256 hash-chained receipt; deferred outcomes on /v1/feedback tune the serve threshold. Coding-agent tool-call turns are gated by non-empty, json-valid and tool-args-valid, and agent conversations are grouped into sessions without a header. A dashed box below the proxy marks the experimental, default-off MCP gateway at POST /mcp/{server_id}. A strip at the bottom lists the request path in order: wire signals, route match, budget and breaker check, session pin, context-window fit, rung call, concurrent gates, escalate or serve, receipt with translation losses, spend views and OpenTelemetry." width="900"></div>

| Endpoint | For |
| --- | --- |
| `POST /v1/messages` | Anthropic Messages (Claude Code and anything Anthropic-native) |
| `POST /v1/chat/completions` | OpenAI Chat Completions and OpenAI-compatible clients |
| `POST /v1/responses` | OpenAI Responses, including tool calls |
| `POST /v1beta/models/{m}:generateContent` | Gemini CLI inbound (`GOOGLE_GEMINI_BASE_URL`) — observe and enforce |
| `GET /v1/models` | Model discovery for agent CLIs |

Vendors can be crossed mid-ladder: `reasoning_effort` is carried to Anthropic rungs as `thinking`, and tool calls survive the `/v1/responses` round trip. On the Gemini endpoint a lone positive integer `thinkingBudget` is carried as effort; any other `thinkingConfig` shape is relayed ungated.

Brought-your-own keys are metered on observe passthrough: spend is tracked per caller key (a SHA-256, never the key), and `[budget] per_day_usd` caps each key per UTC day. A key over its cap gets HTTP 402 and increments `firstpass_byok_over_budget_total`. Counters are in memory and reset on restart.

Each attempt on an enforce receipt records `reported_model`, the model id the provider's response says it served. It is the provider's own statement, not proof of which weights ran. A disagreement with the requested model (version and date suffixes aside) logs a warning and increments `firstpass_reported_model_mismatch_total{provider}`; routing is unchanged.

### Gates

| Effort | You get |
|---|---|
| **None** (observe mode) | Firstpass reports what it would route and save. Nothing changes. |
| **One sentence** (judge gate) | A second model grades each answer against your plain-English rubric. |
| **One config line** (consistency gate) | The model answers *k* times; agreement is the confidence (self-consistency, Wang et al. 2022). |
| **Your existing tests** | The strongest gate: generated code ships only if your suite passes. |

Built-in gates are `non-empty`, `json-valid` and `tool-args-valid` (agent tool calls), plus three output guards, `no-secrets`, `no-pii` and `injection-markers`; everything else is a `[[gate]]` block. On Codex turns `tool-args-valid` also checks `apply_patch` against Codex's own patch grammar, including its lenient `<<EOF` heredoc form. Flaky gates auto-disable on an error budget. Your test runner becomes a gate via `scripts/gates/run-tests.py` ([Gates](https://dshakes.github.io/firstpass/guide/gates.html#wrapper)).

The output guards scan response text and tool-call arguments with deterministic, precision-first patterns (credential formats, email addresses and Luhn-valid card numbers, a short literal phrase list). A hit fails the attempt like any gate failure, so it escalates, and the rule ids land on the receipt, never the matched text. By default a hit is not withheld: the best attempt can still be served. `[guard] block_on_fail = ["no-secrets"]` makes a listed gate blocking, so a failing attempt is never served and a request with no clean rung ends as a 502. Nothing is redacted. Observe passthrough is not scanned, there is no input-side check, and `injection-markers` is a low-recall heuristic, not a classifier. Blocked attempts increment `firstpass_guard_blocked_total{gate}` ([ADR 0015](docs/adr/0015-guard-gates.md)).

<div align="center"><img src="assets/gate-wrapper.svg" alt="How a test suite becomes a Firstpass gate. The model's reply arrives as JSON on stdin; run-tests.py extracts the code, writes it to a temp directory with your tests, and runs your real command. All tests pass: the gate returns pass and the answer is served. Some fail: it returns fail with the pass fraction as a graded score and the ladder escalates. Runner missing: it abstains rather than fabricating a verdict." width="900"></div>

### Providers

`anthropic` and `openai` are built in. Eight more OpenAI-compatible platforms need no `[[provider]]` block: `groq`, `deepseek`, `together`, `fireworks`, `mistral`, `openrouter`, `xai`, `cerebras`. Any other OpenAI-compatible host (Azure, an aggregator, your own Ollama or vLLM) needs a `[[provider]]`; Gemini (`dialect = "gemini"`), AWS Bedrock (`auth = "aws_sigv4"`) and Google Vertex (`auth = "gcp_oauth"`) use the same shape. Every variant ships in [`firstpass.example.toml`](firstpass.example.toml), guarded by a parse test.

```toml
[[route]]
mode = "enforce"
ladder = ["groq/llama-3.3-70b-versatile", "anthropic/claude-sonnet-5"]
gates = ["non-empty"]

[[price]]   # required: endpoints ship built in, prices do not
model = "groq/llama-3.3-70b-versatile"
input_per_mtok = 0.59
output_per_mtok = 0.79
```

A rung can also pin a reasoning effort and a service tier: `provider/model[@low|@medium|@high][@batch]`, for example `anthropic/claude-sonnet-5@low` then `anthropic/claude-sonnet-5@high`. It prices as the base model, with `@batch` at 0.5x. An `@batch` rung is skipped unless the request sends `x-firstpass-latency` (e.g. `24h`), and only the Anthropic provider has a batch path.

Prices are deliberately not built in for these platforms: a stale price would write a wrong `cost_usd` into a tamper-evident receipt and mis-feed your `[budget]` caps, so the proxy refuses to start without a `[[price]]` for every rung. `firstpass doctor` fails loudly on a missing API key.

> **Verification status.** The Anthropic path is live-verified end to end. The OpenAI-compatible, Gemini, Bedrock and Vertex adapters are implemented and offline-tested against recorded wire shapes, pending live verification ([roadmap](docs/roadmap.md)).

### Long conversations

- **A prompt too large for the cheap rung escalates** instead of failing; the receipt records `context_overflow` so capacity-forced escalations are not pooled with quality failures.
- **A session that had to escalate starts there next turn** (`[escalation.session_promotion]`), with a periodic downward probe so promotion is never a one-way ratchet.
- **Cached prompts are billed as cached.** All three prompt-caching counters are priced, so receipts and `[budget]` caps see the real cost.
- **A conversation that fits nowhere is condensed rather than refused** (`[escalation.condense]`, off by default), only once every rung has overflowed.

### Certified model selection

The mechanism behind [It says no, too](#it-says-no-too):

```toml
[route.challenger]
ladder  = ["openrouter/minimax-m2.5"]   # what you'd like to switch to
percent = 10                             # % of sessions served by it, randomized per session
```

Post task outcomes to `/v1/feedback`; `firstpass experiment` (also `GET /v1/experiments` and the `/panel` view) reports **certified**, **halted** or **undecided**. The default margin is 5 points. Paired mode needs a real gate; a route whose only gate is `non-empty` is rejected. Halt state is per process and rebuilt from receipts at startup; for a global halt across replicas set `redis_url` under `[route.challenger]` (needs the `redis-cache` Cargo feature). Method and limits: [ADR 0014](docs/adr/0014-certified-model-selection.md).

### Running more than one replica

The verified cache and session promotion are in-process by default, so behind a load balancer a retraction only reaches the replica that got the feedback. Share them through Redis (build with `cargo install firstpass-proxy --features redis-cache`):

```toml
[escalation.verified_cache]
ttl_secs  = 900
redis_url = "redis://cache:6379/0"

[escalation.session_promotion]
after_failures = 2
window         = "30m"
redis_url      = "redis://cache:6379/0"
```

Setting `redis_url` without the feature, or pointing it at an unreachable server, fails at startup rather than silently falling back.

The verified cache key defaults to the raw request bytes; `key = "canonical"` hashes the parsed body minus `stream`, `stream_options`, `metadata` and `user`. An opt-in `[escalation.verified_cache.similar]` (`threshold`, `max_candidates`) nominates a cached answer for a lexically close prompt (not a semantic match), then re-runs the route's gates on it for the new request and serves it only if a gate that reads the request passes. It needs such a gate on the route and is in-memory only: with `redis_url` set it is disabled with a startup warning. Receipts record `request.cache_key` and `final.cache_similarity`; metrics are `firstpass_cache_hits_total{kind}` and `firstpass_cache_regate_rejections_total` ([ADR 0016](docs/adr/0016-cache-canonical-and-similar.md)).

### MCP gateway (experimental)

**Experimental and default-off.** It is pending external security review and is not yet recommended for production use with untrusted tenants. With `FIRSTPASS_MCP_GATEWAY=1` and at least one `[[mcp_server]]` block, `POST /mcp/{server_id}` forwards MCP tool calls over Streamable HTTP to a server you name in config. Without the variable, or with no server, the path is 404. Each server lists the tenants it admits, optional `allow_tools` / `deny_tools`, and what to do when a tool definition changes.

```toml
[[mcp_server]]
id          = "github"
url         = "https://mcp.example.com/mcp"
tenants     = ["acme"]
auth_env    = "GITHUB_MCP_TOKEN"   # the name of an env var, never the token
deny_tools  = ["delete_*"]
```

The caller's credential is not forwarded: the gateway sends the operator's one credential for that upstream. Upstream addresses are checked when the connection is made. Every tool call that is forwarded or denied by policy gets a receipt in a second hash chain; a receipt slot is reserved before anything is forwarded. A call refused before that for capacity (no receipt slot free, the tenant's receipt share used up, or the per-tenant stream limit) is neither forwarded nor receipted, so the chain covers every call that was forwarded or denied by policy, not every request received. Arguments are stored as a hash and a size only. `firstpass verify` reports that chain when it has records.

Limits: HTTP upstreams only (no stdio); one shared operator credential per upstream, no per-user OAuth; tool results are not scanned; argument validation covers a subset of JSON Schema and marks partial validation on the receipt; session bindings, tool pins and caches are per process, so multiple replicas are not supported yet; a tool that silently drops out of later listings stays callable under its last admitted definition until a list-changed notification or re-listing; SSE streams have an idle timeout only; `firstpass verify --file` does not cover tool receipts. Reference: [Configuration](https://dshakes.github.io/firstpass/guide/configuration.html#mcp-gateway), [ADR 0018](docs/adr/0018-mcp-gateway.md).

### Virtual keys (experimental)

**Experimental and default-off.** It is pending external security review. With `FIRSTPASS_VIRTUAL_KEYS=1`, an operator can hand a team or tool a key (`vk_<16 hex>.<64 hex>`) that works with an unmodified SDK, spends the operator's provider keys from the server environment, and is held to a daily dollar cap per key and per team (within the limits listed below). Nothing new is stored except a hash of the key.

```bash
firstpass key team-budget platform 50
firstpass key create --tenant platform --daily-usd 10 --label ci   # prints the key once
```

**This is a strict, hard-cap mode: it gives up compatibility to get the cap.** Requests are checked against allow-lists, and anything not reviewed is refused with a 400 instead of metered. Ordinary agent traffic breaks: default turns of a coding agent that always sends a hosted web-search tool or a priority service tier, turns of another that use web search or beta flags outside the allow-list, and turns of a third that use search grounding or URL context. Admission also reserves a worst-case "floor" for every request, so a large request on a ladder ending in the top-tier model can reserve most of a small cap. Size caps for the worst-case request.

Limits: budgets are per process, so each replica enforces the cap separately; a restart re-seeds from receipts and forgets floor surcharges and in-flight reservations; a process abort loses dispatched-but-unreceipted calls; pricing tiers the table does not model are priced flat; failed key lookups have no rate limit beyond the verification queue; shadow, probe and paired-challenger evaluations are skipped for virtual-key requests; virtual keys are refused on the MCP gateway route; a softer metering-only mode is not built. Reference: [Configuration](https://dshakes.github.io/firstpass/guide/configuration.html#virtual-keys), [API](https://dshakes.github.io/firstpass/guide/api.html#virtual-keys), [ADR 0017](docs/adr/0017-virtual-keys.md).

### Modes

`x-firstpass-mode` (or per route / env) selects a profile: `cost`, `balanced`, `quality`, `latency`, `max`. Same ladder, different serve threshold and escalation appetite.

Every proxied response says what served it: `x-firstpass-served-model`, `x-firstpass-rung`, `x-firstpass-route`, `x-firstpass-reason` (`first_pass`, `escalated_gate_fail`, `escalated_provider_error`, `pinned`, `passthrough`, `cache_hit`, `best_attempt`, `budget_stop`, `error`) and `x-firstpass-gated`, with `x-firstpass-ungated-reason` when an enforce route was bypassed or no gate reached a verdict. Streaming enforce responses send their headers before the ladder runs, so the outcome is an SSE comment (`: firstpass ...`) ahead of the first event.

Send `x-firstpass-model: <rung>` to pin a request to one rung of its route's ladder (exact string): gates still run, nothing escalates, anything else is a 400. Observe traffic ignores it.

### Under the hood

- **Learned start-rung bandit.** UCB1 or Thompson sampling with discounted Beta posteriors ([ADR 0007](docs/adr/0007-thompson-start-rung.md)). It predicts where to start; the gate still decides what to serve.
- **The bound.** Split-conformal (Hoeffding UCB) or Learn-then-Test exact-binomial testing (`firstpass calibrate --method ltt`), tracked under drift by adaptive conformal. Prometheus gauges: `firstpass_serve_threshold`, `firstpass_realized_served_failure`.
- **Off-policy evaluation.** `firstpass ope` replays your logged receipts against a candidate ladder with IPS / SNIPS / DR estimators and confidence intervals: rehearse a policy change before you ship it.
- **Elastic verification** (validated research, phase-1 shipped, not default-on). A cheap *k*-sample probe decides how much proof to spend ([ADR 0008](docs/adr/0008-elastic-verification.md)). In a validation study (k=5, n=150) unanimous agreement was 99% oracle-correct and the probe alone decided 77% of traffic, with a traffic split of 12% / 23% / 65% ([artifact](docs/benchmarks/probe-study-mbpp.txt)).

<div align="center"><img src="assets/elastic.svg" alt="Elastic verification: a cheap 5-sample probe decides how much verification to spend. Agreement 0/5: escalate now (12% of traffic, 0% oracle-correct). Agreement 1 to 4 of 5: run the full gate (23%, mixed). Agreement 5/5: serve without the expensive gate (65%, 99% oracle-correct). 77% of traffic is decided by the probe alone. Validated, k=5, n=150." width="900"></div>

### Decision-model routers (Jev) and the optional prior

Decision models such as TypeSafe's **Jev** answer one cheap closed-form question per query and can pick a model tier directly. Firstpass's position is narrower: **predict the start, verify what is served.** The same cheap signal can choose where the ladder opens, but the gate still runs on every attempt, so a wrong prediction costs money or latency, never an unverified answer.

- **Simulation only:** in Firstpass's own simulation harness (`cargo run -p firstpass-bench`), a Jev-style router that serves unverified output shows a much higher served-failure rate than the gated arm. This is a simulation, not a live result ([ADR 0013](docs/adr/0013-verified-predictive-routing.md)).
- **`[escalation.prior]` is experimental and default-off.** Replaying the prior on real recorded MBPP outcomes across three ladders, with **OpenJev** run locally as the prior source (not TypeSafe's hosted Jev), pooled $/success fell **−4.6%** with served-failure held ([replay](docs/benchmarks/openjev-prior-replay.md)). The win is ladder-dependent and says nothing about hosted Jev's accuracy.
- **Blending a learned signal in was worse** than the prior alone, so the prior alone stays the recommendation ([replay](docs/benchmarks/prior-blend-replay.md)).
- **The `decision` gate is NOT-RECOMMENDED.** Measured with local OpenJev against hidden-test labels on served MBPP answers, it missed the pre-registered bar; hosted Jev is unmeasured ([study](docs/benchmarks/decision-gate-study.md)).

```toml
[escalation.prior]
provider    = "typesafe"                # the only accepted value today
base_url    = "https://api.typesafe.ai" # default; point at a local OpenJev, e.g. http://127.0.0.1:8080
model       = "jev-latest"
api_key_env = "TYPESAFE_API_KEY"        # required even for a keyless local server (set any placeholder)
timeout_ms  = 150                       # any error fails open: no prior
strength    = 10                        # Beta pseudo-count weight of the prior
rungs = [
  "rung 0 (claude-haiku) is the least capable tier that fully handles this request",
  "rung 1 (claude-sonnet) is the least capable tier that fully handles this request",
]
```

`rungs` needs exactly one entry per rung of every `enforce` route's ladder; a mismatch is rejected at parse. Run OpenJev locally ([razorback16/openjev](https://github.com/razorback16/openjev)): `OPENJEV_BACKEND=mlx python -m openjev` on Apple Silicon, or `docker compose up` on NVIDIA. The `decision` gate is `[[gate]] decision = { provider = "typesafe", model = "jev-latest", threshold = 0.6 }`; transport errors or unparseable replies abstain, never pass.

Comparison on method, not marketing (RouteLLM, Not Diamond, Martian, FrugalGPT, AutoMix, CP-Router, and others): [docs/related-work.md](docs/related-work.md). Further reading: the [agentic routing research report](docs/research/2026-12-agentic-routing.md) (2026-12-21, mostly abstract-level paper findings) and the [roadmap](docs/roadmap.md).

<details>
<summary><b>Configuration</b> (12-factor, env-driven)</summary>

| Variable | Purpose | Default |
|---|---|---|
| `FIRSTPASS_MODE` | `observe` \| `enforce` | `observe` |
| `FIRSTPASS_BIND` | listen address | `127.0.0.1:8080` |
| `FIRSTPASS_CONFIG` | path to `firstpass.toml` (inert unless set) | none |
| `FIRSTPASS_DB` | trace store path | `firstpass.db` |
| `FIRSTPASS_RECEIPTS` | `best_effort` \| `durable` (durable spills receipts to disk under backpressure and drains on boot; the chain stays valid) | `best_effort` |

**Reloading config** (unix): `kill -HUP <pid>` re-reads `FIRSTPASS_CONFIG`. In-flight requests finish on the old config, and an invalid file changes nothing. Environment variables, `[[mcp_server]]` and `[route.challenger]` routes need a restart: [details](docs/guide/configuration.html#reload).

Other endpoints: `POST /v1/feedback` · `GET /v1/capabilities` · `GET /healthz` · `GET /metrics`. `route.mode = "enforce"` is what enables enforcement per route.

Multi-tenant deployments add per-tenant auth (Argon2id), rate limits, gate-health scoping and AES-256-GCM key custody, all opt-in and default-off ([ADR 0004](docs/adr/0004-hosted-multitenant-plane.md)).
</details>

---

## Status

**Version 0.11.0, pre-1.0, developed in the open.** Published on crates.io (`firstpass-proxy`, `firstpass-core`), PyPI, Homebrew, GHCR and GitHub Releases. Shipped: both wire dialects, all gate kinds, start-rung bandit, conformal and Learn-then-Test bounds, OPE, receipts with export, verify and checkpoints, certified model selection. Unreleased on this branch: see [CHANGELOG](CHANGELOG.md). Research or unfinished: elastic verification is not default-on, four provider dialects await live wire verification, and the hosted multi-tenant plane, a soak period and an external security audit are still open. GA is a checklist we publish ([ADR 0003](docs/adr/0003-production-ga-readiness.md), [GA handoff](docs/ga-handoff.md)), not an adjective.

## Links

[Website](https://dshakes.github.io/firstpass/) · [Guide](https://dshakes.github.io/firstpass/guide/) · [How it works](https://dshakes.github.io/firstpass/guide/how-it-works.html) · [The guarantee](https://dshakes.github.io/firstpass/guide/guarantee.html) · [SPEC](SPEC.md) · [Example config](firstpass.example.toml) · [ADRs](docs/adr) · [Coding agents](https://dshakes.github.io/firstpass/guide/agents.html) · [Agent guide](AGENTS.md) · [llms.txt](llms.txt) · [License](LICENSE)

<div align="center">

**Try cheap. Prove it. Escalate only on failure.**

<sub>proof over prediction · receipts over adjectives</sub>

</div>

<sub>PRs here are gated by <a href="https://github.com/dshakes/compass">compass</a>: agent review · security · cross-model audits · tests, then a human merges.</sub>

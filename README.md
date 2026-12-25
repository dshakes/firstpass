<div align="center">

# Firstpass

### Find out which model your work actually needs. With proof.

**Measure what your agents cost. Test a cheaper model on your own traffic. Route to it only where it holds up.**

<a href="https://github.com/dshakes/firstpass/actions/workflows/ci.yml"><img src="https://github.com/dshakes/firstpass/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="https://github.com/dshakes/firstpass/releases"><img src="https://img.shields.io/github/v/release/dshakes/firstpass?color=19E3B1&label=release" alt="release"></a>
<a href="https://pypi.org/project/firstpass/"><img src="https://img.shields.io/pypi/v/firstpass?color=19E3B1" alt="PyPI"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="license"></a>

[Website](https://dshakes.github.io/firstpass/) · [Guide](https://dshakes.github.io/firstpass/guide/) · [Quickstart](#quickstart) · [How it works](#how-it-works) · [Proof](#evidence) · [Limits](#limits)

<img src="assets/demo.svg" alt="Terminal output of firstpass demo. The cheap model fails the gate at $0.0023. The next model passes at $0.0046 and is served. Total $0.0069 against $0.0115 for always using the top tier. The receipt's hash chain verifies, and still verifies after a later outcome is reported." width="860">

<sub>What <code>firstpass demo</code> prints: the real proxy and receipt, a local mock model, illustrative prices. The saving on a receipt is an estimate (<a href="#limits">Limits</a>). No API key needed.</sub>

</div>

## Why

You send everything to the biggest model because you cannot tell in advance which requests need it. Picking from the prompt does not fix that: the answer does not exist yet. Firstpass works from the answers.

1. **Measure.** In **observe** mode it forwards every request unchanged and writes a receipt: which model answered and what it cost, by session and by agent. Nothing about your traffic changes.
2. **Test.** Name a cheaper model as a challenger. It is tried on your real traffic and graded by your own checks, and a statistical test ends in *certified* or *halted*. A halted challenger is stopped automatically. Adopting a certified one is a config change you make.
3. **Route.** Where it pays, turn on **enforce**: the cheap model answers first, your tests, a schema or a judge check what it actually wrote, and only a failure moves the request up to the next model.

**It also tells you when the answer is no.** Two live runs on the same 500 coding tasks: a haiku-to-opus ladder cost 46% less than opus alone, and a haiku-to-sonnet ladder cost the same as sonnet alone and solved fewer. Both are below, with the files.

It is one open-source proxy, written in Rust, in front of the agent you already use. Every decision leaves a receipt you can verify yourself. Leaving is unsetting one environment variable.

## What we measured

| **46%** less than always-opus, live | **71%** lower cost | **7.7%** served failures |
|---|---|---|
| 500 MBPP tasks sent live to a haiku-to-opus ladder and to opus alone, twice each, graded on a test the model never saw: 46% less spend (95% CI 40% to 51%) for 2.6 points less success (0.9 to 4.4). Against sonnet alone: 16% less, no significant difference in success. [Run](docs/benchmarks/mbpp-live-paired-opus-v0.13.0.txt). Same test on OpenAI (nano to gpt-5.5): 57% less. On Gemini (flash-lite to pro, one run): 75% less. Neither lost a significant amount of success ([OpenAI](docs/benchmarks/mbpp-live-paired-openai-v0.13.0.txt), [Gemini](docs/benchmarks/mbpp-live-paired-gemini-v0.13.0.txt)) | Choosing one model for the whole workload from measured results, on 500 SWE-bench Verified agent runs: 374 solved against 384 for always-opus, a difference that is not significant. Replay of public runs. [Numbers](docs/benchmarks/agentic-real-runs.md) | Against a target of at most 10% at 95% confidence, on 974 MBPP coding tasks. 83% of tasks never reached the bigger model. One live run, measured on the tasks that set the threshold. [Artifact](docs/benchmarks/mbpp-live-base.txt) |

We publish what went against us too:

- **A cheap-first ladder is not always cheaper.** With sonnet on top instead of opus, on the same 500 tasks, the ladder cost about the same as sonnet alone (+2%, 95% CI -6% to +11%) and solved 4.8 points fewer (CI 2.5 to 7.2). The two models are only 2x apart in price, and haiku wrote longer answers. [Run](docs/benchmarks/mbpp-live-paired-hidden-v0.13.0.txt)
- **The saving printed on a receipt is an estimate.** In that run the receipts said 27% to 31% saved and the measured difference was none; in the opus run they said 66% and the measured saving was 46%.
- **On agent runs, escalating request by request did not beat always using the top model.**

All of it is in [Evidence](#evidence), with every number linked to a committed file. A wide price gap between rungs and a gate that checks the work itself are what a ladder needs to pay; `firstpass scorecard` and a [challenger test](#the-guarantee-and-testing-a-cheaper-model) tell you whether yours does.

## Quickstart

```bash
# install
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/dshakes/firstpass/releases/latest/download/firstpass-proxy-installer.sh | sh

# see one gated decision and its receipt: no API key, local mock model
firstpass demo

# set it up for this machine: prints the plan first, changes nothing until --apply
firstpass onboard
firstpass onboard --apply      # writes firstpass.toml, starts the proxy in observe mode, self-tests
firstpass launch claude        # or: codex, gemini, aider. Your agent now runs through the proxy
firstpass spend                # what each session, agent and model cost
firstpass offboard             # undo: removes the shell line, stops the proxy
```

Turn on routing with a `firstpass.toml`:

```toml
[[route]]
match  = {}
mode   = "enforce"
ladder = ["anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-5"]
gates  = ["non-empty", "tool-args-valid"]
```

```bash
FIRSTPASS_MODE=enforce FIRSTPASS_CONFIG=./firstpass.toml firstpass up
```

These two gates check structure, not correctness. Add your test suite as a gate to check the work itself ([gates](https://dshakes.github.io/firstpass/guide/gates.html)). In enforce mode the ladder's model answers, not the one you picked in your agent. Undo with `unset ANTHROPIC_BASE_URL`.

`firstpass onboard` (dry run; `--apply` to execute) sets this up for you, and `firstpass offboard` reverses it. `firstpass launch claude` (or `codex`, `gemini`) starts an agent already pointed at a running proxy.

<details>
<summary>Other install methods, and features newer than the last release</summary>

| | |
|---|---|
| pip / uvx | `pip install firstpass` · `uvx --from firstpass firstpass-proxy` |
| Homebrew | `brew install dshakes/tap/firstpass-proxy` |
| npm | `npm i -g firstpass-proxy` (the npm name `firstpass` is an unrelated package) |
| Docker | `docker run -p 8080:8080 -e FIRSTPASS_BIND=0.0.0.0:8080 ghcr.io/dshakes/firstpass:latest` |
| Cargo | `cargo install firstpass-proxy` |
| Kubernetes | [Helm chart](deploy/helm/firstpass) |
| Binaries | [Releases](https://github.com/dshakes/firstpass/releases) |

This README describes v0.13.0 ([CHANGELOG](CHANGELOG.md)). To build from source instead:

```bash
cargo install --git https://github.com/dshakes/firstpass firstpass-proxy
firstpass onboard --preset coding-agent          # dry run: one config for Claude Code or Codex
```

</details>

### Verify a release

This applies from v0.12.0 on; there is no attestation for v0.11.0 or earlier. With a [GitHub CLI](https://cli.github.com) that is logged in:

```bash
# a file downloaded from the release page (archive, installer script, SBOM)
gh attestation verify firstpass-proxy-x86_64-unknown-linux-gnu.tar.xz --repo dshakes/firstpass
# the container image: put the release tag in place of vX.Y.Z
gh attestation verify oci://ghcr.io/dshakes/firstpass:vX.Y.Z --repo dshakes/firstpass
```

A pass shows that a GitHub Actions workflow in this repository produced those bytes; it says nothing about whether the code is free of defects. The installer one-liner above does not run this check. PyPI wheels and crates.io packages are not covered by these attestations. Each release also carries a CycloneDX SBOM (`firstpass-proxy.cdx.xml`), and the image carries BuildKit SBOM and provenance records: `docker buildx imagetools inspect ghcr.io/dshakes/firstpass:vX.Y.Z --format '{{ json .SBOM }}'`.

## How it works

<img src="assets/hero.svg" alt="A request goes to the cheapest model. A gate checks the real output. A pass is served; a fail escalates one rung and is checked again. Every decision writes a hash-chained receipt." width="900">

In enforce mode each request starts on the cheapest model in your **ladder** (an ordered list of models). A **gate** (your tests, a JSON schema, an LLM judge, a built-in check) inspects the real output. Pass, and it is served. Fail, and the request moves up one **rung** (ladder step). The full path of one request:

<img src="assets/request-path.svg" alt="The enforce request path: classify and breaker check, route, session pin, budget hold, rung call, gates, escalate, serve, receipt, feedback, calibrate." width="900">

1. **Route.** The first matching route gives the ladder. The request starts at the bottom rung unless a learned start rung is configured.
2. **Check.** Gates run on the real output. A gate that errors abstains. By default an abstain does not block serving; set `on_abstain = "fail_closed"` on a gate to make it block.
3. **Escalate.** Only on failure, one rung up, within your caps, then check again.
4. **Record.** A hash-chained receipt. Outcomes you learn later go to `POST /v1/feedback` without altering it.

If every rung fails its gates, the best attempt can still be served. A gate listed under `[guard] block_on_fail` is never bypassed this way: the request ends in an error instead.

**What is new here and what is not.** Verify-before-serve, task routing and live model switching also exist in other routers, and the cascade itself is published prior art. [Related work](docs/related-work.md) says what is borrowed. What Firstpass adds is evidence you can check: a stated bound on served failures, receipts you can re-verify, and a test of a cheaper model on your own traffic.

### A receipt

From a real run of the proxy against a local mock model, with the gate `json-valid`. Fields are trimmed; values are unchanged.

```jsonc
{
  "prev_hash": "0000000000000000000000000000000000000000000000000000000000000000",
  "mode": "enforce",
  "attempts": [
    { "rung": 0, "model": "anthropic/claude-haiku-4-5", "cost_usd": 0.000732,
      "gates": [{ "gate_id": "json-valid", "verdict": "fail" }], "verdict": "fail" },
    { "rung": 1, "model": "anthropic/claude-sonnet-5", "cost_usd": 0.002196,
      "gates": [{ "gate_id": "json-valid", "verdict": "pass" }], "verdict": "pass" }
  ],
  "final": { "served_rung": 1, "served_from": "attempt", "escalations": 1,
             "total_cost_usd": 0.002928,
             "counterfactual_baseline_usd": 0.002196, "savings_usd": -0.000732 }
}
```

The saving is negative: this request paid for both models. The receipt says so. Savings come from the requests where the first rung passes.

<img src="assets/receipts.svg" alt="Receipts form a SHA-256 hash chain. verify re-derives it; a published checkpoint also catches truncation and rewrite." width="900">

```bash
firstpass export --out receipts.jsonl
firstpass verify --file receipts.jsonl      # no proxy or database needed
```

The chain shows records were not edited piecemeal. It does not show none are missing from the end, or that the whole log was not rebuilt; a [checkpoint](https://dshakes.github.io/firstpass/guide/receipts.html#checkpoints) stored elsewhere does.

### Keeping the prompt cache warm

Provider prompt caches are per model. Switching mid-session pays to rebuild the cache, which can cost more than the cheaper model saves. With `[route.session] policy = "pin"`, a session stays on its model unless the arithmetic says moving pays.

<img src="assets/session-pinning.svg" alt="Worked example: a 0.046 dollar cache rewrite against 0.00775 dollars saved per call breaks even after 5.94 calls, or 8.90 with the safety margin. Four calls are expected, so the session stays." width="900">

The numbers are list-price arithmetic ([ADR 0020](docs/adr/0020-cache-aware-session-pinning.md)), not a measured saving.

### The guarantee, and testing a cheaper model

<img src="assets/guarantee.svg" alt="Two separate checks. Calibration on labelled outcomes gives a serve threshold with a bound on served failures. Certified model selection compares a challenger on the same requests and reports certified, halted or undecided." width="900">

Both are statistical statements about the data they were computed from, with [stated assumptions](https://dshakes.github.io/firstpass/guide/guarantee.html). Certification is described in [experiments](https://dshakes.github.io/firstpass/guide/experiments.html).

## What you can do

| Job | Features |
|---|---|
| **See where the money goes** | [Spend by session, agent, model](https://dshakes.github.io/firstpass/guide/cli.html#spend), `savings`, `latency`, [OpenTelemetry](docs/observability/opentelemetry.md), Prometheus `/metrics`, [gate drift alarm](docs/observability/gate-drift.md) |
| **Cap and stop** | [Budgets](https://dshakes.github.io/firstpass/guide/configuration.html#budget) per request, session, day; [breakers](https://dshakes.github.io/firstpass/guide/configuration.html#breaker) for looping agents |
| **Route** | [Per request class and agent](https://dshakes.github.io/firstpass/guide/routing.html#classes), [session pinning](https://dshakes.github.io/firstpass/guide/routing.html#pinning), effort and batch rungs, [model aliases](https://dshakes.github.io/firstpass/guide/configuration.html#model-alias), [hot reload](https://dshakes.github.io/firstpass/guide/configuration.html#reload) |
| **Check quality** | [Gates](https://dshakes.github.io/firstpass/guide/gates.html): tests, schema, judge, self-consistency, tool arguments, secret and PII output guards |
| **Prove it** | [Receipts](https://dshakes.github.io/firstpass/guide/receipts.html), checkpoints, [served-failure bound](https://dshakes.github.io/firstpass/guide/guarantee.html), [challenger experiments](https://dshakes.github.io/firstpass/guide/experiments.html), measured gate false accepts |
| **Agent access** | [`llms.txt`](llms.txt), [`AGENTS.md`](AGENTS.md), `GET /v1/capabilities`, `firstpass handshake`, `firstpass mcp` |

Session budgets and breakers key on headers the client sends. They stop accidents and runaway cooperating agents, not a client that rotates session ids. A model call is given 30 seconds to finish after its client hangs up; if its usage is still not known, it is recorded at an estimate and the receipt says so. Virtual keys and the MCP gateway are [experimental, off by default and awaiting security review](https://dshakes.github.io/firstpass/guide/configuration.html#virtual-keys).

## Clients and providers

<img src="assets/deployment.svg" alt="Coding agents and SDKs call the Firstpass proxy, which calls providers with your keys, stores receipts in SQLite and can export OpenTelemetry and Prometheus metrics." width="900">

| Client | How |
|---|---|
| Claude Code | `ANTHROPIC_BASE_URL`, or `firstpass launch claude` |
| Codex | `firstpass launch codex` |
| Gemini CLI | `firstpass launch gemini` |
| aider | `firstpass launch aider` |
| OpenAI-compatible (SDKs) | base URL `http://127.0.0.1:8080/v1`, or `firstpass launch openai -- <cmd>` |
| Cursor IDE | needs a public URL and tenant auth ([steps and limits](https://dshakes.github.io/firstpass/guide/agents.html#cursor)) |

What has been run against which client: [compatibility matrix](docs/benchmarks/agent-compat.md) (observe mode, fake upstream).

**Providers.** Built in: `anthropic`, `openai`, `groq`, `deepseek`, `together`, `fireworks`, `mistral`, `openrouter`, `xai`, `cerebras`. Gemini, AWS Bedrock, Google Vertex, Azure and local servers (Ollama, LM Studio, vLLM, llama.cpp) need a `[[provider]]` block: `firstpass provider add ollama` prints one, and `firstpass provider test` checks it ([example config](firstpass.example.toml)). Every rung needs a price. The bundled catalog has list prices for 463 models (127 at 9 vendors, 336 through OpenRouter), each with its source page and the date it was read; `firstpass models` lists them. It is a dated snapshot: a `[[price]]` block overrides it, and a model it does not have needs one. The Anthropic path was live-verified in earlier work; the other adapters are tested against local mocks only. Nothing unreleased has been run against a live provider.

## Evidence

Each number links to a committed artifact. Each belongs to one dataset and ladder.

| Finding | Kind of run |
|---|---|
| 974 MBPP coding tasks, haiku to opus: gating added **+15.2 points** of success over always-cheap (95% CI 12.9 to 17.5) and made no task worse than always-cheap. It cost **20% less** per success than always-opus and was **2.3 points less** successful ([artifact](docs/benchmarks/mbpp-policy-974-opus.txt)). On this workload opus is no better than sonnet, and with sonnet on top gating cost **11% more** per success than always-sonnet ([artifact](docs/benchmarks/mbpp-policy-974.txt)). The artifacts print 57% less and 12% less, from prices that were too high ([correction](docs/benchmarks/README.md#corrections)). The gate's asserts are also in the prompt. | Live calls |
| Same tasks, target of at most 10% served failure at 95% confidence: served failure **7.7%**, about 83% (813 of 974) served by the cheap model, gate false-accept rate 14.7%. The exact-binomial `ltt` method (the default) certifies that threshold; the older `conformal` method does not. Measured on the set used to calibrate, not held out ([artifact](docs/benchmarks/mbpp-live-base.txt), [correction](docs/benchmarks/README.md#corrections)). | Live calls, one run |
| 500 SWE-bench Verified agent runs per model: **no per-request cascade beat always using the top model.** Choosing one model for the whole workload solved 374 against 384 (difference not significant, though non-inferiority within 1 point was not shown) at **71% lower cost** ([numbers](docs/benchmarks/agentic-real-runs.md)). | Replay of public runs |
| The same test on two more vendors (2026-12-25), requests sent in the Anthropic dialect and translated by the proxy. **OpenAI**, gpt-5.4-nano to gpt-5.5 against gpt-5.5 alone, two runs each: spend **-57.2%** (95% CI -63.6 to -50.8), success -1.4 points (-2.9 to 0.0) ([artifact](docs/benchmarks/mbpp-live-paired-openai-v0.13.0.txt)). **Gemini**, 3.1-flash-lite to 3.1-pro-preview against the pro model alone, one run each: spend **-75.3%** (-81.7 to -68.4), success -1.4 points (-3.0 to +0.2), on the 431 tasks both arms completed; the pro-model run hit its own $8 day cap and the proxy refused the last 69 ([artifact](docs/benchmarks/mbpp-live-paired-gemini-v0.13.0.txt)). The receipts' estimate of the top model's cost was 23% to 25% too low on OpenAI and 71% too low on Gemini. | Live calls; Gemini is one run per arm |
| 500 MBPP tasks sent live to a haiku-to-opus ladder, to opus alone and to sonnet alone, two runs each on v0.13.0 (2026-12-25). The model saw two of each task's three asserts, the gate ran those two, and every served answer was graded on the third. Ladder: **93.8% and 94.2%** solved for $0.79 and $0.79. Always-opus: **96.6% and 96.6%** for $1.43 and $1.47. Always-sonnet: **95.4% and 95.0%** for $0.96 and $0.91. Paired over tasks, ladder against opus: spend **-45.8%** (95% CI -50.9 to -40.4), success **-2.6 points** (-4.4 to -0.9), cost per success -44.3% (-49.6 to -38.7). Ladder against sonnet: spend -15.8% (-24.5 to -5.9), success -1.2 points (-3.1 to +0.7). The sonnet arm was added after the first two were seen. The receipts' estimate of always-opus was 60% above its measured cost ([artifact](docs/benchmarks/mbpp-live-paired-opus-v0.13.0.txt), [per task](docs/benchmarks/mbpp-live-paired-opus-v0.13.0.jsonl)). | Live calls, two runs per arm |
| 500 MBPP tasks sent live to a haiku-to-sonnet ladder and to sonnet alone, two runs each on v0.13.0 (2026-12-25). The model saw one of each task's three asserts, the gate ran that one, and every served answer was graded on the two it never saw. Ladder: **85.8% and 86.0%** solved for $0.77 and $0.73. Always-sonnet: **90.2% and 91.2%** for $0.74 and $0.72. Paired over tasks: success **-4.8 points** (95% CI -7.2 to -2.5), spend +2.4% (-5.9 to +11.0), cost per success +8.1% (-0.7 to +17.7). The receipts' always-top estimate was 42% and 45% above what always-sonnet actually cost ([artifact](docs/benchmarks/mbpp-live-paired-hidden-v0.13.0.txt), [per task](docs/benchmarks/mbpp-live-paired-hidden-v0.13.0.jsonl); an earlier unpaired run is [corrected](docs/benchmarks/README.md#corrections)). | Live calls, two runs per arm |
| Certified selection: MBPP **halted** the cheaper model (84.6% against 95.4%); APPS (290 problems) stayed **undecided**. The run also exposed three Firstpass bugs, since fixed ([write-up](docs/benchmarks/live-certified-selection.md)). | Live calls |

Your numbers will differ. Receipts record an always-top estimate, so `firstpass scorecard` gives a first reading on your own traffic; for a measurement, post outcomes to `/v1/feedback`, and add the top model alone as a [paired challenger](https://dshakes.github.io/firstpass/guide/experiments.html) with a small `sample_rate`: it answers that share of the same requests off the hot path, and the scorecard then leads with the measured difference instead of the estimate. To rerun the offline evaluations: `cargo run --release -p firstpass-bench -- --suite` ([Evaluation](https://dshakes.github.io/firstpass/guide/evaluation.html)).

## Limits

**It is the wrong tool if your output cannot be checked.** For open-ended prose the available gates (a judge, self-consistency) are weaker than a test or a schema.

It is not a hosted service or a prompt-based classifier.

**More than one replica** works, with limits ([guide](https://dshakes.github.io/firstpass/guide/quickstart.html#replicas)):
- **The saving on a receipt is an estimate, and can be far off.** It prices the served call's tokens at the top model's rate, as if the top model would have written an answer of the same length. Measured once: the estimate was 42% to 45% above what the top model actually cost, and a reported saving of 27% to 31% was really none ([run](docs/benchmarks/mbpp-live-paired-hidden-v0.13.0.txt)); in another, 60% above, with 66% reported and 46% measured ([run](docs/benchmarks/mbpp-live-paired-opus-v0.13.0.txt)). It can be too low as well: 23% to 25% on an OpenAI ladder and 71% on a Gemini one, where the top model's thinking made its answers far longer. Spend and caps are exact; the comparison is not. Correcting it from the requests that escalated was tried and was still 25% to 32% off on one ladder, since those are the hard requests. A paired challenger measures it.
- Each of N replicas enforces an equal share of the session, day and shadow caps. Together they stay under the cap, but a caller whose requests all reach one replica is refused at cap/N.
- Virtual keys and the MCP gateway need a Redis that the replicas share (`FIRSTPASS_REDIS_URL`), and a challenger needs a shared log. Without them the proxy does not start. While that Redis is down, every virtual key and MCP call is refused, and with virtual keys no replica is ready (`/readyz`).
- Key and team budgets see no overshoot from running several replicas, and are not divided. The reservation
  is still [an estimate](docs/adr/0025-shared-state-for-replicas.md#bounds): a provider that bills more is
  charged in full afterwards.
- An audit needs every replica's export. `firstpass verify` checks the set and names one that is missing. Reports read one replica's receipts and say so.
- No autoscaling: the caps and the receipts both depend on the number of replicas.

**Verified by hand against hosted APIs** (2026-12-23, v0.12.0, a few dozen short requests; not a soak or a benchmark):
- Anthropic, OpenAI and Gemini, each as passthrough and as an enforced ladder, buffered and streamed, with the cost on the receipt.
- A Messages, Chat or Gemini client served by another vendor's model, including tool calls and a tool result.
- Escalation on a failed gate within one vendor and across all three.
- `stream = "window"` on Anthropic and OpenAI rungs from both client dialects, and a client leaving mid-stream.
- Effort rungs (`@low`, `@high`) on Anthropic, OpenAI and Gemini; an Anthropic `@batch` rung; the embeddings relay; the Responses API.
- A day cap that serves, then refuses, and still refuses after a restart. `firstpass verify` over all receipts.
- The v0.12.0 release itself: a downloaded binary matches its checksum, and `gh attestation verify` passes for it and for the container image. The SBOM is attached to the release.

**Not verified:**
- What v0.13.0 adds, against a hosted provider, other than the enforce ladder with a command gate and outcome feedback (about 5,500 requests to Anthropic, 2,200 to OpenAI and 1,000 to Gemini, 2026-12-25). That includes shared Redis state for several replicas, which has been run against a local Redis 8, Redis 7 and Valkey 8 containers, a local Sentinel failover and a kind cluster, and not against a managed Redis or a cloud cluster. Its known limits are in [ADR 0025](docs/adr/0025-shared-state-for-replicas.md).
- The other built-in hosts (Groq, DeepSeek, Together, Fireworks, Mistral, OpenRouter, xAI, Cerebras), Azure, Bedrock and Vertex against their live endpoints. Of the local runtimes only Ollama has been run.
- The Helm chart beyond a local kind cluster. Three replicas have been installed there, with a pod deleted, a scale-down to two, and all three chains exported and verified (`deploy/helm/tests/kind-replicas.sh`). No cloud cluster, load balancer or storage class has been tried.
- Session-pinning savings on live traffic.
- OpenTelemetry `gen_ai.*` attribute names against the conventions registry (export itself is checked against a real collector).
- Proxy overhead against a real provider (there is a [mock-upstream benchmark](docs/benchmarks/proxy-overhead.md)).

**Not built:**
- Pruning the receipt store in place. Rotate the database file instead ([store runbook](docs/runbooks/store.md)).

**Status:** pre-1.0. No external security audit or soak period yet. The GA checklist is public ([ADR 0003](docs/adr/0003-production-ga-readiness.md)).

## Where to go next

- [Guide](https://dshakes.github.io/firstpass/guide/): [quickstart](https://dshakes.github.io/firstpass/guide/quickstart.html), [every scenario](https://dshakes.github.io/firstpass/guide/request-flow.html), [configuration](https://dshakes.github.io/firstpass/guide/configuration.html), [CLI](https://dshakes.github.io/firstpass/guide/cli.html), [API](https://dshakes.github.io/firstpass/guide/api.html)
- [SPEC](SPEC.md) · [ADRs](docs/adr) · [Roadmap](docs/roadmap.md) · [Related work](docs/related-work.md) · [Threat model](docs/threat-model.md) · [Benchmark provenance](docs/benchmarks/README.md)

<sub>Apache-2.0. PRs here are gated by <a href="https://github.com/dshakes/compass">compass</a>, then a human merges.</sub>

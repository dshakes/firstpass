# ADR 0020 — Cache-aware session pinning

- **Status:** Accepted (2026-12-22); implemented in `feat/session-pin`.
- **Relates:** ADR 0007 (Thompson start-rung), ADR 0016 (cache canonical and similar).
  The switch-cost arithmetic reuses `switch.rs` and `cache_ledger.rs` from the
  certified-routes work (ADR 0019).

## Context

Provider prompt caches are **per model and per prefix**. When a session switches
models mid-conversation — whether by escalation, downgrade, or manual override —
the full context is re-uploaded and billed as new cache-write tokens. On a
long-running agentic session this penalty can exceed the per-call savings that
motivated the switch.

Firstpass has session affinity (`session_promotion` in `escalation`) but no
mechanism that:

1. Keeps track of *how warm* a model's cache is for a given session, and
2. Refuses a switch when the cache-rewrite cost exceeds the expected future savings.

The result: multi-turn agent sessions silently accumulate switch penalties that
the spend report never surfaces.

## Decision

Add a **session-pin layer** that fires between prompt routing and the model call.
It runs five rules (Cold, PinnedToolLoop, Stay, Downgrade, UpgradeGateFail) and
emits the arithmetic — including a post-serve reconciliation delta — into every
trace receipt.

### Five rules (applied in order; first match wins)

| Rule | Trigger | Action |
|------|---------|--------|
| **Cold** | No existing pin for this `(session, agent)` | Pin to bandit start-rung; begin tracking |
| **PinnedToolLoop** | Active tool call within the same turn | Stay on pin; skip arithmetic (cache is already warm) |
| **Stay** | Switch arithmetic says no | Stay on pin; record numbers on receipt |
| **Downgrade** | Turn boundary + arithmetic says yes to cheaper rung | Switch down; pay the penalty once |
| **UpgradeGateFail** | Gate failed on pinned rung | Upgrade to next rung; repin after serve |

`UpgradeEffort` (effort-tier upgrade before model upgrade, using `effort_keeps_cache`)
is reserved for a future pass once provider effort semantics are stable.

### Break-even arithmetic

```
penalty_usd         = (L − L_warm_on_target) × (w_to − r_to)
per_call_saving_usd = (L·r_from + d·w_from + o·q_from) − (L·r_to + d·w_to + o·q_to)
break_even_calls    = penalty_usd / per_call_saving_usd     (saving ≤ 0 → never)
decided_switch      = expected_remaining_calls > break_even_calls × (1 + safety_margin)
```

`L` cached tokens, `d` new input tokens and `o` output tokens per call; `w`, `r`, `q` are the
per-token cache-write, cache-read and output prices (`firstpass_core::switch`).

*Corrected 2026-12-22 to match the implementation; the original text priced the first re-read
separately and used input rather than cache-write rates.*

`expected_remaining_calls` comes from (priority order):
1. `session.expected_remaining_calls` override in config.
2. 3 × session mean calls-per-turn, at least 10 (once a turn has completed).
3. Default 20.

### Config

```toml
[[route]]
match = {}
mode  = "enforce"
ladder = ["anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-5"]
gates  = ["non-empty"]

[route.session]
policy                    = "pin"      # only valid value today
safety_margin             = 0.5        # break-even × 1.5 ≤ remaining to approve
expected_remaining_calls  = 30.0       # optional override; default: session-learned
upgrade_on                = ["gate_fail"]
downgrade                 = "at_turn_boundary"
```

Validation rejects:
- `policy = "pin"` + `escalation.speculation > 0` — speculative parallel arms cannot agree on a single pin.
- `policy = "pin"` + `[escalation.session_promotion]` on the same route — both are session-affinity mechanisms; use one.
- `safety_margin < 0` or non-finite.
- `expected_remaining_calls ≤ 0` or non-finite.

**Challenger arms** skip session pinning entirely (`on_challenger = true` bypasses the pin decision).
The challenger ladder has its own rung names; writing a pin keyed to the incumbent ladder
is incorrect, and reading a pin written for the incumbent would start the challenger at a stale rung.
The conservative choice is for challengers to follow the Cold rule on every call.

**`UpgradeEffort`** (prefer a same-model higher-effort rung before switching models when
`effort_keeps_cache = true`) is **reserved** for a future pass once provider effort semantics are
stable. The rule enum already defines `UpgradeEffort`; it is never emitted by the current code.

**After an escalation, no downgrade.** Once a cheaper rung has failed its gate in a session, the
session is not sent back down for the saving: it would fail again and pay the cache penalty in
both directions. The block lasts until the pin resets (idle past the table TTL, or a ladder change).

**Auxiliary requests** (`request_class = auxiliary`: titles, classifiers) carry the session id
but neither read nor move the pin.

**No provider cache, no protection.** When the provider reports no cached tokens for the pinned
model, the penalty is zero and any positive saving authorises a downgrade at the next turn
boundary. That equals the route's behaviour without pinning.

### Receipt field

```json
"session_pin": {
  "rule": "stay",
  "pinned_before": "anthropic/claude-haiku-4-5",
  "pinned_after":  "anthropic/claude-haiku-4-5",
  "switch": {
    "cached_tokens": 40000,
    "new_tokens_per_call": 1000,
    "output_tokens_per_call": 500,
    "from_input_per_mtok": 3.0,
    "to_input_per_mtok": 1.0,
    "penalty_usd": 0.046,
    "per_call_saving_usd": 0.0155,
    "break_even_calls": { "after": 2.97 },
    "safety_margin": 0.5,
    "expected_remaining_calls": 4.0,
    "expected_remaining_calls_basis": "config_override",
    "decided_switch": false
  }
}
```

Rule values are `cold`, `pinned_tool_loop`, `stay`, `downgrade`, `upgrade_gate_fail` and `upgrade_effort`
(never emitted). `upgrade_gate_fail` is recorded when a rung below the served one failed its gate; it
re-pins to what served and blocks later downgrades. A failover past a provider error, a rate limit
or a context-window skip is not a quality signal: the pin stays where it was.

After the model responds, `penalty_billed_usd` and `penalty_delta_usd` are filled
in if a switch was authorised (reconciliation: estimated vs actually billed tokens).

### State

`PinEntry` per `(session, agent_id)` in the in-memory `SessionMeter`:

```
pinned_rung         — current pinned ladder index
ladder_fp           — fingerprint of the ladder at pin time (config-reload detection)
sum_new_tokens      — running total of new (non-cached) input tokens
sum_output_tokens   — running total of output tokens
call_count          — total calls this session
calls_this_turn     — calls within the current turn (reset at turn boundary)
sum_calls_per_turn  — sum of completed per-turn call counts
completed_turns     — number of completed turns seen
```

The ladder fingerprint is computed with `DefaultHasher` from the rung names joined
by `\x00`. A config reload that changes the ladder shape resets the pin to bandit
start-rung (Rule Cold).

### Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `firstpass_switch_penalty_estimated_usd_total` | gauge (increment) | Estimated penalty on each authorised switch |
| `firstpass_switch_penalty_billed_usd_total`    | gauge (increment) | Reconciled billed penalty on each authorised switch |

### CLI

`firstpass spend --switches` appends a `SwitchSummary` section:

```json
"switches": {
  "switch_count": 12,
  "estimated_penalty_usd": 0.0183,
  "billed_penalty_usd": 0.0196,
  "reconciled_count": 12,
  "avg_delta_usd": 0.0011
}
```

### Pricing note

All savings and penalty estimates use the **list prices** in `PriceTable` (or any per-model
`[[price]]` override). This arithmetic has **not been measured on live traffic** and should be
treated as an approximation. It is re-derivable from the receipt fields alone, so any auditor can
verify the numbers, but it cannot account for private discounts, tier pricing, or provider-side
rounding. The safety margin (`safety_margin`) exists precisely to absorb estimation error.

## Alternatives considered

**Always stay on initial model.** No arithmetic, no switch ever. Simple but forfeits
quality-driven upgrades after gate failures — the main value of the ladder.

**Global session affinity (`session_promotion`).** Already exists. It is model-agnostic:
it pins to a provider, not a rung, and has no break-even arithmetic. Session pinning
is strictly more precise; the two mechanisms are mutually exclusive on the same route.

**Speculation.** Parallel arms cannot share a session pin; the two are incompatible.
Speculation is for latency, session pinning is for cost. Config validation rejects both on the same route.

## Consequences

- Every enforce trace for a `policy = "pin"` route gains a `session_pin` field.
  The field is `null`/absent for all other routes — backward compatible.
- `session_promotion` and `policy = "pin"` are mutually exclusive on a route.
- `speculation > 0` and `policy = "pin"` are mutually exclusive on a route.
- The break-even arithmetic is re-derivable from the receipt fields alone — no
  hidden state is needed to audit a switch decision.
- In-memory pin state is lost on proxy restart. The first call after restart follows
  the Cold rule and re-pins from bandit start-rung. This is intentional: a cold start
  is cheap relative to the alternative (persisting and potentially replaying stale
  cache-warmth assumptions).

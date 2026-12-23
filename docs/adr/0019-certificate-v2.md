# ADR 0019 — Certificate v2: split-sample certification, session-clustered analysis, explicit guarantee statements, and audit-slice design

Status: **accepted — implemented: A (several pre-registered challengers, Holm), B, C, D (session-level audit slice that marks receipts), E, and the bench scenario F. Not implemented: a selection fold for tuning margin or alpha on experiment data, and serving audited sessions from a different arm.**
Date: 2026-12-22

Related: [ADR 0014](0014-certified-model-selection.md), [ADR 0011](0011-anytime-valid-risk-control.md),
`crates/firstpass-core/src/select.rs`, `crates/firstpass-proxy/src/experiment.rs`.

## Context

ADR 0014 ships a sequential non-inferiority test with anytime-valid guarantees that is correct for
what it claims. Four gaps, identified from recent literature and from reading the code, are addressed
here:

**Gap 1 — Selection and certification on the same data overfits.**
Selecting the cheapest policy that passes a test on the same data used to certify it is a form of
multiple testing without correction. In one study ~32% of such deployments broke their contract on
held-out data; a margin rule on disjoint folds cut that sharply. For the current ADR 0014 flow —
exactly one pre-registered challenger, no tuning — the split is *unnecessary*: there is no selection
and nothing to overfit. The gap becomes real the moment multiple challengers are compared or any
parameter is tuned on experiment data.

**Gap 2 — Paired mode treats requests as i.i.d. within a session.**
In live mode, ADR 0014 already uses sessions as the unit: only the first outcome per session enters
the e-process. In paired mode, every request's pair is fed independently. If a session contains
multiple requests and their quality is correlated (e.g. a first question that bootstraps later ones
in an agent), the paired e-process sees more "evidence" than is warranted and its type-I error
inflates above the nominal α. This is an existing defect in the code that is fixed here.

**Gap 3 — The certificate does not state what it certifies.**
A `firstpass experiment` report currently shows e-values and a status but not what the outcomes *are*
(gate verdicts? deferred human labels?), nor whether the two agree when both are present. An operator
reading "certified" needs to know whether that means "passes the gate on the same traffic" or
"produces better task outcomes on independent labels", because the two are very different claims.

**Gap 4 — The deterministic ladder has propensity 0 or 1.**
Counterfactual estimates of an alternative policy (IPS/SNIPS) need a randomized slice with logged
propensities; on the deterministic serving path all propensities are 0 or 1, so off-policy estimates
are undefined. The existing `[escalation.exploration]` epsilon-greedy mechanism already logs
propensities but is per-request; a session-level audit slice is the correct unit.

## Decision

Six parts, A–F. Each section states what is built and what is not.

---

## A. Several challengers: Holm's step-down over e-values (implemented)

### Configuration

Repeat the challenger table. Every challenger must use paired mode and the same `alpha`; ladders must
differ. Margins, sample rates and daily caps are per challenger.

```toml
[[route]]
mode   = "enforce"
ladder = ["anthropic/claude-sonnet-5"]
gates  = ["json-valid"]

[[route.challenger]]
ladder          = ["anthropic/claude-haiku-4-5"]
mode            = "paired"
max_usd_per_day = 5.0

[[route.challenger]]
ladder          = ["openai/gpt-4.1-mini"]
mode            = "paired"
max_usd_per_day = 5.0
```

### Rule

Each challenger `j` has its own certify e-process against `H_j` ("worse than the incumbent by at
least the margin"), its own set of sessions already counted and its own spend cap. Let `M_j` be the
running maximum of its e-process, starting at 1. Sort the `K` maxima in descending order. The `i`-th
largest is certified if it is at least `(K − i + 1)/α` and every larger one passed too.
`K` is the number of challengers in the config, including those with no evidence yet.

Halting stays per challenger at `1/α`, uncorrected: with `K` challengers the chance of some wrong
halt can reach `K·α`. A wrong halt loses an opportunity, never quality. A halted challenger is never
reported certified, even if it once cleared its threshold.

### Why it is valid under optional stopping

1. **One true null.** If `H_j` is true its e-process is a nonnegative supermartingale started at 1,
   so by Ville's inequality `P(M_j ≥ x) ≤ 1/x`, where `M_j` is the maximum over the whole run, not
   at a chosen time. Equivalently `1/M_j` is a valid p-value.
2. **All true nulls at once.** Let `m` of the `K` nulls be true. By a union bound,
   `P(some true null has M_j ≥ m/α) ≤ m · α/m = α`. No independence is needed, which matters
   because challengers share the incumbent's outcomes.
3. **The step-down adds nothing.** Suppose no true null reached `m/α`, and take the true null ranked
   highest. At most `K − m` false nulls precede it, so its rank is `i ≤ K − m + 1` and its threshold
   `(K − i + 1)/α ≥ m/α`. It fails, and the walk stops there, so no true null is certified.
4. **Reading it repeatedly is free.** Running maxima never decrease, and raising any input never
   removes a certification, so everything certified at any time is still certified by the maxima at
   the end of the run. Step 3 applied to those bounds the chance of *ever* certifying a true null.
   Withholding certification from halted challengers can remove certifications, never add one.

This is Holm (1979) on the p-values `1/M_j`. What is not claimed: that averaging or merging e-values
would be valid on running maxima (it would not), or that the bound covers several routes, tenants or
successive experiments together. It is per route, per tenant, per experiment.

The argument needs `K` fixed in advance. Dropping a losing challenger after looking would lower the
thresholds for the rest, so each fingerprint covers every member's ladder and margin: any change to
the family starts all of its experiments over. The decision is a function of each challenger's own
pairs, so replicas and replays agree however the challengers' pairs interleave.

### No split is needed for this

Any or all of the certified challengers can be adopted, including the cheapest, because the bound is
simultaneous. A selection fold is needed to tune margin or alpha, or to choose which challengers
to test, on the same data. That is **not implemented**; do not do it by editing the config against the
experiment's own results.

### Simulation

`firstpass-bench --certificate-v2` and the tests `family_wise_error_*` in
`crates/firstpass-bench/src/certificate_v2.rs`: seeded, 1,000 families, up to 3,000 pairs each,
`α = 0.05`, limit `α + 3σ = 0.0707`. A null challenger is exactly the margin worse.

| Family | Holm `(K−i+1)/α` | Looser `K/(α·i)` |
|---|---|---|
| K = 5, all null | 0.032 | 0.032 |
| K = 10, 5 null and 5 as good as the incumbent | 0.043 | **0.122** (fails) |

An earlier draft of this ADR shipped the looser thresholds and was removed. Its successor was to be
checked with every challenger null. **That check cannot catch the error:** both rules need `K/α`
from the largest e-value and stop if it falls short, so with all nulls they reject on exactly the same
data. The leak appears when some challengers are genuinely good, are certified, and pull the bar
down for the rest. The second row is therefore the test that guards the rule.

### On the receipt and in the report

Receipts of such a route carry `experiment.family = {k, alpha, fingerprints}`. The report and
`firstpass experiment` state `K`, the challenger's rank, its running maximum and the threshold it
needs, which is enough to recompute the decision.

---

## B. Session-clustered paired analysis

### The defect

In paired mode, every request of a session contributes an independent pair to the e-process. If two
requests in the same session are positively correlated (a reasonable assumption for most agent
workloads), the effective sample size is smaller than the pair count, and the e-process's type-I
error is above α.

**Demonstration (see `select.rs` test `session_clustered_holds_nominal_request_level_does_not`):**
Under a seeded simulation with 2 requests per session and within-session correlation ρ = 0.5, at the
null boundary (gap = 0), the request-level analysis certifies in ~10% of replays at α = 0.05 (above
nominal). The session-clustered analysis (average the two pairs to one session-level observation)
certifies in ≤ 5% of replays.

### The fix

`LogRecord::Pair` gains a `session_hash: u64` field (`#[serde(default = 0)]`, never `0` for real
sessions, since `sha2` of any string is non-zero with overwhelming probability). `apply_pair_locally`
and `apply_log_record` for Pair records now check a per-entry `paired_sessions: HashSet<u64>`:

- If `session_hash == 0`: old behavior (no session dedup). This keeps backward compatibility with
  pre-v2 log records that do not carry a `session_hash`.
- If `session_hash != 0` and already in `paired_sessions`: drop the pair from the e-process
  (evidence for this session already counted). Cost and health are still tallied, since spend and
  errors from subsequent requests are real.
- If `session_hash != 0` and not in `paired_sessions`: count normally, insert into set.

**What is NOT averaged:** the first pair per session is used directly (not the mean of all pairs
in the session). This is equivalent to what live mode does, is simpler to implement, and is
conservative relative to averaging (less power, same validity). An operator who wants to aggregate
all pairs per session before certifying can do so via the `firstpass evals` path (feature for a
future PR).

### Backward compatibility

Old `LogRecord::Pair` records (without `session_hash`) have the field deserialized as `0`, which
activates the old behavior. Pairs written by this version carry a non-zero `session_hash` and
benefit from the fix going forward. No existing evidence is retroactively dropped.

---

## C. Explicit guarantee statements

### `OutcomeSource` and `GuaranteeDescriptor`

Two new types in `select.rs`:

```rust
/// What kind of outcomes fed the e-process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutcomeSource {
    /// Gate verdict on the served response (paired shadow mode).
    GateVerdict,
    /// Deferred feedback from /v1/feedback (live mode with operator-posted outcomes).
    DeferredFeedback,
    /// Independent labels from an audit slice (reserved: no experiment uses it yet).
    AuditLabel,
    /// Both gate verdicts and deferred feedback are present.
    Mixed,
}

/// Plain-English summary of what the certificate covers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuaranteeDescriptor {
    /// One-line human-readable summary.
    pub statement: String,
    /// Exchangeable unit used for the test.
    pub exchangeable_unit: String,
    /// Whether the bound holds anytime (Ville's inequality) or only at a fixed sample.
    pub anytime_valid: bool,
    pub margin: f64,
    pub alpha: f64,
    pub outcome_source: OutcomeSource,
}
```

These are added to `select::Report` as `#[serde(default, skip_serializing_if = "Option::is_none")]`
optional fields: `outcome_source: Option<OutcomeSource>` and `guarantee: Option<GuaranteeDescriptor>`.
Absent means the monitor was built from code that pre-dates this ADR. All existing serialized reports
remain byte-identical; nothing on the hash chain is affected.

### One-line statement

`ExperimentMonitor::reports()` populates both fields on every `Snapshot`. Example output for paired
mode:

```
"non-inferior within 5.0pp on gate verdicts (not independently labelled), first pair per session as unit, anytime-valid at α=0.05"
```

For live mode with deferred feedback:

```
"non-inferior within 5.0pp on deferred operator feedback, session as unit, anytime-valid at α=0.05"
```

The `firstpass experiment` CLI prints this line next to the status.

### Independent labels vs gate verdicts

When a route runs in paired mode AND the same sessions also receive deferred `/v1/feedback`
outcomes (independent labels), the monitor runs two tests: the gate-based test (paired mode) and the
label-based test (live mode). If the two disagree — gate says `Certified`, labels say `Halted` or
`Undecided` — the conservative recommendation (not `Adopt`) is used. The report prints both results
and flags the disagreement.

This is correct because: the gate certifies "passes gate non-inferiorly", while the labels certify
"achieves task outcomes non-inferiorly". A gate that passes but tasks that fail means the gate is
a poor proxy for the workload; the product must not silently adopt a model in that case.

**Currently:** the existing code runs either live mode OR paired mode per route — not both — so the
disagreement case does not arise. The comparison logic is implemented and tested on a synthetic
`Snapshot` pair; wiring both tests simultaneously on one route is left for a future PR when the
config model supports it.

---

## D. Randomized session-level audit slice (implemented)

### Motivation

The gate's false-accept rate in E is measured on whichever answers happened to get an outcome. To
speak for all gated traffic, the labelled answers must be a random sample. The session is the unit
drawn, because answers within one are correlated.

### Behaviour

```toml
[escalation.audit]
rate = 0.01        # share of sessions drawn; absent = off
```

- A session is drawn when `sha256(salt, "audit", session_id)` falls below the rate, the salted-hash
  bucketing that rollout and challenger arms use, under its own domain tag so the draws are
  independent. Nothing else about the request is read. A request with no session is its own session.
- Every enforce-route receipt of a drawn session carries `audit = {propensity, bucket}`. The
  propensity is the one applied, to a resolution of 0.0001; a positive rate below that is rejected.
  Receipts of other sessions are byte-identical to before.
- **Drawn sessions are served exactly like the rest.** Nothing in the serving path reads the mark.
- The operator labels them: `GET /v1/receipts` shows `audit`, and outcomes go to `/v1/feedback` as
  usual. `firstpass evals` then reports, next to the existing figure, how many drawn sessions'
  earliest labelled, gate-passed answer failed downstream, with the exact Clopper-Pearson interval and
  the label "random-sample estimate".

**What the interval assumes.** Every drawn session with a gate-passed answer gets a label. The
report prints how many did not, because labelling just the convenient ones brings the bias back. If
the rate changed over the period, the report says so: the pooled figure then weighs each period by
its rate. Verified-cache replays had no fresh gate run and are not counted.

### Changes from the original design

- **No `arm`.** The design served drawn sessions from the top model, or from a random rung. That
  answers a different question (would the strong model have done better?) and would make the
  false-accept figure describe the top model's answers instead of the traffic. It also changes what
  a session is served. Not built; `[escalation.exploration]` remains the source of propensities for
  IPS/SNIPS.
- **`bucket` instead of `seed`.** The seed is the deployment's secret salt. The bucket lets an
  auditor who holds the salt re-derive the draw.
- The non-audit propensity `1 − rate` is not written on other receipts, which stay unchanged.

---

## E. Delivered-error estimate independent of the gate (implemented)

A certificate built on gate verdicts certifies the gate's opinion. If the gate passes bad answers,
the certificate misleads. The number an operator needs is how often a *served, gate-passed* answer
turned out wrong by a measure the gate did not produce.

**Implemented:** `firstpass evals` counts served, gate-passed answers that later received a
downstream Pass/Fail (`/v1/feedback` or a deferred gate) and prints how many failed, with an exact
95% Clopper-Pearson interval (`firstpass_core::clopper_pearson_95`). With no outcomes it prints
"unmeasured", never zero.

**Limit, printed with the number:** the answers that receive an outcome are whichever ones the
operator's systems reported, not a random sample. The interval is valid for that labelled set and
says nothing certain about the rest. A rate for all traffic comes from the audit slice in D, which
gives every session a known chance of being drawn; `firstpass evals` prints it on its own line.

Until this change `firstpass evals` and the `get_evals` MCP tool read the sealed trace bodies, which
never contain posted outcomes, so both numbers always printed "unmeasured". They now merge the
outcomes from the feedback table, without touching the sealed records.

---

## F. Bench scenario: `certificate_v2`

The bench includes a `certificate_v2` scenario (invoked with `--certificate-v2`) that demonstrates:

1. **Same-data selection is overfit:** 20 candidate challengers, all truly identical to the
   incumbent (gap = 0), evaluated on the SAME 1000 sessions used to select "the best". The best
   among 20 by chance looks non-inferior more often than α. Measured false-adopt rate from 500
   replays with a fixed seed.

2. **Split-sample selection is at or below nominal:** the same 20 candidates, but selection fold
   (500 sessions) and certification fold (500 sessions) are disjoint. The best from the selection
   fold is then tested on the certification fold. False-adopt rate measured over the same 500 replays.

3. **Report:** both rates are printed with the seed and the binomial 95% CI, so the reader can
   verify the claim.

The bench explicitly labels the numbers as a simulation with planted parameters, not a real-traffic
result. The claim is about the method, not about a specific workload.

---

4. **Several challengers:** the family-wise simulation described in section A.

---

## Precise guarantee statement for the adopt decision

> **What is certified:** Under the ADR 0014 paired or live experiment design with a single
> pre-registered challenger and no post-hoc tuning, `status = Certified` means: the sequential
> non-inferiority e-process for the null H₀ "the challenger's mean outcome is worse than the
> incumbent's by more than `margin`" has crossed `1/alpha` on the certification data. By Ville's
> inequality, the probability that this crossing ever occurred under H₀ is at most `alpha`,
> regardless of when the report is read. The unit is the **session** (live mode) or the
> **first-pair-per-session** (paired mode, post this ADR). The outcomes are gate verdicts (paired
> mode) or operator-posted deferred feedback (live mode), as stated in `outcome_source`.
>
> With `K` challengers registered on the route, `status = Certified` means the challenger passed the
> Holm step-down of section A, and the probability that **any** truly worse challenger of that route
> is ever certified is at most `alpha`. `family` in the report carries `K`, the rank and the
> threshold.

> **What is NOT certified:** task outcome quality on traffic not seen during the experiment; workload
> shifts after certification; cost (reported, not tested); the gate's false-accept rate; quality on
> independent labels when only gate verdicts were observed.

---

## Consequences

- `LogRecord::Pair` gains `session_hash: u64` with `#[serde(default)]`. Records written by older
  replicas deserialize with `session_hash = 0`, activating the backward-compatible no-dedup path.
  Records written by this version carry a non-zero hash and benefit from session-level dedup.
- `select::Report` gains two optional serde fields (`outcome_source`, `guarantee`). Absent on
  reports reconstructed from pre-v2 data. The hash chain is unaffected (Report is not on-chain).
- `firstpass experiment` output gains a one-line guarantee statement below each experiment's status.
- `[[route.challenger]]` accepts several tables. A single `[route.challenger]` parses, fingerprints
  and decides as before, and its receipts are byte-identical.
- `ExperimentRecord` gains `family`, `Trace` gains `audit`, and `Report` gains `family`: optional,
  omitted when absent. Receipts without them re-derive the same hash.
- `experiment_pairs` gains `session_hash`. Before it, a restart or the `firstpass experiment` CLI
  rebuilt paired evidence without the one-pair-per-session rule of section B, so the replayed
  e-values could exceed the live ones. Rows written earlier have no session and still count singly.
- The bench scenario in F shows why tuning on the certification data needs a split.
- Known limit, unchanged by this ADR: when requests of one session overlap, the pair that counts is
  the one whose challenger run finishes earliest. If run time is related to the outcome (timeouts are
  slow), that choice is not independent of it. Sessions whose requests do not overlap are unaffected.

## Open questions requiring a paid live run

1. **Does session-level dedup matter in practice?** The planted simulation shows it matters in
   theory; a real workload may have little within-session correlation, making the difference
   negligible. Measure on a real paired experiment with multi-request sessions.
2. **What is the gate's false-accept rate on a real workload?** `firstpass evals` reports it once
   outcomes are posted. It is the most important open question for the product's honesty claim.
3. **Is 50% the right split?** Relevant if tuning on experiment data is ever built. A larger
   certification fold gives more power; a larger selection fold reduces selection noise. The replay in
   `scripts/sim-certified-selection.py` can be re-run to find the optimal split for a real workload.

# ADR 0019 — Certificate v2: split-sample certification, session-clustered analysis, explicit guarantee statements, and audit-slice design

Status: **accepted — implemented: B, C, the bench scenario F, and the feedback-based part of E. A is a rule with no code yet; D is designed only.**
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

This ADR is implemented in four parts (A–C, F) and two written designs (D, E). The
split is explicit: all four implemented parts are in this branch; D and E are
specified precisely below and left unimplemented pending operator spending approval.

---

## A. Split-sample certification (rule only, no code)

### When the split applies

For exactly one pre-registered challenger and no tuning of margin/alpha, **no split is needed and
behaviour is unchanged.** That is the only case the config supports today (one challenger per route).

Testing several challengers on one route, or tuning margin/alpha on experiment data, needs a
selection fold and a disjoint certification fold (split by session), plus a family-wise correction
across challengers. **Neither is implemented.** A first draft shipped a fold function and an
"e-Holm" routine with no caller; review found the routine's thresholds (`K/(α·i)` for the i-th
largest e-value) are looser than Holm's (`(K−i+1)/α`, stopping at the first failure) and do not
control family-wise error, so both were removed. When multi-challenger config is built, it must
use the Holm thresholds and ship with a null-hypothesis simulation that fails for the looser rule.
The bench scenario in F shows why the split is required.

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
    /// Independent labels from an audit slice (not yet implemented — see ADR 0019 §E).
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

## D. Audit/exploration slice with logged propensity (designed, code not started)

### Motivation

The existing `[escalation.exploration]` epsilon-greedy mechanism already logs propensities per
**request**. For IPS/SNIPS estimates of an alternative policy, this is valid when requests are
exchangeable. For session-level comparisons, using per-request propensities conflates within-session
correlations with between-session variation.

### Design

Add `[escalation.audit]` config section:

```toml
[escalation.audit]
rate = 0.01        # fraction of SESSIONS routed to the audit arm (default: 0.0, off)
arm = "top"        # which arm to route to: "top" (strongest model), "uniform" (random rung)
                   # "top" recovers the counterfactual "would the strong model have done better?"
                   # on a gate PASS — the cascade never observes this.
```

Behavior:
- Per **session** (not per request), with probability `rate`, all requests in that session are served
  from `arm`. This respects session coherence and prompt caches.
- The receipt carries `audit: { arm, propensity: rate, seed, policy_version }` on every request of
  an audit session.
- The non-audit arm's propensity is recorded as `1 − rate`.
- `ope.rs` IPS/SNIPS already reads `policy.propensity` from receipts. The deliverable here is to
  make the existing epsilon-exploration into a session-level mechanism and add the `arm = "top"`
  option, which ε-greedy does not currently support.

**Reuse:** `bandit.rs` already supports session-level arm assignment by salted hash. The audit slice
uses the same mechanism as the rollout and challenger arm assignment, with a different domain tag
(`audit`) to prevent cross-contamination of bucket assignments.

**Tests required (not yet written):**
1. Seeded simulation: IPS/SNIPS using logged propensities recovers the true value of an alternative
   policy within its CI (seed deterministic).
2. Mutation: with propensities mis-logged (all set to 1.0 instead of `rate`), the IPS estimate
   is biased and the CI excludes the true value.

**Why not started:** requires a config change (`[escalation.audit]`), a proxy serving-path change
(session-level arm assignment for audit), and proxy.rs serving-path changes. That is a wider change
to the hot path than is appropriate in the same PR as the statistical fixes. The design is precise
enough to implement in a follow-on PR without further design work.

---

## E. Delivered-error estimate independent of the gate (feedback-based part implemented)

A certificate built on gate verdicts certifies the gate's opinion. If the gate passes bad answers,
the certificate misleads. The number an operator needs is how often a *served, gate-passed* answer
turned out wrong by a measure the gate did not produce.

**Implemented:** `firstpass evals` counts served, gate-passed answers that later received a
downstream Pass/Fail (`/v1/feedback` or a deferred gate) and prints how many failed, with an exact
95% Clopper-Pearson interval (`firstpass_core::clopper_pearson_95`). With no outcomes it prints
"unmeasured", never zero.

**Limit, printed with the number:** the answers that receive an outcome are whichever ones the
operator's systems reported, not a random sample. The interval is valid for that labelled set and
says nothing certain about the rest. A rate for all traffic needs the randomized audit slice in D,
which gives every session a known chance of being labelled. Not built.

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

## Precise guarantee statement for the adopt decision (single-challenger case)

> **What is certified:** Under the ADR 0014 paired or live experiment design with a single
> pre-registered challenger and no post-hoc tuning, `status = Certified` means: the sequential
> non-inferiority e-process for the null H₀ "the challenger's mean outcome is worse than the
> incumbent's by more than `margin`" has crossed `1/alpha` on the certification data. By Ville's
> inequality, the probability that this crossing ever occurred under H₀ is at most `alpha`,
> regardless of when the report is read. The unit is the **session** (live mode) or the
> **first-pair-per-session** (paired mode, post this ADR). The outcomes are gate verdicts (paired
> mode) or operator-posted deferred feedback (live mode), as stated in `outcome_source`.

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
- The `certificate_v2` bench scenario shows why A's split is required before multi-challenger config ships.

## Open questions requiring a paid live run

1. **Does session-level dedup matter in practice?** The planted simulation shows it matters in
   theory; a real workload may have little within-session correlation, making the difference
   negligible. Measure on a real paired experiment with multi-request sessions.
2. **What is the gate's false-accept rate on a real workload?** `firstpass evals` reports it once
   outcomes are posted. It is the most important open question for the product's honesty claim.
3. **Is 50% the right split?** For the multi-challenger case a larger certification fold gives more
   power per challenger; a larger selection fold reduces selection noise. The replay in
   `scripts/sim-certified-selection.py` can be re-run to find the optimal split for a real workload.

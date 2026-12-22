# ADR 0019 — Certificate v2: split-sample certification, session-clustered analysis, explicit guarantee statements, and audit-slice design

Status: **accepted — implemented (A, B, C, F); D and E designed, code not started**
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

## A. Split-sample certification with margin and "do not deploy"

### When the split applies

For exactly one pre-registered challenger and no tuning of margin/alpha: **the split is unnecessary
and existing behavior is kept byte-compatible.** `recommend` returns the same values as before.

The split is activated when: (a) multiple challengers are under test on the same route, or (b) any
experiment parameter (margin, alpha, ladder order) was tuned on experiment data. Since the current
config model supports at most one challenger per route, case (a) cannot arise yet. The
`split_fold` function and `e_holm_reject` are implemented as pure utilities for auditing and to
make future multi-challenger config safe.

### The `split_fold` function

```rust
/// Deterministically assign a session to a fold.
pub fn split_fold(session_id: &str, seed: u64) -> Fold
```

Uses SHA-256 of `(session_id || seed)` and maps the first 8 bytes to `Fold::Selection` (even) or
`Fold::Certification` (odd). The `seed` is a config-time constant recorded in the report so an
auditor can reproduce the split. The split is 50/50 by construction (SHA-256 output is uniform).

An auditor holding only the receipts can replay `split_fold` on every session_id to verify which
sessions entered each fold, and check that no "certified" conclusion was drawn from selection-fold
data.

### The e-Holm correction for multiple simultaneous challengers

```rust
/// For K simultaneous challengers with e-values e₁ ≥ e₂ ≥ … ≥ e_K, apply
/// the e-value Holm correction at family-wise error ≤ α:
/// reject Hᵢ if eᵢ ≥ K / (α · i) for each i (after sorting descending).
pub fn e_holm_reject(e_values: &[f64], alpha: f64) -> Vec<bool>
```

This is Holm (1979) adapted for e-values (Vovk & Wang 2021): the i-th-largest e-value must exceed
`K / (α · i)` to reject the i-th null. Under independence of the e-processes, this controls the
family-wise error at α regardless of how many challengers are tested. Under arbitrary dependence,
the bound degrades to Bonferroni (`K/α` for every challenger). The more conservative Bonferroni
bound is used for a single challenger to stay consistent with the existing crossing-level formula
in `select.rs`.

For the current single-challenger case: `e_holm_reject(&[e_certify], alpha)` is equivalent to the
existing threshold `e_certify >= 1/alpha`.

### The "do not deploy" outcome

The `Recommendation` enum gains `DoNotDeploy` as the unified outcome for "certified inferior OR
certified no better than margin on the certification fold". The existing `ChallengerStopped` variant
remains for backward compatibility (the serde wire format `"challenger_stopped"` is unchanged).
For the current single-challenger path, `ChallengerStopped` continues to be the returned value;
`DoNotDeploy` is reserved for the multi-challenger selection path.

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
"non-inferior within 5.0pp on gate verdicts (not independently labelled), session as unit, anytime-valid at α=0.05"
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

## E. Delivered-error estimate independent of the gate (designed, code not started)

### Motivation

A certificate built on gate verdicts certifies the gate's opinion. If the gate has a high
false-accept rate (passes bad responses), the certificate is misleading. The delivered failure rate
— the fraction of *served* responses that are actually incorrect, as judged independently — is
the quantity an operator cares about. This requires an independent label for some served responses.

### Design

A pure estimator in `select.rs` (or a new `ope_delivered.rs`):

```rust
/// Given receipts with gate verdicts and a labelled subset with known propensities,
/// estimate the delivered failure rate and the gate's false-accept rate.
pub struct DeliveredErrorEstimate {
    /// Point estimate of delivered failure rate (IPW proportion on audit slice).
    pub delivered_failure_rate: f64,
    /// Clopper-Pearson 95% CI.
    pub ci_lo: f64,
    pub ci_hi: f64,
    /// How many independently-labelled examples were used.
    pub n_labelled: usize,
    /// Whether there are enough labels to report a number (minimum: 30).
    pub reportable: bool,
    /// Gate-based failure rate for comparison.
    pub gate_failure_rate: f64,
    /// Gate false-accept rate: fraction of gate-passing served responses with label = fail.
    pub gate_false_accept_rate: Option<f64>,
}

pub fn estimate_delivered_error(
    gate_verdicts: &[(f64, bool)],    // (gate_score, served) for all receipts
    labelled: &[(bool, f64, bool)],   // (gate_pass, propensity, label) for audited subset
) -> DeliveredErrorEstimate
```

The estimator is an inverse-propensity weighted proportion (Horvitz-Thompson) on the audited subset,
with a conservative Clopper-Pearson CI on the effective sample. When `labelled` is empty or
`n_labelled < 30`, `reportable` is `false` and the returned point estimate is `NaN` (not zero).

**Display rule:** `firstpass evals` prints "no independent labels yet" rather than a number when
`!reportable`, and surfaces the gate false-accept rate alongside the delivered error when both are
available. If gate says "2% failure" and labels say "12% failure", the gap is printed prominently.

**Seeded simulation test required (not yet written):**
Plant gate false-accepts: gate-pass-based error stays flat while the delivered-error estimate rises
and its CI excludes the gate-based number. The simulation uses a known propensity (from the audit
slice design in D) and a planted false-accept rate.

**Why not started:** requires the audit slice from D (propensities are needed for a valid IPW
estimate), and an end-to-end test requires both a live experiment and a labelled audit slice, which
is a paid-operator decision. The estimator itself is a ~100-line pure function; the blocker is the
test harness.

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
- `Recommendation` gains `DoNotDeploy`. The existing `ChallengerStopped` wire name is unchanged.
- `firstpass experiment` output gains a one-line guarantee statement below each experiment's status.
- The `certificate_v2` bench scenario provides the runnable evidence for claim A.

## Open questions requiring a paid live run

1. **Does session-level dedup matter in practice?** The planted simulation shows it matters in
   theory; a real workload may have little within-session correlation, making the difference
   negligible. Measure on a real paired experiment with multi-request sessions.
2. **What is the gate's false-accept rate on a real workload?** The delivered-error estimate (D/E)
   requires this measurement. It is the most important open question for the product's honesty claim.
3. **Is 50% the right split?** For the multi-challenger case a larger certification fold gives more
   power per challenger; a larger selection fold reduces selection noise. The replay in
   `scripts/sim-certified-selection.py` can be re-run to find the optimal split for a real workload.

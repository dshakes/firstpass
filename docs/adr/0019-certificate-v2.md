# ADR 0019 — Certificate v2: split-sample certification, session-clustered analysis, explicit guarantee statements, and audit-slice design

Status: **accepted — implemented (A, B, C, D-config+trace, E-estimator, F)**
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

This ADR is implemented in six parts. Parts A, B, C, and F are fully implemented.
Part D is implemented at the config and trace-schema level (`AuditConfig`,
`AuditSignal`); proxy-side session sampling and off-path model calls are designed
but left for a follow-on PR (the config surface is complete so TOML is forward-
compatible). Part E (`estimate_delivered_error`, `DeliveredErrorEstimate`,
`clopper_pearson_95`) is fully implemented as a pure function in `select.rs`.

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
`K / (α · i)` to reject the i-th null. For e-values — unlike p-values — the Holm procedure
controls the family-wise error rate (FWER) at α under **arbitrary dependence** between the
e-processes (not just independence). The proof uses the sum argument: any rejection ⟹ the sum of
the top-i e-values ≥ K/α; under H₀ the expectation of that sum is ≤ K (by Markov on the sum of
anytime-valid e-processes), so P(any rejection) ≤ α regardless of the correlation structure.
This is a strict advantage over the p-value version, where Holm only controls FWER under
independence and degrades to Bonferroni under dependence.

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

## D. Audit/exploration slice with logged propensity

### Implemented (config and trace schema)

`AuditConfig` is added to `Escalation` and validated by `Config::parse`:

```toml
[escalation.audit]
rate = 0.05            # fraction of SESSIONS evaluated off-path against the top rung
max_usd_per_day = 1.0  # hard cap on audit-slice spend per UTC day (default: 1.0 USD)
```

`AuditSignal` is added to `Trace` as an optional `#[serde(default, skip_serializing_if = "Option::is_none")]` field, so old traces remain byte-identical. It records:
- `top_rung` / `top_rung_model`: which rung was evaluated off-path
- `top_rung_pass`: whether the top rung's gate passed
- `audit_cost_usd`: cost of the off-path call (separate from served cost)
- `propensity`: the sampling rate from config (`rate`), for use in the Horvitz-Thompson estimator (Part E)

### Still pending (proxy-side wiring, follow-on PR)

The serving-path session sampling (session-level random coin, off-path model call, `AuditSignal`
construction) is not yet wired in `proxy.rs`. The design reuses the shadow probe machinery
(`spawn_shadow`/`evaluate_shadow`) with a session-level coin rather than request-level. The
config surface is complete and TOML is forward-compatible; the proxy change is isolated to
`firstpass-proxy` and does not affect any invariant in this crate.

**Tests required for proxy-side wiring:**
1. Seeded simulation: HT estimator using `propensity` recovers the true delivered failure rate.
2. Mutation: mis-logged propensities (all 1.0 vs. `rate`) give a biased estimate whose CI excludes
   the truth.
3. Skip when `vk.is_some()` — same guard as shadow/probe.

---

## E. Delivered-error estimate independent of the gate

### Implemented (pure function in `select.rs`)

```rust
/// Given a labelled subset with known propensities, estimate the delivered failure rate.
/// labelled: (gate_pass: bool, propensity: f64, label_success: bool)
pub fn estimate_delivered_error(labelled: &[(bool, f64, bool)]) -> DeliveredErrorEstimate

pub struct DeliveredErrorEstimate {
    pub delivered_failure_rate: f64,  // HT-weighted proportion; NaN if not reportable
    pub ci_lo: f64, pub ci_hi: f64,  // Clopper-Pearson 95% CI; NaN if not reportable
    pub n_labelled: usize,            // entries with valid propensity (> 0, finite)
    pub reportable: bool,             // true iff n_labelled >= MIN_LABELLED_FOR_REPORTABLE (30)
    pub gate_failure_rate: f64,       // fraction with gate_pass=false
    pub gate_false_accept_rate: Option<f64>, // fraction label=fail among gate-passing
}
```

The estimator is an inverse-propensity weighted proportion (Horvitz-Thompson / SNIPS) on the
labelled subset. Entries with propensity ≤ 0, NaN, or infinite are silently dropped (they represent
invalid records, not real data). When `n_labelled < 30`, `reportable` is `false` and the
returned point estimates are `NaN` (not zero — a zero is a real measurement).

The Clopper-Pearson 95% CI is computed by bisection of the binomial CDF (exact, no normal
approximation). `gate_false_accept_rate` is set to `None` when no gate-passing entries are present.

**Display rule:** `firstpass evals` should print "no independent labels yet" rather than a number
when `!reportable`. If gate says "2% failure" and labels say "12% failure", the gap should be
printed prominently.

**Seeded simulation test (`estimate_delivered_error_planted_false_accepts`):** Plants gate
false-accepts (gate passes 90% of requests; 20% of gate-passing are label-fail). The
delivered-error estimate's CI excludes the gate-based failure rate (10%), revealing the gap.

**What still requires a live run:** End-to-end wiring of `estimate_delivered_error` output into
`firstpass evals` CLI, and the proxy-side audit slice from D to supply the propensities.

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
- `Escalation` gains `audit: Option<AuditConfig>` (additive, `#[serde(default)]`). Old configs
  without `[escalation.audit]` deserialize without change.
- `Trace` gains `audit: Option<AuditSignal>` (additive, `#[serde(default, skip_serializing_if = "Option::is_none")]`). Existing receipts remain byte-identical; hash chain unaffected.
- `select.rs` exports `DeliveredErrorEstimate`, `estimate_delivered_error`, and `MIN_LABELLED_FOR_REPORTABLE` (all pure, no I/O).
- The e-value Holm FWER claim is FWER ≤ α under **arbitrary dependence** (not just independence). This is strictly stronger than the p-value Holm. The docstring correction is in `select.rs`.

## Open questions requiring a paid live run

1. **Does session-level dedup matter in practice?** The planted simulation shows it matters in
   theory; a real workload may have little within-session correlation, making the difference
   negligible. Measure on a real paired experiment with multi-request sessions.
2. **What is the gate's false-accept rate on a real workload?** The delivered-error estimate (E)
   requires labelled observations from the audit slice (D). Once the proxy-side wiring of D is
   deployed, the estimator is ready. This is the most important open question for the product's
   honesty claim.
3. **Is 50% the right split?** For the multi-challenger case a larger certification fold gives more
   power per challenger; a larger selection fold reduces selection noise. The replay in
   `scripts/sim-certified-selection.py` can be re-run to find the optimal split for a real workload.
4. **Wire `estimate_delivered_error` output into `firstpass evals` CLI.** The function is implemented
   and tested; the CLI display layer is not yet updated (requires CLI/UX work, not statistical).
5. **Proxy-side session sampling for audit.** The `AuditConfig` and `AuditSignal` schema are merged;
   the actual off-path model call and session-level random coin in `proxy.rs` are the remaining PR.

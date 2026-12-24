# ADR 0023 — First-pick: measured, and not turned on

- **Status:** Rejected as a default (2026-12-23). The rule stays in `firstpass-bench`; the proxy is unchanged
  except that `firstpass calibrate` now labels thresholds learned from mixed start rungs.
- **Relates:** ADR 0007 (start-rung bandit), 0011 (anytime-valid risk control), 0012 (trajectory
  features), 0013 (decision-model prior), 0014 (certified selection), 0020 (session pinning), 0021
  (stream window).
- **Evidence:** [first-pick-replay.md](../benchmarks/first-pick-replay.md), pre-registered.

## Context

An enforce route starts every request on the cheapest rung. When that rung will obviously fail, the
attempt is wasted. Routers that choose a model from the request avoid that cost, and accept unverified
answers in exchange. The question was whether Firstpass can choose the first rung well enough to do so by
default, with the gates still deciding what is served.

### What already chooses a start rung

| mechanism | what it does | why it is off | evidence |
|---|---|---|---|
| `[escalation.bandit]` (`bandit.rs`, called in `proxy.rs`) | per (task kind, prompt-size band): UCB1 or Thompson pass rates times list prices | ADR 0007: the default waits for a live A/B, which has not run | for: -46.5% on one agent ladder here. Neutral: starts at rung 0 on all three MBPP streams |
| `[escalation.prior]` (`prior.rs`) | asks an external decision model per request, blends the answer into the bandit | needs a third-party call; hosted model never measured | for: -4.6% pooled with a local model. Against: the simulation gate said STOP; blending with learned statistics was worse than the prior alone |
| `[escalation.predictor]` (`firstpass-core/src/predictor.rs`) | logistic P(pass) from the request features, recorded on the receipt | shadow only: never acts | none on real traffic; `firstpass predictor-eval` scores it on a store |
| `[escalation.session_promotion]` (`affinity.rs`) | a session that climbed starts higher, with probes back down | opt-in | none published |
| `[route.session] policy = "pin"` (`session_pinner.rs`) | stays on a model while its prompt cache is worth more than switching | opt-in; needs a session | arithmetic only, not measured on live traffic |
| trajectory hint (`features.rs`, `difficulty_hint`) | recorded, no longer acts | removed after three measurements | against: 3.4% dearer on MBPP |
| `[route.challenger]` (ADR 0014) | proves a cheaper ladder for the route | opt-in experiment | for: choosing one model per workload saved 71% on 500 agent runs |

One defect found on the way and not fixed here: the bandit's key has no route in it (`ContextBucket`), so
two routes with different ladders share counts for "rung 1" although it is a different model on each. Turn
the bandit on only when the enforce routes share a ladder.

## The rule that was tested

- **Class:** route, task kind, request class, tool turn or new turn, prompt-size band. All are already in
  the feature vector; nothing reads the prompt text and no model is called.
- **Estimate:** the mean total cost of a request started at rung `s`, from receipts, gate costs included.
  Until `s` has been tried, the cost of climbing to it, scaled back for climbing requests being dearer.
- **Choice:** the cheapest start, if it beats rung 0 by 5%. A class with under 50 requests starts at rung 0.
- **Exploration:** 5% of requests go back to rung 0 while the pick is higher. If rung-0 evidence fades out,
  the class starts at rung 0 again.
- **State:** in memory, rebuilt from the store at boot. With N replicas each would learn from its own
  receipts, so warm-up takes N times the traffic.
- **Precedence it would have had:** pinned model, max mode, session pin, first-pick, rung 0. Session
  failures are left to promotion, output shape (JSON, schema) to the route's gates.

## Decision

Do not build it into the proxy, and do not change any default. It missed three of the five criteria fixed
in advance: without one agent ladder the saving is not separable from zero, on single requests it is
-0.2% [-1.2, +1.0], and one stream got dearer. Where it does pay, the bandit already pays about as much.

`x-firstpass-*` start reasons, receipt fields, metrics and `explain` output were therefore not added:
there is no new behaviour for them to describe.

## Does choosing the start rung weaken the served-failure bound?

The gate and the threshold are applied to every served answer wherever the climb began. That keeps a
failing answer from being served. It does not by itself keep the *bound* valid, because the bound is
about which requests a rung answers, and the start rung changes that:

| wrong answers among gate passes at the top rung | climbed there | started there |
|---|---|---|
| mbpp-974-haiku-opus | 6/152 = 3.9% | 16/935 = 1.7% |
| mbpp-974-haiku-sonnet-judged | 13/142 = 9.2% | 27/936 = 2.9% |
| mbpp-974-haiku-sonnet-turn1 | 7/116 = 6.0% | 25/929 = 2.7% |

A request that climbed is one the cheap rung failed. The same rung, gate and score mean more wrong answers
there. So:

- **`ltt` and `conformal` thresholds are tied to the start policy they were calibrated under.** Receipts
  from one policy are not exchangeable with requests served under another, not even per rung. The
  dangerous direction is calibrating while most requests start high and then starting low again.
- **Calibrating per rung does not repair it.** The table is per rung. Each (start, served) pair would need
  its own calibration, and a policy that is still learning also moves requests between classes.
- **The e-process does not need exchangeability.** The start is fixed before the answer exists, from past
  data and the request alone. Under "the risk at this threshold is above alpha at every round, given the
  past", each update still has expectation at most 1, whatever chose the start. The false-certification
  limit stands. A change of policy that raises risk is a change of regime, which withdraws the
  certificate as failures arrive, not before (ADR 0011). It still sees only answers with reported outcomes.
- **Adaptive conformal** promises a long-run average and is as affected as by any other shift.

This applies today to every option in the table above, not just to first-pick. So `firstpass calibrate`
(`ltt` and `conformal`) counts the answers that began above rung 0 and prints a warning when there are
any: the threshold holds for that mix, recalibrate after changing it. It warns and does not refuse,
because a fixed mix is a valid use.

## What would change this

1. **Traffic with more than one class.** Every recording is one class with no prompts, so the replay could
   not show the benefit of telling classes apart. `firstpass predictor-eval` on a real store is free and
   says whether the features predict gate passes at all. Near AUC 0.5, no rule on these features can help.
2. **A signal from the prompt itself.** The oracle start saves 12% to 29% on the single-request streams and
   class-level rules get almost none of it. A small local text classifier trained on the route's own
   receipts is the natural next candidate. It needs prompts, which the store deliberately does not keep, so it is a
   privacy decision first. Evidence so far is modest: 6.3% on one ladder, 0% on another, from a model that
   reads the prompt.
3. **For agent traffic, choose per workload, not per request** (ADR 0014). That is where the measured
   saving is.

# Benchmarks

## The scorecard

[`scorecard.md`](scorecard.md) is the current evaluation: every offline scenario, the same metrics,
95% intervals. [`scorecard.json`](scorecard.json) is the same data and the baseline CI compares
against. The [Evaluation guide](../guide/evaluation.html) explains how to read it.

```sh
cargo build --release -p firstpass-bench
target/release/firstpass-bench --suite                                            # Markdown
target/release/firstpass-bench --suite --json                                     # JSON
target/release/firstpass-bench --suite --check docs/benchmarks/scorecard.json     # exit 1 on a regression
```

Same commit, same bytes. No key, no network. To check a row with the older tool that first produced it:

| Row | Second command |
|---|---|
| `sim-default` | `firstpass-bench --json` |
| `mbpp-974-haiku-opus` | `firstpass-bench --replay docs/benchmarks/mbpp-974-opus.checkpoint.jsonl` |
| `mbpp-974-haiku-sonnet-judged` | `firstpass-bench --replay docs/benchmarks/mbpp-974-sonnet-k5.checkpoint.jsonl` |
| `mbpp-974-haiku-sonnet-turn1` | None offline. The suite is the only scorer of the first turn. |
| `swebench-60-stratified-turn1` | `python3 scripts/analyze-swe-checkpoint.py docs/benchmarks/swebench-60-stratified.checkpoint.jsonl` |
| `sim-elastic` | `firstpass-bench --elastic` |
| `sim-certificate` | `firstpass-bench --certificate-v2` |

**Provenance.** `simulation` is a seeded model and says nothing about real quality. `replay` is real
model output, recorded once and re-scored offline; its file and hash are listed. `live` means calls made
for that run, and no suite row is live. `held-out` means the threshold was chosen on one half and
measured on the other. The suite restates recorded costs at the billed prices, so the second commands
above print the older, higher costs for the same files (see Corrections).

**Not measured.** The scorecard ends with the list. The large ones are your traffic, quality where no
executable check exists, provider latency, and vendors other than Anthropic.

**After a change you meant to make**, regenerate both files and commit them with it. CI fails if they
are stale, and on a pull request compares with the base branch, so a worse number has to be explained
rather than overwritten.

```sh
target/release/firstpass-bench --suite --json > docs/benchmarks/scorecard.json
target/release/firstpass-bench --suite > docs/benchmarks/scorecard.md
```

## Corrections

Artifacts are never edited. Where a figure in one no longer reproduces, it is listed here.

| Artifact | It says | Now | Why |
|---|---|---|---|
| `mbpp-live-base.txt` | calibrated risk 5.5% at threshold 0.500 | Not valid. By hand from the printed rates: about 63 wrong of 813 at that threshold (7.7%), which the `conformal` method (the default at the time) does not certify at 10% and the exact-binomial `ltt` method (now the default) does. The `conformal` method certifies the strictest threshold: about 33 wrong of 783 (4.2%). | Calibration stopped inside a group of tied scores. Fixed. |
| `mbpp-974-opus.txt` | threshold 0.5, calibration risk 3.79%, held-out 5.21% of 403 | threshold 1.0, 3.30%, 3.05% of 394 | Same defect. |
| `mbpp-974-opus.txt`, `mbpp-974-sonnet-k5.txt` | meta-verifier section, 487 held-out | The current code scores 974. Opus: first-pass 0.9333 at $2.9961, was 0.9343 at $1.4674. Sonnet: 0.9230 at $15.2522, was 0.9240 at $7.7321. | The scoring code changed after the run. |
| `swebench-60-stratified.txt` | $0.80 per resolved task | $0.53 | The $0.80 charges both rungs on every task. Firstpass stops when the first passes: $0.75. Sonnet was also overpriced (next row): $0.53. |
| Every artifact with `claude-sonnet-5` or `claude-opus-4-8` in it | Costs at $3 / $15 and $15 / $75 per million tokens | Billed at $2 / $10 and $5 / $25. That model's own cost is 2/3 (sonnet) or 1/3 (opus) of what is printed. Success, escalation and served-failure figures are not affected. | The built-in prices were too high. The sonnet price was announced for September 2026 and never took effect. |
| `mbpp-policy-974-opus.txt` | first-pass 57% less per success than always-top; $3.0352 and $7.3004 in total, $0.0034 and $0.0079 per success | 20% less; $1.8983 and $2.4335, $0.0021 and $0.0026. The ladder's price gap is 5x, not 15x. | Same prices. By hand from the printed totals. |
| `mbpp-policy-974.txt` | first-pass 12% less per success than always-top; $2.4846 and $2.8633 in total, $0.0027 and $0.0031 per success | **11% more**; $2.0909 and $1.9089, $0.0024 and $0.0021. The price gap is 2x, not 3x. | Same prices. By hand from the printed totals. |
| `mbpp-live-500-v0.13.0.txt` | saving 22.1% against always calling the top model ($0.9538 against $1.2249) | Not a measurement of always-sonnet: $1.2249 is the receipts' estimate. Always-sonnet was not run with that prompt. In the paired run with one assert shown (`mbpp-live-paired-hidden-v0.13.0.txt`) the same estimate was 42% and 45% above the measured always-sonnet spend, and the ladder cost about the same as always-sonnet. | The estimate prices the served call's tokens at the top model's rate. Haiku wrote about 200 output tokens per answer and sonnet about 127. |
| `mbpp-974-opus.txt` | first-pass 58% less per success than always-top; AIQ lift +0.0526, 72% of the headroom | 21% less; +0.0343, 43% | Same prices. Replayed on a repriced copy of the recording. The paper (`paper/`) quotes the old figures. |
| `competitor-headtohead.md` | On the opus ladder, first-pass $0.00330 and always-top $0.00793 per success; 86.3% of the gap to a perfect predictive router closed. On SWE-bench, $1.217 and $1.268 per correct turn. | $0.00208 and $0.0026; 53.3%. $0.840 and $0.845. | Same prices, replayed the same way. |
| `live-certified-selection.md` | haiku cost 0.30 (MBPP) and 0.09 (APPS) of sonnet per request | 0.45 and 0.14. The decisions do not use cost and stand. | Same prices. By hand. |
| `mbpp-974-sonnet-k5.txt`, `certified-selection.md`, `openjev-prior-replay.md`, `prior-blend-replay.md` | Cost comparisons, including the prior's 4.6% saving | Not restated. Treat the cost figures and the verdicts that rest on them as unconfirmed. | Same prices, and judge calls are mixed into each rung's cost or the outcome files were not committed. |
| ADR 0013 simulation table; `firstpass-bench` with no arguments | $0.0469 per success, 65% less than always-top, "Decision: PROCEED" | $0.0240, 47% less, "Decision: STOP": the cheap rung clears the gate on 43.8% of tasks and break-even is now 46.2% (was 30.8%). The prior study's verdict is still STOP. | Same prices. |

## Artifacts

Every number Firstpass publishes must regenerate from a committed command — this directory
holds the raw output of the runs the docs cite, exactly as the harness printed it. If a
number appears in the README or on the site and its artifact isn't here, treat the number
as stale and the artifact as the bug to file.

| Artifact | Claim it backs | Command | Cost |
|---|---|---|---|
| [`mbpp-live-base.txt`](mbpp-live-base.txt) ✅ | MBPP served-failure bound, base (test) gate | `FIRSTPASS_CODING_DATASET=./mbpp.jsonl cargo run --release -p firstpass-bench -- --coding-live` | your key + Docker, ~$5 |
| [`mbpp-policy-974.txt`](mbpp-policy-974.txt) ✅ | Routing policy vs always-cheap / always-top, haiku→sonnet ladder | `FIRSTPASS_CODING_DATASET=./mbpp-974.jsonl cargo run --release -p firstpass-bench -- --coding-policy` | your key + Docker, ~$3 |
| [`mbpp-policy-974-opus.txt`](mbpp-policy-974-opus.txt) ✅ | Same comparison on a 5× ladder, haiku→opus | same, plus `FIRSTPASS_CODING_LADDER="anthropic/claude-haiku-4-5,anthropic/claude-opus-4-8"` | your key + Docker, ~$9 |
| [`elastic-validation.txt`](elastic-validation.txt) ✅ | Elastic-verification Phase 3: cost saved + held-out served-failure bound | `cargo run --release -p firstpass-bench -- --elastic` | free (offline) |
| [`first-pick-replay.md`](first-pick-replay.md) ✅ | Learning the start rung per traffic class: criterion missed, default unchanged | `cargo run --release -p firstpass-bench -- --first-pick <dir>` | free (offline; the agent files are fetched) |
| [`prior-blend-replay.md`](prior-blend-replay.md) ✅ | Study A: prior+learned blend is BLEND-NEUTRAL (+ the hindsight-leak correction) | `cargo run --release -p firstpass-bench -- --replay-blend <mbpp.jsonl> <matrix1> <priors1> ...` | free (offline replay of committed matrices + priors) |
| [`decision-gate-study.md`](decision-gate-study.md) ✅ | Study B: `decision` gate error rates on real MBPP, NOT-RECOMMENDED (OpenJev) | `cargo run --release -p firstpass-bench -- --decision-study <candidates.jsonl> <mbpp.jsonl> <base_url> <labels.jsonl> <scores.jsonl>` | local OpenJev + fail-closed sandbox |

Provenance rules:

- Artifacts are the harness's stdout, unedited. The harness self-labels simulation vs live.
- The MBPP dataset is not vendored (license + size); the command above fetches the same
  public `mbpp.jsonl` the published runs used (974 rows; tasks that fail the loader's
  strict assert-conversion are skipped and counted in the artifact).
- Model prices drift; `$/success` comparisons inside one artifact are internally consistent
  (same price table snapshot), but cross-artifact dollar comparisons are not meaningful.
- **A saving is meaningless without its ladder.** The two policy artifacts run the same policy
  on the same 974 tasks and differ only in the top rung: 11% dearer and 20% cheaper at the billed prices (they print
  12% and 57% cheaper, see Corrections). Quote
  either number with the ladder attached, or it says nothing.
- The policy artifacts compare policies **paired**, on one shared matrix of measurements: each
  task is solved once per rung and every policy is replayed over those same outcomes. Marginal
  confidence intervals are the wrong test for that design — they carry the same task-difficulty
  variance twice and overlap even when every disagreement points one way. The per-task
  difference is what the artifacts report a CI on.
- A re-run on your account will differ (model updates, sampling): the *bound machinery* is
  the reproducible part — the harness recomputes the conformal bound from your own run's
  gate/oracle outcomes with the same pre-registered α/δ.

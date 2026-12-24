# First-pick replay: does choosing the start rung per traffic class beat always starting at the cheapest?

Written **before** the replay was run and before its code existed. Everything above the line
"Results" is frozen at that commit; `git log -- docs/benchmarks/first-pick-replay.md` shows the order.

date: 2026-12-23 · spend: $0 (recorded runs)

## What was already known when this was written

The fixed-start costs of these recordings are published, so this is not a blind test:

| stream | recorded unit | n | start-at-top vs start-at-cheapest, $/success, from published rows |
|---|---|---|---|
| `mbpp-opus` | coding task, haiku → opus | 974 | about +140% (scorecard) |
| `mbpp-judged` | coding task, haiku → sonnet, five judge calls billed per rung | 974 | about -12% (scorecard) |
| `mbpp-turn1` | coding task, haiku → sonnet, first turn | 974 | about +30% (scorecard) |
| `swe60-turn1` | SWE-bench submission, haiku → sonnet | 60 | about +25%, interval includes 0 (scorecard) |
| `agent-claude` | whole agent run, haiku → sonnet → opus | 500 | about -55% (agentic-real-runs.md) |
| `agent-gpt52` | whole agent run, gpt-5-mini → gpt-5.2 | 500 | about -9% (agentic-real-runs.md) |
| `agent-gpt5` | whole agent run, gpt-5-mini → gpt-5 | 500 | about +4%, interval includes 0 (agentic-real-runs.md) |

Not known: what an online rule that starts cold, learns only from requests it has already served,
and pays for its own mistakes gets out of them. The rule and its constants were chosen knowing the
table. Success on these streams is therefore weaker evidence than on new traffic.

The first four streams are single requests, the unit the proxy routes. In the last three a "request"
is a whole agent run and an escalation reruns the task, which the proxy does not do. They test the
rule where the cheap rung is expensive and often rejected; they do not show what the proxy would save
on agent calls.

The agent runs come from github.com/SWE-bench/experiments@40f164d, which states no licence. They are
fetched, not committed. Their gate is the published step-count gate, with the published cross-fit
thresholds (agentic-real-runs.md): claude [19, 19] on even instances and [34, 36] on odd ones, gpt-5.2
[6] and [8], gpt-5 [12] and [4], by position in the sorted instance ids. Nothing is refitted.

## The rule under test

One estimate per traffic class. Inputs are the cost the route actually paid, gates included.

- `E(0)` = mean total cost of the class's requests that started at rung 0.
- `E(s)`, `s > 0`, once `s` has been started at least 20 times = the same mean over those requests.
- `E(s)` before that = (mean cost from rung `s` up, over rung-0 starts that climbed to `s`) x
  (mean rung-0 cost of all rung-0 starts) / (mean rung-0 cost of the ones that climbed). Requests that
  climb are longer and dearer; the factor takes that back out. It needs at least 10 climbs.
- Start at the cheapest `E`, but above 0 only when it is at least 5% below `E(0)`.
- Fewer than 50 requests in the class, or fewer than 10 recent rung-0 starts: start at rung 0.
- While the pick is above 0, 5% of requests start at rung 0 anyway, so the comparison stays current.
- Counts fade by a factor 0.998 per request (about the last 500 matter).

Constants: 50 / 20 / 10 / 5% / 5% / 0.998. They are not tuned after this point.

## Method

- Prequential: the start is chosen before the task's outcome is read, then the outcome is learned.
- 200 random arrival orders per stream (seed 20261223). A task's cost and success are averaged over
  orders. The share of orders that end dearer per success than always starting at rung 0 is reported.
- 95% intervals: paired percentile bootstrap over tasks, 2000 draws. Streams that share task ids share
  the resampled indices.
- Dollar scales differ by a factor of 500 between streams, so results are combined as the unweighted
  mean over streams of `ln($/success of the arm / $/success of rung 0)`.
- Every recording holds one traffic class, because the recordings carry no prompts. Whether classes
  separate easy from hard requests is **not** tested here.
- Arms: start at rung 0 (today); the existing UCB1 bandit (`min_observations = 50`, `exploration = 1`,
  list prices, as `[escalation.bandit]` runs it); start at the top; oracle start (the cheapest start
  for that task, knowing the outcome); first-pick.
- Latency is not recorded. Attempts per request is the proxy.

## Kill criterion

First-pick is on by default only if **all** hold for first-pick against rung 0:

1. **Pays.** The mean log ratio over the seven streams has a 95% interval below 0.
2. **Not one dataset.** That still holds after dropping any single stream.
3. **Pays per request.** It holds on the four request-level streams alone.
4. **Harms nobody.** No stream has a `$/success` interval entirely above 0.
5. **Quality.** No stream's success-rate difference has a lower limit below -1 point.

Any miss: the default stays off and this page says which. Criterion 1 alone is not enough because the
published table already shows that most of the possible saving sits in a few streams.

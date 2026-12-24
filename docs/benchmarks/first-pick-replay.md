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

---

## Results

Run once, at the commit after the pre-registration; nothing was tuned afterwards. The tables below are
the tool's output. To reproduce, put the seven agent files (names and hashes at the end; from
`https://raw.githubusercontent.com/SWE-bench/experiments/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified/<system>/per_instance_details.json`)
in one directory as `<system>.json`, then:

```sh
cargo run --release -p firstpass-bench -- --first-pick <dir>
```

**Verdict: the criterion is missed on three of five counts, so first-pick is not on by default, and it
was not built into the proxy.**

- **It is one dataset (2).** The mean change is -9.3% [-9.9, -8.6]. Without the Claude agent ladder it is
  -0.8% [-1.4, +0.0].
- **It does not pay on single requests (3).** -0.2% [-1.2, +1.0] over the four request-level streams. The
  only one it helps is the one that bills five judge calls per rung (-3.0%).
- **It makes one stream dearer (4).** +0.2% [+0.1, +0.2] on `mbpp-turn1`: early climbs sometimes make the
  top rung look cheap for a while.
- Quality never dropped by a point on any stream (5).

What the tables say beyond that:

- **The bandit that already exists gets most of it.** `[escalation.bandit]` saves 46.5% where first-pick
  saves 47.1%, and stays out of the way elsewhere. First-pick does better on `mbpp-judged` and
  `agent-gpt52`, because it counts gate costs and adjusts for climbing requests being dearer, and worse on
  the three streams where the right answer is rung 0.
- **Where a higher start pays, the cheap rung is expensive and usually rejected.** That is a property of
  the route. An operator can see it in the receipts, and can drop the rung from the ladder.
- **What is left needs to know the request.** On the single-request streams the oracle start saves 12% to
  29%. A rule that sees only the traffic class cannot reach that when a class mixes easy and hard
  requests. Earlier studies on the judged ladder: prompt length saved 2.2%, an external decision model
  that reads the prompt 6.3% (prior-blend-replay.md).

| stream | arm | success | $/success | change vs rung 0 | success vs rung 0, points | calls per request | started above rung 0 | orders worse than rung 0 |
|---|---|---|---|---|---|---|---|---|
| mbpp-opus (n=974) | rung 0 (today) | 93.3% | $0.00330 | | | 1.19 | 0% | |
| | first-pick | 93.3% | $0.00330 | -0.0% [-0.0, +0.0] | +0.00 [+0.00, +0.00] | 1.19 | 0% | 0% |
| | ucb1 bandit | 93.3% | $0.00330 | -0.0% [-0.0, +0.0] | +0.00 [+0.00, +0.00] | 1.19 | 0% | 0% |
| | start at top | 94.4% | $0.00793 | +140.5% [+120.8, +162.7] | +1.03 [+0.10, +1.95] | 1.00 | 100% |  |
| | oracle start | 93.3% | $0.00279 | -15.3% [-16.7, -13.9] | +0.00 [+0.00, +0.00] | 1.00 | 19% |  |
| mbpp-judged (n=974) | rung 0 (today) | 92.3% | $0.01697 | | | 1.18 | 0% | |
| | first-pick | 92.6% | $0.01646 | -3.0% [-4.1, -1.7] | +0.27 [-0.03, +0.58] | 1.13 | 27% | 8% |
| | ucb1 bandit | 92.3% | $0.01697 | -0.0% [-0.0, +0.0] | +0.00 [+0.00, +0.00] | 1.18 | 0% | 0% |
| | start at top | 93.3% | $0.01500 | -11.6% [-15.8, -6.9] | +1.03 [-0.10, +2.16] | 1.00 | 100% |  |
| | oracle start | 92.6% | $0.01203 | -29.1% [-31.2, -26.8] | +0.31 [-0.41, +1.13] | 1.00 | 46% |  |
| mbpp-turn1 (n=974) | rung 0 (today) | 92.0% | $0.00208 | | | 1.15 | 0% | |
| | first-pick | 92.0% | $0.00209 | +0.2% [+0.1, +0.2] | +0.00 [-0.00, +0.01] | 1.15 | 0% | 12% |
| | ucb1 bandit | 92.0% | $0.00208 | -0.0% [-0.0, +0.0] | +0.00 [+0.00, +0.00] | 1.15 | 0% | 0% |
| | start at top | 92.8% | $0.00271 | +29.8% [+21.6, +39.8] | +0.82 [-0.41, +2.05] | 1.00 | 100% |  |
| | oracle start | 92.2% | $0.00174 | -16.5% [-19.7, -13.5] | +0.21 [-0.41, +0.72] | 1.00 | 18% |  |
| swe60-turn1 (n=60) | rung 0 (today) | 13.3% | $0.75370 | | | 1.92 | 0% | |
| | first-pick | 13.0% | $0.76820 | +1.9% [-1.4, +6.8] | -0.34 [-0.87, +0.00] | 1.82 | 11% | 19% |
| | ucb1 bandit | 13.3% | $0.75645 | +0.4% [-0.0, +0.9] | -0.04 [-0.11, +0.00] | 1.91 | 0% | 2% |
| | start at top | 10.0% | $0.94512 | +25.4% [-12.7, +167.9] | -3.33 [-8.33, +0.00] | 1.00 | 100% |  |
| | oracle start | 13.3% | $0.66510 | -11.8% [-15.7, -9.1] | +0.00 [+0.00, +0.00] | 1.00 | 92% |  |
| agent-claude (n=500) | rung 0 (today) | 75.6% | $2.19912 | | | 2.80 | 0% | |
| | first-pick | 76.6% | $1.16307 | -47.1% [-48.2, -46.1] | +1.02 [+0.33, +1.88] | 1.27 | 85% | 0% |
| | ucb1 bandit | 76.6% | $1.17560 | -46.5% [-47.6, -45.5] | +1.00 [+0.32, +1.85] | 1.29 | 84% | 0% |
| | start at top | 76.8% | $0.98165 | -55.4% [-56.5, -54.2] | +1.20 [+0.40, +2.20] | 1.00 | 100% |  |
| | oracle start | 75.6% | $0.96756 | -56.0% [-57.1, -54.9] | +0.00 [+0.00, +0.00] | 1.00 | 95% |  |
| agent-gpt52 (n=500) | rung 0 (today) | 72.8% | $0.71416 | | | 1.99 | 0% | |
| | first-pick | 72.8% | $0.68619 | -3.9% [-4.2, -3.7] | +0.00 [+0.00, +0.00] | 1.56 | 44% | 0% |
| | ucb1 bandit | 72.8% | $0.69646 | -2.5% [-2.6, -2.3] | +0.00 [+0.00, +0.00] | 1.72 | 28% | 0% |
| | start at top | 72.8% | $0.65050 | -8.9% [-9.5, -8.3] | +0.00 [+0.00, +0.00] | 1.00 | 100% |  |
| | oracle start | 72.8% | $0.64941 | -9.1% [-9.6, -8.5] | +0.00 [+0.00, +0.00] | 1.00 | 99% |  |
| agent-gpt5 (n=500) | rung 0 (today) | 63.6% | $0.41431 | | | 1.73 | 0% | |
| | first-pick | 63.7% | $0.41541 | +0.3% [-0.0, +0.7] | +0.07 [-0.03, +0.18] | 1.69 | 5% | 16% |
| | ucb1 bandit | 63.6% | $0.41431 | -0.0% [-0.0, +0.0] | +0.00 [+0.00, +0.00] | 1.73 | 0% | 0% |
| | start at top | 65.0% | $0.43136 | +4.1% [-0.7, +10.2] | +1.40 [-0.40, +3.20] | 1.00 | 100% |  |
| | oracle start | 63.6% | $0.36582 | -11.7% [-12.8, -10.7] | +0.00 [+0.00, +0.00] | 1.00 | 73% |  |

First-pick against rung 0, mean change in $/success over streams:

| criterion | result | |
|---|---|---|
| 1. all streams | -9.3% [-9.9, -8.6] | met |
| 2. without mbpp-opus | -10.8% [-11.4, -10.0] | met |
| 2. without mbpp-judged | -10.3% [-10.9, -9.6] | met |
| 2. without mbpp-turn1 | -10.8% [-11.5, -10.0] | met |
| 2. without swe60-turn1 | -11.1% [-11.4, -10.7] | met |
| 2. without agent-claude | -0.8% [-1.4, +0.0] | **missed** |
| 2. without agent-gpt52 | -10.2% [-10.8, -9.4] | met |
| 2. without agent-gpt5 | -10.8% [-11.5, -10.0] | met |
| 3. request-level streams | -0.2% [-1.2, +1.0] | **missed** |
| 4. streams made dearer | mbpp-turn1 | **missed** |
| 5. streams with a possible quality loss | none | met |

**Default: off**

Wrong answers among gate passes at the top rung, by where the request began:

| stream | climbed from rung 0 | started there |
|---|---|---|
| mbpp-opus | 6/152 = 3.9% [1.5, 8.4] | 16/935 = 1.7% [1.0, 2.8] |
| mbpp-judged | 13/142 = 9.2% [5.0, 15.1] | 27/936 = 2.9% [1.9, 4.2] |
| mbpp-turn1 | 7/116 = 6.0% [2.5, 12.0] | 25/929 = 2.7% [1.7, 3.9] |
| swe60-turn1 | 3/8 = 37.5% [8.5, 75.5] | 4/10 = 40.0% [12.2, 73.8] |

Agent files (not committed), SHA-256:

- `20250807_mini-v1.7.0_gpt-5.json` `e3c909bb4b7c922782f0787a73c9f1136463c3b77a23e4683d611da23fdf6ec9`
- `20250807_mini-v1.7.0_gpt-5-mini.json` `325d43131ff0d2309db74b3bb27a9ec5ff7bc00688a18106d3dd7f62adb8f170`
- `20260217_mini-v2.0.0_claude-4-5-haiku-high.json` `4104e3cf041d57048ac22bf1ffc0805b154a064dfcbb1c0666647e4613008533`
- `20260217_mini-v2.0.0_claude-4-5-opus-high.json` `e9657d90a145b9b22db233eb8a796d978ef9f8ecb9434570d0d599a635831907`
- `20260217_mini-v2.0.0_claude-4-5-sonnet-high.json` `c7f61049937deafa6327e0d5f17c0baf482751388530530bb9f5d53ce0fbf7cc`
- `20260217_mini-v2.0.0_gpt-5-2-high.json` `8bac088fcc87374906a207a3cf93e25df715546ace895b3a588cc075f6353fd1`
- `20260217_mini-v2.0.0_gpt-5-mini.json` `b98b3f03cf9fbcf0eaa878ccde6d34a72483149ceb04559c90fd52277cb9d1ae`

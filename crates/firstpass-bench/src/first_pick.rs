//! First-pick replayed on recorded outcomes (`docs/benchmarks/first-pick-replay.md`, ADR 0023).
//!
//! The rule under test is the shipped one, [`firstpass_core::first_pick`]; this file only plays the
//! recordings back to it in random orders and applies the criterion fixed in that document.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use firstpass_core::first_pick::FirstPick;
use firstpass_core::hashchain::sha256_hex;
use serde::Serialize;

use crate::coding_policy::{RungOutcome, load_matrix};
use crate::costaware::first_pass_from;
use crate::sim::Rng;
use crate::stats::Ci;

/// Seed for arrival orders and resamples.
pub const SEED: u64 = 20_261_223;
const ORDERS: usize = 200;
const DRAWS: usize = 2_000;
/// Lower limit a success-rate difference may reach.
const QUALITY_FLOOR: f64 = -0.01;

/// Systems and published step-count thresholds (even, odd instances) of each agent stream.
type AgentLadder = (
    &'static str,
    &'static [&'static str],
    [&'static [f64]; 2],
    &'static [f64],
);
const AGENT_LADDERS: [AgentLadder; 3] = [
    (
        "agent-claude",
        &[
            "20260217_mini-v2.0.0_claude-4-5-haiku-high",
            "20260217_mini-v2.0.0_claude-4-5-sonnet-high",
            "20260217_mini-v2.0.0_claude-4-5-opus-high",
        ],
        [&[19.0, 19.0], &[34.0, 36.0]],
        &[1.0, 3.0, 5.0],
    ),
    (
        "agent-gpt52",
        &[
            "20260217_mini-v2.0.0_gpt-5-mini",
            "20260217_mini-v2.0.0_gpt-5-2-high",
        ],
        [&[6.0], &[8.0]],
        &[1.0, 7.0],
    ),
    (
        "agent-gpt5",
        &[
            "20250807_mini-v1.7.0_gpt-5-mini",
            "20250807_mini-v1.7.0_gpt-5",
        ],
        [&[12.0], &[4.0]],
        &[1.0, 5.0],
    ),
];

/// One recorded traffic class: every task's outcome at every rung.
#[derive(Debug, Clone)]
pub struct Stream {
    /// Name used in the pre-registration.
    pub id: &'static str,
    /// Whether one row is one request, the unit the proxy routes.
    pub per_request: bool,
    /// Rows, cheapest rung first.
    pub rows: Vec<Vec<RungOutcome>>,
    /// List-price ratio of each rung to the cheapest, for the bandit.
    prices: Vec<f64>,
}

/// The four committed streams, single requests all.
///
/// # Errors
/// A missing or malformed file.
pub fn request_streams(data: &Path) -> Result<Vec<Stream>, String> {
    let mk = |id, rows, top| Stream {
        id,
        per_request: true,
        rows,
        prices: vec![1.0, top],
    };
    let first = |file: &str| -> Result<_, String> {
        let path = data.join(file);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Ok(crate::suite::first_turns(file, &text)?.0)
    };
    let matrix = |file: &str| Ok::<_, String>(load_matrix(&data.join(file), None)?.0);
    Ok(vec![
        mk("mbpp-opus", matrix("mbpp-974-opus.checkpoint.jsonl")?, 15.0),
        mk(
            "mbpp-judged",
            matrix("mbpp-974-sonnet-k5.checkpoint.jsonl")?,
            3.0,
        ),
        mk(
            "mbpp-turn1",
            first("mbpp-974-agentic-multiturn.checkpoint.jsonl")?,
            3.0,
        ),
        mk(
            "swe60-turn1",
            first("swebench-60-stratified.checkpoint.jsonl")?,
            3.0,
        ),
    ])
}

/// The three agent-run streams, from a directory of the public per-instance files named
/// `<system>.json`. Returns each file's SHA-256 too, because the files are not committed.
///
/// # Errors
/// A missing or malformed file.
pub fn agent_streams(dir: &Path) -> Result<(Vec<Stream>, BTreeMap<String, String>), String> {
    let mut hashes = BTreeMap::new();
    let mut out = Vec::new();
    for (id, systems, taus, prices) in AGENT_LADDERS {
        let mut files = Vec::new();
        for s in systems {
            let path = dir.join(format!("{s}.json"));
            let text = std::fs::read_to_string(&path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            hashes.insert((*s).to_owned(), sha256_hex(text.as_bytes()));
            files.push(((*s).to_owned(), text));
        }
        let rows = crate::paired_replay::from_swebench_experiments(&files)?
            .iter()
            .enumerate()
            .map(|(i, session)| {
                systems
                    .iter()
                    .enumerate()
                    .map(|(k, s)| {
                        let run = session.runs.get(*s).ok_or("missing run")?;
                        // The last rung is served whatever its gate says.
                        let pass = taus[i % 2]
                            .get(k)
                            .is_none_or(|t| run.gate_signal.is_some_and(|steps| steps <= *t));
                        Ok(RungOutcome {
                            gate_score: f64::from(u8::from(pass)),
                            gate_full_pass: pass,
                            oracle_correct: run.success,
                            cost_usd: run.cost_usd,
                            judge_score: None,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
            .collect::<Result<Vec<_>, String>>()?;
        out.push(Stream {
            id,
            per_request: false,
            rows,
            prices: prices.to_vec(),
        });
    }
    Ok((out, hashes))
}

/// Per-task results of one arm; averages over arrival orders where the arm learns.
#[derive(Debug, Clone, Default)]
struct Series {
    cost: Vec<f64>,
    ok: Vec<f64>,
    attempts: Vec<f64>,
    /// Share of tasks not started at rung 0.
    raised: f64,
}

impl Series {
    fn zeros(n: usize) -> Self {
        Self {
            cost: vec![0.0; n],
            ok: vec![0.0; n],
            attempts: vec![0.0; n],
            raised: 0.0,
        }
    }

    fn add(&mut self, i: usize, row: &[RungOutcome], start: usize, weight: f64) {
        let (ok, cost, paid) = first_pass_from(row, start);
        self.cost[i] += cost * weight;
        self.ok[i] += f64::from(u8::from(ok)) * weight;
        self.attempts[i] += paid as f64 * weight;
        self.raised += f64::from(u8::from(start > 0)) * weight / self.cost.len() as f64;
    }

    fn fixed(rows: &[Vec<RungOutcome>], start: impl Fn(&[RungOutcome]) -> usize) -> Self {
        let mut s = Self::zeros(rows.len());
        for (i, row) in rows.iter().enumerate() {
            s.add(i, row, start(row), 1.0);
        }
        s
    }

    fn per_success(&self, idx: &[usize]) -> f64 {
        let sum = |v: &[f64]| idx.iter().map(|&i| v[i]).sum::<f64>();
        // Never zero: with no success in either arm the ratio of two arms is their cost ratio.
        sum(&self.cost) / sum(&self.ok).max(1e-12)
    }
}

/// Costs of a request's attempts when it starts at `start`: what the proxy learns from its receipt.
fn attempts(row: &[RungOutcome], start: usize) -> Vec<(usize, f64)> {
    let paid = first_pass_from(row, start).2;
    (start..start + paid)
        .map(|r| (r, row[r].cost_usd))
        .collect()
}

/// `[escalation.bandit]` with its defaults: UCB1 pass rates times list prices
/// (`firstpass_proxy::bandit`, mirrored because the bench does not link the proxy).
#[derive(Default)]
struct Ucb(Vec<(f64, f64)>);

impl Ucb {
    fn start(&self, prices: &[f64]) -> usize {
        let total: f64 = self.0.iter().map(|(p, f)| p + f).sum();
        if total < 50.0 {
            return 0;
        }
        let pass = |r: usize| match self.0.get(r) {
            Some((p, f)) if p + f > 0.0 => (p / (p + f) + (total.ln() / (p + f)).sqrt()).min(1.0),
            _ => 1.0,
        };
        let cost = |s: usize| {
            let mut reach = 1.0;
            (s..prices.len())
                .map(|r| {
                    let c = reach * prices[r];
                    reach *= 1.0 - pass(r);
                    c
                })
                .sum::<f64>()
        };
        (0..prices.len())
            .min_by(|a, b| cost(*a).total_cmp(&cost(*b)))
            .unwrap_or(0)
    }

    fn observe(&mut self, row: &[RungOutcome], start: usize) {
        self.0.resize(row.len(), (0.0, 0.0));
        for (r, _) in attempts(row, start) {
            if row[r].gate_full_pass {
                self.0[r].0 += 1.0;
            } else {
                self.0[r].1 += 1.0;
            }
        }
    }
}

/// An arm against always starting at rung 0, on one stream.
#[derive(Debug, Clone, Serialize)]
pub struct ArmRow {
    /// Arm name.
    pub arm: &'static str,
    /// Share of tasks answered correctly.
    pub success: f64,
    /// USD per correct answer.
    pub usd_per_success: f64,
    /// Relative change in USD per success; negative is cheaper.
    pub change: Ci,
    /// Difference in success rate.
    pub success_delta: Ci,
    /// Model calls per request.
    pub attempts: f64,
    /// Share of requests started above rung 0.
    pub raised: f64,
    /// Share of arrival orders that ended dearer per success than rung 0, for arms that learn.
    pub worse_orders: Option<f64>,
}

/// One stream's table.
#[derive(Debug, Clone, Serialize)]
pub struct StreamStudy {
    /// Stream name.
    pub id: &'static str,
    /// Tasks.
    pub n: usize,
    /// Whether one row is one request.
    pub per_request: bool,
    /// Rung-0 success rate.
    pub base_success: f64,
    /// Rung-0 USD per success.
    pub base_usd_per_success: f64,
    /// Rung-0 attempts per request.
    pub base_attempts: f64,
    /// The other arms.
    pub arms: Vec<ArmRow>,
    /// Point and draws of the first-pick log ratio, for combining streams.
    #[serde(skip)]
    log_ratio: (f64, Vec<f64>),
}

fn interval(point: f64, mut draws: Vec<f64>) -> Ci {
    draws.sort_by(f64::total_cmp);
    let at = |q: f64| draws[(q * (draws.len() - 1) as f64).round() as usize];
    Ci {
        point,
        lo: at(0.025),
        hi: at(0.975),
    }
}

/// Score every arm on one stream.
#[must_use]
pub fn study(stream: &Stream) -> StreamStudy {
    let rows = &stream.rows;
    let n = rows.len();
    let all: Vec<usize> = (0..n).collect();
    let base = Series::fixed(rows, |_| 0);
    let base_ratio = base.per_success(&all);

    let mut learned = [Series::zeros(n), Series::zeros(n)];
    let mut worse = [0usize; 2];
    let mut rng = Rng::new(SEED);
    let mut order = all.clone();
    for _ in 0..ORDERS {
        for i in (1..n).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let mut pick = FirstPick::default();
        let mut ucb = Ucb::default();
        let mut once = [Series::zeros(n), Series::zeros(n)];
        for &i in &order {
            let row = &rows[i];
            let starts = [
                pick.pick(&(), row.len(), rng.unit()).rung,
                ucb.start(&stream.prices),
            ];
            pick.observe((), starts[0], &attempts(row, starts[0]));
            ucb.observe(row, starts[1]);
            for a in 0..2 {
                once[a].add(i, row, starts[a], 1.0);
                learned[a].add(i, row, starts[a], 1.0 / ORDERS as f64);
            }
        }
        for a in 0..2 {
            worse[a] += usize::from(once[a].per_success(&all) > base_ratio * (1.0 + 1e-12));
        }
    }
    let [pick, ucb] = learned;
    let share = |a: usize| Some(worse[a] as f64 / ORDERS as f64);
    let top = Series::fixed(rows, |r| r.len() - 1);
    let oracle = Series::fixed(rows, |r| {
        (0..r.len())
            .min_by(|a, b| {
                first_pass_from(r, *a)
                    .1
                    .total_cmp(&first_pass_from(r, *b).1)
            })
            .unwrap_or(0)
    });

    // The same seed and n give the same resampled indices, so streams over the same tasks (all MBPP,
    // all agent runs) keep their correlation when they are combined.
    let mut rng = Rng::new(SEED ^ 1);
    let resamples: Vec<Vec<usize>> = (0..DRAWS)
        .map(|_| (0..n).map(|_| rng.below(n)).collect())
        .collect();
    let mut log_ratio = (0.0, Vec::new());
    let arms = [
        ("first-pick", &pick, share(0)),
        ("ucb1 bandit", &ucb, share(1)),
        ("start at top", &top, None),
        ("oracle start", &oracle, None),
    ]
    .map(|(arm, s, worse_orders)| {
        let ratio = |idx: &[usize]| s.per_success(idx) / base.per_success(idx);
        let draws: Vec<f64> = resamples.iter().map(|i| ratio(i)).collect();
        if arm == "first-pick" {
            log_ratio = (
                ratio(&all).ln(),
                draws.iter().map(|d| d.ln()).collect::<Vec<_>>(),
            );
        }
        let mean =
            |v: &[f64], idx: &[usize]| idx.iter().map(|&i| v[i]).sum::<f64>() / idx.len() as f64;
        let gap = |idx: &[usize]| mean(&s.ok, idx) - mean(&base.ok, idx);
        ArmRow {
            arm,
            success: mean(&s.ok, &all),
            usd_per_success: s.per_success(&all),
            change: interval(ratio(&all) - 1.0, draws.iter().map(|d| d - 1.0).collect()),
            success_delta: interval(gap(&all), resamples.iter().map(|i| gap(i)).collect()),
            attempts: mean(&s.attempts, &all),
            raised: s.raised,
            worse_orders,
        }
    });
    StreamStudy {
        id: stream.id,
        n,
        per_request: stream.per_request,
        base_success: base.ok.iter().sum::<f64>() / n as f64,
        base_usd_per_success: base_ratio,
        base_attempts: base.attempts.iter().sum::<f64>() / n as f64,
        arms: arms.to_vec(),
        log_ratio,
    }
}

/// Mean over streams of the first-pick change in USD per success (geometric).
fn combine<'a>(streams: impl Iterator<Item = &'a StreamStudy>) -> Ci {
    let streams: Vec<_> = streams.collect();
    let mean = |f: &dyn Fn(&StreamStudy) -> f64| {
        (streams.iter().map(|s| f(s)).sum::<f64>() / streams.len() as f64).exp() - 1.0
    };
    interval(
        mean(&|s| s.log_ratio.0),
        (0..DRAWS).map(|d| mean(&|s| s.log_ratio.1[d])).collect(),
    )
}

/// The pre-registered criterion, applied.
#[derive(Debug, Clone, Serialize)]
pub struct Verdict {
    /// 1. All streams.
    pub overall: Ci,
    /// 2. Each stream left out in turn.
    pub without: Vec<(&'static str, Ci)>,
    /// 3. Request-level streams only.
    pub per_request: Ci,
    /// 4. Streams whose interval is entirely above zero.
    pub harmed: Vec<&'static str>,
    /// 5. Streams whose success may have dropped by more than a point.
    pub quality: Vec<&'static str>,
    /// Criteria met, in order.
    pub met: [bool; 5],
    /// Whether first-pick may be on by default.
    pub default_on: bool,
}

/// Apply the criterion.
#[must_use]
pub fn verdict(streams: &[StreamStudy]) -> Verdict {
    let names = |bad: &dyn Fn(&ArmRow) -> bool| -> Vec<&'static str> {
        streams
            .iter()
            .filter(|s| bad(&s.arms[0]))
            .map(|s| s.id)
            .collect()
    };
    let overall = combine(streams.iter());
    let without: Vec<_> = streams
        .iter()
        .map(|out| (out.id, combine(streams.iter().filter(|s| s.id != out.id))))
        .collect();
    let per_request = combine(streams.iter().filter(|s| s.per_request));
    let harmed = names(&|a| a.change.lo > 0.0);
    let quality = names(&|a| a.success_delta.lo < QUALITY_FLOOR);
    let met = [
        overall.hi < 0.0,
        without.iter().all(|(_, ci)| ci.hi < 0.0),
        per_request.hi < 0.0,
        harmed.is_empty(),
        quality.is_empty(),
    ];
    Verdict {
        overall,
        without,
        per_request,
        harmed,
        quality,
        met,
        default_on: met.iter().all(|m| *m),
    }
}

/// Wrong answers among answers that passed the gate at the top rung, by where the climb began.
///
/// The difference is why a threshold calibrated on receipts from one start policy does not carry
/// over to another: the same rung sees different requests.
#[derive(Debug, Clone, Serialize)]
pub struct TopRungRisk {
    /// Stream name.
    pub id: &'static str,
    /// (wrong, passed) when the request climbed there from rung 0.
    pub climbed: (usize, usize),
    /// (wrong, passed) when every request starts there.
    pub started: (usize, usize),
}

/// Measure [`TopRungRisk`] on the request-level streams.
#[must_use]
pub fn top_rung_risk(streams: &[Stream]) -> Vec<TopRungRisk> {
    streams
        .iter()
        .filter(|s| s.per_request)
        .map(|s| {
            let count = |climbed_only: bool| {
                let passed: Vec<_> = s
                    .rows
                    .iter()
                    .filter(|r| !climbed_only || r[..r.len() - 1].iter().all(|o| !o.gate_full_pass))
                    .filter_map(|r| r.last())
                    .filter(|o| o.gate_full_pass)
                    .collect();
                let wrong = passed.iter().filter(|o| !o.oracle_correct).count();
                (wrong, passed.len())
            };
            TopRungRisk {
                id: s.id,
                climbed: count(true),
                started: count(false),
            }
        })
        .collect()
}

/// Markdown report.
#[must_use]
pub fn render(
    streams: &[StreamStudy],
    v: &Verdict,
    risk: &[TopRungRisk],
    hashes: &BTreeMap<String, String>,
) -> String {
    let pct = |c: &Ci| {
        format!(
            "{:+.1}% [{:+.1}, {:+.1}]",
            c.point * 100.0,
            c.lo * 100.0,
            c.hi * 100.0
        )
    };
    let mut out = String::from(
        "| stream | arm | success | $/success | change vs rung 0 | success vs rung 0, points | calls per request | started above rung 0 | orders worse than rung 0 |\n|---|---|---|---|---|---|---|---|---|\n",
    );
    for s in streams {
        let _ = writeln!(
            out,
            "| {} (n={}) | rung 0 (today) | {:.1}% | ${:.5} | | | {:.2} | 0% | |",
            s.id,
            s.n,
            s.base_success * 100.0,
            s.base_usd_per_success,
            s.base_attempts
        );
        for a in &s.arms {
            let _ = writeln!(
                out,
                "| | {} | {:.1}% | ${:.5} | {} | {:+.2} [{:+.2}, {:+.2}] | {:.2} | {:.0}% | {} |",
                a.arm,
                a.success * 100.0,
                a.usd_per_success,
                pct(&a.change),
                a.success_delta.point * 100.0,
                a.success_delta.lo * 100.0,
                a.success_delta.hi * 100.0,
                a.attempts,
                a.raised * 100.0,
                a.worse_orders
                    .map_or(String::new(), |w| format!("{:.0}%", w * 100.0)),
            );
        }
    }
    let ok = |b: bool| if b { "met" } else { "**missed**" };
    let _ = writeln!(
        out,
        "\nFirst-pick against rung 0, mean change in $/success over streams:\n"
    );
    let _ = writeln!(out, "| criterion | result | |\n|---|---|---|");
    let _ = writeln!(
        out,
        "| 1. all streams | {} | {} |",
        pct(&v.overall),
        ok(v.met[0])
    );
    for (id, ci) in &v.without {
        let _ = writeln!(
            out,
            "| 2. without {id} | {} | {} |",
            pct(ci),
            ok(ci.hi < 0.0)
        );
    }
    let _ = writeln!(
        out,
        "| 3. request-level streams | {} | {} |",
        pct(&v.per_request),
        ok(v.met[2])
    );
    let list = |l: &[&str]| {
        if l.is_empty() {
            "none".to_owned()
        } else {
            l.join(", ")
        }
    };
    let _ = writeln!(
        out,
        "| 4. streams made dearer | {} | {} |",
        list(&v.harmed),
        ok(v.met[3])
    );
    let _ = writeln!(
        out,
        "| 5. streams with a possible quality loss | {} | {} |",
        list(&v.quality),
        ok(v.met[4])
    );
    let _ = writeln!(
        out,
        "\n**Default: {}**\n",
        if v.default_on { "on" } else { "off" }
    );
    let _ = writeln!(
        out,
        "Wrong answers among gate passes at the top rung, by where the request began:\n\n| stream | climbed from rung 0 | started there |\n|---|---|---|"
    );
    for r in risk {
        let cell = |(w, n): (usize, usize)| {
            let (lo, hi) = firstpass_core::clopper_pearson_95(w, n);
            format!(
                "{w}/{n} = {:.1}% [{:.1}, {:.1}]",
                100.0 * w as f64 / n.max(1) as f64,
                lo * 100.0,
                hi * 100.0
            )
        };
        let _ = writeln!(
            out,
            "| {} | {} | {} |",
            r.id,
            cell(r.climbed),
            cell(r.started)
        );
    }
    if !hashes.is_empty() {
        let _ = writeln!(out, "\nAgent files (not committed), SHA-256:\n");
        for (f, h) in hashes {
            let _ = writeln!(out, "- `{f}.json` `{h}`");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn o(pass: bool, ok: bool, cost: f64) -> RungOutcome {
        RungOutcome {
            gate_score: 0.0,
            gate_full_pass: pass,
            oracle_correct: ok,
            cost_usd: cost,
            judge_score: None,
        }
    }

    fn stream(id: &'static str, per_request: bool, fails: usize, top: f64) -> Stream {
        Stream {
            id,
            per_request,
            rows: (0..400)
                .map(|i| {
                    let pass = i % 10 >= fails;
                    vec![o(pass, pass, 1.0), o(true, true, top)]
                })
                .collect(),
            prices: vec![1.0, top],
        }
    }

    /// The criterion must be able to say yes and no.
    #[test]
    fn the_criterion_passes_a_broad_win_and_fails_a_single_stream_win() {
        let hard = |id, per| study(&stream(id, per, 9, 1.5));
        let easy = |id| study(&stream(id, true, 1, 9.0));
        let win = verdict(&[hard("a", true), hard("b", true), hard("c", false)]);
        assert!(win.default_on, "{win:?}");
        let one = verdict(&[hard("a", true), easy("b"), easy("c")]);
        assert_eq!(one.met, [true, false, true, true, true], "{one:?}");
        assert!(!one.default_on);
    }

    /// Before the first pick there is nothing to learn from, so a stream shorter than the warm-up is
    /// exactly today's behaviour; an easy one is too, whatever its length.
    #[test]
    fn an_easy_or_short_stream_is_left_exactly_alone() {
        let mut short = stream("s", true, 9, 1.5);
        short.rows.truncate(45);
        for s in [short, stream("e", true, 1, 9.0)] {
            let a = &study(&s).arms[0];
            assert_eq!((a.raised, a.worse_orders), (0.0, Some(0.0)));
            assert!(a.change.point.abs() < 1e-9 && a.change.hi.abs() < 1e-9);
        }
    }
}

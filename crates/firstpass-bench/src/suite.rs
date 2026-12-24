//! One evaluation suite, one scorecard.
//!
//! A fixed, named set of scenarios scored with the same metrics by the same code, plus the bound
//! checks behind every rate the product promises, plus the recorded results that cannot be
//! re-scored offline (listed, never faked). Seeded and offline: the same commit prints the same
//! bytes, so the committed `docs/benchmarks/scorecard.json` doubles as the regression baseline.
//!
//! Every row carries a [`Provenance`]. It is a plain field, not an `Option`, and a replay cannot be
//! built without the hash of the file it re-scored.

use std::fmt::Write as _;
use std::path::Path;

use firstpass_core::conformal::{calibrate, served_failure_rate};
use firstpass_core::hashchain::sha256_hex;
use firstpass_core::{PriceTable, Verdict, clopper_pearson_95, ltt};
use serde::{Deserialize, Serialize};

use crate::BenchConfig;
use crate::agentic::RecordedTask;
use crate::coding_policy::{RungOutcome, load_matrix};
use crate::metrics::evaluate;
use crate::policy::{AlwaysCheap, AlwaysTop, Attempt, Decision, Firstpass, Policy};
use crate::sim::{Gate, ModelBackend, Rng, SimBackend, SimGate, hash01, task_suite};

/// Version of the scorecard JSON. Bump on any change a consumer could trip over.
pub const SCHEMA_VERSION: u32 = 1;
/// Seed for every split and resample in the suite.
pub const SEED: u64 = 20_261_222;
/// Target served-failure rate the serving bounds are checked against (the product default).
const ALPHA: f64 = 0.10;
/// Allowed probability that a serving bound fails.
const DELTA: f64 = 0.05;
/// Fewest served calibration items a bound may be certified on.
const MIN_N: usize = 50;
/// Bootstrap resamples per interval.
const RESAMPLES: usize = 2_000;
/// Share of the baseline interval's bad-side half-width a metric may move before [`check`] fails.
///
/// The scenarios are deterministic and score the same tasks as the baseline, so there is no
/// sampling noise between the two runs. The interval only sets the scale of a change that matters.
const TOLERANCE: f64 = 0.5;

/// Where a row's numbers come from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Provenance {
    /// A seeded model of models and gates. Tests the method; says nothing about real quality.
    Simulation,
    /// Recorded real model outputs, re-scored offline.
    Replay {
        /// File under `docs/benchmarks/`.
        file: String,
        /// SHA-256 of that file as scored.
        sha256: String,
    },
    /// Real provider calls made by this run. The suite never makes any.
    Live,
}

impl Provenance {
    fn label(&self) -> &'static str {
        match self {
            Self::Simulation => "simulation",
            Self::Replay { .. } => "replay",
            Self::Live => "live",
        }
    }
}

/// How an interval was computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// Exact binomial (Clopper-Pearson).
    Exact,
    /// Seeded percentile bootstrap; paired by task when it compares two policies.
    Bootstrap,
}

/// A number with its 95% interval and sample size.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    /// Point estimate.
    pub point: f64,
    /// Lower 95% limit.
    pub lo: f64,
    /// Upper 95% limit.
    pub hi: f64,
    /// Items the estimate is over.
    pub n: usize,
    /// How the interval was computed.
    pub method: Method,
}

impl Estimate {
    fn exact(k: usize, n: usize) -> Option<Self> {
        let (lo, hi) = clopper_pearson_95(k, n);
        (n > 0).then(|| Self {
            point: tidy(k as f64 / n as f64),
            lo: tidy(lo),
            hi: tidy(hi),
            n,
            method: Method::Exact,
        })
    }

    /// Percentile bootstrap of `stat` over resampled task indices. A `$/success` with no success is
    /// infinite, not missing, so it lands at the top of the sorted draws; `None` only if that
    /// reaches the point or an end of the interval.
    fn bootstrap(n: usize, stat: impl Fn(&[usize]) -> f64) -> Option<Self> {
        if n == 0 {
            return None;
        }
        let point = stat(&(0..n).collect::<Vec<_>>());
        let mut rng = Rng::new(SEED);
        let mut idx = vec![0usize; n];
        let mut draws: Vec<f64> = (0..RESAMPLES)
            .map(|_| {
                idx.fill_with(|| rng.below(n));
                stat(&idx)
            })
            .collect();
        draws.sort_by(f64::total_cmp);
        let at = |q: f64| draws[(q * (RESAMPLES - 1) as f64).round() as usize];
        let (lo, hi) = (at(0.025), at(0.975));
        [point, lo, hi].iter().all(|x| x.is_finite()).then(|| Self {
            point: tidy(point),
            lo: tidy(lo),
            hi: tidy(hi),
            n,
            method: Method::Bootstrap,
        })
    }
}

/// Round so the last bits of a platform's math library never reach the committed bytes.
fn tidy(x: f64) -> f64 {
    (x * 1e7).round() / 1e7 + 0.0
}

/// Firstpass minus a baseline policy, over the same tasks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Versus {
    /// Success-rate difference. Negative means Firstpass is worse.
    pub success_delta: Option<Estimate>,
    /// Relative change in cost per successful task. Negative means Firstpass is cheaper.
    pub cost_per_success_change: Option<Estimate>,
    /// Tasks Firstpass got right and the baseline got wrong.
    pub wins: usize,
    /// Tasks Firstpass got wrong and the baseline got right.
    pub losses: usize,
}

/// Time Firstpass adds over calling the top rung directly, in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AddedLatency {
    /// Difference of the medians.
    pub p50_ms: f64,
    /// Difference of the 95th percentiles.
    pub p95_ms: f64,
}

/// One scenario's core metrics. The same set for every scenario; `null` means not measurable here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scenario {
    /// Stable id; [`check`] matches on it.
    pub id: String,
    /// Where the numbers come from.
    pub provenance: Provenance,
    /// What one unit of `n` is.
    pub unit: String,
    /// Models, cheapest first.
    pub ladder: Vec<String>,
    /// Units scored.
    pub n: usize,
    /// Share of units whose served answer was correct.
    pub success: Option<Estimate>,
    /// USD per correctly served unit, counting rejected attempts.
    pub cost_per_success_usd: Option<Estimate>,
    /// Share of units served a wrong answer.
    pub served_failure: Option<Estimate>,
    /// `P(correct | gate passed)` over every gated attempt.
    pub gate_precision: Option<Estimate>,
    /// `P(gate passed | correct)` over every gated attempt.
    pub gate_recall: Option<Estimate>,
    /// Share of units that paid for more than one rung.
    pub escalation_rate: Option<Estimate>,
    /// Share of units answered by the cheapest rung.
    pub cheapest_rung_share: Option<Estimate>,
    /// Against always calling the top rung.
    pub vs_always_top: Versus,
    /// Against always calling the cheapest rung.
    pub vs_always_cheap: Versus,
    /// Added latency; `null` where the recording holds no timings.
    pub added_latency: Option<AddedLatency>,
    /// What a reader must know before quoting the row.
    pub caveats: Vec<String>,
}

/// Which data an observed rate was measured on, relative to the data that chose the threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sample {
    /// Items the threshold never saw. The suite publishes no in-sample rate.
    HeldOut,
    /// Fresh draws from a simulation; no threshold was fitted.
    Fresh,
}

/// What the interval says about a promised rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundStatus {
    /// The whole interval is at or under the limit.
    Under,
    /// The point estimate is at or under the limit, the upper end is not.
    NotSeparated,
    /// The point estimate is over the limit.
    Over,
    /// No threshold could be certified, so nothing is promised or served on a bound.
    Infeasible,
}

/// One promised rate, checked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundCheck {
    /// Stable id; [`check`] matches on it.
    pub id: String,
    /// Where the numbers come from.
    pub provenance: Provenance,
    /// The rate being bounded.
    pub what: String,
    /// The promised maximum.
    pub limit: f64,
    /// Threshold chosen by calibration, where there is one.
    pub threshold: Option<f64>,
    /// Which data `observed` was measured on.
    pub sample: Sample,
    /// Observed rate.
    pub observed: Option<Estimate>,
    /// What the interval says.
    pub status: BoundStatus,
}

impl BoundCheck {
    fn new(
        id: String,
        provenance: Provenance,
        what: &str,
        limit: f64,
        threshold: Option<f64>,
        sample: Sample,
        observed: Option<Estimate>,
    ) -> Self {
        let status = match observed {
            None => BoundStatus::Infeasible,
            Some(e) if e.hi <= limit => BoundStatus::Under,
            Some(e) if e.point <= limit => BoundStatus::NotSeparated,
            Some(_) => BoundStatus::Over,
        };
        Self {
            id,
            provenance,
            what: what.to_owned(),
            limit,
            threshold: threshold.map(tidy),
            sample,
            observed,
            status,
        }
    }
}

/// Another way to choose the start rung, against starting at the cheapest rung as Firstpass does by
/// default. The gates run either way, so only cost and the mix of rungs can change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StartRung {
    /// `<scenario id>/<rule>`; [`check`] matches on it.
    pub id: String,
    /// Where the numbers come from.
    pub provenance: Provenance,
    /// Relative change in cost per successful task. Negative is cheaper.
    pub cost_per_success_change: Estimate,
    /// Success-rate difference. Negative is worse.
    pub success_delta: Estimate,
    /// Model calls per request under this rule.
    pub calls_per_request: f64,
    /// Model calls per request when every request starts at the cheapest rung.
    pub calls_per_request_default: f64,
    /// Share of requests that started above the cheapest rung.
    pub started_higher: f64,
}

/// A published result this suite does not recompute, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recorded {
    /// File under `docs/benchmarks/`.
    pub artifact: String,
    /// What it holds.
    pub result: String,
    /// Why it is not a replay scenario.
    pub not_rescored_because: String,
}

/// The whole scorecard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scorecard {
    /// [`SCHEMA_VERSION`] at the time of writing.
    pub schema_version: u32,
    /// [`SEED`].
    pub seed: u64,
    /// Scored scenarios.
    pub scenarios: Vec<Scenario>,
    /// Checked bounds.
    pub bounds: Vec<BoundCheck>,
    /// Start-rung rules against the default. Absent from scorecards older than the comparison.
    #[serde(default)]
    pub start_rungs: Vec<StartRung>,
    /// Published results listed but not recomputed.
    pub recorded_not_rescored: Vec<Recorded>,
    /// Questions no row here answers.
    pub not_measured: Vec<String>,
}

/// What the price table charged for these models when the checkpoints were recorded, over what the
/// vendor bills: $15/$75 against $5/$25, and $3/$15 against $2/$10 (the $3/$15 was announced for
/// September 2026 and never took effect). Input, output and cache rates were all off by the same
/// factor, so dividing a recorded cost by it gives exactly the cost at the billed rates.
const OVERSTATED: [(&str, f64); 2] = [
    ("anthropic/claude-opus-4-8", 3.0),
    ("anthropic/claude-sonnet-5", 1.5),
];

/// Restate recorded costs at the billed rates. Only for runs without a judge: a rung's cost must be
/// its own model's calls and nothing else.
fn reprice(matrix: &mut [Vec<RungOutcome>], ladder: &[String]) {
    for row in matrix {
        for (rung, model) in row.iter_mut().zip(ladder) {
            for (m, factor) in OVERSTATED {
                if model == m {
                    rung.cost_usd /= factor;
                }
            }
        }
    }
}

/// Run the suite over the artifacts in `data` (normally `docs/benchmarks`).
///
/// `certificates` adds the false-certification simulations: a couple of seconds optimised, two
/// minutes in a debug build, which is the only reason they can be left out.
///
/// # Errors
/// A missing, malformed or empty artifact. Never skipped: a scorecard with a row missing would
/// read as a complete one.
pub fn run(data: &Path, certificates: bool) -> Result<Scorecard, String> {
    let mut scenarios = Vec::new();
    let mut bounds = Vec::new();

    let (s, b) = simulation();
    scenarios.push(s);
    bounds.extend(b);

    let overlap = "The gate runs 2 of the 3 asserts the grader runs, and shows them in the \
                   prompt. It can never reject a correct answer, so recall is 1 by construction \
                   and precision is partly self-grading.";
    let k5 = "Five judge calls are billed into every rung, for every policy, which flattens the \
              price gap between rungs. Do not use this row to compare costs with always-top.";
    let repriced = "Recorded costs charged claude-sonnet-5 at 1.5 times and claude-opus-4-8 at 3 \
                    times the billed rate. They are restated here at the billed rate; the \
                    recorded file is unchanged.";
    let not_repriced = "Costs are as recorded, with claude-sonnet-5 at 1.5 times the billed rate. \
                        The judge's haiku calls are in the same figure, so it cannot be restated.";
    for (id, file, caveats) in [
        (
            "mbpp-974-haiku-opus",
            "mbpp-974-opus.checkpoint.jsonl",
            vec![repriced, overlap],
        ),
        (
            "mbpp-974-haiku-sonnet-judged",
            "mbpp-974-sonnet-k5.checkpoint.jsonl",
            vec![k5, not_repriced, overlap],
        ),
    ] {
        let (prov, _) = read(data, file)?;
        let (mut matrix, ladder) = load_matrix(&data.join(file), None)?;
        if caveats.contains(&repriced) {
            reprice(&mut matrix, &ladder);
        }
        let (s, b) = replay(id, prov, "task", ladder, &matrix, &caveats)?;
        scenarios.push(s);
        bounds.extend(b);
    }

    for (id, file, unit, caveats) in [
        (
            "mbpp-974-haiku-sonnet-turn1",
            "mbpp-974-agentic-multiturn.checkpoint.jsonl",
            "task, first turn",
            vec![
                "First turn only. Later turns exist only for tasks that failed, so they are not \
                 a sample of anything.",
                repriced,
                overlap,
            ],
        ),
        (
            "swebench-60-stratified-turn1",
            "swebench-60-stratified.checkpoint.jsonl",
            "instance, first submission",
            vec![
                "60 instances spread round-robin over 12 repositories. The interval on success \
                 is wide, and the solver is weak: read the cost figures with the success rate.",
                "The gate runs the benchmark's own target tests, which a real caller would not \
                 have.",
                repriced,
                "Cost counts only the rungs Firstpass would have paid for. The write-up's $0.80 \
                 per resolved task charges both rungs on every instance, at the old rates.",
            ],
        ),
    ] {
        let (prov, text) = read(data, file)?;
        let (mut matrix, ladder) = first_turns(file, &text)?;
        reprice(&mut matrix, &ladder);
        let (s, b) = replay(id, prov, unit, ladder, &matrix, &caveats)?;
        scenarios.push(s);
        bounds.extend(b);
    }

    let start_rungs = start_rungs(data, &scenarios)?;

    bounds.push(elastic());
    if certificates {
        bounds.extend(false_certification()?);
    }

    Ok(Scorecard {
        schema_version: SCHEMA_VERSION,
        seed: SEED,
        scenarios,
        bounds,
        start_rungs,
        recorded_not_rescored: recorded(),
        not_measured: NOT_MEASURED.map(str::to_owned).to_vec(),
    })
}

/// The replays, with the start rung chosen another way (`first-pick-replay.md`). The oracle row is
/// what knowing each outcome in advance would save: the ceiling for any rule.
fn start_rungs(data: &Path, scenarios: &[Scenario]) -> Result<Vec<StartRung>, String> {
    let streams = crate::first_pick::request_streams(data)?;
    let replays: Vec<&Scenario> = scenarios
        .iter()
        .filter(|s| matches!(s.provenance, Provenance::Replay { .. }))
        .collect();
    if replays.len() != streams.len() {
        return Err("start-rung streams and replay scenarios differ".to_owned());
    }
    let mut out = Vec::new();
    for (stream, scenario) in streams.iter().zip(replays) {
        let study = crate::first_pick::study(stream);
        let estimate = |c: crate::stats::Ci| Estimate {
            point: tidy(c.point),
            lo: tidy(c.lo),
            hi: tidy(c.hi),
            n: study.n,
            method: Method::Bootstrap,
        };
        for arm in study.arms.iter().filter(|a| a.arm != "start at top") {
            out.push(StartRung {
                id: format!("{}/{}", scenario.id, arm.arm.replace(' ', "-")),
                provenance: scenario.provenance.clone(),
                cost_per_success_change: estimate(arm.change),
                success_delta: estimate(arm.success_delta),
                calls_per_request: tidy(arm.attempts),
                calls_per_request_default: tidy(study.base_attempts),
                started_higher: tidy(arm.raised),
            });
        }
    }
    Ok(out)
}

fn read(data: &Path, file: &str) -> Result<(Provenance, String), String> {
    let path = data.join(file);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let sha256 = sha256_hex(text.as_bytes());
    let file = file.to_owned();
    Ok((Provenance::Replay { file, sha256 }, text))
}

/// The first turn of every recorded conversation, as a task-by-rung matrix.
pub(crate) fn first_turns(
    file: &str,
    text: &str,
) -> Result<(Vec<Vec<RungOutcome>>, Vec<String>), String> {
    let mut matrix = Vec::new();
    let mut ladder: Vec<String> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let bad = |e: String| format!("{file}:{}: {e}", i + 1);
        let task: RecordedTask = serde_json::from_str(line).map_err(|e| bad(e.to_string()))?;
        let models: Vec<String> = task
            .turns
            .first()
            .map(|t| t.rungs.iter().map(|r| r.model.clone()).collect())
            .ok_or_else(|| bad("no turns".to_owned()))?;
        if ladder.is_empty() {
            ladder.clone_from(&models);
        }
        if ladder != models {
            return Err(bad(format!("ladder {models:?} differs from {ladder:?}")));
        }
        matrix.push(task.to_multiturn().turns.swap_remove(0).rungs);
    }
    Ok((matrix, ladder))
}

/// Firstpass over one recorded row: climb until a gate passes, else serve the top rung.
fn climb(ladder: &[String], row: &[RungOutcome]) -> Decision {
    let mut attempts = Vec::with_capacity(row.len());
    for (i, o) in row.iter().enumerate() {
        attempts.push(attempt(ladder, i, o, true));
        if o.gate_full_pass {
            break;
        }
    }
    decision(attempts)
}

fn attempt(ladder: &[String], i: usize, o: &RungOutcome, gated: bool) -> Attempt {
    Attempt {
        rung_idx: i,
        model: ladder[i].clone(),
        model_cost_usd: o.cost_usd,
        gate_cost_usd: 0.0,
        verdict: gated.then_some(if o.gate_full_pass {
            Verdict::Pass
        } else {
            Verdict::Fail
        }),
        correct: o.oracle_correct,
        latency_ms: 0,
    }
}

fn decision(attempts: Vec<Attempt>) -> Decision {
    Decision {
        served: attempts.len().checked_sub(1),
        escalations: attempts.len().saturating_sub(1) as u32,
        attempts,
    }
}

fn replay(
    id: &str,
    provenance: Provenance,
    unit: &str,
    ladder: Vec<String>,
    matrix: &[Vec<RungOutcome>],
    caveats: &[&str],
) -> Result<(Scenario, Vec<BoundCheck>), String> {
    if ladder.is_empty() || matrix.iter().any(|r| r.len() != ladder.len()) {
        return Err(format!("{id}: empty or ragged matrix"));
    }
    let fixed = |i: usize| -> Vec<Decision> {
        matrix
            .iter()
            .map(|r| decision(vec![attempt(&ladder, i, &r[i], false)]))
            .collect()
    };
    let fp: Vec<Decision> = matrix.iter().map(|r| climb(&ladder, r)).collect();

    let signal = crate::sweep::signal_for(matrix);
    let pairs: Vec<(f64, bool)> = matrix
        .iter()
        .map(|r| (signal.score(&r[0]), r[0].oracle_correct))
        .collect();
    // A seeded coin per task, so neither half inherits the order the dataset was written in.
    let (cal, held): (Vec<_>, Vec<_>) = pairs
        .iter()
        .enumerate()
        .partition(|(i, _)| hash01(SEED, *i as u64, 1) < 0.5);
    let strip = |v: Vec<(usize, &(f64, bool))>| -> Vec<(f64, bool)> {
        v.into_iter().map(|(_, p)| *p).collect()
    };
    let bounds = serving_bounds(id, &provenance, &strip(cal), &strip(held));

    let mut scenario = score(&fp, &fixed(ladder.len() - 1), &fixed(0));
    scenario.id = id.to_owned();
    scenario.provenance = provenance;
    scenario.unit = unit.to_owned();
    scenario.ladder = ladder;
    scenario.caveats = caveats.iter().map(|c| (*c).to_owned()).collect();
    Ok((scenario, bounds))
}

/// The serving bound at the cheapest rung: choose the threshold on `calibration`, measure on
/// `held_out`. Once per calibration method `firstpass calibrate` ships, because the default can
/// decline to certify data the exact one certifies.
fn serving_bounds(
    id: &str,
    provenance: &Provenance,
    calibration: &[(f64, bool)],
    held_out: &[(f64, bool)],
) -> Vec<BoundCheck> {
    let hoeffding = calibrate(calibration, ALPHA, DELTA, MIN_N);
    let exact = ltt::calibrate(calibration, ALPHA, DELTA, MIN_N);
    [
        ("conformal", hoeffding.feasible, hoeffding.threshold),
        ("ltt", exact.feasible, exact.threshold),
    ]
    .into_iter()
    .map(|(method, feasible, threshold)| {
        let (rate, n) = served_failure_rate(held_out, threshold);
        let failed = (rate * n as f64).round() as usize;
        BoundCheck::new(
            format!("{id}/serve/{method}"),
            provenance.clone(),
            "wrong answers among cheapest-rung answers served at or above the threshold",
            ALPHA,
            feasible.then_some(threshold),
            Sample::HeldOut,
            feasible.then(|| Estimate::exact(failed, n)).flatten(),
        )
    })
    .collect()
}

/// The pre-registered simulation, decided by the same policies `run_benchmark` uses.
fn simulation() -> (Scenario, Vec<BoundCheck>) {
    let cfg = BenchConfig::default();
    let prices = PriceTable::defaults();
    let backend = SimBackend::new(cfg.backend_seed);
    let gate = SimGate::new(
        cfg.backend_seed ^ 0xA11CE,
        cfg.gate_fpr,
        cfg.gate_fnr,
        cfg.gate_cost_usd,
    );
    let suite = task_suite(cfg.n_tasks, cfg.seed);
    let decide = |p: &dyn Policy| -> Vec<Decision> {
        suite
            .iter()
            .map(|t| p.decide(t, &cfg.ladder, &backend, &gate, &prices))
            .collect()
    };
    let fp = decide(&Firstpass { budget_usd: None });
    let top = decide(&AlwaysTop);
    let mut s = score(&fp, &top, &decide(&AlwaysCheap));
    let ms = |d: &[Decision]| {
        let m = evaluate("", d, cfg.seed, cfg.alpha);
        (m.p50_latency_ms, m.p95_latency_ms)
    };
    let ((f50, f95), (t50, t95)) = (ms(&fp), ms(&top));
    s.id = "sim-default".to_owned();
    s.unit = "simulated task".to_owned();
    s.ladder = cfg.ladder.iter().map(|r| r.model.clone()).collect();
    s.added_latency = Some(AddedLatency {
        p50_ms: f50 - t50,
        p95_ms: f95 - t95,
    });
    s.caveats = vec![
        "Rung strengths, gate error rates and latencies are assumptions. Later rungs succeed \
         independently of earlier ones, which is why success beats always-top here and does not \
         in the replays."
            .to_owned(),
    ];

    let pairs = |tasks: &[crate::sim::Task]| -> Vec<(f64, bool)> {
        let rung = &cfg.ladder[0];
        tasks
            .iter()
            .map(|t| {
                let c = backend.run(t, rung);
                (gate.judge(t, rung, &c).score, c.correct)
            })
            .collect()
    };
    let calibration = task_suite(2_000, cfg.seed.wrapping_add(1));
    let bounds = serving_bounds(&s.id, &s.provenance, &pairs(&calibration), &pairs(&suite));
    (s, bounds)
}

/// The core metrics, identical for every scenario. The caller fills in the labels.
fn score(fp: &[Decision], top: &[Decision], cheap: &[Decision]) -> Scenario {
    let n = fp.len();
    let share =
        |f: &dyn Fn(&Decision) -> bool| Estimate::exact(fp.iter().filter(|d| f(d)).count(), n);
    let gated = |given: &dyn Fn(&Attempt) -> bool, hit: &dyn Fn(&Attempt) -> bool| {
        let (mut k, mut n) = (0, 0);
        for a in fp.iter().flat_map(|d| &d.attempts) {
            if a.verdict.is_some() && given(a) {
                n += 1;
                k += usize::from(hit(a));
            }
        }
        Estimate::exact(k, n)
    };
    let pass = |a: &Attempt| a.verdict == Some(Verdict::Pass);
    let correct = |a: &Attempt| a.correct;
    let (cost, ok) = series(fp);
    Scenario {
        id: String::new(),
        provenance: Provenance::Simulation,
        unit: String::new(),
        ladder: Vec::new(),
        n,
        success: share(&Decision::served_correct),
        cost_per_success_usd: Estimate::bootstrap(n, |ix| ratio(&cost, &ok, ix)),
        served_failure: share(&|d| d.served.is_some() && !d.served_correct()),
        gate_precision: gated(&pass, &correct),
        gate_recall: gated(&correct, &pass),
        escalation_rate: share(&|d| d.attempts.len() > 1),
        cheapest_rung_share: share(&|d| d.served.is_some_and(|i| d.attempts[i].rung_idx == 0)),
        vs_always_top: versus(fp, top),
        vs_always_cheap: versus(fp, cheap),
        added_latency: None,
        caveats: Vec::new(),
    }
}

/// Per-task cost and success, in task order.
fn series(d: &[Decision]) -> (Vec<f64>, Vec<f64>) {
    d.iter()
        .map(|d| (d.total_cost(), f64::from(u8::from(d.served_correct()))))
        .unzip()
}

/// Cost over successes for the tasks in `ix`; infinite with no success.
fn ratio(cost: &[f64], ok: &[f64], ix: &[usize]) -> f64 {
    let (c, s) = ix
        .iter()
        .fold((0.0, 0.0), |(c, s), &i| (c + cost[i], s + ok[i]));
    if s > 0.0 { c / s } else { f64::INFINITY }
}

fn versus(fp: &[Decision], base: &[Decision]) -> Versus {
    let (fc, fo) = series(fp);
    let (bc, bo) = series(base);
    let n = fp.len();
    Versus {
        success_delta: Estimate::bootstrap(n, |ix| {
            ix.iter().map(|&i| fo[i] - bo[i]).sum::<f64>() / ix.len() as f64
        }),
        cost_per_success_change: Estimate::bootstrap(n, |ix| {
            let change = ratio(&fc, &fo, ix) / ratio(&bc, &bo, ix) - 1.0;
            // Neither policy solved anything in this draw: count it against Firstpass.
            if change.is_nan() {
                f64::INFINITY
            } else {
                change
            }
        }),
        wins: (0..n).filter(|&i| fo[i] > bo[i]).count(),
        losses: (0..n).filter(|&i| fo[i] < bo[i]).count(),
    }
}

/// Skipping the expensive gate on confident answers: the skipped ones must keep the bound.
fn elastic() -> BoundCheck {
    let r = crate::elastic::run_elastic_validation(10_000, ALPHA, DELTA, 1);
    let n = (r.skipped_frac * r.n_eval as f64).round() as usize;
    let failed = (r.skip_served_failure * n as f64).round() as usize;
    BoundCheck::new(
        "sim-elastic/skip".to_owned(),
        Provenance::Simulation,
        "wrong answers among those served without the expensive gate",
        ALPHA,
        r.feasible.then_some(r.skip_threshold),
        Sample::HeldOut,
        r.feasible.then(|| Estimate::exact(failed, n)).flatten(),
    )
}

/// How often certified selection adopts a challenger that sits exactly on the losing side of the
/// margin. That is the worst case, so these rates belong near the limit, not far below it.
fn false_certification() -> Result<Vec<BoundCheck>, String> {
    use crate::certificate_v2::{family_wise, run};
    const REPS: usize = 2_000;
    let limit = firstpass_core::select::DEFAULT_ALPHA;
    let row = |id: &str, what: &str, k: usize| {
        BoundCheck::new(
            id.to_owned(),
            Provenance::Simulation,
            what,
            limit,
            None,
            Sample::Fresh,
            Estimate::exact(k, REPS),
        )
    };
    let split = run(REPS, 2_000, 0xDEAD_C0DE_CAFE_BABE)
        .iter()
        .filter(|r| r.split_fold_adopted)
        .count();
    let family = family_wise(10, 5, REPS, 5_000, 0xFA31_11E5)?;
    let holm = (family.holm * REPS as f64).round() as usize;
    Ok(vec![
        row(
            "sim-certificate/split-fold",
            "false certifications: 20 challengers all exactly the margin worse, best one retested on fresh pairs",
            split,
        ),
        row(
            "sim-certificate/family-of-10",
            "false certifications: 10 challengers at once, 5 of them exactly the margin worse",
            holm,
        ),
    ])
}

const NOT_MEASURED: [&str; 8] = [
    "Your traffic. Run `firstpass scorecard` on your own receipts.",
    "Live provider quality or price today: no row in this suite makes a network call.",
    "Answer quality where no executable check exists (prose, chat, open-ended agent work).",
    "Provider latency on real traffic: the recordings hold no timings, so added latency is simulated only.",
    "Whether a learned start rung can tell easy traffic from hard: each recording is one traffic class, with no prompts.",
    "A gate independent of the grader on MBPP. The two overlap, so real gate precision is likely lower.",
    "Whole agent sessions as the unit of success. On 500 recorded runs, per-run cascades did not beat always-top (agentic-real-runs.md).",
    "Ladders outside Anthropic: the committed recordings are haiku, sonnet and opus only.",
];

fn recorded() -> Vec<Recorded> {
    [
        (
            "agent-paired-replay.txt",
            "Certified selection on 500 recorded agent runs per model. Both pre-registered bars missed (STOP).",
            "The runs come from a public repository that states no licence, so they are fetched, not committed. Rerun: `firstpass-bench --paired-replay`.",
        ),
        (
            "agentic-real-runs.md, agent-granularity.md, certified-selection.md",
            "Routing granularity on the same 500 runs. Per-run cascades lose to always-top.",
            "Same uncommitted data. Rerun with the script named in each file.",
        ),
        (
            "live-certified-selection.md",
            "Live paired run: haiku halted against sonnet on MBPP (974 pairs), undecided on APPS (290 pairs).",
            "Live provider calls. The receipts were not committed.",
        ),
        (
            "mbpp-live-base.txt",
            "Served-failure at a calibrated threshold on MBPP, n = 974.",
            "Only the printed report survives. Its bound is in-sample, and its calibration risk came from a tie-handling defect fixed since. Use the held-out rows above.",
        ),
        (
            "mbpp-policy-974.txt, mbpp-policy-974-opus.txt",
            "Two live routing comparisons on MBPP, n = 974 each. As printed: 12% (sonnet on top) and 57% (opus on top) cheaper per success than always-top. At the billed rates: 11% dearer and 20% cheaper.",
            "Only the printed reports survive. `mbpp-974-haiku-opus` and `mbpp-974-haiku-sonnet-turn1` are independent runs of the same ladders.",
        ),
        (
            "openjev-prior-replay.md, prior-blend-replay.md",
            "A learned start-rung prior: 4.6% cheaper per success as printed, n = 2418, with sonnet and opus overpriced. Blending it with traffic statistics: neutral.",
            "Two of the three outcome files were never committed. The third (n = 974) replays with `firstpass-bench --replay-prior`.",
        ),
        (
            "first-pick-replay.md",
            "Learning the start rung per traffic class. Three of five pre-registered criteria missed, so it is not built into the proxy. 47% cheaper per success on one of three recorded agent ladders.",
            "The single-request streams are rows above. The agent runs are the same uncommitted data. Rerun: `firstpass-bench --first-pick <dir>`.",
        ),
        (
            "decision-gate-study.md, verifier-bakeoff.md",
            "Model-based verifiers on MBPP, checked against hidden tests. All NOT-RECOMMENDED.",
            "Needs local model servers and a sandbox.",
        ),
        (
            "proxy-overhead.md",
            "Time the proxy adds against an instant mock upstream: p50 85 us, p95 117 us, n = 2000.",
            "Wall-clock timing on one machine is not deterministic. Rerun the ignored test named in the file.",
        ),
        (
            "swebench-22, -30, -50, -150 and swebench-gate-precision",
            "Early SWE-bench runs.",
            "Excluded on purpose: each is an alphabetical prefix of the dataset (2 of 12 repositories), so no rate in them generalises. Only the stratified 60 is scored.",
        ),
    ]
    .map(|(artifact, result, why)| Recorded {
        artifact: artifact.to_owned(),
        result: result.to_owned(),
        not_rescored_because: why.to_owned(),
    })
    .to_vec()
}

/// One metric that moved the wrong way, or a row that went missing.
#[derive(Debug, Clone, PartialEq)]
pub struct Regression {
    /// Scenario or bound id.
    pub row: String,
    /// Metric name.
    pub metric: String,
    /// What happened, with both figures.
    pub detail: String,
}

/// Compare `current` with `baseline`. Empty means no regression.
///
/// A metric fails when it moves in the bad direction by more than [`TOLERANCE`] of the distance
/// from the baseline's point to the bad end of its interval. A lost row, a lost metric, a smaller
/// sample, changed replay data or a bound that slips to a worse status always fails.
#[must_use]
pub fn check(baseline: &Scorecard, current: &Scorecard) -> Vec<Regression> {
    let mut out = Vec::new();
    let mut fail = |row: &str, metric: &str, detail: String| {
        out.push(Regression {
            row: row.to_owned(),
            metric: metric.to_owned(),
            detail,
        });
    };
    if baseline.schema_version != current.schema_version {
        fail(
            "scorecard",
            "schema_version",
            format!("{} -> {}", baseline.schema_version, current.schema_version),
        );
        return out;
    }
    for b in &baseline.scenarios {
        let Some(c) = current.scenarios.iter().find(|c| c.id == b.id) else {
            fail(&b.id, "row", "missing from the current run".to_owned());
            continue;
        };
        if c.provenance != b.provenance {
            fail(
                &b.id,
                "provenance",
                "label or data file changed; the runs are not comparable".to_owned(),
            );
        }
        if c.n < b.n {
            fail(&b.id, "n", format!("{} -> {}", b.n, c.n));
        }
        for ((name, up_is_good, was), (_, _, now)) in headline(b).into_iter().zip(headline(c)) {
            if let Some(detail) = moved(up_is_good, was, now) {
                fail(&b.id, name, detail);
            }
        }
    }
    for b in &baseline.bounds {
        let Some(c) = current.bounds.iter().find(|c| c.id == b.id) else {
            fail(&b.id, "row", "missing from the current run".to_owned());
            continue;
        };
        if c.limit > b.limit {
            fail(
                &b.id,
                "limit",
                format!("loosened {} -> {}", b.limit, c.limit),
            );
        }
        if rank(c.status) > rank(b.status) {
            fail(&b.id, "status", format!("{:?} -> {:?}", b.status, c.status));
        }
        if let Some(detail) = moved(false, b.observed, c.observed) {
            fail(&b.id, "observed", detail);
        }
    }
    for b in &baseline.start_rungs {
        let Some(c) = current.start_rungs.iter().find(|c| c.id == b.id) else {
            fail(&b.id, "row", "missing from the current run".to_owned());
            continue;
        };
        let cost = |s: &StartRung| Some(s.cost_per_success_change);
        if let Some(detail) = moved(false, cost(b), cost(c)) {
            fail(&b.id, "cost_per_success_change", detail);
        }
        let success = |s: &StartRung| Some(s.success_delta);
        if let Some(detail) = moved(true, success(b), success(c)) {
            fail(&b.id, "success_delta", detail);
        }
    }
    out
}

/// Worse is larger. Infeasible promises nothing, so it is worse than an unresolved bound and
/// better than a broken one.
const fn rank(s: BoundStatus) -> u8 {
    match s {
        BoundStatus::Under => 0,
        BoundStatus::NotSeparated => 1,
        BoundStatus::Infeasible => 2,
        BoundStatus::Over => 3,
    }
}

/// The metrics the gate watches: `(name, higher is better, value)`.
fn headline(s: &Scenario) -> [(&'static str, bool, Option<Estimate>); 11] {
    [
        ("success", true, s.success),
        ("cost_per_success_usd", false, s.cost_per_success_usd),
        ("served_failure", false, s.served_failure),
        ("gate_precision", true, s.gate_precision),
        ("gate_recall", true, s.gate_recall),
        ("escalation_rate", false, s.escalation_rate),
        ("cheapest_rung_share", true, s.cheapest_rung_share),
        (
            "vs_always_top.success_delta",
            true,
            s.vs_always_top.success_delta,
        ),
        (
            "vs_always_top.cost_per_success_change",
            false,
            s.vs_always_top.cost_per_success_change,
        ),
        (
            "vs_always_cheap.success_delta",
            true,
            s.vs_always_cheap.success_delta,
        ),
        (
            "added_latency.p95_ms",
            false,
            // No interval on a difference of percentiles, so 5% of the figure sets the scale.
            s.added_latency.map(|l| Estimate {
                point: l.p95_ms,
                lo: l.p95_ms * 0.95,
                hi: l.p95_ms * 1.05,
                n: s.n,
                method: Method::Bootstrap,
            }),
        ),
    ]
}

fn moved(up_is_good: bool, was: Option<Estimate>, now: Option<Estimate>) -> Option<String> {
    let was = was?;
    let Some(now) = now else {
        return Some(format!("was {:.4}, now not measured", was.point));
    };
    let (worse_by, scale) = if up_is_good {
        (was.point - now.point, was.point - was.lo)
    } else {
        (now.point - was.point, was.hi - was.point)
    };
    let tolerance = scale * TOLERANCE;
    (worse_by > tolerance + 1e-9).then(|| {
        format!(
            "{:.4} -> {:.4}, worse by {worse_by:.4} (tolerance {tolerance:.4}, half of the baseline interval's bad side)",
            was.point, now.point
        )
    })
}

impl Scorecard {
    /// Pretty JSON.
    ///
    /// # Errors
    /// If serialization fails.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| e.to_string())
    }

    /// The scorecard as Markdown.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut o = String::new();
        let _ = writeln!(
            o,
            "# Firstpass evaluation scorecard\n\n\
             Schema v{} · seed {} · 95% intervals in brackets · generated by \
             `cargo run --release -p firstpass-bench -- --suite`\n\n\
             `simulation` = a seeded model, not real quality. `replay` = recorded real model \
             outputs, re-scored offline. No row is `live`. Gate intervals treat each attempt as \
             independent.\n\n\
             ## Firstpass\n\n\
             | scenario | provenance | n | success | $/success | served failure | gate precision | gate recall | escalated | served by cheapest rung |\n\
             |---|---|---|---|---|---|---|---|---|---|",
            self.schema_version, self.seed
        );
        for s in &self.scenarios {
            let _ = writeln!(
                o,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                s.id,
                s.provenance.label(),
                s.n,
                pct(s.success),
                usd(s.cost_per_success_usd),
                pct(s.served_failure),
                pct(s.gate_precision),
                pct(s.gate_recall),
                pct(s.escalation_rate),
                pct(s.cheapest_rung_share),
            );
        }
        o.push_str(
            "\n## Against fixed models, same tasks\n\n\
             Negative cost is cheaper. Negative success is worse.\n\n\
             | scenario | provenance | n | success vs always-top | $/success vs always-top | success vs always-cheap | $/success vs always-cheap | added latency p50 / p95 |\n\
             |---|---|---|---|---|---|---|---|\n",
        );
        for s in &self.scenarios {
            let _ = writeln!(
                o,
                "| {} | {} | {} | {} | {} | {} | {} | {} |",
                s.id,
                s.provenance.label(),
                s.n,
                points(s.vs_always_top.success_delta),
                change(s.vs_always_top.cost_per_success_change),
                points(s.vs_always_cheap.success_delta),
                change(s.vs_always_cheap.cost_per_success_change),
                s.added_latency.map_or_else(
                    || "not recorded".to_owned(),
                    |l| format!("{:+.0} / {:+.0} ms", l.p50_ms, l.p95_ms)
                ),
            );
        }
        o.push_str(
            "\n## Choosing the start rung\n\n\
             Against starting every request at the cheapest rung, which is the default. The gates run \
             either way. `first-pick` learns from what earlier requests cost; it is not in the proxy \
             (first-pick-replay.md). `ucb1-bandit` is `[escalation.bandit]`, off by default. \
             `oracle-start` knows each outcome in advance and spends the least a start rule can.\n\n\
             | rule | provenance | n | $/success | success | calls per request | started higher |\n\
             |---|---|---|---|---|---|---|\n",
        );
        for s in &self.start_rungs {
            let c = s.cost_per_success_change;
            let [p, l, h] = [c.point, c.lo, c.hi].map(|x| x * 100.0);
            let _ = writeln!(
                o,
                "| {} | {} | {} | {p:+.1}% [{l:+.1}, {h:+.1}] | {} | {:.2}, default {:.2} | {:.0}% |",
                s.id,
                s.provenance.label(),
                c.n,
                points(Some(s.success_delta)),
                s.calls_per_request,
                s.calls_per_request_default,
                s.started_higher * 100.0,
            );
        }
        o.push_str(
            "\n## Bounds\n\n\
             `held-out` = the threshold was chosen on a seeded half and measured on the other. \
             Nothing here is in-sample. `ltt` (exact binomial) is the default method of `firstpass calibrate`; \
             `conformal` is its Hoeffding-bound alternative.\n\n\
             | check | provenance | sample | limit | threshold | observed | n | status |\n\
             |---|---|---|---|---|---|---|---|\n",
        );
        for b in &self.bounds {
            let _ = writeln!(
                o,
                "| {} | {} | {} | {:.0}% | {} | {} | {} | {} |",
                b.id,
                b.provenance.label(),
                match b.sample {
                    Sample::HeldOut => "held-out",
                    Sample::Fresh => "fresh draws",
                },
                b.limit * 100.0,
                b.threshold
                    .map_or_else(|| "none".to_owned(), |t| format!("{t:.3}")),
                pct(b.observed),
                b.observed.map_or(0, |e| e.n),
                match b.status {
                    BoundStatus::Under => "under the limit",
                    BoundStatus::NotSeparated => "point under, interval crosses",
                    BoundStatus::Over => "OVER",
                    BoundStatus::Infeasible => "no bound certified",
                },
            );
        }
        o.push_str("\nWhat is bounded:\n\n");
        let mut told: Vec<&str> = Vec::new();
        for b in &self.bounds {
            if !told.contains(&b.what.as_str()) {
                told.push(&b.what);
                let family = b.id.split_once('/').map_or("", |(_, check)| check);
                let _ = writeln!(o, "- `{family}`: {}", b.what);
            }
        }
        o.push_str("\n## Read before quoting a row\n\n");
        for s in &self.scenarios {
            let _ = writeln!(o, "- **{}** ({})", s.id, s.ladder.join(" → "));
            for c in &s.caveats {
                let _ = writeln!(o, "  - {c}");
            }
        }
        o.push_str("\n## Replay data\n\n| file | sha256 |\n|---|---|\n");
        for s in &self.scenarios {
            if let Provenance::Replay { file, sha256 } = &s.provenance {
                let _ = writeln!(o, "| `{file}` | `{sha256}` |");
            }
        }
        o.push_str(
            "\n## Recorded results, not re-scored\n\n| artifact | result | why it is not a row above |\n|---|---|---|\n",
        );
        for r in &self.recorded_not_rescored {
            let _ = writeln!(
                o,
                "| {} | {} | {} |",
                r.artifact, r.result, r.not_rescored_because
            );
        }
        o.push_str("\n## Not measured\n\n");
        for n in &self.not_measured {
            let _ = writeln!(o, "- {n}");
        }
        o
    }
}

fn cell(e: Option<Estimate>, f: impl Fn(Estimate) -> String) -> String {
    e.map_or_else(|| "n/a".to_owned(), f)
}

fn pct(e: Option<Estimate>) -> String {
    cell(e, |e| {
        let [p, l, h] = [e.point, e.lo, e.hi].map(|x| x * 100.0);
        format!("{p:.1}% [{l:.1}, {h:.1}]")
    })
}

fn change(e: Option<Estimate>) -> String {
    cell(e, |e| {
        let [p, l, h] = [e.point, e.lo, e.hi].map(|x| x * 100.0);
        format!("{p:+.0}% [{l:+.0}, {h:+.0}]")
    })
}

fn points(e: Option<Estimate>) -> String {
    cell(e, |e| {
        let [p, l, h] = [e.point, e.lo, e.hi].map(|x| x * 100.0);
        format!("{p:+.1} pts [{l:+.1}, {h:+.1}]")
    })
}

fn usd(e: Option<Estimate>) -> String {
    cell(e, |e| format!("${:.4} [{:.4}, {:.4}]", e.point, e.lo, e.hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/benchmarks")
    }

    fn committed() -> Scorecard {
        let text = std::fs::read_to_string(data().join("scorecard.json")).unwrap();
        serde_json::from_str(&text).unwrap()
    }

    /// The published scorecard is this code's output on this commit. CI repeats this on the full
    /// suite; here the certificate simulations are left out because a debug build takes minutes.
    #[test]
    fn the_committed_scorecard_is_current() {
        let mut want = committed();
        want.bounds
            .retain(|b| !b.id.starts_with("sim-certificate/"));
        let got = run(&data(), false).unwrap();
        assert_eq!(
            got.to_json().unwrap(),
            want.to_json().unwrap(),
            "regenerate docs/benchmarks/scorecard.{{json,md}} (see docs/benchmarks/README.md)"
        );
        // The published prose table is the JSON, rendered.
        let md = std::fs::read_to_string(data().join("scorecard.md")).unwrap();
        assert_eq!(md, committed().to_markdown());
        assert!(check(&committed(), &committed()).is_empty());
    }

    /// The guide quotes intervals by hand. Each must be one this scorecard prints.
    #[test]
    fn the_evaluation_page_quotes_the_scorecard() {
        let page = std::fs::read_to_string(data().join("../guide/evaluation.html")).unwrap();
        let md = committed().to_markdown();
        let quoted: Vec<&str> = page
            .split(['<', '>'])
            .filter(|t| t.ends_with(']') && t.contains(" [") && !t.contains('\n'))
            .collect();
        assert!(quoted.len() > 20, "found only {}", quoted.len());
        for q in quoted {
            assert!(
                md.contains(q),
                "evaluation.html quotes {q:?}, not in scorecard.md"
            );
        }
    }

    /// The suite and the older per-artifact tools must not disagree about the same file.
    #[test]
    fn replay_rows_match_the_original_harness() {
        let card = committed();
        for (id, file) in [
            ("mbpp-974-haiku-opus", "mbpp-974-opus.checkpoint.jsonl"),
            (
                "mbpp-974-haiku-sonnet-judged",
                "mbpp-974-sonnet-k5.checkpoint.jsonl",
            ),
        ] {
            let row = card.scenarios.iter().find(|s| s.id == id).unwrap();
            let (mut matrix, ladder) = load_matrix(&data().join(file), None).unwrap();
            if id == "mbpp-974-haiku-opus" {
                // First task: haiku $0.002198 stays, opus $0.022875 at $15/$75 is $0.007625.
                reprice(&mut matrix, &ladder);
                assert!((matrix[0][0].cost_usd - 0.002_198).abs() < 1e-12);
                assert!((matrix[0][1].cost_usd - 0.007_625).abs() < 1e-12);
            }
            let study = crate::coding_policy::replay(&matrix, &ladder, "replay");
            let fp = study
                .policies
                .iter()
                .find(|p| p.name == "first-pass")
                .unwrap();
            let top = &study.paired[0];
            assert!((row.success.unwrap().point - fp.success_rate).abs() < 1e-6);
            assert!((row.cost_per_success_usd.unwrap().point - fp.usd_per_success).abs() < 1e-6);
            assert!((row.escalation_rate.unwrap().point - fp.escalation_rate).abs() < 1e-6);
            assert_eq!(
                (row.vs_always_top.wins, row.vs_always_top.losses),
                (top.wins, top.losses)
            );
        }
        let sim = crate::run_benchmark(&BenchConfig::default());
        let fp = sim.policy("firstpass").unwrap();
        let row = &card.scenarios[0];
        assert!((row.success.unwrap().point - fp.success.point).abs() < 1e-6);
        assert!((row.gate_precision.unwrap().point - fp.gate_precision.unwrap()).abs() < 1e-6);
        assert!((row.gate_recall.unwrap().point - fp.gate_recall.unwrap()).abs() < 1e-6);
    }

    /// The published kill of trajectory routing still follows from its committed recording.
    #[test]
    fn the_multiturn_recording_still_kills_trajectory_routing() {
        let text =
            std::fs::read_to_string(data().join("mbpp-974-agentic-multiturn.checkpoint.jsonl"))
                .unwrap();
        let tasks: Vec<_> = text
            .lines()
            .map(|l| {
                serde_json::from_str::<RecordedTask>(l)
                    .unwrap()
                    .to_multiturn()
            })
            .collect();
        let r = crate::multiturn::evaluate(&tasks, crate::multiturn::PreRegistered::default());
        // The figures printed in mbpp-974-agentic-multiturn.txt.
        assert!((r.baseline_cost_per_success - 0.00529).abs() < 5e-6);
        assert!((r.trajectory_cost_per_success - 0.00547).abs() < 5e-6);
        assert!(!r.ships);
    }

    fn est(point: f64, lo: f64, hi: f64) -> Option<Estimate> {
        Some(Estimate {
            point,
            lo,
            hi,
            n: 100,
            method: Method::Exact,
        })
    }

    #[test]
    fn a_move_past_the_tolerance_fails_and_names_the_metric() {
        let base = committed();
        let mut now = base.clone();
        let row = &mut now.scenarios[1];
        row.success = est(0.80, 0.77, 0.83);
        row.cost_per_success_usd = None;
        let found = check(&base, &now);
        let metrics: Vec<&str> = found.iter().map(|r| r.metric.as_str()).collect();
        assert_eq!(metrics, ["success", "cost_per_success_usd"]);
        assert!(found[0].detail.contains("0.9333 -> 0.8000"));
        assert!(found.iter().all(|r| r.row == "mbpp-974-haiku-opus"));
    }

    #[test]
    fn tolerance_is_one_sided_and_scales_with_the_interval() {
        let was = est(0.90, 0.88, 0.92);
        // Half of the 0.02 to the bad end is allowed, a hair more is not, and better never fails.
        assert_eq!(moved(true, was, est(0.89, 0.8, 1.0)), None);
        assert!(moved(true, was, est(0.8899, 0.8, 1.0)).is_some());
        assert_eq!(moved(true, was, est(0.99, 0.9, 1.0)), None);
        assert_eq!(moved(false, was, est(0.10, 0.0, 0.2)), None);
        assert!(moved(false, was, est(0.92, 0.9, 0.95)).is_some());
        assert_eq!(moved(true, None, was), None, "a new metric is not a loss");
    }

    #[test]
    fn lost_rows_changed_data_and_worse_bounds_always_fail() {
        let base = committed();
        let mut now = base.clone();
        now.scenarios.remove(0);
        now.scenarios[0].provenance = Provenance::Simulation;
        now.bounds[0].status = BoundStatus::Over;
        now.bounds[1].limit = 0.5;
        let metrics: Vec<String> = check(&base, &now).into_iter().map(|r| r.metric).collect();
        assert_eq!(metrics, ["row", "provenance", "status", "limit"]);
    }

    #[test]
    fn a_dearer_or_lost_start_rung_row_fails_and_an_older_baseline_still_loads() {
        let base = committed();
        let mut now = base.clone();
        let at = |rule| base.start_rungs.iter().position(|r| r.id == rule).unwrap();
        let judged = at("mbpp-974-haiku-sonnet-judged/first-pick");
        now.start_rungs[judged].cost_per_success_change.point = 0.0;
        now.start_rungs.remove(0);
        let metrics: Vec<String> = check(&base, &now).into_iter().map(|r| r.metric).collect();
        assert_eq!(metrics, ["row", "cost_per_success_change"]);

        let mut old: serde_json::Value = serde_json::from_str(&base.to_json().unwrap()).unwrap();
        old.as_object_mut().unwrap().remove("start_rungs");
        let old: Scorecard = serde_json::from_value(old).unwrap();
        assert!(check(&old, &base).is_empty());
    }

    #[test]
    fn a_bound_is_only_under_when_its_whole_interval_is() {
        let status = |e| {
            BoundCheck::new(
                String::new(),
                Provenance::Simulation,
                "",
                0.10,
                None,
                Sample::HeldOut,
                e,
            )
            .status
        };
        assert_eq!(status(Estimate::exact(1, 400)), BoundStatus::Under);
        assert_eq!(status(Estimate::exact(9, 100)), BoundStatus::NotSeparated);
        assert_eq!(status(Estimate::exact(20, 100)), BoundStatus::Over);
        assert_eq!(status(None), BoundStatus::Infeasible);
    }

    #[test]
    fn a_missing_artifact_is_an_error_not_a_shorter_scorecard() {
        assert!(run(Path::new("/nonexistent"), false).is_err());
        assert!(first_turns("f", "{\"id\":\"x\",\"turns\":[]}").is_err());
    }

    #[test]
    fn no_row_loses_its_provenance() {
        let json: serde_json::Value =
            serde_json::from_str(&committed().to_json().unwrap()).unwrap();
        for key in ["scenarios", "bounds"] {
            for row in json[key].as_array().unwrap() {
                let kind = row["provenance"]["kind"].as_str().unwrap();
                assert!(["simulation", "replay"].contains(&kind));
                assert_eq!(kind == "replay", row["provenance"]["sha256"].is_string());
            }
        }
        // A row without the label does not parse back.
        let mut broken = json;
        broken["scenarios"][0]
            .as_object_mut()
            .unwrap()
            .remove("provenance");
        assert!(serde_json::from_value::<Scorecard>(broken).is_err());
    }
}

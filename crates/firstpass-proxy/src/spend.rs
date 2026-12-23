//! Spend attribution from the receipts: which session, agent and kind of request burned the money,
//! and how much of the input was fresh, cache-read or cache-write. Read-only over the store.
//!
//! A token column is `None` (JSON `null`, `-`) when no attempt in the group reported it. Receipts
//! store zero and "not reported" alike, so a zero counts as a report only where the provider is
//! known to send that counter (see [`reports_zero_cache`]).

use std::collections::{HashMap, VecDeque};
use std::sync::{LazyLock, Mutex, PoisonError};

use firstpass_core::{Attempt, ServedFrom, Trace};
use jiff::Timestamp;
use serde::Serialize;

/// Earlier windows the baseline median looks at; also bounds the live history per session.
const BASELINE_WINDOWS: usize = 7;
/// Sessions tracked for live drain alerts before the oldest is dropped.
const LIVE_SESSIONS: usize = 4096;
/// Rows in the panel's session table.
const PANEL_SESSIONS: usize = 10;

/// What to group receipts by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GroupBy {
    /// Session id.
    Session,
    /// Calling agent (`claude-code`, `codex`, …).
    Agent,
    /// `x-firstpass-subagent` label.
    Subagent,
    /// Request class (main, subagent, compaction, auxiliary, …).
    Class,
    /// Kind of spawned agent.
    AgentType,
    /// Model called, per attempt.
    Model,
    /// Virtual key id.
    Key,
}

/// When a session's spend rate counts as a drain: growth over its own baseline, never a fixed
/// token threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrainRule {
    /// Requests per window.
    pub window: usize,
    /// The latest window must cost at least this many times the median earlier window.
    pub multiple: f64,
    /// …and at least this much, so tiny sessions never fire.
    pub floor_usd: f64,
}

impl Default for DrainRule {
    fn default() -> Self {
        Self {
            window: 10,
            multiple: 3.0,
            floor_usd: 0.50,
        }
    }
}

/// Whether the latest window of per-request costs (oldest first) is a drain. Windows are counted
/// back from the newest request; at least two earlier full windows are needed for a baseline.
#[must_use]
pub fn drain_fires(costs: &[f64], rule: DrainRule) -> bool {
    if rule.window == 0 {
        return false;
    }
    let mut windows = costs
        .rchunks_exact(rule.window)
        .map(|w| w.iter().sum::<f64>());
    let Some(latest) = windows.next() else {
        return false;
    };
    let mut before: Vec<f64> = windows.take(BASELINE_WINDOWS).collect();
    if before.len() < 2 {
        return false;
    }
    before.sort_by(f64::total_cmp);
    let mid = before.len() / 2;
    let median = if before.len().is_multiple_of(2) {
        f64::midpoint(before[mid - 1], before[mid])
    } else {
        before[mid]
    };
    latest > 0.0 && latest >= rule.floor_usd && latest >= rule.multiple * median
}

#[derive(Default)]
struct LiveDrain {
    sessions: HashMap<(String, String), (VecDeque<f64>, bool)>,
    order: VecDeque<(String, String)>,
}

impl LiveDrain {
    /// Record one request's cost; `true` when the session has just started draining.
    fn observe(&mut self, key: (String, String), cost: f64, rule: DrainRule) -> bool {
        if !self.sessions.contains_key(&key) {
            if self.order.len() >= LIVE_SESSIONS
                && let Some(oldest) = self.order.pop_front()
            {
                self.sessions.remove(&oldest);
            }
            self.order.push_back(key.clone());
        }
        let (costs, alerting) = self.sessions.entry(key).or_default();
        costs.push_back(cost);
        if costs.len() > rule.window.saturating_mul(BASELINE_WINDOWS + 1) {
            costs.pop_front();
        }
        let fires = drain_fires(costs.make_contiguous(), rule);
        let started = fires && !*alerting;
        *alerting = fires;
        started
    }
}

static LIVE: LazyLock<Mutex<LiveDrain>> = LazyLock::new(Mutex::default);

fn label<T: Serialize>(v: &T) -> Option<String> {
    serde_json::to_value(v).ok()?.as_str().map(str::to_owned)
}

/// Per-receipt live signals: bounded-cardinality spend counters, and the drain alert (default
/// [`DrainRule`]; history is in memory, so it restarts with the process).
pub(crate) fn record_live(t: &Trace) {
    let f = &t.request.features;
    let class = label(&f.request_class).unwrap_or_else(|| "unknown".to_owned());
    let kind = f
        .agent_type
        .and_then(|k| label(&k))
        .unwrap_or_else(|| "none".to_owned());
    metrics::gauge!("firstpass_spend_usd_total", "class" => class.clone(), "agent_type" => kind.clone())
        .increment(t.final_.total_cost_usd);
    for a in &t.attempts {
        for (token_kind, n) in [
            ("input", a.in_tokens),
            ("cache_read", a.cache_read_tokens),
            ("cache_write", a.cache_write_tokens),
            ("output", a.out_tokens),
        ] {
            if n > 0 {
                metrics::counter!(
                    "firstpass_spend_tokens_total",
                    "class" => class.clone(),
                    "agent_type" => kind.clone(),
                    "kind" => token_kind
                )
                .increment(n);
            }
        }
    }
    // A request with no session header gets its own trace id as the session: nothing to baseline.
    if uuid::Uuid::try_parse(&t.session_id) == Ok(t.trace_id) {
        return;
    }
    let started = LIVE.lock().unwrap_or_else(PoisonError::into_inner).observe(
        (t.tenant_id.clone(), t.session_id.clone()),
        t.final_.total_cost_usd,
        DrainRule::default(),
    );
    if started {
        metrics::counter!("firstpass_spend_drain_alerts_total").increment(1);
        tracing::warn!(
            tenant = %t.tenant_id,
            session = %t.session_id,
            trace_id = %t.trace_id,
            "session spend rate has grown well beyond its own baseline; see `firstpass spend --session`"
        );
    }
}

/// One line of a spend report.
#[derive(Debug, Clone, Default, Serialize)]
pub struct SpendRow {
    /// Group value (`-` when the receipts carry none).
    pub key: String,
    /// Receipts. When grouping by model, a receipt counts under the model that served it.
    pub requests: u64,
    /// Total USD, model calls plus gates.
    pub cost_usd: f64,
    /// Uncached input tokens.
    pub input_tokens: Option<u64>,
    /// Input tokens read from the provider's cache.
    pub cache_read_tokens: Option<u64>,
    /// Input tokens written to the provider's cache.
    pub cache_write_tokens: Option<u64>,
    /// Output tokens.
    pub output_tokens: Option<u64>,
    /// Cache reads over all input, across the attempts that reported cache reads.
    pub cache_read_share: Option<f64>,
    /// USD of `cost_usd` spent on gates and judges.
    pub gate_cost_usd: f64,
    /// Rung escalations.
    pub escalations: u64,
    /// Requests whose answer no gate checked.
    pub ungated: u64,
    /// Message batches and background responses among `requests` whose cost was not recorded, so it
    /// is not in `cost_usd`.
    pub cost_not_recorded: u64,
    /// Drain flag; only when grouping by session.
    pub drain: Option<bool>,
    #[serde(skip)]
    read_base: u64,
}

/// Whether a zero cache counter from this provider means "none" rather than "not reported".
/// ponytail: by provider id, since the receipt cannot tell the two apart; a custom
/// Anthropic-dialect provider shows `-` for zero. Record a presence flag if that matters.
pub(crate) fn reports_zero_cache(provider: &str) -> bool {
    matches!(provider, "anthropic" | "bedrock" | "vertex")
}

fn add(total: &mut Option<u64>, n: Option<u64>) {
    if let Some(n) = n {
        *total = Some(total.unwrap_or(0).saturating_add(n));
    }
}

impl SpendRow {
    fn named(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            ..Self::default()
        }
    }

    fn add_tokens(&mut self, a: &Attempt) {
        // All four zero is a call whose usage never arrived (or a re-gate with no model call).
        if a.billable_input() == 0 && a.out_tokens == 0 {
            return;
        }
        let zero_is_real = reports_zero_cache(&a.provider);
        let cache = |n: u64| (n > 0 || zero_is_real).then_some(n);
        add(&mut self.input_tokens, Some(a.in_tokens));
        add(&mut self.output_tokens, Some(a.out_tokens));
        add(&mut self.cache_read_tokens, cache(a.cache_read_tokens));
        add(&mut self.cache_write_tokens, cache(a.cache_write_tokens));
        if cache(a.cache_read_tokens).is_some() {
            self.read_base = self.read_base.saturating_add(a.billable_input());
        }
        self.cache_read_share = self
            .cache_read_tokens
            .filter(|_| self.read_base > 0)
            .map(|r| r as f64 / self.read_base as f64);
    }

    /// Count one receipt, with `cost` of its money attributed to this row.
    fn add_receipt(&mut self, t: &Trace, cost: f64) {
        self.requests += 1;
        self.cost_usd += cost;
        self.gate_cost_usd += t.final_.gate_cost_usd;
        self.escalations += u64::from(t.final_.escalations);
        let unchecked = !matches!(t.final_.served_from, ServedFrom::Cache | ServedFrom::Error)
            && t.attempts.iter().all(|a| a.gates.is_empty());
        self.ungated += u64::from(t.ungated_reason.is_some() || unchecked);
        self.cost_not_recorded += u64::from(crate::relay::is_cost_unknown(t));
    }

    fn add_whole(&mut self, t: &Trace) {
        self.add_receipt(t, t.final_.total_cost_usd);
        t.attempts.iter().for_each(|a| self.add_tokens(a));
    }
}

fn group_key(t: &Trace, by: GroupBy) -> String {
    let f = &t.request.features;
    match by {
        GroupBy::Session => Some(t.session_id.clone()),
        GroupBy::Agent => f.agent.clone(),
        GroupBy::Subagent => f.subagent.clone(),
        GroupBy::Class => label(&f.request_class).or_else(|| Some("unknown".to_owned())),
        GroupBy::AgentType => f.agent_type.and_then(|k| label(&k)),
        GroupBy::Key => t.key_id.clone(),
        GroupBy::Model => None,
    }
    .unwrap_or_else(|| "-".to_owned())
}

fn row_mut<'a>(rows: &'a mut HashMap<String, SpendRow>, key: &str) -> &'a mut SpendRow {
    rows.entry(key.to_owned())
        .or_insert_with(|| SpendRow::named(key))
}

fn by_cost(a: &SpendRow, b: &SpendRow) -> std::cmp::Ordering {
    b.cost_usd
        .total_cmp(&a.cost_usd)
        .then_with(|| a.key.cmp(&b.key))
}

/// Group `traces` (oldest first), most expensive group first.
#[must_use]
pub fn group(traces: &[Trace], by: GroupBy, rule: DrainRule) -> Vec<SpendRow> {
    let mut rows: HashMap<String, SpendRow> = HashMap::new();
    let mut costs: HashMap<&str, Vec<f64>> = HashMap::new();
    for t in traces {
        if by == GroupBy::Model {
            // Each attempt's money goes to its model; the receipt, its gate cost and anything
            // not on an attempt go to the model that served (else the last one tried).
            let served = t
                .attempts
                .iter()
                .find(|a| Some(a.rung) == t.final_.served_rung)
                .or_else(|| t.attempts.last());
            let mut rest = t.final_.total_cost_usd;
            for a in &t.attempts {
                let row = row_mut(&mut rows, &a.model);
                row.cost_usd += a.cost_usd;
                row.add_tokens(a);
                rest -= a.cost_usd;
            }
            row_mut(&mut rows, served.map_or("-", |a| a.model.as_str())).add_receipt(t, rest);
        } else {
            row_mut(&mut rows, &group_key(t, by)).add_whole(t);
        }
        if by == GroupBy::Session {
            costs
                .entry(&t.session_id)
                .or_default()
                .push(t.final_.total_cost_usd);
        }
    }
    let mut out: Vec<SpendRow> = rows.into_values().collect();
    if by == GroupBy::Session {
        for row in &mut out {
            row.drain = costs.get(row.key.as_str()).map(|c| drain_fires(c, rule));
        }
    }
    out.sort_by(by_cost);
    out
}

/// One agent in a session's spawn tree. The row holds the agent's own spend, not its children's.
#[derive(Debug, Clone, Serialize)]
pub struct TreeRow {
    /// Nesting depth.
    pub depth: usize,
    /// Parent agent id as the client reported it.
    pub parent: Option<String>,
    /// Kind of agent, when the client says.
    pub agent_type: Option<String>,
    /// The agent's totals; `key` is its id, or `main` for requests carrying none.
    #[serde(flatten)]
    pub row: SpendRow,
}

/// The agent tree of one session's receipts, siblings ordered by the cost of their subtree.
#[must_use]
pub fn tree(traces: &[Trace]) -> Vec<TreeRow> {
    let mut nodes: HashMap<Option<&str>, TreeRow> = HashMap::new();
    for t in traces {
        let f = &t.request.features;
        let id = f.agent_id.as_deref();
        let node = nodes.entry(id).or_insert_with(|| TreeRow {
            depth: 0,
            parent: None,
            agent_type: None,
            row: SpendRow::named(id.unwrap_or("main")),
        });
        node.row.add_whole(t);
        if id.is_some() && node.parent.is_none() {
            node.parent.clone_from(&f.parent_agent_id);
        }
        if node.agent_type.is_none() {
            node.agent_type = f.agent_type.and_then(|k| label(&k));
        }
    }

    // An agent with no parent, or one never seen, hangs off the main loop.
    let main = nodes.contains_key(&None).then_some(None);
    let mut children: HashMap<Option<Option<&str>>, Vec<Option<&str>>> = HashMap::new();
    for t in traces {
        let id = t.request.features.agent_id.as_deref();
        let Some(node) = nodes.get(&id) else { continue };
        let parent = id.and_then(|me| {
            node.parent
                .as_deref()
                .filter(|p| *p != me)
                .and_then(|p| nodes.get_key_value(&Some(p)).map(|(k, _)| *k))
                .or(main)
        });
        let siblings = children.entry(parent).or_default();
        if !siblings.contains(&id) {
            siblings.push(id);
        }
    }

    // Subtree cost: walk each node up its parents. `seen` stops a client-made cycle.
    let parent_of: HashMap<Option<&str>, Option<&str>> = children
        .iter()
        .filter_map(|(p, kids)| p.map(|p| (p, kids)))
        .flat_map(|(p, kids)| kids.iter().map(move |k| (*k, p)))
        .collect();
    let mut subtree: HashMap<Option<&str>, f64> = HashMap::new();
    for (id, node) in &nodes {
        let mut seen = std::collections::HashSet::new();
        let mut at = Some(*id);
        while let Some(n) = at.filter(|n| seen.insert(*n)) {
            *subtree.entry(n).or_default() += node.row.cost_usd;
            at = parent_of.get(&n).copied();
        }
    }
    let cost = |id: &Option<&str>| subtree.get(id).copied().unwrap_or_default();
    // Ascending, because the stack below pops from the end.
    let ascending = |ids: &mut Vec<Option<&str>>| {
        ids.sort_by(|a, b| cost(a).total_cmp(&cost(b)).then_with(|| b.cmp(a)));
    };
    children.values_mut().for_each(ascending);

    let mut all: Vec<Option<&str>> = nodes.keys().copied().collect();
    ascending(&mut all);
    let mut roots = children.remove(&None).unwrap_or_default();
    let mut out = Vec::with_capacity(all.len());
    let mut done = std::collections::HashSet::new();
    loop {
        let mut stack: Vec<(Option<&str>, usize)> = roots.iter().map(|r| (*r, 0)).collect();
        while let Some((id, depth)) = stack.pop() {
            if !done.insert(id) {
                continue;
            }
            if let Some(node) = nodes.get(&id) {
                out.push(TreeRow {
                    depth,
                    ..node.clone()
                });
            }
            for kid in children.get(&Some(id)).into_iter().flatten() {
                stack.push((*kid, depth + 1));
            }
        }
        // Anything left is in a parent cycle: promote the most expensive and carry on.
        match all.iter().rev().find(|id| !done.contains(*id)) {
            Some(id) => roots = vec![*id],
            None => break,
        }
    }
    out
}

fn total(traces: &[Trace]) -> SpendRow {
    let mut row = SpendRow::named("total");
    traces.iter().for_each(|t| row.add_whole(t));
    row
}

/// A `--since` value: `30d`/`12h` back from `now`, or an RFC 3339 timestamp.
pub(crate) fn parse_since(v: &str, now: Timestamp) -> Result<Timestamp, String> {
    v.parse::<Timestamp>()
        .ok()
        .or_else(|| {
            let back = crate::cli::parse_expiry(v).ok()?;
            now.checked_sub(back).ok()
        })
        .ok_or_else(|| format!("--since: {v:?} is not like 30d, 12h or 2026-01-31T00:00:00Z"))
}

/// A parsed `firstpass spend` invocation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Options {
    /// Grouping; `None` means the default (class, or the tree when a session is named).
    pub by: Option<GroupBy>,
    /// Only receipts at or after this instant.
    pub since: Option<Timestamp>,
    /// Only this session.
    pub session: Option<String>,
    /// Show at most this many rows.
    pub top: Option<usize>,
    /// Machine-readable output.
    pub json: bool,
    /// Tenant override.
    pub tenant: Option<String>,
    /// Drain thresholds.
    pub rule: DrainRule,
    /// Include a session-pin switch-penalty summary (ADR 0020).
    pub switches: bool,
}

impl Options {
    /// Parse the arguments after `spend`. `--since` takes `30d`/`12h` or an RFC 3339 timestamp.
    ///
    /// # Errors
    /// Returns a message naming the offending flag.
    pub fn parse(args: &[String], now: Timestamp) -> Result<Self, String> {
        let (pos, flags) = crate::cli::split_flags(
            args,
            &[
                "--by",
                "--since",
                "--session",
                "--top",
                "--tenant",
                "--drain-window",
                "--drain-multiple",
                "--drain-floor",
            ],
            &["--json", "--switches"],
        )
        .map_err(|e| e.to_string())?;
        if let Some(extra) = pos.first() {
            return Err(format!("unexpected argument {extra:?}"));
        }
        fn num<T: std::str::FromStr>(flag: &str, v: Option<&&str>) -> Result<Option<T>, String> {
            v.map(|v| {
                v.parse()
                    .map_err(|_| format!("{flag}: {v:?} is not a valid number"))
            })
            .transpose()
        }
        let by = flags
            .get("--by")
            .map(|v| match *v {
                "session" => Ok(GroupBy::Session),
                "agent" => Ok(GroupBy::Agent),
                "subagent" => Ok(GroupBy::Subagent),
                "class" => Ok(GroupBy::Class),
                "agent-type" => Ok(GroupBy::AgentType),
                "model" => Ok(GroupBy::Model),
                "key" => Ok(GroupBy::Key),
                other => Err(format!(
                    "--by: {other:?} is not session|agent|subagent|class|agent-type|model|key"
                )),
            })
            .transpose()?;
        let since = flags
            .get("--since")
            .map(|v| parse_since(v, now))
            .transpose()?;
        let default = DrainRule::default();
        let rule = DrainRule {
            window: num("--drain-window", flags.get("--drain-window"))?.unwrap_or(default.window),
            multiple: num("--drain-multiple", flags.get("--drain-multiple"))?
                .unwrap_or(default.multiple),
            floor_usd: num("--drain-floor", flags.get("--drain-floor"))?
                .unwrap_or(default.floor_usd),
        };
        Ok(Self {
            by,
            since,
            session: flags.get("--session").map(|s| (*s).to_owned()),
            top: num("--top", flags.get("--top"))?,
            json: flags.contains_key("--json"),
            tenant: flags.get("--tenant").map(|s| (*s).to_owned()),
            rule,
            switches: flags.contains_key("--switches"),
        })
    }
}

/// Aggregated session-pin switch-penalty data for the `--switches` section (ADR 0020).
#[derive(Debug, Default, Serialize)]
pub struct SwitchSummary {
    /// Total requests where a switch was authorised.
    pub switch_count: u64,
    /// Sum of estimated switch penalties (USD).
    pub estimated_penalty_usd: f64,
    /// Sum of actually-billed switch penalties (USD), only for requests with reconciliation data.
    pub billed_penalty_usd: f64,
    /// Number of receipts that have reconciliation data.
    pub reconciled_count: u64,
    /// Average delta (billed − estimated), only when at least one reconciliation exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_delta_usd: Option<f64>,
}

/// A spend report: groups or a tree, plus the total over every receipt in the window.
#[derive(Debug, Serialize)]
pub struct Report {
    /// Grouping used; `null` for a session tree.
    pub by: Option<GroupBy>,
    /// Session drilled into.
    pub session: Option<String>,
    /// Grouped rows.
    pub groups: Vec<SpendRow>,
    /// Session agent tree.
    pub tree: Vec<TreeRow>,
    /// Rows hidden by `--top` (still in `total`).
    pub omitted: usize,
    /// Every receipt in the window.
    pub total: SpendRow,
    /// Session-pin switch-penalty summary (ADR 0020). Present only when `opts.switches = true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switches: Option<SwitchSummary>,
}

/// Build the report `opts` asks for from a tenant's receipts, oldest first.
#[must_use]
pub fn report(mut traces: Vec<Trace>, opts: &Options) -> Report {
    traces.retain(|t| {
        opts.since.is_none_or(|s| t.ts >= s)
            && opts.session.as_ref().is_none_or(|s| *s == t.session_id)
    });
    let by = opts
        .by
        .or_else(|| opts.session.is_none().then_some(GroupBy::Class));
    let mut groups = by.map_or_else(Vec::new, |by| group(&traces, by, opts.rule));
    let mut rows = if by.is_none() {
        tree(&traces)
    } else {
        Vec::new()
    };
    let top = opts.top.unwrap_or(usize::MAX);
    let omitted = groups.len().saturating_sub(top) + rows.len().saturating_sub(top);
    groups.truncate(top);
    rows.truncate(top);
    let switches = opts.switches.then(|| switch_summary(&traces));
    Report {
        by,
        session: opts.session.clone(),
        groups,
        tree: rows,
        omitted,
        total: total(&traces),
        switches,
    }
}

/// Build the switch-penalty summary from traces.
fn switch_summary(traces: &[Trace]) -> SwitchSummary {
    let mut s = SwitchSummary::default();
    let mut total_delta = 0.0f64;
    for t in traces {
        let Some(pin) = &t.session_pin else {
            continue;
        };
        let Some(sw) = &pin.switch else {
            continue;
        };
        if !sw.decided_switch {
            continue;
        }
        s.switch_count += 1;
        s.estimated_penalty_usd += sw.penalty_usd;
        if let Some(billed) = sw.penalty_billed_usd {
            s.billed_penalty_usd += billed;
            s.reconciled_count += 1;
            total_delta += sw.penalty_delta_usd.unwrap_or(0.0);
        }
    }
    if s.reconciled_count > 0 {
        s.avg_delta_usd = Some(total_delta / s.reconciled_count as f64);
    }
    s
}

/// Session ids and labels are caller-supplied; keep them from driving the terminal.
fn printable(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).collect()
}

/// Render a [`Report`] for humans (`--json` serializes the struct instead).
#[must_use]
pub fn format(r: &Report) -> String {
    if r.total.requests == 0 {
        return "no receipts in this window".to_owned();
    }
    let tok = |n: Option<u64>| n.map_or_else(|| "-".to_owned(), |n| n.to_string());
    let cells = |name: String, row: &SpendRow| {
        vec![
            name,
            row.requests.to_string(),
            format!("{:.4}", row.cost_usd),
            tok(row.input_tokens),
            tok(row.cache_read_tokens),
            tok(row.cache_write_tokens),
            tok(row.output_tokens),
            row.cache_read_share
                .map_or_else(|| "-".to_owned(), |s| format!("{:.1}%", s * 100.0)),
            format!("{:.4}", row.gate_cost_usd),
            row.escalations.to_string(),
            row.ungated.to_string(),
            match row.drain {
                Some(true) => "DRAIN".to_owned(),
                _ => String::new(),
            },
        ]
    };
    let title = match r.by {
        Some(by) => label(&by).unwrap_or_default(),
        None => "agent".to_owned(),
    };
    let mut table = vec![
        [
            title.as_str(),
            "reqs",
            "cost_usd",
            "fresh_in",
            "cache_read",
            "cache_write",
            "output",
            "read_share",
            "gate_usd",
            "esc",
            "ungated",
            "",
        ]
        .map(str::to_owned)
        .to_vec(),
    ];
    table.extend(r.groups.iter().map(|g| cells(printable(&g.key), g)));
    table.extend(r.tree.iter().map(|n| {
        let kind = n
            .agent_type
            .as_ref()
            .map_or_else(String::new, |k| format!(" ({k})"));
        let name = format!("{}{}{kind}", "  ".repeat(n.depth), printable(&n.row.key));
        cells(name, &n.row)
    }));
    table.push(cells("total".to_owned(), &r.total));
    let widths: Vec<usize> = (0..table[0].len())
        .map(|i| {
            table
                .iter()
                .map(|row| row[i].chars().count())
                .max()
                .unwrap_or(0)
        })
        .collect();
    let mut lines: Vec<String> = table
        .iter()
        .map(|row| {
            let mut line = String::new();
            for (i, (cell, w)) in row.iter().zip(&widths).enumerate() {
                let w = *w;
                line.push_str(&if i == 0 {
                    format!("{cell:<w$}")
                } else {
                    format!("  {cell:>w$}")
                });
            }
            line.trim_end().to_owned()
        })
        .collect();
    if let Some(s) = &r.session {
        lines.insert(0, format!("session {}", printable(s)));
    }
    if r.total.cost_not_recorded > 0 {
        lines.push(crate::relay::cost_unknown_text(r.total.cost_not_recorded));
    }
    if r.omitted > 0 {
        lines.push(format!(
            "({} more rows not shown; total includes them)",
            r.omitted
        ));
    }
    lines.join("\n")
}

/// The panel's two tables, from receipts in any order.
#[derive(Debug, Serialize)]
pub(crate) struct PanelReport {
    receipts: usize,
    by_class: Vec<SpendRow>,
    top_sessions: Vec<SpendRow>,
}

pub(crate) fn panel_report(mut traces: Vec<Trace>) -> PanelReport {
    // The store pages newest first; the drain windows need oldest first.
    traces.reverse();
    let rule = DrainRule::default();
    let mut top_sessions = group(&traces, GroupBy::Session, rule);
    top_sessions.truncate(PANEL_SESSIONS);
    PanelReport {
        receipts: traces.len(),
        by_class: group(&traces, GroupBy::Class, rule),
        top_sessions,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use firstpass_core::{GENESIS_HASH, canonical_json, record_hash, verify_chain};
    use serde_json::{Value, json};

    /// `(model, provider, [fresh, cache_read, cache_write, output], cost)`.
    type Call<'a> = (&'a str, &'a str, [u64; 4], f64);

    fn receipt(session: &str, features: Value, calls: &[Call<'_>], gate_usd: f64) -> Trace {
        let attempts: Vec<Value> = calls
            .iter()
            .enumerate()
            .map(|(rung, (model, provider, t, cost))| {
                json!({ "rung": rung, "model": model, "provider": provider,
                    "in_tokens": t[0], "cache_read_tokens": t[1], "cache_write_tokens": t[2],
                    "out_tokens": t[3], "cost_usd": cost, "latency_ms": 1, "gates": [],
                    "verdict": "pass" })
            })
            .collect();
        let cost = calls.iter().map(|c| c.3).sum::<f64>() + gate_usd;
        let mut f = json!({ "version": 4, "task_kind": "other", "prompt_token_bucket": 1,
            "tool_count": 0, "has_images": false, "session_failure_count": 0, "hour_bucket": 0 });
        for (k, v) in features.as_object().unwrap() {
            f[k] = v.clone();
        }
        serde_json::from_value(json!({
            "trace_id": uuid::Uuid::now_v7(), "prev_hash": GENESIS_HASH, "tenant_id": "default",
            "session_id": session, "ts": "2026-12-01T00:00:00Z", "mode": "observe",
            "policy": { "id": "p" },
            "request": { "api": "anthropic.messages", "prompt_hash": "h", "features": f },
            "attempts": attempts,
            "final": { "served_rung": calls.len().checked_sub(1), "served_from": "attempt",
                "total_cost_usd": cost, "gate_cost_usd": gate_usd, "total_latency_ms": 1,
                "escalations": calls.len().saturating_sub(1),
                "counterfactual_baseline_usd": cost, "savings_usd": 0.0 }
        }))
        .unwrap()
    }

    const HAIKU: &str = "anthropic/claude-haiku-4-5";
    const OPUS: &str = "anthropic/claude-opus-4-8";

    fn call(model: &str, cost: f64) -> Call<'_> {
        (model, "anthropic", [10, 80, 10, 5], cost)
    }

    fn fixture() -> Vec<Trace> {
        let mut keyed = receipt(
            "s1",
            json!({ "request_class": "main", "agent": "claude-code" }),
            &[call(OPUS, 1.0)],
            0.0,
        );
        keyed.key_id = Some("vk_1".to_owned());
        vec![
            keyed,
            receipt(
                "s1",
                json!({ "request_class": "subagent", "agent": "claude-code", "subagent": "tester",
                    "agent_type": "Explore".to_lowercase(), "agent_id": "a1" }),
                &[call(HAIKU, 0.1), call(OPUS, 0.5)],
                0.05,
            ),
            receipt(
                "s2",
                json!({ "request_class": "compaction", "agent": "codex" }),
                &[call(HAIKU, 0.2)],
                0.0,
            ),
        ]
    }

    /// Fill a temp store the way the proxy does, then read it back the way the CLI does.
    async fn through_store(traces: Vec<Trace>) -> Vec<Trace> {
        let db = std::env::temp_dir().join(format!("firstpass-spend-{}.db", uuid::Uuid::now_v7()));
        let (tx, handle) = crate::store::open(&db).unwrap();
        for t in traces {
            tx.send(t).await.unwrap();
        }
        drop(tx);
        handle.await.unwrap();
        let loaded = crate::store::load_tenant_traces(&db, "default").unwrap();
        let _ = std::fs::remove_file(&db);
        loaded
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn keys(traces: &[Trace], by: GroupBy) -> Vec<(String, u64, f64)> {
        group(traces, by, DrainRule::default())
            .into_iter()
            .map(|r| (r.key, r.requests, (r.cost_usd * 100.0).round() / 100.0))
            .collect()
    }

    #[tokio::test]
    async fn every_grouping_is_correct_and_reconciles_with_the_receipts() {
        let traces = through_store(fixture()).await;
        let want = |rows: &[(&str, u64, f64)]| -> Vec<(String, u64, f64)> {
            rows.iter().map(|r| (r.0.to_owned(), r.1, r.2)).collect()
        };
        for (by, rows) in [
            (GroupBy::Session, want(&[("s1", 2, 1.65), ("s2", 1, 0.2)])),
            (
                GroupBy::Agent,
                want(&[("claude-code", 2, 1.65), ("codex", 1, 0.2)]),
            ),
            (
                GroupBy::Subagent,
                want(&[("-", 2, 1.2), ("tester", 1, 0.65)]),
            ),
            (
                GroupBy::Class,
                want(&[
                    ("main", 1, 1.0),
                    ("subagent", 1, 0.65),
                    ("compaction", 1, 0.2),
                ]),
            ),
            (
                GroupBy::AgentType,
                want(&[("-", 2, 1.2), ("explore", 1, 0.65)]),
            ),
            // The escalated receipt counts once (under opus, which served it, with the gate
            // cost); haiku keeps the money its failed attempt burned.
            (GroupBy::Model, want(&[(OPUS, 2, 1.55), (HAIKU, 1, 0.3)])),
            (GroupBy::Key, want(&[("vk_1", 1, 1.0), ("-", 2, 0.85)])),
        ] {
            assert_eq!(keys(&traces, by), rows, "{by:?}");
            let groups = group(&traces, by, DrainRule::default());
            let sum_f = |f: fn(&SpendRow) -> f64| groups.iter().map(f).sum::<f64>();
            let sum_u = |f: fn(&SpendRow) -> u64| groups.iter().map(f).sum::<u64>();
            let cost = traces.iter().map(|t| t.final_.total_cost_usd).sum::<f64>();
            assert!(close(sum_f(|r| r.cost_usd), cost), "{by:?}");
            assert!(close(sum_f(|r| r.gate_cost_usd), 0.05), "{by:?}");
            assert_eq!(sum_u(|r| r.requests), 3, "{by:?}");
            assert_eq!(sum_u(|r| r.escalations), 1, "{by:?}");
            assert_eq!(sum_u(|r| r.ungated), 3, "{by:?}");
            assert_eq!(sum_u(|r| r.input_tokens.unwrap_or(0)), 40, "{by:?}");
            assert_eq!(sum_u(|r| r.cache_read_tokens.unwrap_or(0)), 320, "{by:?}");
            assert_eq!(sum_u(|r| r.cache_write_tokens.unwrap_or(0)), 40, "{by:?}");
            assert_eq!(sum_u(|r| r.output_tokens.unwrap_or(0)), 20, "{by:?}");
        }
        let all = total(&traces);
        assert!(close(all.cost_usd, 1.85));
        assert!(close(all.cache_read_share.unwrap(), 0.8));
    }

    /// The 0 of a batch or a background response is not a cost: spend, savings and the scorecard all say so, in text and JSON.
    #[test]
    fn a_cost_that_was_not_recorded_is_counted_apart_from_spend_in_every_report() {
        use crate::{cli, scorecard};
        let mut batch = fixture().remove(0);
        batch.mode = firstpass_core::Mode::Observe;
        batch.ungated_reason = Some("batch_cost_unknown".to_owned());
        batch.final_.total_cost_usd = 0.0;
        let mut background = batch.clone();
        background.ungated_reason = Some("background_cost_unknown".to_owned());
        for (n, line) in [
            (0, None),
            (
                1,
                Some("1 batch or background submission, cost not recorded"),
            ),
            (
                2,
                Some("2 batch or background submissions, cost not recorded"),
            ),
        ] {
            let mut traces = vec![fixture().remove(0)];
            traces.extend([&background, &batch].into_iter().take(n).cloned());
            let mut said = Vec::new();
            for by in [GroupBy::Agent, GroupBy::Model, GroupBy::Session] {
                let r = report(
                    traces.clone(),
                    &Options {
                        by: Some(by),
                        ..Options::default()
                    },
                );
                let v = serde_json::to_value(&r).unwrap();
                said.push((format(&r), v["total"]["cost_not_recorded"].clone()));
            }
            let s = cli::summarize_savings(&traces);
            let v = serde_json::to_value(&s).unwrap();
            said.push((cli::format_savings(&s), v["cost_not_recorded"].clone()));
            let c = scorecard::Scorecard::from_traces(traces, &scorecard::Options::default());
            let v = serde_json::to_value(&c).unwrap();
            said.push((c.render(), v["savings"]["cost_not_recorded"].clone()));
            for (text, json) in said {
                assert_eq!(json, n, "{text}");
                match line {
                    Some(line) => assert!(text.contains(line), "{text}"),
                    None => assert!(!text.contains("cost not recorded"), "{text}"),
                }
            }
        }
    }

    #[test]
    fn a_gated_or_cached_answer_is_not_counted_ungated() {
        let base = receipt("s", json!({}), &[call(HAIKU, 0.1)], 0.0);
        let mut gated = base.clone();
        gated.attempts[0].gates = vec![
            serde_json::from_value(
                json!({ "gate_id": "g", "verdict": "pass", "cost_usd": 0.0, "ms": 1 }),
            )
            .unwrap(),
        ];
        let mut cached = base.clone();
        cached.attempts.clear();
        cached.final_.served_from = ServedFrom::Cache;
        assert_eq!(total(&[gated.clone(), cached]).ungated, 0);
        gated.ungated_reason = Some("no_gate_ran".to_owned());
        assert_eq!(total(&[base, gated]).ungated, 2);
    }

    #[test]
    fn a_counter_the_provider_did_not_report_is_null_not_zero() {
        let row = |provider: &'static str, t: [u64; 4]| {
            total(&[receipt("s", json!({}), &[("m", provider, t, 0.1)], 0.0)])
        };
        // Anthropic reports both cache counters, so zero is a real zero.
        let a = row("anthropic", [10, 0, 0, 5]);
        assert_eq!(
            (a.cache_read_tokens, a.cache_write_tokens),
            (Some(0), Some(0))
        );
        assert_eq!(a.cache_read_share, Some(0.0));
        // OpenAI-style never reports writes, and a zero read is indistinguishable from absent.
        let o = row("openai", [10, 0, 0, 5]);
        assert_eq!((o.cache_read_tokens, o.cache_write_tokens), (None, None));
        assert_eq!(o.cache_read_share, None);
        let o = row("openai", [10, 30, 0, 5]);
        assert_eq!(
            (o.cache_read_tokens, o.cache_write_tokens),
            (Some(30), None)
        );
        assert_eq!(o.cache_read_share, Some(0.75));
        // No usage at all: every column is unknown.
        let none = row("anthropic", [0, 0, 0, 0]);
        assert_eq!((none.input_tokens, none.output_tokens), (None, None));
        let v = serde_json::to_value(&none).unwrap();
        assert!(v["cache_read_tokens"].is_null());
        // A non-reporter in the group does not dilute the read share.
        let mixed = total(&[
            receipt(
                "s",
                json!({}),
                &[("m", "openai", [1000, 0, 0, 1], 0.1)],
                0.0,
            ),
            receipt("s", json!({}), &[call(HAIKU, 0.1)], 0.0),
        ]);
        assert_eq!(mixed.cache_read_share, Some(0.8));
    }

    #[test]
    fn the_session_tree_nests_agents_and_orders_by_subtree_cost() {
        let t = |id: Option<&str>, parent: Option<&str>, cost| {
            let mut f = json!({});
            if let Some(id) = id {
                f["agent_id"] = id.into();
            }
            if let Some(p) = parent {
                f["parent_agent_id"] = p.into();
            }
            receipt("s", f, &[call(HAIKU, cost)], 0.0)
        };
        let traces = vec![
            t(None, None, 0.1),
            t(Some("cheap"), None, 0.5),
            t(Some("boss"), None, 0.2),
            t(Some("worker"), Some("boss"), 2.0),
            t(Some("worker"), Some("boss"), 1.0),
            t(Some("orphan"), Some("never-seen"), 0.3),
            // Hostile: a parent cycle and a self-parent must still appear exactly once.
            t(Some("x"), Some("y"), 0.02),
            t(Some("y"), Some("x"), 0.01),
            t(Some("me"), Some("me"), 0.05),
        ];
        let rows = tree(&traces);
        let shape: Vec<_> = rows.iter().map(|n| (n.depth, n.row.key.as_str())).collect();
        assert_eq!(
            shape,
            [
                (0, "main"),
                (1, "boss"),
                (2, "worker"),
                (1, "cheap"),
                (1, "orphan"),
                (1, "me"),
                (0, "x"),
                (1, "y"),
            ]
        );
        assert_eq!(rows[2].row.requests, 2);
        assert!(
            close(rows[1].row.cost_usd, 0.2),
            "own spend, not the subtree"
        );
        assert!(close(
            rows.iter().map(|n| n.row.cost_usd).sum::<f64>(),
            total(&traces).cost_usd
        ));
        // A session with agents but no main-loop request still lists them.
        assert_eq!(tree(&[t(Some("solo"), None, 1.0)])[0].depth, 0);
    }

    #[test]
    fn drain_table() {
        let rule = DrainRule {
            window: 2,
            multiple: 3.0,
            floor_usd: 0.5,
        };
        for (name, costs, want) in [
            ("steady", vec![1.0; 10], false),
            ("5x jump", vec![0.2, 0.2, 0.2, 0.2, 1.0, 1.0], true),
            ("exactly 3x", vec![0.5, 0.5, 0.5, 0.5, 1.5, 1.5], true),
            ("just under 3x", vec![0.5, 0.5, 0.5, 0.5, 1.4, 1.4], false),
            (
                "tiny, under floor",
                vec![0.001, 0.001, 0.001, 0.001, 0.1, 0.1],
                false,
            ),
            ("one baseline window", vec![0.1, 0.1, 5.0, 5.0], false),
            (
                "median ignores one earlier spike",
                vec![0.1, 0.1, 9.0, 9.0, 0.1, 0.1, 1.0, 1.0],
                true,
            ),
            ("free so far", vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0], true),
            // The oldest, incomplete window is dropped.
            (
                "partial oldest",
                vec![9.0, 0.2, 0.2, 0.2, 0.2, 1.0, 1.0],
                true,
            ),
            ("empty", vec![], false),
        ] {
            assert_eq!(drain_fires(&costs, rule), want, "{name}");
        }
        let zero_floor = DrainRule {
            floor_usd: 0.0,
            ..rule
        };
        assert!(!drain_fires(&[0.0; 8], zero_floor), "free is not a drain");
        assert!(!drain_fires(&[1.0; 8], DrainRule { window: 0, ..rule }));
    }

    #[test]
    fn a_live_drain_alerts_once_and_sessions_are_bounded() {
        let rule = DrainRule {
            window: 1,
            multiple: 3.0,
            floor_usd: 0.5,
        };
        let mut live = LiveDrain::default();
        let key = || ("t".to_owned(), "s".to_owned());
        let started: Vec<bool> = [0.1, 0.1, 1.0, 9.0, 0.1]
            .map(|c| live.observe(key(), c, rule))
            .to_vec();
        assert_eq!(started, [false, false, true, false, false]);
        for i in 0..LIVE_SESSIONS + 5 {
            live.observe(("t".to_owned(), i.to_string()), 0.1, rule);
        }
        assert_eq!(live.sessions.len(), LIVE_SESSIONS);
        for _ in 0..50 {
            live.observe(key(), 0.1, rule);
        }
        assert_eq!(live.sessions[&key()].0.len(), BASELINE_WINDOWS + 1);
    }

    #[test]
    fn session_and_top_and_since_narrow_the_report() {
        let now: Timestamp = "2026-12-02T00:00:00Z".parse().unwrap();
        let parse = |a: &str| {
            let args: Vec<String> = a.split_whitespace().map(str::to_owned).collect();
            Options::parse(&args, now)
        };
        let traces = fixture();
        let r = report(traces.clone(), &parse("--top 1").unwrap());
        assert_eq!(
            (r.by, r.groups.len(), r.omitted),
            (Some(GroupBy::Class), 1, 2)
        );
        assert!(
            close(r.total.cost_usd, 1.85),
            "--top never changes the total"
        );

        let r = report(traces.clone(), &parse("--session s1").unwrap());
        assert!(r.groups.is_empty() && r.tree.len() == 2);
        assert!(close(r.total.cost_usd, 1.65));
        let r = report(traces.clone(), &parse("--session s1 --by model").unwrap());
        assert!(r.tree.is_empty() && r.groups.len() == 2);

        for (since, requests) in [
            ("2d", 3),
            ("1h", 0),
            ("2026-12-01T00:00:00Z", 3),
            ("2026-12-01T00:00:01Z", 0),
        ] {
            let opts = parse(&format!("--since {since}")).unwrap();
            assert_eq!(
                report(traces.clone(), &opts).total.requests,
                requests,
                "{since}"
            );
        }
        for bad in [
            "--since soon",
            "--by cost",
            "--top x",
            "--bogus",
            "stray",
            "--session",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        let rule = parse("--drain-window 3 --drain-multiple 2 --drain-floor 0.1")
            .unwrap()
            .rule;
        assert_eq!((rule.window, rule.multiple, rule.floor_usd), (3, 2.0, 0.1));
    }

    #[test]
    fn session_rows_carry_the_drain_flag() {
        let mut traces = Vec::new();
        for (session, last) in [("calm", 0.1), ("hot", 2.0)] {
            for i in 0..6 {
                let cost = if i < 4 { 0.1 } else { last };
                traces.push(receipt(session, json!({}), &[call(HAIKU, cost)], 0.0));
            }
        }
        let rule = DrainRule {
            window: 2,
            ..DrainRule::default()
        };
        let flags: Vec<_> = group(&traces, GroupBy::Session, rule)
            .into_iter()
            .map(|r| (r.key, r.drain))
            .collect();
        assert_eq!(
            flags,
            [
                ("hot".to_owned(), Some(true)),
                ("calm".to_owned(), Some(false))
            ]
        );
        assert_eq!(group(&traces, GroupBy::Class, rule)[0].drain, None);
    }

    #[test]
    fn text_output_shows_dashes_and_strips_control_characters() {
        let t = receipt(
            "a\u{1b}[2Jb",
            json!({}),
            &[("m", "openai", [7, 0, 0, 3], 0.25)],
            0.0,
        );
        let opts = Options::parse(&["--by".into(), "session".into()], Timestamp::now()).unwrap();
        let out = format(&report(vec![t], &opts));
        assert!(!out.contains('\u{1b}'), "{out:?}");
        let row = out.lines().nth(1).unwrap();
        assert_eq!(
            row.split_whitespace().collect::<Vec<_>>(),
            [
                "a[2Jb", "1", "0.2500", "7", "-", "-", "3", "-", "0.0000", "0", "1"
            ],
        );
        assert_eq!(
            format(&report(Vec::new(), &opts)),
            "no receipts in this window"
        );
    }

    /// A receipt sealed before agent ids existed loads, re-derives the same hash and chains.
    #[tokio::test]
    async fn receipts_without_agent_ids_still_load_and_verify() {
        let old = receipt(
            "s",
            json!({ "agent": "claude-code" }),
            &[call(HAIKU, 0.1)],
            0.0,
        );
        let bytes = canonical_json(&serde_json::to_value(&old).unwrap());
        assert!(!format!("{bytes:?}").contains("agent_id"));
        let sealed = record_hash(&old).unwrap();
        let mut next = receipt("s", json!({ "agent_id": "a1" }), &[call(HAIKU, 0.1)], 0.0);
        next.prev_hash.clone_from(&sealed);
        let loaded = through_store(vec![old, next]).await;
        assert_eq!(record_hash(&loaded[0]).unwrap(), sealed);
        assert_eq!(loaded[0].request.features.agent_id, None);
        assert_eq!(loaded[1].request.features.agent_id.as_deref(), Some("a1"));
        verify_chain(&loaded, GENESIS_HASH).unwrap();
    }

    // ── switch_summary tests (ADR 0020) ──────────────────────────────────────────────────────

    /// Helper: build a trace with a `session_pin` carrying decided switch arithmetic.
    fn pin_receipt(
        session: &str,
        decided_switch: bool,
        penalty_usd: f64,
        billed_usd: Option<f64>,
    ) -> Trace {
        use firstpass_core::switch::BreakEven;
        use firstpass_core::trace::{PinRule, SessionPinDecision, SwitchArithmetic};
        let mut t = receipt(session, json!({}), &[call(HAIKU, 0.1)], 0.0);
        t.session_pin = Some(SessionPinDecision {
            rule: if decided_switch {
                PinRule::Downgrade
            } else {
                PinRule::Stay
            },
            pinned_before: Some(OPUS.to_owned()),
            pinned_after: HAIKU.to_owned(),
            switch: Some(SwitchArithmetic {
                cached_tokens: 50_000.0,
                new_tokens_per_call: 1_000.0,
                output_tokens_per_call: 500.0,
                from_input_per_mtok: 15.0,
                to_input_per_mtok: 1.0,
                penalty_usd,
                per_call_saving_usd: 0.01,
                break_even_calls: BreakEven::After(5.0),
                expected_remaining_calls: 10.0,
                expected_remaining_calls_basis: "config_override".to_owned(),
                safety_margin: 0.5,
                decided_switch,
                penalty_billed_usd: billed_usd,
                penalty_delta_usd: billed_usd.map(|b| b - penalty_usd),
            }),
        });
        t
    }

    /// `switch_summary` counts only `decided_switch = true` entries.
    #[test]
    fn switch_summary_counts_only_decided_switches() {
        let traces = vec![
            pin_receipt("s1", true, 0.01, None),
            pin_receipt("s1", true, 0.02, None),
            pin_receipt("s2", false, 0.03, None), // stay — must not be counted
            receipt("s3", json!({}), &[call(HAIKU, 0.1)], 0.0), // no session_pin at all
        ];
        let opts = Options::parse(&["--switches".into()], jiff::Timestamp::now()).unwrap();
        let r = report(traces, &opts);
        let sw = r.switches.expect("--switches must produce a SwitchSummary");
        assert_eq!(sw.switch_count, 2, "only decided switches count");
        assert!((sw.estimated_penalty_usd - 0.03).abs() < 1e-12);
        assert_eq!(sw.reconciled_count, 0, "no billed data");
        assert!(sw.avg_delta_usd.is_none(), "no avg when no reconciliation");
    }

    /// `switch_summary` computes reconciliation correctly from billed data.
    #[test]
    fn switch_summary_reconciles_billed_vs_estimated() {
        let traces = vec![
            pin_receipt("s1", true, 0.010, Some(0.012)), // delta = +0.002
            pin_receipt("s1", true, 0.020, Some(0.018)), // delta = -0.002
        ];
        let opts = Options::parse(&["--switches".into()], jiff::Timestamp::now()).unwrap();
        let r = report(traces, &opts);
        let sw = r.switches.unwrap();
        assert_eq!(sw.switch_count, 2);
        assert!((sw.estimated_penalty_usd - 0.030).abs() < 1e-12);
        assert!((sw.billed_penalty_usd - 0.030).abs() < 1e-12);
        assert_eq!(sw.reconciled_count, 2);
        // avg_delta = (0.002 + (-0.002)) / 2 = 0.0
        assert!(
            sw.avg_delta_usd.is_some_and(|d| d.abs() < 1e-12),
            "avg_delta must be 0"
        );
    }

    /// `--switches` absent → `report.switches` is `None`.
    #[test]
    fn switch_summary_absent_without_flag() {
        let traces = vec![pin_receipt("s1", true, 0.01, None)];
        let opts = Options::parse(&[], jiff::Timestamp::now()).unwrap();
        let r = report(traces, &opts);
        assert!(r.switches.is_none(), "--switches absent → None");
    }
}

//! `firstpass` — the unified CLI (SPEC §7.3/§7.4): start the proxy, validate a setup, or read the
//! audit trail. Every subcommand reads the same environment as the server, so onboarding is one
//! `base_url` swap and offboarding is one `unset`.

use firstpass_core::{
    Checkpoint, CheckpointStatus, ReplicaChain, ReplicaRef, RoutingMode, SetProblem,
    TOOL_RECEIPT_CHAIN, check_replica_set, split_replica_id, trace_chain_name,
};
use firstpass_proxy::calibrate::{
    calibrate_from_store, calibrate_from_store_eprocess, calibrate_from_store_ltt,
};
use firstpass_proxy::ope::{CandidatePolicy, ips_from_store, ope_from_store};
use firstpass_proxy::{ProxyConfig, cli, run, store};

/// One-line blurb shown when `firstpass` is run with no arguments.
const START_HERE: &str = "\
firstpass — route every LLM call to the cheapest model that provably passes, with a receipt.

  firstpass demo             try it with no key: one gated request and its receipt
  firstpass onboard          show the setup plan for this machine (changes nothing)
  firstpass onboard --apply  write firstpass.toml, start the proxy, run a self-test
  firstpass launch claude    start your agent through the proxy (also: codex, gemini, aider)
  firstpass spend            what each session, agent and model cost
  firstpass offboard         undo it: remove the shell line and stop the proxy

Run `firstpass --help` for all commands.";

const HELP: &str = "\
firstpass — the cheapest model that provably passes, with a receipt for every call.

START:
    firstpass onboard [--apply]   detect your setup, write firstpass.toml, start the proxy.
        [--provider anthropic|openai|google|local] [--shape json|code|prose|mixed]
        [--mode observe|enforce]  set answers without prompting (safe for scripted / agent use)
        [--yes] [--no-config]     skip confirmations / skip config generation
        [--preset coding-agent]   coding-agent config (Claude Code or Codex; auto-detected)
    firstpass provider list | add <preset> | test <name-or-url>
                                  plug in a local or other host: print its config block, and
                                  check that the host answers
    firstpass models [--provider NAME] | check <provider/model> [--json]
                                  models with a known price, and where each price came from
    firstpass offboard            undo: strip the rc line, stop the proxy, print the unset
    firstpass doctor              validate config, provider key, and gate binaries
    firstpass upgrade             upgrade in place, or print the install command

RUN:
    firstpass up                  start the proxy (serves until Ctrl-C)
    firstpass launch <agent> [-- args…]
                                  start a coding agent already pointed here (claude, codex,
                                  gemini, aider, or openai -- <cmd>); refuses if no proxy
                                  is listening
    firstpass kiosk               one keypress: write config, route one REAL request, receipt
    firstpass demo                keyless: run one gated decision with a mock upstream
    firstpass handshake           JSON: keys found, config, keyless self-test, env vars to set

SEE:
    firstpass trace [--limit N]   recent audit traces as JSON lines (default 20)
    firstpass scorecard [--since 7d|<RFC3339>] [--route N] [--json] [--tenant ID]
                                  is this working for me? savings, escalations, gates,
                                  measured wrong answers, overhead, and a verdict
    firstpass savings [--json]    spend vs always-top-model, from your receipts
    firstpass spend [--by session|agent|subagent|class|agent-type|model|key]
                    [--since 7d|<RFC3339>] [--session ID] [--top N] [--json]
                    [--drain-window N] [--drain-multiple X] [--drain-floor USD]
    firstpass latency [--json]    time this proxy adds, per-route gate/TTFB/escalation split
    firstpass evals [--json]      per-gate verdict rates + escalation + serve-by-rung
    firstpass explain <trace-id> [--json]  why one routing decision went the way it did
    firstpass modes               routing-mode profiles, what each sets, and honest tradeoffs

PROVE:
    firstpass checkpoint [--json]  print each chain's head (publish somewhere you don't control alone)
    firstpass verify [--file [ID=]F]... [--json] [--checkpoint LINE|FILE]...
                                   re-derive the receipt hash chain; exit 1 broken, 2 bad input
    firstpass export [--out F] [--format rl]  sealed receipt log as JSONL, or RL training rows
    firstpass calibrate [--method ltt|conformal|eprocess] [--alpha A] [--delta D] [--min-n N]
    firstpass predictor-eval [--json] [--lr L] [--l2 R]
    firstpass ope --config <candidate.toml>  evaluate a candidate policy before enforcing
    firstpass experiment [--json] [--tenant ID]  certified model selection live results

ADVANCED:
    firstpass key <subcommand>    virtual keys: create, revoke, list, import (run `firstpass key`)
    firstpass store stats         row count, oldest/newest timestamp, chain head, DB size
    firstpass mcp-repin <server>  MCP gateway: accept a server's changed tools (several replicas)
    firstpass mcp                 MCP over stdio (agent reads traces + submits feedback)
    firstpass --help | --version

ENVIRONMENT (shared by every subcommand):
    FIRSTPASS_MODE=observe|enforce       FIRSTPASS_BIND=127.0.0.1:8080
    FIRSTPASS_MODE_PROFILE=balanced|...  global routing-mode preset (default: balanced)
    FIRSTPASS_CONFIG=./firstpass.toml (or FIRSTPASS_CONFIG_TOML=<inline>)
    FIRSTPASS_DB=./firstpass.db          RUST_LOG=info

Point your agent at it:  export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
Offboard any time:       unset ANTHROPIC_BASE_URL";

/// Every subcommand that recognises `--help` / `-h` returns its own brief usage.
fn subcommand_help(cmd: &str) -> Option<&'static str> {
    match cmd {
        "onboard" => Some(
            "firstpass onboard [--apply] [--json] [--yes] [--no-config]\n\
             \x20   [--provider anthropic|openai|google|local]\n\
             \x20   [--shape json|code|prose|mixed]\n\
             \x20   [--mode observe|enforce]\n\
             \x20   [--preset coding-agent]\n\
             \n\
             Detect your environment, write firstpass.toml, start the proxy, wire your shell.\n\
             Default is a dry run — nothing is changed until --apply.\n\
             Auto-detects the claude or codex CLI and chooses the coding-agent preset.\n\
             All flags work non-interactively; safe to call from a script or another agent.",
        ),
        "offboard" => Some(
            "firstpass offboard\n\
             \n\
             Remove the ANTHROPIC_BASE_URL line from your shell rc and stop the proxy\n\
             that onboard started. Prints the manual unset command for the current shell.",
        ),
        "doctor" => Some(
            "firstpass doctor [--json]\n\
             \n\
             Check config, provider key presence, gate binaries, and proxy reachability.\n\
             Each failed check prints the exact command to fix it.\n\
             Exits 0 when all checks pass, 1 when any check fails.",
        ),
        "up" => Some(
            "firstpass up\n\
             \n\
             Start the proxy; serves until Ctrl-C.\n\
             Reads FIRSTPASS_CONFIG (path or FIRSTPASS_CONFIG_TOML for inline TOML),\n\
             FIRSTPASS_BIND (default 127.0.0.1:8080), and RUST_LOG.",
        ),
        "launch" => Some(
            "firstpass launch <agent> [-- args…]\n\
             \n\
             Start a coding agent already pointed at this proxy.\n\
             Agents: claude, codex, gemini, aider, openai.\n\
             Refuses if no proxy is listening on FIRSTPASS_BIND.",
        ),
        "provider" => Some(firstpass_proxy::provider_cli::USAGE),
        "models" => Some(firstpass_proxy::models::USAGE),
        "kiosk" => Some(
            "firstpass kiosk\n\
             \n\
             Interactive one-press setup: detect key, write config, route one real request,\n\
             print the receipt. Falls through to the keyless demo when no key is set.",
        ),
        "handshake" => Some(
            "firstpass handshake\n\
             \n\
             Print a JSON document: provider keys found (by name only, never value),\n\
             the config that would run, a keyless self-test of the whole path,\n\
             and the env vars to set and to unset.",
        ),
        "demo" => Some(
            "firstpass demo\n\
             \n\
             No keys, no config: run one gated decision with a local mock upstream\n\
             and print the receipt.",
        ),
        "trace" => Some(
            "firstpass trace [--limit N]\n\
             \n\
             Print the N most recent audit traces as JSON lines. Default 20.",
        ),
        "savings" => Some(
            "firstpass savings [--json]\n\
             \n\
             Spend vs the always-top-model counterfactual, computed from your own receipts.",
        ),
        "spend" => Some(
            "firstpass spend [--by session|agent|subagent|class|agent-type|model|key]\n\
             \x20              [--since 7d|<RFC3339>] [--session ID] [--top N] [--json]\n\
             \x20              [--drain-window N] [--drain-multiple X] [--drain-floor USD]\n\
             \n\
             Who burned the tokens: cost and cache read/write split per group.\n\
             --session alone prints that session's agent tree.",
        ),
        "verify" => Some(
            "firstpass verify [--file [ID=]F]... [--json] [--checkpoint LINE|FILE]...\n\
             \n\
             Re-derive the receipt hash chain independently. Exit codes:\n\
             0 OK · 1 chain broken, or one replica's chain given twice or mixed with another's\n\
             2 bad input · 3 truncated · 4 rewritten since checkpoint · 5 a replica's chain missing\n\
             \n\
             With replicas, give --file once per replica's export and --checkpoint a file with one\n\
             line per replica. An export with no receipts needs a name: --file fp-2=empty.jsonl",
        ),
        "checkpoint" => Some(
            "firstpass checkpoint [--json]\n\
             \n\
             Print each chain's head hash. Publish this somewhere you do not control alone\n\
             so a future `firstpass verify --checkpoint` can detect tampering.",
        ),
        "export" => Some(
            "firstpass export [--out F] [--format rl]\n\
             \n\
             Write the sealed receipt log as JSONL (hand to an auditor), or with\n\
             --format rl as flat training rows carrying the logged propensity.",
        ),
        "calibrate" => Some(
            "firstpass calibrate [--method ltt|conformal|eprocess]\n\
             \x20                 [--alpha A] [--delta D] [--min-n N]\n\
             \n\
             Recalibrate the serving threshold from deferred feedback.\n\
             Default method: conformal. ltt = Learn-then-Test/RCPS.\n\
             eprocess = anytime-valid, holds at every round under drift.",
        ),
        "latency" => Some(
            "firstpass latency [--json]\n\nTime this proxy adds, per-route gate/TTFB/escalation split.",
        ),
        "evals" => Some(
            "firstpass evals [--json]\n\nPer-gate verdict rates, escalation, and serve-by-rung from receipts.",
        ),
        "predictor-eval" => Some(
            "firstpass predictor-eval [--json] [--lr L] [--l2 R]\n\nPrequential AUC/Brier of the per-query P(pass) predictor.",
        ),
        "explain" => Some(
            "firstpass explain <trace-id> [--json]\n\nWhy one routing decision went the way it did.",
        ),
        "ope" => Some(
            "firstpass ope --config <candidate.toml> [--db <path>] [--tenant <id>]\n\
             firstpass ope --start-rung N [--json] [--db <path>] [--tenant <id>]\n\
             \n\
             Evaluate a candidate policy against logged traffic before enforcing it.",
        ),
        "experiment" => Some(
            "firstpass experiment [--json] [--tenant ID]\n\
             \n\
             Certified model selection: per route with a [route.challenger],\n\
             the live non-inferiority test (certified/halted/undecided),\n\
             each arm's success rate and $/request, and what to do next.",
        ),
        "modes" => Some(
            "firstpass modes\n\nList routing-mode profiles, what each sets, and honest tradeoffs.",
        ),
        "key" => Some(
            "firstpass key team-budget|create|revoke|list|import|forget-replica [flags]\n\
             \n\
             Virtual keys (operator-only). Run `firstpass key` for subcommand usage.",
        ),
        "mcp-repin" => Some(
            "firstpass mcp-repin <server_id>\n\n\
             MCP gateway on several replicas: accept a server's tools as they are now. Pins are kept\n\
             in FIRSTPASS_REDIS_URL and outlive a restart. Clients must list the tools again.\n\
             Without FIRSTPASS_REDIS_URL, restart the proxy instead.",
        ),
        "mcp" => {
            Some("firstpass mcp\n\nServe MCP over stdio. Agents read traces and submit feedback.")
        }
        "upgrade" => Some(
            "firstpass upgrade\n\nUpgrade in place, or print the exact command for how this copy was installed.",
        ),
        _ => None,
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    // No args → short "start here" rather than the wall of --help.
    if cmd.is_empty() {
        println!("{START_HERE}");
        return Ok(());
    }
    // Subcommand --help / -h: answered without running anything.
    let wants_help = args.get(2).map(String::as_str) == Some("--help")
        || args.get(2).map(String::as_str) == Some("-h");
    if wants_help && let Some(text) = subcommand_help(cmd) {
        println!("{text}");
        return Ok(());
    }
    match cmd {
        "up" => {
            run::init_tracing();
            run::serve(ProxyConfig::from_env()?).await
        }
        "demo" => firstpass_proxy::demo::run().await,
        "kiosk" => firstpass_proxy::kiosk::run().await,
        "handshake" => {
            // Agent-native: JSON on stdout, nothing else, always exit 0 with a readable document.
            let doc = firstpass_proxy::kiosk::handshake().await;
            println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
            Ok(())
        }
        "launch" => firstpass_proxy::launch::run(&args[2..]).await,
        "provider" => cmd_provider(&args[2..]).await,
        "models" => cmd_models(&args[2..]),
        "upgrade" => cmd_upgrade(),
        "onboard" => cmd_onboard(args.iter().any(|a| a == "--apply")).await,
        "offboard" => cmd_offboard(),
        "doctor" => cmd_doctor(),
        "trace" => cmd_trace(&args),
        "savings" => cmd_savings(&args),
        "spend" => cmd_spend(&args[2..]),
        "latency" => cmd_latency(&args),
        "evals" => cmd_evals(&args),
        "scorecard" => cmd_scorecard(&args[2..]),
        "predictor-eval" => cmd_predictor_eval(&args),
        "explain" => cmd_explain(&args),
        "export" => cmd_export(&args),
        "verify" => cmd_verify(&args),
        "checkpoint" => cmd_checkpoint(&args),
        "calibrate" => cmd_calibrate(&args),
        "ope" => cmd_ope(&args),
        "experiment" => cmd_experiment(&args),
        "modes" => cmd_modes(),
        "key" => cmd_key(&args[2..]).await,
        "store" => cmd_store(&args[2..]),
        "mcp-repin" => cmd_mcp_repin(&args[2..]).await,
        "mcp" => {
            // Synchronous stdio server; run it off the async runtime so nothing else contends.
            // Scoped to a single tenant (ADR 0004 §D3): `--tenant <id>` or the configured default.
            let config = ProxyConfig::from_env()?;
            let tenant = tenant_arg(&args, &config);
            let db = config.db_path;
            tokio::task::spawn_blocking(move || firstpass_proxy::mcp::serve_stdio(&db, &tenant))
                .await??;
            Ok(())
        }
        "--help" | "-h" | "help" => {
            println!("{HELP}");
            Ok(())
        }
        "--version" | "-V" => {
            println!("firstpass {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => {
            eprintln!("firstpass: unknown command `{other}`\n\n{START_HERE}");
            std::process::exit(2);
        }
    }
}

/// `firstpass mcp-repin <server_id>` (ADR 0025).
async fn cmd_mcp_repin(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let url = std::env::var("FIRSTPASS_REDIS_URL").unwrap_or_default();
    let [server] = args else {
        eprintln!("usage: firstpass mcp-repin <server_id>");
        std::process::exit(2);
    };
    if url.trim().is_empty() {
        eprintln!(
            "firstpass mcp-repin: FIRSTPASS_REDIS_URL is not set. With one replica, restart the \
             proxy to accept changed tools"
        );
        std::process::exit(2);
    }
    let n = firstpass_proxy::mcp_gateway::repin(url.trim(), server).await?;
    println!("{server}: tools and pins forgotten for {n} tenants; the next list pins them anew");
    Ok(())
}

/// `firstpass key …` (ADR 0017 D6). Prints the plaintext key once on stdout; usage errors exit 2,
/// store errors exit 1.
async fn cmd_key(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    // Only the DB path, never the full config: a broken `FIRSTPASS_CONFIG` must not stop an
    // emergency `key revoke`. Same variable and default as `ProxyConfig`.
    let db_path = std::env::var("FIRSTPASS_DB").unwrap_or_else(|_| "firstpass.db".to_owned());
    // Whole seconds: timestamps in the store and in `key list` stay readable.
    let now = jiff::Timestamp::from_second(jiff::Timestamp::now().as_second())?;
    // Legacy tenant names, when readable, so `team-budget`/`create` refuse a colliding name
    // (finding 6). Best effort, same sources as `ProxyConfig`; startup re-checks.
    let roster = std::env::var("FIRSTPASS_TENANT_KEYS_JSON")
        .ok()
        .or_else(|| {
            std::env::var("FIRSTPASS_TENANT_KEYS")
                .ok()
                .and_then(|p| std::fs::read_to_string(p).ok())
        });
    let legacy = cli::tenant_ids_of(roster.as_deref());
    let env = |k: &str| std::env::var(k).ok();
    let (redis, replicas) = (env("FIRSTPASS_REDIS_URL"), env("FIRSTPASS_REPLICAS"));
    let ran = match cli::KeyHome::new(redis.as_deref(), replicas.as_deref(), &db_path) {
        Ok(home) => cli::key_run(args, home, now, &legacy).await,
        Err(e) => Err(e),
    };
    match ran {
        Ok(out) => {
            print!("{}", out.stdout);
            eprint!("{}", out.stderr);
            Ok(())
        }
        Err(e) => {
            eprintln!("firstpass key: {e}");
            std::process::exit(if matches!(e, cli::KeyCliError::Usage(_)) {
                2
            } else {
                1
            });
        }
    }
}

/// `firstpass models …`: what has a price, and where it came from.
fn cmd_models(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    // A config that does not load is often the reason someone is looking a model up.
    let prices = ProxyConfig::from_env().map_or_else(
        |e| {
            eprintln!("config not loaded, showing the bundled catalog alone: {e}\n");
            firstpass_core::PriceTable::defaults()
        },
        |c| c.prices,
    );
    print_output(&firstpass_proxy::models::run(
        args,
        &prices,
        firstpass_proxy::sunset::today(),
    ));
    Ok(())
}

/// Print what a subcommand answered, and exit with its code when that is not 0.
fn print_output(out: &firstpass_proxy::provider_cli::Output) {
    print!("{}", out.stdout);
    eprint!("{}", out.stderr);
    if out.code != 0 {
        std::process::exit(out.code);
    }
}

/// `firstpass provider …`: exit codes are [`firstpass_proxy::provider_cli::Output::code`].
async fn cmd_provider(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let load = || {
        ProxyConfig::from_env()
            .map(|c| c.routing)
            .map_err(|e| e.to_string())
    };
    print_output(&firstpass_proxy::provider_cli::run(args, load).await);
    Ok(())
}

/// `firstpass store stats …` — trace-store management.
///
/// Exit codes: 0 success, 1 store error, 2 usage error.
fn cmd_store(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let db_path = std::env::var("FIRSTPASS_DB").unwrap_or_else(|_| "firstpass.db".to_owned());
    let sub = args.first().map(String::as_str).unwrap_or("--help");
    match sub {
        "stats" => match store::store_stats(&db_path) {
            Ok(s) => {
                println!("schema_version:      {}", s.schema_version);
                println!("traces:              {}", s.trace_count);
                println!("tool_receipts:       {}", s.tool_receipt_count);
                println!(
                    "oldest:              {}",
                    s.oldest_ts.as_deref().unwrap_or("(empty)")
                );
                println!(
                    "newest:              {}",
                    s.newest_ts.as_deref().unwrap_or("(empty)")
                );
                println!("chain_head:          {}", s.chain_head);
                println!(
                    "db_size:             {} bytes (~{:.1} MiB)",
                    s.db_size_bytes,
                    s.db_size_bytes as f64 / (1024.0 * 1024.0)
                );
            }
            Err(e) => {
                eprintln!("firstpass store stats: {e}");
                std::process::exit(1);
            }
        },
        _ => {
            println!(
                "firstpass store <subcommand>\n\
                 \n  stats             row counts, timestamps, chain head, DB size"
            );
        }
    }
    Ok(())
}

/// `firstpass modes` — print each routing-mode profile: what knobs it sets and its tradeoff.
/// Pure: reads no config and touches no store. Useful as a quick reference before setting
/// FIRSTPASS_MODE_PROFILE, route-level routing_mode, or x-firstpass-mode.
fn cmd_modes() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "Coding agent? `firstpass onboard --preset coding-agent` writes a starting config \
         (a config preset, not one of these profiles).\n"
    );
    println!(
        "Routing-mode profiles — set via x-firstpass-mode header, \
         route `routing_mode`, or FIRSTPASS_MODE_PROFILE env var.\n"
    );
    for mode in RoutingMode::ALL {
        let p = mode.preset();
        println!("  {:8}  {}", mode.as_str(), p.description);
        println!("           tradeoff: {}", p.tradeoff);
        let mut overrides = Vec::new();
        if let Some(s) = p.speculation {
            overrides.push(format!("speculation={s}"));
        }
        if let Some(d) = p.max_rungs_delta {
            overrides.push(format!("max_rungs+={d}"));
        }
        if p.start_at_top {
            overrides.push("start_at_top=true".to_owned());
        }
        if !overrides.is_empty() {
            println!("           sets:     {}", overrides.join(", "));
        }
        println!();
    }
    Ok(())
}

/// `firstpass doctor [--json]` — a config error is itself a finding, so report it and exit
/// non-zero rather than bubbling a raw error.
///
/// `--json` emits a stable document:
/// ```json
/// { "healthy": true, "checks": [
///     { "name": "config", "status": "ok", "detail": "..." },
///     { "name": "provider:openai", "status": "fail",
///       "detail": "OPENAI_API_KEY not set ...",
///       "fix_cmd": "export OPENAI_API_KEY=<your-key>" }
/// ]}
/// ```
fn cmd_doctor() -> Result<(), Box<dyn std::error::Error>> {
    let json = std::env::args().any(|a| a == "--json");
    match ProxyConfig::from_env() {
        Ok(config) => {
            let report = cli::doctor(&config, |k| std::env::var(k).ok());
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", report.render());
            }
            if report.healthy() {
                Ok(())
            } else {
                std::process::exit(1);
            }
        }
        Err(e) => {
            if json {
                let v = serde_json::json!({
                    "healthy": false,
                    "checks": [{
                        "name": "config",
                        "status": "fail",
                        "detail": e.to_string(),
                        "fix_cmd": "check FIRSTPASS_CONFIG points at a valid firstpass.toml",
                    }]
                });
                println!("{}", serde_json::to_string_pretty(&v)?);
            } else {
                println!("✗ config: {e}\n\nnot healthy — fix the config error above.");
            }
            std::process::exit(1);
        }
    }
}

/// `firstpass upgrade` — the discoverable front door to updating. Only the installer-script
/// channel ships an updater we own, so that one runs in place; every other channel is owned by a
/// package manager and gets its exact command printed rather than mutated behind its back.
fn cmd_upgrade() -> Result<(), Box<dyn std::error::Error>> {
    // Resolve symlinks before matching. `current_exe()` hands back the path the binary was
    // launched through, not the file itself — and pipx (plus uv tool, and Homebrew) put a
    // symlink on PATH pointing into a private directory. Matching the link means seeing
    // `~/.local/bin` and concluding nothing, which is exactly what happened in the field.
    let exe = std::env::current_exe().unwrap_or_default();
    let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
    let in_container = std::path::Path::new("/.dockerenv").exists();
    let path_var = std::env::var("PATH").ok();
    // The updater sits beside the binary the installer placed, or on PATH.
    let updater_present = exe
        .parent()
        .is_some_and(|d| d.join("firstpass-update").is_file())
        || cli::command_on_path("firstpass-update", path_var.as_deref());

    let channel = cli::detect_channel(&exe, updater_present, in_container);
    print!(
        "{}",
        cli::upgrade_report(channel, env!("CARGO_PKG_VERSION"))
    );

    if channel == cli::Channel::Dist {
        let updater = exe
            .parent()
            .map(|d| d.join("firstpass-update"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| "firstpass-update".into());
        let status = std::process::Command::new(updater).status()?;
        if !status.success() {
            eprintln!("\nupdater exited with {status} — see the output above");
            std::process::exit(status.code().unwrap_or(1));
        }
    }
    Ok(())
}

/// Ask one question and return the chosen variant. Only ever called when stdin is a terminal.
fn ask<T: Copy>(prompt: &str, opts: &[(T, &str, &str)], default_ix: usize) -> T {
    use std::io::Write as _;
    println!("\n{prompt}");
    for (i, (_, id, blurb)) in opts.iter().enumerate() {
        let mark = if i == default_ix { "*" } else { " " };
        println!("  {mark} {}) {id:<9} {blurb}", i + 1);
    }
    print!(
        "  choice [1-{}, enter = {}]: ",
        opts.len(),
        opts[default_ix].1
    );
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line).is_err() {
        return opts[default_ix].0;
    }
    let line = line.trim();
    if line.is_empty() {
        return opts[default_ix].0;
    }
    // Accept either the number or the id itself, so an agent piping answers can use words.
    line.parse::<usize>()
        .ok()
        .filter(|n| (1..=opts.len()).contains(n))
        .map_or_else(
            || {
                opts.iter()
                    .find(|(_, id, _)| *id == line)
                    .map_or(opts[default_ix].0, |o| o.0)
            },
            |n| opts[n - 1].0,
        )
}

/// Resolve the three ladder answers: explicit flags win, then an interactive prompt when stdin is
/// a terminal, then the do-nothing defaults. The non-interactive path never blocks — an agent
/// running `onboard --apply` in a pipe must not hang waiting on a question.
fn resolve_choice(
    args: &[String],
    interactive: bool,
) -> (firstpass_proxy::onboard::LadderChoice, bool) {
    use firstpass_core::Mode;
    use firstpass_proxy::onboard::{LadderChoice, Provider, Shape};
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let d = LadderChoice::default();
    let provider = flag("--provider")
        .and_then(|v| Provider::ALL.into_iter().find(|p| p.id() == v))
        .unwrap_or(d.provider);
    let shape = flag("--shape")
        .and_then(|v| Shape::ALL.into_iter().find(|s| s.id() == v))
        .unwrap_or(d.shape);
    let mode = match flag("--mode").as_deref() {
        Some("enforce") => Mode::Enforce,
        Some("observe") => Mode::Observe,
        _ => d.mode,
    };
    let all_given =
        flag("--provider").is_some() && flag("--shape").is_some() && flag("--mode").is_some();
    if !interactive || all_given || args.iter().any(|a| a == "--yes" || a == "-y") {
        return (
            LadderChoice {
                provider,
                shape,
                mode,
            },
            false,
        );
    }
    println!("\nThree questions and onboarding writes your firstpass.toml.");
    let provider = ask(
        "1/3 · Which provider should the ladder open on?",
        &Provider::ALL.map(|p| (p, p.id(), p.blurb())),
        0,
    );
    let shape = ask(
        "2/3 · What do these requests produce? (this picks the gate)",
        &Shape::ALL.map(|s| (s, s.id(), s.blurb())),
        0,
    );
    let mode = ask(
        "3/3 · Start in which mode?",
        &[
            (
                Mode::Observe,
                "observe",
                "forward unchanged, just collect receipts (recommended)",
            ),
            (
                Mode::Enforce,
                "enforce",
                "serve from the cheap rung once a gate passes",
            ),
        ],
        0,
    );
    (
        LadderChoice {
            provider,
            shape,
            mode,
        },
        true,
    )
}

/// The value following `name` in `args`.
fn flag_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

/// True when the run should use the coding-agent preset.
///
/// Priority order:
/// 1. `--preset coding-agent` flag (explicit)
/// 2. `claude` or `codex` CLI detected on PATH (auto, non-interactive friendly)
/// 3. Interactive prompt when none of the above and no other ladder flags were given
///
/// Usage errors exit 2.
fn wants_coding_agent(
    args: &[String],
    interactive: bool,
    env: &firstpass_proxy::onboard::Environment,
) -> bool {
    use firstpass_proxy::onboard::CODING_AGENT_PRESET;
    if args.iter().any(|a| a == "--preset") {
        if flag_value(args, "--preset") != Some(CODING_AGENT_PRESET) {
            eprintln!("firstpass onboard: the only --preset is {CODING_AGENT_PRESET}");
            std::process::exit(2);
        }
        return true;
    }
    // Explicit ladder flags (--provider/--shape/--mode) mean the user already chose a shape —
    // don't override their intent with auto-detect. --yes just skips the interactive prompt;
    // it does NOT disable coding-agent auto-detection.
    let ladder_flags = ["--provider", "--shape", "--mode"];
    if args.iter().any(|a| ladder_flags.contains(&a.as_str())) {
        return false;
    }
    // Auto-detect: coding CLIs on PATH → coding-agent without asking, even with --yes.
    if env.has_claude_cli || env.has_codex_cli {
        return true;
    }
    let skip_prompt = args.iter().any(|a| a == "--yes" || a == "-y");
    interactive
        && !skip_prompt
        && ask(
            "Is this for a coding agent (Claude Code, Codex)?",
            &[
                (false, "no", "answer three questions about your requests"),
                (
                    true,
                    CODING_AGENT_PRESET,
                    "preset: routes by request class, enforcing",
                ),
            ],
            0,
        )
}

/// The coding-agent preset: enforcing when asked for by name, observing when auto-detected.
fn coding_agent_plan(
    args: &[String],
    path: std::path::PathBuf,
) -> firstpass_proxy::onboard::ConfigPlan {
    use firstpass_proxy::onboard::{ConfigPlan, LadderChoice, coding_agent_provider};
    let provider =
        match coding_agent_provider(flag_value(args, "--provider"), |k| std::env::var(k).ok()) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("firstpass onboard: {e}");
                std::process::exit(2);
            }
        };
    // A preset the user asked for by name enforces, as documented. One picked because a CLI was
    // found on PATH only observes: nothing routes differently until the user opts in.
    let asked = args.iter().any(|a| a == "--preset");
    let mode = match flag_value(args, "--mode") {
        Some("enforce") => firstpass_core::Mode::Enforce,
        Some("observe") => firstpass_core::Mode::Observe,
        _ if asked => firstpass_core::Mode::Enforce,
        _ => firstpass_core::Mode::Observe,
    };
    // Detection/selection message is printed by the caller.
    ConfigPlan {
        path,
        choice: LadderChoice {
            provider,
            mode,
            ..LadderChoice::default()
        },
        coding_agent: true,
        minimal: false,
    }
}

/// `firstpass onboard [--apply] [--json]` — agentic setup: detect the environment, ask the three
/// questions that decide a starting ladder, plan the exact steps, execute them under `--apply`
/// (dry run otherwise), and verify end-to-end.
///
/// `--json` emits a stable document (key values are NEVER included — only env var names):
/// ```json
/// { "dry_run": true,
///   "environment": { "shell": "zsh", "proxy_running": false, "already_routed": false,
///                    "has_api_key": false, "has_claude_cli": true, "bind": "127.0.0.1:8080" },
///   "steps": [
///     { "action": "write_config", "path": "firstpass.toml" },
///     { "action": "start_proxy", "config": "firstpass.toml", "mode": "observe" },
///     { "action": "wire_shell", "rc": "~/.zshrc",
///       "line": "export ANTHROPIC_BASE_URL=http://127.0.0.1:8080  ..." },
///     { "action": "verify" }
///   ],
///   "config_toml": "...",
///   "activate": "FIRSTPASS_MODE=observe FIRSTPASS_CONFIG=./firstpass.toml firstpass up",
///   "route_env_var": "ANTHROPIC_BASE_URL",
///   "route_env_value": "http://127.0.0.1:8080",
///   "offboard": "unset ANTHROPIC_BASE_URL",
///   "next_command": "firstpass onboard --apply"
/// }
/// ```
async fn cmd_onboard(apply: bool) -> Result<(), Box<dyn std::error::Error>> {
    use firstpass_proxy::onboard;
    let args: Vec<String> = std::env::args().collect();
    let json = args.iter().any(|a| a == "--json");

    let env = onboard::detect(
        |k| std::env::var(k).ok(),
        |bin| {
            std::env::var("PATH")
                .is_ok_and(|p| std::env::split_paths(&p).any(|d| d.join(bin).is_file()))
        },
        || {
            // Not a bare TCP connect: anything holding the port would read as a running proxy, and
            // onboard would then wire the agent's credentialed traffic into a stranger and report
            // success. Ask who is answering.
            let bind = std::env::var("FIRSTPASS_BIND").unwrap_or_else(|_| "127.0.0.1:8080".into());
            onboard::firstpass_listening(&bind)
        },
    );
    let home = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()));
    let (rc, _) = onboard::shell_wiring(&env.shell, &home, &env.bind);

    // Config generation. Skipped entirely with --no-config, and never when a firstpass.toml is
    // already there — onboarding must be safe to re-run, and clobbering an operator's routing
    // file is the one mistake there is no undo for.
    let cfg_path = std::path::PathBuf::from("firstpass.toml");
    let config = if args.iter().any(|a| a == "--no-config") {
        None
    } else if cfg_path.exists() {
        if !json {
            println!(
                "firstpass.toml already present — leaving it alone (--no-config to silence).\n"
            );
        }
        None
    } else {
        let interactive = !json && std::io::IsTerminal::is_terminal(&std::io::stdin());
        if wants_coding_agent(&args, interactive, &env) {
            let plan = coding_agent_plan(&args, cfg_path);
            if !json {
                let how = if args.iter().any(|a| a == "--preset") {
                    "explicit --preset flag"
                } else if env.has_claude_cli || env.has_codex_cli {
                    "claude/codex CLI detected"
                } else {
                    "interactive"
                };
                println!(
                    "config: preset=coding-agent provider={} ({})\n",
                    plan.choice.provider.id(),
                    how
                );
            }
            Some(plan)
        } else {
            let ladder_flags = ["--provider", "--shape", "--mode"];
            let has_flag = args.iter().any(|a| ladder_flags.contains(&a.as_str()));
            if !interactive && !has_flag {
                // Non-interactive, no flags, no coding agent: minimal observe config so the
                // user is never silently opted into the JSON-extraction example schema.
                let provider =
                    onboard::coding_agent_provider(flag_value(&args, "--provider"), |k| {
                        std::env::var(k).ok()
                    })
                    .unwrap_or(firstpass_proxy::onboard::Provider::Anthropic);
                Some(onboard::ConfigPlan {
                    path: cfg_path,
                    choice: onboard::LadderChoice {
                        provider,
                        ..onboard::LadderChoice::default()
                    },
                    coding_agent: false,
                    minimal: true,
                })
            } else {
                let (choice, asked) = resolve_choice(&args, interactive);
                if !json && !asked {
                    println!(
                        "config: provider={} shape={} mode={} \
                     (set with --provider/--shape/--mode; asked interactively on a terminal)\n",
                        choice.provider.id(),
                        choice.shape.id(),
                        if choice.mode == firstpass_core::Mode::Enforce {
                            "enforce"
                        } else {
                            "observe"
                        },
                    );
                }
                Some(onboard::ConfigPlan {
                    path: cfg_path,
                    choice,
                    coding_agent: false,
                    minimal: false,
                })
            }
        }
    };

    let mut steps = onboard::plan(&env, &home, onboard::rc_wired(&rc), config.as_ref());
    let agent = config.as_ref().filter(|c| c.coding_agent);
    let openai =
        agent.is_some_and(|c| c.choice.provider == firstpass_proxy::onboard::Provider::OpenAi);
    if openai {
        // The OpenAI file is not for Claude Code, so do not point it at the proxy.
        steps.retain(|s| !matches!(s, onboard::Step::WireShell { .. }));
    }

    if json {
        // In JSON mode: emit the plan document and execution report together.
        // Key values are never printed: only env var names appear.
        let plan_doc = onboard::render_json(&env, &steps, apply);
        if apply {
            let _exec_report = onboard::execute(&env, &steps)?;
            // Run the keyless self-test so the JSON caller gets a machine-readable verdict.
            let selftest = firstpass_proxy::kiosk::selftest().await;
            let mut done_doc = onboard::render_json(&env, &steps, true);
            if let Some(obj) = done_doc.as_object_mut() {
                obj.insert("selftest".into(), selftest);
            }
            println!("{}", serde_json::to_string_pretty(&done_doc)?);
        } else {
            println!("{}", serde_json::to_string_pretty(&plan_doc)?);
        }
        return Ok(());
    }

    print!("{}", onboard::render(&env, &steps, apply));
    if apply {
        print!("\n{}", onboard::execute(&env, &steps)?);
        // Keyless self-test: spawn a demo upstream + proxy in-process, send one request,
        // verify the receipt and hash chain. This is the same path `firstpass handshake` uses.
        println!("\nrunning keyless self-test…");
        let result = firstpass_proxy::kiosk::selftest().await;
        let ok = result.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        let chain_ok = result
            .get("chain_verified")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if ok {
            let receipt_ok = result
                .get("receipt")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            println!("self-test passed  receipt={receipt_ok}  chain_verified={chain_ok}");
        } else {
            let reason = result
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            println!("self-test failed: {reason}");
            println!("run `firstpass doctor` to diagnose");
        }
        // First-value moment: tell new users what just happened and where their numbers are.
        print_first_value_summary(&env, &steps);
    }
    if agent.is_some() {
        if openai {
            println!(
                "\nnext: start your agent with `firstpass launch codex`. If a proxy was already \
                 running,\n      restart it with FIRSTPASS_CONFIG=./firstpass.toml."
            );
        } else {
            println!(
                "\nnext: start your agent with `firstpass launch claude`. The request-class routes \
                 only\n      match when launched that way (or with CLAUDE_CODE_GATEWAY_HINT_HEADERS=1 \
                 exported).\n      If a proxy was already running, restart it with \
                 FIRSTPASS_CONFIG=./firstpass.toml."
            );
        }
    }
    // The code gate ships as a placeholder on purpose (see `Shape::gate_block`), so say plainly
    // that one step remains rather than letting `doctor` be the first to mention it.
    if let Some(c) = &config
        && c.choice.shape == firstpass_proxy::onboard::Shape::Code
    {
        println!(
            "\nnext: the `unit-tests` gate is a placeholder. Point its `cmd` at a wrapper that \
             reads\n      the candidate as JSON on stdin and prints a verdict on stdout, then run \
             `firstpass doctor`."
        );
    }
    Ok(())
}

/// Print a brief summary after a successful `firstpass onboard --apply`, so a first-time user
/// knows what just happened, what mode they are in, and where to find their numbers.
fn print_first_value_summary(
    env: &firstpass_proxy::onboard::Environment,
    steps: &[firstpass_proxy::onboard::Step],
) {
    use firstpass_proxy::onboard::Step;
    let enforcing = steps.iter().any(|s| matches!(s, Step::WriteConfig { toml, .. } if firstpass_core::Config::parse(toml).is_ok_and(|c| c.routes.iter().any(|r| r.mode == firstpass_core::Mode::Enforce))));
    let mode_line = if enforcing {
        "enforce mode: requests route through the ladder, receipts record every decision."
    } else {
        "observe mode: requests forward unchanged, receipts written off-path. Nothing changes yet."
    };
    println!("\n── what happens next ───────────────────────────────────────");
    println!("  {mode_line}");
    println!();
    println!("  firstpass spend     — costs by session, model, and agent");
    println!("  firstpass savings   — your numbers vs always using the top model");
    println!("  firstpass doctor    — verify config, keys, and gates");
    println!("  firstpass verify    — re-derive the receipt chain from scratch");
    println!(
        "  GET http://{}/panel — live receipts in your browser",
        env.bind
    );
    println!();
    println!("  To leave: unset ANTHROPIC_BASE_URL");
    println!("────────────────────────────────────────────────────────────");
}

/// `firstpass offboard` — the mirror: strip the marked rc line(s), stop the proxy onboard started,
/// print the one command for this shell.
fn cmd_offboard() -> Result<(), Box<dyn std::error::Error>> {
    let home = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()));
    print!("{}", firstpass_proxy::onboard::offboard(&home)?);
    Ok(())
}

/// The tenant a read-side CLI scopes to: `--tenant <id>` if given, else the configured default
/// (ADR 0004 §D3). Keeps single-operator use zero-config while never silently reading across tenants.
fn tenant_arg(args: &[String], config: &ProxyConfig) -> String {
    args.iter()
        .position(|a| a == "--tenant")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| config.tenant_id.clone())
}

/// Which replica of several this store belongs to, or `None`: from its receipts, else from the
/// environment (a store with no traffic yet).
fn one_of_several(
    db: &std::path::Path,
    config: &ProxyConfig,
) -> Result<Option<ReplicaRef>, store::StoreError> {
    Ok(store::store_replica(db)?
        .or_else(|| config.replica.clone())
        .filter(|r| r.of > 1))
}

/// Print a report that reads one store. When that store is one replica's of several, say so: in the
/// text, and as a `replica` key of a JSON object. Otherwise the output is exactly the report.
fn print_report<T: serde::Serialize>(
    args: &[String],
    config: &ProxyConfig,
    report: &T,
    text: impl FnOnce(&T) -> String,
) -> Result<(), Box<dyn std::error::Error>> {
    let json = args.iter().any(|a| a == "--json");
    let replica = one_of_several(std::path::Path::new(&config.db_path), config)?;
    let mut value = match (json, &replica) {
        (true, None) => {
            println!("{}", serde_json::to_string_pretty(report)?);
            return Ok(());
        }
        (true, Some(_)) => serde_json::to_value(report)?,
        (false, _) => {
            if let Some(r) = &replica {
                println!("{}", cli::only_replica(r));
            }
            println!("{}", text(report));
            return Ok(());
        }
    };
    if let (Some(r), Some(obj)) = (&replica, value.as_object_mut()) {
        obj.insert("replica".to_owned(), serde_json::to_value(r)?);
    }
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

/// `firstpass trace [--limit N] [--tenant ID]` — read recent audit records, scoped to one tenant.
fn cmd_trace(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let limit = args
        .iter()
        .position(|a| a == "--limit")
        .and_then(|i| args.get(i + 1))
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(20);
    let config = ProxyConfig::from_env()?;
    let tenant = tenant_arg(args, &config);
    let traces = store::load_tenant_traces(std::path::Path::new(&config.db_path), &tenant)
        .unwrap_or_default();
    println!("{}", cli::format_traces(&traces, limit));
    Ok(())
}

/// `firstpass savings [--json] [--tenant ID]` — aggregate spend vs the always-top counterfactual
/// from the trace store: the operator's own measured number, not a marketing claim. Empty or
/// missing store prints the zero state and exits 0, like `trace`.
/// `firstpass latency [--json]` — how much time this proxy itself adds, from your own receipts.
fn cmd_latency(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let config = ProxyConfig::from_env()?;
    let tenant = tenant_arg(args, &config);
    let traces = store::load_tenant_traces(std::path::Path::new(&config.db_path), &tenant)
        .unwrap_or_default();
    let summary = cli::summarize_overhead(&traces);
    print_report(args, &config, &summary, cli::format_overhead)
}

fn cmd_savings(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let config = ProxyConfig::from_env()?;
    let tenant = tenant_arg(args, &config);
    let traces = store::load_tenant_traces(std::path::Path::new(&config.db_path), &tenant)
        .unwrap_or_default();
    let summary = cli::summarize_savings(&traces);
    print_report(args, &config, &summary, cli::format_savings)
}

/// `firstpass spend …` — spend attribution from the trace store. Usage errors exit 2.
fn cmd_spend(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let config = ProxyConfig::from_env()?;
    let opts = match firstpass_proxy::spend::Options::parse(args, jiff::Timestamp::now()) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("firstpass spend: {e}");
            std::process::exit(2);
        }
    };
    let tenant = opts.tenant.as_deref().unwrap_or(&config.tenant_id);
    let db = std::path::Path::new(&config.db_path);
    // No store yet is the zero state; an unreadable one is an error, not "no spend".
    let traces = if db.exists() {
        store::load_tenant_traces(db, tenant)?
    } else {
        Vec::new()
    };
    let report = firstpass_proxy::spend::report(traces, &opts);
    print_report(args, &config, &report, firstpass_proxy::spend::format)
}

/// `firstpass evals [--json] [--tenant ID]` — the live eval suite computed from receipts:
/// per-gate pass/fail/abstain, escalation count, and which rung serves. Empty store → zero
/// state, exit 0, like `savings`.
fn cmd_evals(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let config = ProxyConfig::from_env()?;
    let tenant = tenant_arg(args, &config);
    let traces = store::load_tenant_trace_views(std::path::Path::new(&config.db_path), &tenant)
        .unwrap_or_default();
    let summary = cli::summarize_evals(&traces);
    print_report(args, &config, &summary, cli::format_evals)
}

/// `firstpass scorecard …`: one screen over the receipts and outcomes. Usage errors exit 2.
fn cmd_scorecard(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use firstpass_proxy::scorecard::{Options, Scorecard};
    let config = ProxyConfig::from_env()?;
    let opts = match Options::parse(args, jiff::Timestamp::now()) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("firstpass scorecard: {e}");
            std::process::exit(2);
        }
    };
    let tenant = opts.tenant.as_deref().unwrap_or(&config.tenant_id);
    let db = std::path::Path::new(&config.db_path);
    // No store yet is the zero state; an unreadable one is an error, not "nothing to report".
    let traces = if db.exists() {
        store::load_tenant_trace_views(db, tenant)?
    } else {
        Vec::new()
    };
    let mut card = Scorecard::from_traces(traces, &opts);
    // A paired challenger that is the top rung alone gives a measured always-top cost.
    if let Some(routing) = config.routing.as_ref().filter(|_| db.exists()) {
        use firstpass_proxy::experiment;
        let full = store::load_tenant_traces(db, tenant).unwrap_or_default();
        let deferred = store::load_all_deferred(db).unwrap_or_default();
        let mut pairs = store::load_all_experiment_pairs(db).unwrap_or_default();
        pairs.retain(|r| r.tenant == tenant);
        let reports = experiment::experiments_from_traces(&full, &deferred, &pairs, routing);
        card = card.with_measured_top(&experiment::views(reports, routing), routing);
    }
    print_report(args, &config, &card, Scorecard::render)
}

/// `firstpass predictor-eval [--json] [--lr L] [--l2 R] [--tenant ID]` — prequential AUC +
/// Brier of the per-query gate-pass predictor over the trace store (predict-before-update on each
/// labeled attempt). The honest check of whether the predictor beats a coin flip before it is ever
/// allowed to influence routing. Empty store → n=0, exit 0.
fn cmd_predictor_eval(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let config = ProxyConfig::from_env()?;
    let tenant = tenant_arg(args, &config);
    let flag = |name: &str, default: f64| -> f64 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(default)
    };
    let (lr, l2) = (flag("--lr", 0.05), flag("--l2", 1e-4));
    let traces = store::load_tenant_traces(std::path::Path::new(&config.db_path), &tenant)
        .unwrap_or_default();
    let eval = cli::evaluate_predictor(&traces, lr, l2);
    print_report(args, &config, &eval, |eval| {
        let auc = eval
            .auc
            .map_or("n/a (one class)".to_owned(), |a| format!("{a:.3}"));
        format!(
            "predictor-eval: n={} auc={} brier={:.4} (lr={lr} l2={l2})\n  AUC 0.5=no signal, >0.65 usable; Brier 0.25=coin-flip baseline, lower is better",
            eval.n, auc, eval.brier
        )
    })
}

/// `firstpass explain <trace-id> [--json] [--tenant ID]` — explain a single routing decision
/// from its sealed receipt: served model, per-rung verdicts, escalations, cost vs the always-top
/// baseline, and the savings. Unknown id exits 1.
fn cmd_explain(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let trace_id = args
        .get(2)
        .filter(|a| !a.starts_with("--"))
        .ok_or("usage: firstpass explain <trace-id> [--json]")?;
    let config = ProxyConfig::from_env()?;
    let tenant = tenant_arg(args, &config);
    match store::load_trace_view(std::path::Path::new(&config.db_path), &tenant, trace_id)? {
        Some(trace) => {
            let ex = cli::explain_trace(&trace);
            if args.iter().any(|a| a == "--json") {
                println!("{}", serde_json::to_string_pretty(&ex)?);
            } else {
                println!("{}", ex.summary);
                // The signals a route `match` reads, as their wire names.
                let matched = serde_json::json!({
                    "request_class": ex.request_class,
                    "agent_type": ex.agent_type,
                    "task_kind": ex.task_kind,
                    "client_model": ex.client_model,
                });
                println!("  matched on {matched}");
                for a in &ex.attempts {
                    let gates: Vec<String> =
                        a.gates.iter().map(|(g, v)| format!("{g}={v}")).collect();
                    println!(
                        "  rung {} {} → {} [{}]",
                        a.rung,
                        a.model,
                        a.verdict,
                        gates.join(", ")
                    );
                    for l in &a.losses {
                        println!("    translation {l}");
                    }
                }
            }
            Ok(())
        }
        None => {
            eprintln!("unknown trace_id {trace_id:?}");
            std::process::exit(1);
        }
    }
}

/// `firstpass export [--out FILE]` — write the operator-wide sealed receipt log as JSONL
/// (one receipt per line, in chain order), to a file or stdout. This is the artifact an
/// operator hands an external auditor; it carries only the hashed bodies, never the deferred
/// verdicts. Empty/missing store writes nothing and exits 0.
fn cmd_export(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let config = ProxyConfig::from_env()?;
    // Operator-wide (the chain spans all tenants — a per-tenant view can't be chain-verified).
    let traces = store::load_all_traces(std::path::Path::new(&config.db_path)).unwrap_or_default();
    // `--format rl` reshapes receipts into flat training rows. Default stays the receipt itself,
    // which is what an auditor wants.
    let rl = args
        .iter()
        .position(|a| a == "--format")
        .and_then(|i| args.get(i + 1))
        .is_some_and(|f| f == "rl");
    let jsonl = if rl {
        cli::export_training_jsonl(&traces)
    } else {
        cli::export_receipts_jsonl(&traces)
    };
    match args
        .iter()
        .position(|a| a == "--out")
        .and_then(|i| args.get(i + 1))
    {
        Some(path) => {
            std::fs::write(path, jsonl)?;
            eprintln!("exported {} receipts to {path}", traces.len());
        }
        None => print!("{jsonl}"),
    }
    Ok(())
}

/// `firstpass checkpoint [--json]` — print the head of each non-empty chain in the local store.
/// Read-only. Refuses (exit 1) to checkpoint a chain that does not verify.
fn cmd_checkpoint(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let config = ProxyConfig::from_env()?;
    let db = std::path::Path::new(&config.db_path);
    // Opening a missing path would create it, and an empty store has nothing to checkpoint.
    if !db.exists() {
        return Err(format!("no trace store at {}", db.display()).into());
    }
    let traces = store::load_all_traces(db)?;
    let tools = store::load_all_tool_receipts(db)?;
    let trace_ok = cli::verify_receipts(&traces).valid;
    if !trace_ok || !(tools.is_empty() || cli::verify_tool_receipts(&tools).valid) {
        eprintln!("chain does not verify; run `firstpass verify`. No checkpoint written.");
        std::process::exit(1);
    }
    let tools: Vec<_> = tools.into_iter().map(|(r, _)| r).collect();
    let mut out = Vec::new();
    if let Some(cp) = Checkpoint::of(&trace_chain_name(&traces), &traces)? {
        let head = traces.last();
        out.push((
            cp,
            head.map(|t| t.ts),
            head.map(|t| t.request.features.version),
        ));
    }
    if let Some(cp) = Checkpoint::of(TOOL_RECEIPT_CHAIN, &tools)? {
        out.push((cp, tools.last().map(|r| r.ts), None));
    }
    if args.iter().any(|a| a == "--json") {
        let v: Vec<_> = out
            .iter()
            .map(|(cp, ts, feature_version)| {
                serde_json::json!({
                    "chain": cp.chain,
                    "records": cp.records,
                    "head_hash": cp.head_hash,
                    "head_ts": ts.map(|t| t.to_string()),
                    "feature_version": feature_version,
                    "line": cp.to_string(),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&v)?);
    } else {
        if out.is_empty() {
            eprintln!("no receipts yet; nothing to checkpoint");
        }
        for (cp, ..) in &out {
            println!("{cp}");
        }
    }
    Ok(())
}

/// Every `--checkpoint` value: a checkpoint line, or a file of them (`#` comments allowed).
fn checkpoint_args(args: &[String]) -> Result<Vec<Checkpoint>, String> {
    let mut out = Vec::new();
    for (i, _) in args
        .iter()
        .enumerate()
        .filter(|(_, a)| *a == "--checkpoint")
    {
        let value = args
            .get(i + 1)
            .ok_or("--checkpoint needs a line or a file")?;
        let text = if value.starts_with("firstpass-checkpoint") {
            value.clone()
        } else {
            std::fs::read_to_string(value).map_err(|e| format!("{value}: {e}"))?
        };
        let before = out.len();
        for line in text.lines().map(str::trim) {
            if !line.is_empty() && !line.starts_with('#') {
                out.push(Checkpoint::parse(line).map_err(|e| e.to_string())?);
            }
        }
        if out.len() == before {
            return Err(format!("{value}: no checkpoint lines"));
        }
    }
    Ok(out)
}

/// A trace chain given to `verify`: where it came from, the replica named on the command line, and
/// its receipts.
struct VerifyInput {
    source: String,
    named: Option<String>,
    traces: Vec<firstpass_core::Trace>,
}

/// Every `--file [ID=]PATH`, read and parsed. `ID` is recognised only if it is a replica id
/// (`fp-2=export.jsonl`); a path that looks like one can be written `./fp-2=export.jsonl`.
fn verify_files(args: &[String]) -> Result<Vec<VerifyInput>, Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    for (i, _) in args.iter().enumerate().filter(|(_, a)| *a == "--file") {
        let Some(value) = args.get(i + 1) else {
            eprintln!("--file needs a path");
            std::process::exit(2);
        };
        let (named, path) = match value.split_once('=') {
            Some((id, path)) if split_replica_id(id).is_some() => (Some(id.to_owned()), path),
            _ => (None, value.as_str()),
        };
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        out.push(VerifyInput {
            source: path.to_owned(),
            named,
            traces: cli::parse_receipt_jsonl(&text).map_err(|e| format!("{path}: {e}"))?,
        });
    }
    Ok(out)
}

/// `cp` against the chains it can be about. More than one can only mean several chains whose first
/// receipt names no replica, and one that holds it is the one it was taken from. `None`: no such
/// chain was given, which [`check_replica_set`] reports as missing.
fn check_against(
    cp: &Checkpoint,
    chains: &[ReplicaChain<'_>],
) -> firstpass_core::Result<Option<CheckpointStatus>> {
    let mut worst = None;
    for chain in chains.iter().filter(|c| c.matches(&cp.chain)) {
        let status = cp.check(chain.traces)?;
        if status == CheckpointStatus::Holds {
            return Ok(Some(status));
        }
        worst = worst.or(Some(status));
    }
    Ok(worst)
}

// ponytail: `--file` verifies a trace export only; MCP tool receipts are verified from the DB.
// Add a tool-receipt export + `--file` support when the gateway serves traffic.
/// `firstpass verify [--file [ID=]FILE]... [--json] [--checkpoint LINE|FILE]...` — independently
/// re-derive the receipt hash chain from genesis and report whether it is intact. With `--file` it
/// verifies an exported JSONL log (the auditor's path: no proxy, no database, no trust); without
/// it, the local store. **Exits 1 if the chain is broken** so it drops straight into CI /
/// compliance gates. Against checkpoints it also exits 3 (truncated) or 4 (rewritten); 2 means it
/// could not check.
///
/// When receipts name a replica (ADR 0022) the unit of audit is the set of chains: a chain given
/// twice or mixing replicas exits 1, and one that receipts or checkpoints say exists but was not
/// given exits 5. One replica's own store therefore exits 5: it is one chain of several.
fn cmd_verify(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let checkpoints = checkpoint_args(args).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    let mut inputs = verify_files(args)?;
    if !inputs.is_empty() && checkpoints.iter().any(|c| c.chain == TOOL_RECEIPT_CHAIN) {
        eprintln!("--file holds only the traces chain; cannot check a tool-receipts checkpoint");
        std::process::exit(2);
    }
    let mut tool_rows = Vec::new();
    if inputs.is_empty() {
        let config = ProxyConfig::from_env()?;
        let db = std::path::Path::new(&config.db_path);
        // MCP tool receipts (ADR 0018 D6) are their own chain; an absent table is just empty.
        tool_rows = store::load_all_tool_receipts(db)
            .map_err(|e| format!("tool receipts unreadable: {e}"))?;
        let traces = match store::load_all_traces(db) {
            Ok(t) => t,
            // Against a checkpoint, "could not read" must not look like an empty chain.
            Err(e) if !checkpoints.is_empty() => {
                eprintln!("trace store unreadable: {e}");
                std::process::exit(2);
            }
            Err(_) => Vec::new(),
        };
        inputs.push(VerifyInput {
            source: config.db_path,
            named: config.replica.map(|r| r.id),
            traces,
        });
    }
    let chains: Vec<ReplicaChain<'_>> = inputs
        .iter()
        .map(|i| ReplicaChain {
            named: i.named.as_deref(),
            traces: &i.traces,
        })
        .collect();
    let reports: Vec<_> = inputs
        .iter()
        .map(|i| cli::verify_receipts(&i.traces))
        .collect();
    let expected: Vec<&str> = checkpoints.iter().map(|c| c.chain.as_str()).collect();
    let problems = check_replica_set(&chains, &expected);
    let tool_receipts: Vec<_> = tool_rows.iter().map(|(r, _)| r.clone()).collect();
    let mut checks = Vec::new();
    for cp in &checkpoints {
        let status = if cp.chain == TOOL_RECEIPT_CHAIN {
            Some(cp.check(&tool_receipts)?)
        } else {
            check_against(cp, &chains)?
        };
        checks.extend(status.map(|s| (cp, s)));
    }
    // Reported only when tool receipts exist, so output is unchanged for anyone not using the gateway.
    let tool_report = (!tool_rows.is_empty()).then(|| cli::verify_tool_receipts(&tool_rows));
    let all_valid = reports.iter().all(|r| r.valid);
    if args.iter().any(|a| a == "--json") {
        let mut each = Vec::new();
        for ((input, chain), report) in inputs.iter().zip(&chains).zip(&reports) {
            let mut v = serde_json::to_value(report)?;
            if let Some(obj) = v.as_object_mut() {
                if let Some(id) = chain.replica() {
                    obj.insert("replica".to_owned(), id.into());
                }
                if inputs.len() > 1 {
                    obj.insert("source".to_owned(), input.source.as_str().into());
                }
            }
            each.push(v);
        }
        // One chain keeps the shape it always had; several are listed under `chains`.
        let mut v = match each.len() {
            1 => each.remove(0),
            _ => serde_json::json!({
                "receipts": reports.iter().map(|r| r.receipts).sum::<usize>(),
                "valid": all_valid,
                "chains": each,
            }),
        };
        if let Some(obj) = v.as_object_mut() {
            if let Some(t) = &tool_report {
                obj.insert("tool_receipts".to_owned(), serde_json::to_value(t)?);
            }
            if !checks.is_empty() {
                let list: Vec<_> = checks
                    .iter()
                    .map(|(cp, status)| {
                        let status = match status {
                            CheckpointStatus::Holds => "holds",
                            CheckpointStatus::Truncated { .. } => "truncated",
                            CheckpointStatus::Rewritten { .. } => "rewritten",
                        };
                        serde_json::json!({ "line": cp.to_string(), "status": status })
                    })
                    .collect();
                obj.insert("checkpoints".to_owned(), list.into());
            }
            if !problems.is_empty() {
                let list: Vec<_> = problems
                    .iter()
                    .map(|p| {
                        let (kind, detail) = describe_problem(p, &inputs);
                        serde_json::json!({ "problem": kind, "detail": detail })
                    })
                    .collect();
                obj.insert("set".to_owned(), list.into());
            }
        }
        println!("{}", serde_json::to_string_pretty(&v)?);
    } else {
        for ((input, chain), report) in inputs.iter().zip(&chains).zip(&reports) {
            let whose = match chain.replica() {
                Some(id) => format!("{id}: "),
                None if inputs.len() > 1 => format!("{}: ", input.source),
                None => String::new(),
            };
            if report.valid {
                println!(
                    "OK: {whose}{} receipts, hash chain intact from genesis",
                    report.receipts
                );
            } else {
                println!(
                    "TAMPERED: {whose}chain broke at receipt {} — {}",
                    report.broken_at.map_or("?".to_owned(), |i| i.to_string()),
                    report.detail.as_deref().unwrap_or("unknown")
                );
            }
        }
        if let Some(t) = &tool_report {
            if t.valid {
                println!(
                    "OK: {} tool receipts, hash chain intact from genesis",
                    t.count
                );
            } else {
                println!(
                    "TAMPERED: tool-receipt chain broke at receipt {} — {}",
                    t.broken_at.map_or("?".to_owned(), |i| i.to_string()),
                    t.detail.as_deref().unwrap_or("unknown")
                );
            }
        }
        // Text results go to stdout; with --json the document above already carries them.
        for (cp, status) in &checks {
            let (chain, n) = (&cp.chain, cp.records);
            match status {
                CheckpointStatus::Holds => {
                    println!("OK: checkpoint holds for {chain} record {n}");
                }
                CheckpointStatus::Truncated { have } => println!(
                    "TRUNCATED: {chain} has {have} receipts, checkpoint recorded {n} — records were removed"
                ),
                CheckpointStatus::Rewritten { found } => println!(
                    "REWRITTEN: {chain} record {n} hashes to {found}, checkpoint recorded {} — history was changed",
                    cp.head_hash
                ),
            }
        }
        for p in &problems {
            let (kind, detail) = describe_problem(p, &inputs);
            println!("{}: {detail}", kind.to_uppercase());
        }
    }
    let truncated = |s: &CheckpointStatus| matches!(s, CheckpointStatus::Truncated { .. });
    let missing = |p: &SetProblem| matches!(p, SetProblem::Missing { .. });
    let code = if !all_valid
        || tool_report.as_ref().is_some_and(|t| !t.valid)
        || problems.iter().any(|p| !missing(p))
    {
        1
    } else if checks.iter().any(|(_, s)| truncated(s)) {
        3
    } else if checks.iter().any(|(_, s)| *s != CheckpointStatus::Holds) {
        4
    } else if !problems.is_empty() {
        5
    } else {
        return Ok(());
    };
    std::process::exit(code);
}

/// A set problem as `(kind, sentence)`.
fn describe_problem(p: &SetProblem, inputs: &[VerifyInput]) -> (&'static str, String) {
    let source = |at: usize| inputs.get(at).map_or("?", |i| i.source.as_str());
    match p {
        SetProblem::Missing { chain } if split_replica_id(chain).is_some() => (
            "missing",
            format!(
                "no chain given for replica {chain}. Pass its export with --file (or \
                 --file {chain}=PATH if it has no receipts)"
            ),
        ),
        SetProblem::Missing { chain } => (
            "missing",
            format!(
                "a checkpoint names the chain `{chain}`, but no chain without a replica was given"
            ),
        ),
        SetProblem::Duplicate { chain, at } => {
            let files: Vec<&str> = at.iter().map(|i| source(*i)).collect();
            let whose = match split_replica_id(chain) {
                Some(_) => format!("replica {chain}"),
                None => "the chain that names no replica".to_owned(),
            };
            (
                "duplicate",
                format!(
                    "{} chains claim to be {whose}: {}",
                    at.len(),
                    files.join(", ")
                ),
            )
        }
        SetProblem::Mixed {
            at,
            receipt,
            detail,
        } => (
            "mixed",
            format!("{} receipt {receipt}: {detail}", source(*at)),
        ),
    }
}

/// `firstpass calibrate [--alpha A] [--delta D] [--min-n N] [--method conformal|ltt]` —
/// recalibrate the serving threshold from real deferred feedback recorded in the trace store.
/// An empty or not-yet-created store reports 0 pairs (feasible: false) and exits 0, like
/// `trace`; only a genuine store read error exits non-zero.
/// `--method`, defaulting to `ltt`: on held-out replays it certifies a threshold where the
/// Hoeffding-based `conformal` bound certifies none (docs/benchmarks/scorecard.md, Bounds).
fn calibrate_method(args: &[String]) -> &str {
    flag_value(args, "--method").unwrap_or("ltt")
}

fn cmd_calibrate(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let flag = |name: &str, default: f64| -> f64 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(default)
    };
    let alpha = flag("--alpha", 0.1);
    let delta = flag("--delta", 0.05);
    let min_n = flag("--min-n", 30.0) as usize;
    // The CLI must not accept what the config parser rejects. Both are probabilities, and a
    // degenerate value does not error at runtime — it produces `feasible: false` or an infinite
    // crossing level, which an operator reads as "my data is insufficient" rather than "my flag is
    // wrong". Flagged in review, after the same gap was closed in `Config::parse`.
    for (name, v) in [("--alpha", alpha), ("--delta", delta)] {
        if !v.is_finite() || v <= 0.0 || v >= 1.0 {
            eprintln!("{name} must be finite and in (0, 1), got {v}");
            std::process::exit(2);
        }
    }
    let method = calibrate_method(args);

    let config = ProxyConfig::from_env()?;
    let tenant = tenant_arg(args, &config);
    // Sessions stick to a replica, so one replica's traffic is not a random sample of the
    // deployment's, and a threshold calibrated on it need not hold on the others.
    if let Some(r) = one_of_several(std::path::Path::new(&config.db_path), &config)? {
        eprintln!(
            "firstpass calibrate: this store holds the receipts of replica {} of {} only. A \
             threshold calibrated on one replica's traffic need not hold for the others, so none is \
             given. Calibrate on a store written by a single replica.",
            r.id, r.of
        );
        std::process::exit(2);
    }

    // Infeasible is a valid finding (not enough clean feedback yet, or a weak gate) — the
    // report says `feasible: false`. Only a store read error bubbles up as non-zero exit.
    match method {
        "eprocess" => {
            let report = calibrate_from_store_eprocess(&config.db_path, &tenant, alpha, delta)?;
            print!("{}", report.render());
        }
        "ltt" => {
            let report = calibrate_from_store_ltt(&config.db_path, &tenant, alpha, delta, min_n)?;
            print!("{}", report.render());
        }
        _ => {
            let report = calibrate_from_store(&config.db_path, &tenant, alpha, delta, min_n)?;
            print!("{}", report.render());
        }
    }
    Ok(())
}

/// `firstpass experiment [--json] [--tenant ID]` — replay this tenant's receipts and feedback
/// through the certified-selection test (ADR 0014) and say what the evidence supports. Adopting a
/// certified challenger is always a human edit of the config; this only reports. No challenger
/// configured, or no traffic yet, prints the empty state and exits 0.
fn cmd_experiment(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use firstpass_proxy::experiment;
    let config = ProxyConfig::from_env()?;
    let tenant = tenant_arg(args, &config);
    let db = std::path::Path::new(&config.db_path);
    let json = args.iter().any(|a| a == "--json");
    let Some(routing) = config.routing.as_ref() else {
        if json {
            println!("[]");
        } else {
            print!(
                "{}",
                cli::experiment_next_step(None, &config.db_path, db.exists())
            );
        }
        return Ok(());
    };
    // Issue 5a: do not create or migrate a DB that does not exist.  The "No receipt store
    // yet" message must remain reachable for a fresh install; migration is only safe on an
    // existing file (ALTER TABLE on a brand-new empty file would succeed but obscure the
    // "no data yet" state and leave a stray empty DB behind).
    if !db.exists() {
        if json {
            println!("[]");
        } else {
            print!(
                "{}",
                cli::experiment_next_step(Some(routing), &config.db_path, false)
            );
        }
        return Ok(());
    }
    // Ensure the schema is up to date before reading; callers may have an older DB
    // that predates the `in_log` column.  Errors here are surfaced, not swallowed.
    store::ensure_migrated(db)?;
    let traces = store::load_tenant_traces(db, &tenant).unwrap_or_default();
    let deferred = store::load_all_deferred(db).unwrap_or_default();
    let mut pairs = store::load_all_experiment_pairs(db)?;
    // Tenant boundary: `--tenant` scopes paired evidence too, not only the traces.
    pairs.retain(|r| r.tenant == tenant);
    // With a shared log the cluster's evidence lives in the log; this store holds only the pairs
    // THIS replica evaluated. Report them as a single-replica snapshot (its InLog and NotInLog
    // rows) and withhold legacy rows of unknown status, as the server does.
    let has_shared_log = routing
        .routes
        .iter()
        .any(|r| r.challenger.iter().any(|c| c.redis_url.is_some()));
    if has_shared_log {
        pairs.retain(|r| r.in_log != store::InLogStatus::Unknown);
    }
    let reports = experiment::experiments_from_traces(&traces, &deferred, &pairs, routing);
    let views = experiment::views(reports, routing);
    // Always to stderr (also with --json, whose stdout stays machine-readable).
    if let Some(r) = one_of_several(db, &config)? {
        eprintln!("Note: {}", cli::only_replica(&r));
    }
    if has_shared_log {
        eprintln!(
            "Note: a shared experiment log is configured. This is a single-replica snapshot: it\n\
             covers the pairs this replica evaluated, not the cluster. The cluster's evidence lives\n\
             in the log; a replica's /v1/experiments and panel reflect it once that replica has\n\
             served traffic on the route.\n"
        );
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&views)?);
    } else if views.is_empty() {
        print!(
            "{}",
            cli::experiment_next_step(Some(routing), &config.db_path, db.exists())
        );
    } else {
        print!("{}", experiment::render(&views));
    }
    Ok(())
}

/// `firstpass ope` — off-policy evaluation in two modes:
///
/// - `--config <candidate.toml>`: direct-method replay (ladder / threshold changes).
/// - `--start-rung N`: IPS/SNIPS estimate for a fixed start rung (requires propensity-logged
///   traffic from `[escalation.exploration]`), as text or `--json`. Mutually exclusive with `--config`.
///
/// Empty/missing store is treated as zero traces and exits 0, matching `calibrate`.
fn cmd_ope(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    // Env config provides defaults for db and tenant; --db / --tenant override them.
    let env_config = ProxyConfig::from_env()?;
    let db_path = args
        .iter()
        .position(|a| a == "--db")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| env_config.db_path.clone());
    let tenant = tenant_arg(args, &env_config);
    // To stderr, so `--json` stays machine-readable.
    if let Some(r) = one_of_several(std::path::Path::new(&db_path), &env_config)? {
        eprintln!("Note: {}", cli::only_replica(&r));
    }

    // --start-rung N: IPS/SNIPS path (takes precedence over --config when both given).
    if let Some(n_str) = args
        .iter()
        .position(|a| a == "--start-rung")
        .and_then(|i| args.get(i + 1))
    {
        let start_rung: u32 = n_str.parse().map_err(|e| {
            format!("firstpass ope: --start-rung must be a non-negative integer: {e}")
        })?;
        let report = ips_from_store(&db_path, &tenant, start_rung)?;
        if args.iter().any(|a| a == "--json") {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print!("{}", report.render());
        }
        return Ok(());
    }

    // --config <candidate.toml>: direct-method replay path (required if no --start-rung).
    let config_path = args
        .iter()
        .position(|a| a == "--config")
        .and_then(|i| args.get(i + 1))
        .ok_or_else(|| {
            eprintln!(
                "firstpass ope: one of --config <candidate.toml> or --start-rung N is required"
            );
            std::process::exit(1);
            // Unreachable, but satisfies the type: exit(1) never returns.
            #[allow(unreachable_code)]
            "unreachable"
        })?;

    let toml = std::fs::read_to_string(config_path)
        .map_err(|e| format!("firstpass ope: cannot read --config {config_path:?}: {e}"))?;
    let policy = CandidatePolicy::from_toml(&toml)
        .map_err(|e| format!("firstpass ope: invalid candidate config: {e}"))?;

    let report = ope_from_store(&db_path, &tenant, &policy)?;
    print!("{}", report.render());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use firstpass_proxy::onboard::{Environment, LadderChoice, Provider};

    fn bare_env(has_claude: bool, has_codex: bool) -> Environment {
        Environment {
            shell: "zsh".into(),
            proxy_running: false,
            already_routed: false,
            has_api_key: false,
            has_claude_cli: has_claude,
            has_codex_cli: has_codex,
            bind: "127.0.0.1:8080".into(),
        }
    }

    // --- subcommand_help ---

    /// Every named subcommand must have a help entry — a missing one means `--help` is silently
    /// ignored and the subcommand runs instead, which is the bug we're preventing.
    #[test]
    fn subcommand_help_covers_all_subcommands() {
        let cmds = [
            "onboard",
            "offboard",
            "doctor",
            "up",
            "launch",
            "models",
            "kiosk",
            "handshake",
            "demo",
            "trace",
            "savings",
            "spend",
            "verify",
            "checkpoint",
            "export",
            "calibrate",
            "latency",
            "evals",
            "predictor-eval",
            "explain",
            "ope",
            "experiment",
            "modes",
            "key",
            "mcp",
            "mcp-repin",
            "upgrade",
        ];
        for cmd in cmds {
            assert!(
                subcommand_help(cmd).is_some(),
                "subcommand `{cmd}` has no --help text"
            );
        }
    }

    /// The help text for each subcommand must start with "firstpass <cmd>" so the caller
    /// immediately sees what they ran.
    #[test]
    fn subcommand_help_starts_with_firstpass_cmd() {
        let cmds = [
            "onboard",
            "offboard",
            "doctor",
            "up",
            "launch",
            "models",
            "kiosk",
            "handshake",
            "demo",
            "trace",
            "savings",
            "spend",
            "verify",
            "checkpoint",
            "export",
            "calibrate",
            "latency",
            "evals",
            "predictor-eval",
            "explain",
            "ope",
            "experiment",
            "modes",
            "key",
            "mcp",
            "mcp-repin",
            "upgrade",
        ];
        for cmd in cmds {
            let text = subcommand_help(cmd).unwrap_or_default();
            assert!(
                text.starts_with("firstpass"),
                "`{cmd}` help text does not start with `firstpass`: {text:.60}"
            );
        }
    }

    /// An unknown command returns None, not a panic.
    #[test]
    fn subcommand_help_returns_none_for_unknown() {
        assert!(subcommand_help("does-not-exist").is_none());
    }

    // --- wants_coding_agent ---

    /// Finding a CLI on PATH must not change how requests are routed.
    #[test]
    fn calibrate_defaults_to_ltt() {
        let args = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        assert_eq!(calibrate_method(&args(&["firstpass", "calibrate"])), "ltt");
        let explicit = args(&["firstpass", "calibrate", "--method", "conformal"]);
        assert_eq!(calibrate_method(&explicit), "conformal");
    }

    #[test]
    fn an_auto_detected_preset_only_observes() {
        use firstpass_core::Mode;
        let plan = |line: &str| {
            let args: Vec<String> = line.split_whitespace().map(String::from).collect();
            coding_agent_plan(&args, "firstpass.toml".into())
                .choice
                .mode
        };
        assert_eq!(
            plan("firstpass onboard --provider anthropic"),
            Mode::Observe
        );
        assert_eq!(
            plan("firstpass onboard --provider anthropic --preset coding-agent"),
            Mode::Enforce
        );
        assert_eq!(
            plan("firstpass onboard --provider anthropic --mode enforce"),
            Mode::Enforce
        );
    }

    /// --preset coding-agent flag overrides everything.
    #[test]
    fn preset_flag_selects_coding_agent() {
        let args: Vec<String> = "firstpass onboard --preset coding-agent"
            .split_whitespace()
            .map(String::from)
            .collect();
        let env = bare_env(false, false);
        assert!(wants_coding_agent(&args, false, &env));
    }

    /// claude CLI on PATH → coding-agent, even non-interactive and no flags.
    #[test]
    fn claude_cli_auto_selects_coding_agent() {
        let args: Vec<String> = "firstpass onboard"
            .split_whitespace()
            .map(String::from)
            .collect();
        let env = bare_env(true, false);
        assert!(wants_coding_agent(&args, false, &env));
    }

    /// codex CLI on PATH → coding-agent, even non-interactive and no flags.
    #[test]
    fn codex_cli_auto_selects_coding_agent() {
        let args: Vec<String> = "firstpass onboard"
            .split_whitespace()
            .map(String::from)
            .collect();
        let env = bare_env(false, true);
        assert!(wants_coding_agent(&args, false, &env));
    }

    /// Neither CLI, non-interactive, no flags → NOT coding-agent (gets minimal observe config).
    #[test]
    fn no_cli_no_flags_non_interactive_not_coding_agent() {
        let args: Vec<String> = "firstpass onboard"
            .split_whitespace()
            .map(String::from)
            .collect();
        let env = bare_env(false, false);
        assert!(!wants_coding_agent(&args, false, &env));
    }

    /// Any ladder flag short-circuits coding-agent detection regardless of CLI.
    #[test]
    fn ladder_flag_disables_auto_coding_agent() {
        let args: Vec<String> = "firstpass onboard --provider anthropic --shape prose"
            .split_whitespace()
            .map(String::from)
            .collect();
        // Even if claude is on PATH, explicit flags win.
        let env = bare_env(true, false);
        assert!(!wants_coding_agent(&args, false, &env));
    }

    /// --yes skips the interactive prompt but does NOT block auto-detect when a coding CLI
    /// is on PATH. Auto-detect + --yes = coding agent (non-interactively confirmed).
    #[test]
    fn yes_flag_does_not_block_auto_coding_agent() {
        let args: Vec<String> = "firstpass onboard --yes"
            .split_whitespace()
            .map(String::from)
            .collect();
        let env = bare_env(true, false);
        assert!(wants_coding_agent(&args, false, &env));
    }

    // --- minimal config selection ---

    /// Non-interactive, no CLI, no flags → plan uses minimal observe config.
    #[test]
    fn minimal_config_on_non_interactive_non_detected() {
        use firstpass_proxy::onboard::{ConfigPlan, render_minimal_observe_config};
        let cfg = ConfigPlan {
            path: std::path::PathBuf::from("firstpass.toml"),
            choice: LadderChoice {
                provider: Provider::Anthropic,
                ..LadderChoice::default()
            },
            coding_agent: false,
            minimal: true,
        };
        let toml = render_minimal_observe_config(cfg.choice.provider);
        assert!(
            toml.contains("non-empty"),
            "minimal config uses non-empty gate"
        );
        assert!(
            !toml.contains("extract-shape"),
            "minimal config has no schema gate"
        );
        // mode = "observe" (not enforce) — the route must not set enforce mode
        assert!(
            !toml.contains("mode   = \"enforce\""),
            "minimal config must not be enforce mode"
        );
        assert!(
            toml.contains("mode   = \"observe\""),
            "minimal config must set observe mode"
        );
    }

    // --- START_HERE / HELP shape ---

    /// The short blurb is short — at most 10 lines, so it doesn't overwhelm a first-time user.
    #[test]
    fn start_here_is_short() {
        let lines = START_HERE.lines().count();
        assert!(
            lines <= 10,
            "START_HERE is {lines} lines — keep it ≤10 so it fits a standard terminal"
        );
    }

    /// The long --help output has the headings that group commands.
    #[test]
    fn help_has_section_headings() {
        for heading in &["START:", "RUN:", "SEE:", "PROVE:", "ADVANCED:"] {
            assert!(
                HELP.contains(heading),
                "HELP missing section heading `{heading}`"
            );
        }
    }
}

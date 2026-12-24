//! Two real `firstpass up` processes as replicas 0 and 1 of 2 (ADR 0022): separate stores, one mock
//! provider that adds up what it bills.
#![cfg(unix)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use bytes::Bytes;
use firstpass_core::ReplicaRef;
use firstpass_proxy::{cli, store};
use serde_json::{Value, json};

/// Every answer costs its `max_tokens` at $1000 per million output tokens: 100 tokens is $0.10. The
/// input is free, so a request's worst case is exactly what it is billed.
const PRICE: &str = "[[price]]\nmodel = \"anthropic/mock\"\ninput_per_mtok = 0.0\n\
     output_per_mtok = 1000.0\n";
const ROUTE: &str = "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/mock\"]\n\
     gates = [\"non-empty\"]\n";

#[derive(Clone, Default)]
struct Billed(Arc<AtomicU64>);

impl Billed {
    fn usd(&self) -> f64 {
        self.0.load(Ordering::SeqCst) as f64 / 1000.0
    }
}

async fn answer(State(billed): State<Billed>, body: Bytes) -> Json<Value> {
    let req: Value = serde_json::from_slice(&body).unwrap();
    let tokens = req["max_tokens"].as_u64().unwrap();
    if req.to_string().contains("never answered") {
        std::future::pending::<()>().await;
    }
    billed.0.fetch_add(tokens, Ordering::SeqCst);
    // Long enough that concurrent requests overlap.
    tokio::time::sleep(Duration::from_millis(20)).await;
    Json(json!({
        "id": "msg_mock", "type": "message", "role": "assistant", "model": req["model"],
        "content": [{ "type": "text", "text": "ok" }], "stop_reason": "end_turn",
        "usage": { "input_tokens": 1, "output_tokens": tokens },
    }))
}

async fn provider() -> (String, Billed) {
    let billed = Billed::default();
    let app = Router::new()
        .route("/v1/messages", post(answer))
        .with_state(billed.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}"), billed)
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fp-replicas-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The binary with nothing inherited from this machine's environment.
fn firstpass(args: &[&str], env: &[(&str, &str)]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_firstpass"));
    c.args(args)
        .env_clear()
        .env("RUST_LOG", "info")
        .env("NO_COLOR", "1")
        .envs(env.iter().copied());
    c
}

struct Replica {
    proc: Child,
    url: String,
    db: PathBuf,
    log: PathBuf,
}

impl Drop for Replica {
    fn drop(&mut self) {
        let _ = self.proc.kill();
        let _ = self.proc.wait();
    }
}

impl Replica {
    /// Start `fp-<ordinal>` of 2 on the store `dir/fp-<ordinal>.db` and wait until it is ready.
    async fn start(dir: &Path, ordinal: u32, upstream: &str) -> Self {
        let id = format!("fp-{ordinal}");
        let env = [("FIRSTPASS_REPLICA_ID", &*id), ("FIRSTPASS_REPLICAS", "2")];
        Self::start_with(dir, &id, upstream, &env).await
    }

    async fn start_with(dir: &Path, id: &str, upstream: &str, env: &[(&str, &str)]) -> Self {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let bind = format!("127.0.0.1:{port}");
        let db = dir.join(format!("{id}.db"));
        let log = dir.join(format!("{id}.log"));
        let out = std::fs::File::create(&log).unwrap();
        let proc = firstpass(
            &["up"],
            &[
                ("FIRSTPASS_PROMPT_SALT", "test-salt"),
                (
                    "FIRSTPASS_CONFIG",
                    dir.join("firstpass.toml").to_str().unwrap(),
                ),
                ("FIRSTPASS_DB", db.to_str().unwrap()),
                ("FIRSTPASS_BIND", &bind),
                ("FIRSTPASS_UPSTREAM_ANTHROPIC", upstream),
            ],
        )
        .envs(env.iter().copied())
        .stderr(out.try_clone().unwrap())
        .stdout(out)
        .spawn()
        .unwrap();
        let replica = Self {
            proc,
            url: format!("http://{bind}"),
            db,
            log,
        };
        let until = Instant::now() + Duration::from_secs(60);
        while reqwest::get(format!("{}/readyz", replica.url))
            .await
            .is_err()
        {
            assert!(Instant::now() < until, "not ready:\n{}", replica.logged());
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        replica
    }

    fn logged(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap()
    }

    /// Send `signal` and wait for the process to be gone.
    fn stop(&mut self, signal: &str) {
        self.signal(signal);
        self.proc.wait().unwrap();
    }

    fn signal(&self, signal: &str) {
        let pid = self.proc.id().to_string();
        assert!(
            Command::new("kill")
                .args([signal, &pid])
                .status()
                .unwrap()
                .success()
        );
    }

    /// One request costing `tokens`/1000 dollars, on one session. With no `key` the day cap counts
    /// it against the tenant.
    fn request(
        &self,
        key: Option<&str>,
        mode: &str,
        tokens: u32,
        say: &str,
    ) -> reqwest::RequestBuilder {
        let req = reqwest::Client::new()
            .post(format!("{}/v1/messages", self.url))
            .header("x-firstpass-session", "one-session")
            .header("x-firstpass-mode", mode)
            .json(&json!({ "model": "mock", "max_tokens": tokens,
                "messages": [{ "role": "user", "content": say }] }));
        match key {
            Some(key) => req.header("x-api-key", key),
            None => req,
        }
    }

    /// `n` concurrent $0.10 requests on one session and one caller key: how many were served, and
    /// the body of one that was refused.
    async fn send(&self, n: usize) -> (usize, Option<Value>) {
        self.send_as(n, Some("one-caller"), "enforce").await
    }

    async fn send_as(&self, n: usize, key: Option<&str>, mode: &str) -> (usize, Option<Value>) {
        let calls = (0..n).map(|_| {
            let req = self.request(key, mode, 100, "hi");
            tokio::spawn(async move {
                let res = req.send().await.ok()?;
                let status = res.status().as_u16();
                assert!(matches!(status, 200 | 402), "{status}");
                Some((status, res.json::<Value>().await.ok()?))
            })
        });
        let (mut served, mut refused) = (0, None);
        for call in calls.collect::<Vec<_>>() {
            match call.await.unwrap() {
                Some((200, _)) => served += 1,
                Some((_, body)) => refused = Some(body),
                None => {} // the process was killed mid-request
            }
        }
        (served, refused)
    }

    /// Receipts stored, once at least `n` are.
    async fn receipts(&self, n: usize) -> Vec<firstpass_core::Trace> {
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            let traces = store::load_all_traces(&self.db).unwrap();
            if traces.len() >= n {
                return traces;
            }
            assert!(Instant::now() < until, "{} of {n} receipts", traces.len());
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    fn export(&self) -> String {
        let to = self.db.with_extension("jsonl");
        let to = to.to_str().unwrap().to_owned();
        assert!(self.tool(&["export", "--out", &to]).status.success());
        to
    }

    /// A subcommand against this replica's store and config. The environment does not name the
    /// replica: what the command says about it must come from the receipts.
    fn tool(&self, args: &[&str]) -> Output {
        let config = self.db.with_file_name("firstpass.toml");
        let env = [
            ("FIRSTPASS_DB", self.db.to_str().unwrap()),
            ("FIRSTPASS_CONFIG", config.to_str().unwrap()),
        ];
        firstpass(args, &env).output().unwrap()
    }
}

fn write_config(dir: &Path, extra: &str) {
    std::fs::write(dir.join("firstpass.toml"), format!("{extra}{PRICE}{ROUTE}")).unwrap();
}

async fn pair(dir: &Path, upstream: &str) -> [Replica; 2] {
    let (a, b) = tokio::join!(
        Replica::start(dir, 0, upstream),
        Replica::start(dir, 1, upstream)
    );
    [a, b]
}

fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// 1 and 2. Both replicas are asked for the whole cap at once; together they are billed the cap and
/// no more. A reload (SIGHUP) of the same file must not hand either of them the undivided cap.
#[tokio::test(flavor = "multi_thread")]
async fn the_whole_deployment_stays_under_one_cap_and_a_reload_does_not_lift_it() {
    for cap in ["per_session_usd", "per_day_usd"] {
        let dir = scratch();
        write_config(&dir, &format!("[budget]\n{cap} = 2.0\n"));
        let (upstream, billed) = provider().await;
        let [a, b] = pair(&dir, &upstream).await;

        let ((served_a, refused), (served_b, _)) = tokio::join!(a.send(40), b.send(40));
        assert!(
            billed.usd() <= 2.0 + 1e-9,
            "{cap}: billed ${}",
            billed.usd()
        );
        // Not vacuous: each spent its half (give or take float rounding on the last request).
        assert!((9..=10).contains(&served_a), "{cap}: {served_a}");
        assert!((9..=10).contains(&served_b), "{cap}: {served_b}");
        let said = refused.expect("some were refused").to_string();
        assert!(said.contains("this replica's share: 1/2"), "{said}");

        for r in [&a, &b] {
            r.signal("-HUP");
            let until = Instant::now() + Duration::from_secs(10);
            while !r.logged().contains("config reloaded") {
                assert!(Instant::now() < until, "{}", r.logged());
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        tokio::join!(a.send(40), b.send(40));
        assert!(
            billed.usd() <= 2.0 + 1e-9,
            "{cap}: billed ${} after a reload",
            billed.usd()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The most any principal has spent, as far as the store at `db` knows.
fn stored_spend(db: &Path) -> f64 {
    let conn = rusqlite::Connection::open(db).unwrap();
    conn.query_row(
        "SELECT coalesce(max(spent), 0.0) FROM budget_day",
        [],
        |r| r.get(0),
    )
    .unwrap()
}

/// One proxy on its own: what a key has spent today still counts after a restart, a crash included.
#[tokio::test(flavor = "multi_thread")]
async fn todays_spend_still_counts_after_a_restart() {
    for signal in ["-TERM", "-KILL"] {
        let dir = scratch();
        write_config(&dir, "[budget]\nper_day_usd = 0.55\n");
        let (upstream, billed) = provider().await;
        let mut a = Replica::start_with(&dir, "one", &upstream, &[]).await;
        assert_eq!(a.send(5).await.0, 5);
        a.receipts(5).await;
        // A kill loses what the writer had not stored yet, so wait until it has.
        let until = Instant::now() + Duration::from_secs(60);
        while signal == "-KILL" && stored_spend(&a.db) < 0.5 - 1e-9 {
            assert!(Instant::now() < until, "{}", a.logged());
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        a.stop(signal);
        assert!(!a.logged().contains("trace writer"), "{}", a.logged());

        let a = Replica::start_with(&dir, "one", &upstream, &[]).await;
        let (served, refused) = a.send(1).await;
        assert_eq!(served, 0, "{signal}: served past the cap");
        assert!(refused.is_some());
        assert!((billed.usd() - 0.5).abs() < 1e-9);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The day cap has one bucket per caller key and one for a tenant's requests without a key. After a
/// restart each has what was charged to it, not what was charged to another. A 402 from either
/// names the replica's share, on enforce and on passthrough.
#[tokio::test(flavor = "multi_thread")]
async fn a_restart_does_not_move_spend_between_buckets() {
    for mode in ["enforce", "observe"] {
        for (payer, others) in [
            (Some("a"), [Some("b"), None]),
            (None, [Some("a"), Some("b")]),
        ] {
            let case = format!("{mode} {payer:?}");
            let dir = scratch();
            write_config(&dir, "[budget]\nper_day_usd = 0.7\n");
            let (upstream, _) = provider().await;
            let mut a = Replica::start(&dir, 0, &upstream).await;
            assert_eq!(a.send_as(3, payer, mode).await.0, 3, "{case}");
            a.stop("-TERM");

            let a = Replica::start(&dir, 0, &upstream).await;
            let (served, refused) = a.send_as(1, payer, mode).await;
            assert_eq!(served, 0, "{case}");
            let said = refused.unwrap().to_string();
            assert!(said.contains("this replica's share: 1/2"), "{case}: {said}");
            for other in others {
                assert_eq!(
                    a.send_as(3, other, mode).await.0,
                    3,
                    "{case}: {other:?} paid"
                );
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// Killed with a call in flight that holds all that was left of the cap: the hold does not outlive
/// the process, and what was settled before it does.
#[tokio::test(flavor = "multi_thread")]
async fn a_crash_drops_open_reservations_and_keeps_settled_spend() {
    let dir = scratch();
    write_config(&dir, "[budget]\nper_day_usd = 0.55\n");
    let (upstream, _) = provider().await;
    let mut a = Replica::start_with(&dir, "one", &upstream, &[]).await;
    assert_eq!(a.send(1).await.0, 1);
    let open = a.request(Some("one-caller"), "enforce", 440, "never answered");
    let open = tokio::spawn(open.send());
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(
        a.send(1).await.0,
        0,
        "the open call holds the rest of the cap"
    );
    a.stop("-KILL");
    assert!(open.await.unwrap().is_err());

    let a = Replica::start_with(&dir, "one", &upstream, &[]).await;
    assert_eq!(a.send(4).await.0, 4, "the hold outlived the process");
    assert_eq!(a.send(1).await.0, 0, "the settled spend did not");
    let _ = std::fs::remove_dir_all(&dir);
}

/// 3. An auditor given both exports and a published manifest accepts them, and only them.
#[tokio::test(flavor = "multi_thread")]
async fn both_exports_verify_together_and_a_missing_cut_or_repeated_one_does_not() {
    let dir = scratch();
    write_config(&dir, "");
    let (upstream, _) = provider().await;
    let [mut a, mut b] = pair(&dir, &upstream).await;
    tokio::join!(a.send(3), b.send(3));
    a.stop("-TERM");
    b.stop("-TERM");

    let manifest = dir.join("manifest.txt");
    let lines = [&a, &b].map(|r| text(&r.tool(&["checkpoint"])));
    assert!(
        lines[1].starts_with("firstpass-checkpoint v1 traces@fp-1 3 "),
        "{lines:?}"
    );
    std::fs::write(&manifest, lines.concat()).unwrap();
    let manifest = manifest.to_str().unwrap();
    let (fa, fb) = (a.export(), b.export());
    let verify = |files: &[&str]| {
        let mut args = vec!["verify", "--checkpoint", manifest];
        for f in files {
            args.extend(["--file", f]);
        }
        let o = firstpass(&args, &[]).output().unwrap();
        (o.status.code().unwrap(), text(&o))
    };
    let (code, said) = verify(&[&fa, &fb]);
    assert_eq!(code, 0, "{said}");

    let (code, said) = verify(&[&fa]);
    assert_eq!(code, 5, "{said}");
    assert!(
        said.contains("MISSING: no chain given for replica fp-1"),
        "{said}"
    );

    let (code, said) = verify(&[&fa, &fb, &fb]);
    assert_eq!(code, 1, "{said}");
    assert!(
        said.contains("DUPLICATE: 2 chains claim to be replica fp-1"),
        "{said}"
    );

    let kept: Vec<String> = std::fs::read_to_string(&fb)
        .unwrap()
        .lines()
        .take(2)
        .map(str::to_owned)
        .collect();
    std::fs::write(&fb, kept.join("\n")).unwrap();
    let (code, said) = verify(&[&fa, &fb]);
    assert_eq!(code, 3, "{said}");
    assert!(
        said.contains("TRUNCATED: traces@fp-1 has 2 receipts"),
        "{said}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// 4. Killed under load and started again, a replica goes on with the same chain.
#[tokio::test(flavor = "multi_thread")]
async fn a_replica_killed_under_load_continues_its_chain() {
    let dir = scratch();
    write_config(&dir, "");
    let (upstream, _) = provider().await;
    let mut a = Replica::start(&dir, 0, &upstream).await;
    a.send(5).await;
    a.receipts(5).await;
    let ((), _) = tokio::join!(
        async {
            tokio::time::sleep(Duration::from_millis(60)).await;
            a.signal("-KILL");
        },
        a.send(300)
    );
    a.proc.wait().unwrap();
    let before = store::load_all_traces(&a.db).unwrap().len();
    drop(a);

    let a = Replica::start(&dir, 0, &upstream).await;
    a.send(5).await;
    let traces = a.receipts(before + 5).await;
    let report = cli::verify_receipts(&traces);
    assert!(report.valid, "{report:?}");
    let me = ReplicaRef::new("fp-0", 2).unwrap();
    assert!(traces.iter().all(|t| t.replica.as_ref() == Some(&me)));
    let _ = std::fs::remove_dir_all(&dir);
}

/// 5 and 6. What would fork a chain, spend past a cap or make a false claim does not start.
#[tokio::test(flavor = "multi_thread")]
async fn what_replicas_cannot_do_correctly_does_not_start() {
    let dir = scratch();
    write_config(&dir, "");
    let (upstream, _) = provider().await;
    let a = Replica::start(&dir, 0, &upstream).await;

    let challenger = dir.join("challenger.toml");
    std::fs::write(
        &challenger,
        "[[route]]\nmatch = {}\nmode = \"enforce\"\nladder = [\"anthropic/claude-sonnet-5\"]\n\
         gates = [\"non-empty\"]\n[[route.challenger]]\n\
         ladder = [\"anthropic/claude-haiku-4-5\"]\npercent = 50.0\n",
    )
    .unwrap();
    let own = dir.join("other.db");
    let base = [
        ("FIRSTPASS_REPLICA_ID", "fp-1"),
        ("FIRSTPASS_REPLICAS", "2"),
        ("FIRSTPASS_PROMPT_SALT", "test-salt"),
        ("FIRSTPASS_DB", own.to_str().unwrap()),
        ("FIRSTPASS_BIND", "127.0.0.1:0"),
    ];
    for (key, value, says) in [
        ("FIRSTPASS_DB", a.db.to_str().unwrap(), "OtherWriter"),
        (
            "FIRSTPASS_REPLICA_ID",
            "fp-2",
            "below the number of replicas",
        ),
        (
            "FIRSTPASS_VIRTUAL_KEYS",
            "1",
            "FIRSTPASS_VIRTUAL_KEYS with more than one replica needs FIRSTPASS_REDIS_URL",
        ),
        (
            "FIRSTPASS_MCP_GATEWAY",
            "1",
            "FIRSTPASS_MCP_GATEWAY with more than one replica needs FIRSTPASS_REDIS_URL",
        ),
        (
            "FIRSTPASS_PROMPT_SALT",
            "firstpass-dev-salt",
            "set FIRSTPASS_PROMPT_SALT",
        ),
        (
            "FIRSTPASS_CONFIG",
            challenger.to_str().unwrap(),
            "no redis_url",
        ),
    ] {
        let mut proc = firstpass(&["up"], &base)
            .env(key, value)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        while proc.try_wait().unwrap().is_none() && Instant::now() < until {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let _ = proc.kill();
        let o = proc.wait_with_output().unwrap();
        assert_eq!(o.status.code(), Some(1), "{key}={value}: {}", text(&o));
        assert!(text(&o).contains(says), "{key}={value}: {}", text(&o));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// 7. Only the replica that wrote a receipt takes feedback on it. The other says why, and every
/// view of one replica's store says whose it is.
#[tokio::test(flavor = "multi_thread")]
async fn feedback_goes_to_the_replica_that_wrote_the_receipt_and_views_name_theirs() {
    let dir = scratch();
    write_config(&dir, "");
    let (upstream, _) = provider().await;
    let [a, b] = pair(&dir, &upstream).await;
    a.send(1).await;
    a.receipts(1).await;

    let client = reqwest::Client::new();
    let get = async |r: &Replica, path: &str| -> Value {
        let url = format!("{}{path}", r.url);
        client.get(url).send().await.unwrap().json().await.unwrap()
    };
    let page = get(&a, "/v1/receipts").await;
    let id = page["receipts"][0]["trace_id"].as_str().unwrap().to_owned();
    for path in [
        "/v1/receipts",
        "/v1/spend",
        "/v1/experiments",
        "/v1/capabilities",
    ] {
        let seen = &get(&b, path).await["replica"];
        assert_eq!(seen, &json!({ "id": "fp-1", "of": 2 }), "{path}");
    }

    let report = async |r: &Replica| {
        let res = client
            .post(format!("{}/v1/feedback", r.url))
            .json(&json!({ "trace_id": id, "gate_id": "ci", "verdict": "pass", "reporter": "ci" }))
            .send()
            .await
            .unwrap();
        (res.status().as_u16(), res.text().await.unwrap())
    };
    let (status, said) = report(&b).await;
    assert_eq!(status, 404, "{said}");
    assert!(said.contains("This is replica fp-1 of 2"), "{said}");
    let (status, said) = report(&a).await;
    assert_eq!(status, 202, "{said}");

    // Reports, from the store alone.
    for cmd in [
        "savings",
        "spend",
        "evals",
        "latency",
        "scorecard",
        "predictor-eval",
    ] {
        let o = a.tool(&[cmd]);
        assert!(
            text(&o).starts_with("replica fp-0 of 2 only"),
            "{cmd}: {}",
            text(&o)
        );
        let v: Value = serde_json::from_slice(&a.tool(&[cmd, "--json"]).stdout).unwrap();
        assert_eq!(v["replica"]["id"], "fp-0", "{cmd}: {v}");
    }
    for args in [&["experiment"][..], &["ope", "--start-rung", "0"]] {
        assert!(
            text(&a.tool(args)).contains("replica fp-0 of 2 only"),
            "{args:?}"
        );
    }
    let o = a.tool(&["calibrate"]);
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    assert!(text(&o).contains("replica fp-0 of 2 only"), "{}", text(&o));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A store keeps the identity its chain was written under: any other start would add a receipt that
/// makes the chain MIXED for good. One that had none can be given one, and the number of replicas may
/// change, which `verify` allows for.
#[tokio::test(flavor = "multi_thread")]
async fn a_store_does_not_change_hands() {
    let dir = scratch();
    write_config(&dir, "[budget]\nper_day_usd = 100.0\n");
    let (upstream, _) = provider().await;
    let named = |id, of| [("FIRSTPASS_REPLICA_ID", id), ("FIRSTPASS_REPLICAS", of)];
    let mut n = 0;
    for (env, warns) in [
        (&[][..], false),
        (&named("fp-0", "2"), true),
        (&named("fp-0", "2"), false),
        (&named("fp-0", "3"), true),
        (&named("fp-0", "1"), true),
    ] {
        let mut r = Replica::start_with(&dir, "fp-0", &upstream, env).await;
        assert_eq!(
            r.logged().contains("number of replicas changed"),
            warns,
            "{env:?}"
        );
        assert_eq!(r.send(1).await.0, 1);
        n += 1;
        r.receipts(n).await;
        r.stop("-INT");
    }
    let db = dir.join("fp-0.db");
    for env in [
        &[][..],
        &named("fp-1", "2"),
        &named("other-0", "2"),
        &named("fp-1", "3"),
    ] {
        let mut proc = firstpass(
            &["up"],
            &[
                ("FIRSTPASS_PROMPT_SALT", "test-salt"),
                ("FIRSTPASS_DB", db.to_str().unwrap()),
                ("FIRSTPASS_BIND", "127.0.0.1:0"),
            ],
        )
        .envs(env.iter().copied())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        while proc.try_wait().unwrap().is_none() && Instant::now() < until {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let _ = proc.kill();
        let said = text(&proc.wait_with_output().unwrap());
        assert!(said.contains("belongs to replica fp-0"), "{env:?}: {said}");
        assert!(said.contains("FIRSTPASS_REPLICA_ID=fp-0"), "{said}");
    }
    let out = firstpass(&["verify"], &[("FIRSTPASS_DB", db.to_str().unwrap())]);
    let out = { out }.output().unwrap();
    // The chain is whole; only fp-1 and fp-2, which this store cannot have, are missing.
    assert_eq!(out.status.code(), Some(5), "{}", text(&out));
    assert!(!text(&out).contains("MIXED"), "{}", text(&out));
    let _ = std::fs::remove_dir_all(&dir);
}

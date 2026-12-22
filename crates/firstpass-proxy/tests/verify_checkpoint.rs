//! `firstpass checkpoint` / `verify --checkpoint`, through the real binary.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use firstpass_core::Trace;
use firstpass_proxy::store;

fn trace(session: &str) -> Trace {
    serde_json::from_value(serde_json::json!({
        "trace_id": uuid::Uuid::now_v7(),
        "prev_hash": "",
        "tenant_id": "acme",
        "session_id": session,
        "ts": "2026-01-02T03:04:05Z",
        "mode": "observe",
        "policy": { "id": "observe-passthrough@v0", "explore": false },
        "request": {
            "api": "anthropic.messages",
            "prompt_hash": "ab",
            "features": firstpass_core::Features::new(firstpass_core::TaskKind::Other),
        },
        "attempts": [],
        "final": {
            "served_rung": null,
            "served_from": "attempt",
            "total_cost_usd": 0.0,
            "gate_cost_usd": 0.0,
            "total_latency_ms": 1,
            "escalations": 0,
            "counterfactual_baseline_usd": 0.0,
            "savings_usd": 0.0
        }
    }))
    .unwrap()
}

/// A fresh database whose chain holds one receipt per session name, written by the real writer.
async fn db_with(sessions: &[&str]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("fp-checkpoint-{}.db", uuid::Uuid::now_v7()));
    append(&path, sessions).await;
    path
}

async fn append(db: &Path, sessions: &[&str]) {
    let (tx, writer) = store::open(db).unwrap();
    for s in sessions {
        tx.send(trace(s)).await.unwrap();
    }
    drop(tx);
    writer.await.unwrap();
}

fn run(db: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_firstpass"))
        .args(args)
        .env_clear()
        .env("FIRSTPASS_DB", db)
        .output()
        .unwrap()
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn checkpoint(db: &Path) -> String {
    let o = run(db, &["checkpoint"]);
    assert!(o.status.success(), "{o:?}");
    stdout(&o).trim().to_owned()
}

fn verify(db: &Path, line: &str) -> Output {
    run(db, &["verify", "--checkpoint", line])
}

#[tokio::test]
async fn checkpoint_holds_as_the_chain_grows() {
    let db = db_with(&["a", "b", "c"]).await;
    let line = checkpoint(&db);
    assert!(
        line.starts_with("firstpass-checkpoint v1 traces 3 "),
        "{line}"
    );
    assert!(verify(&db, &line).status.success());

    append(&db, &["d", "e"]).await;
    let o = verify(&db, &line);
    assert!(o.status.success(), "{o:?}");
    assert!(stdout(&o).contains("OK: checkpoint holds for traces record 3"));

    let json: serde_json::Value =
        serde_json::from_str(&stdout(&run(&db, &["checkpoint", "--json"]))).unwrap();
    assert_eq!(json[0]["records"], 5);
    assert_eq!(json[0]["head_ts"], "2026-01-02T03:04:05Z");
    assert_eq!(json[0]["feature_version"], firstpass_core::FEATURE_VERSION);

    // A file of lines works too.
    let file = db.with_extension("checkpoints");
    std::fs::write(&file, format!("# published\n{line}\n")).unwrap();
    assert!(verify(&db, file.to_str().unwrap()).status.success());
}

#[tokio::test]
async fn truncation_below_the_checkpoint_exits_3() {
    let db = db_with(&["a", "b", "c"]).await;
    let line = checkpoint(&db);
    rusqlite::Connection::open(&db)
        .unwrap()
        .execute("DELETE FROM traces WHERE seq = 3", [])
        .unwrap();
    assert!(
        run(&db, &["verify"]).status.success(),
        "a dropped tail verifies"
    );
    let o = verify(&db, &line);
    assert_eq!(o.status.code(), Some(3), "{o:?}");
    assert!(stdout(&o).contains("TRUNCATED: traces has 2 receipts"));
}

#[tokio::test]
async fn a_rewritten_chain_passes_plain_verify_and_fails_the_checkpoint() {
    let honest = db_with(&["a", "b", "c"]).await;
    let line = checkpoint(&honest);
    // The database holder rebuilds the whole chain with record 2 changed.
    let forged = db_with(&["a", "forged", "c", "d"]).await;
    assert!(run(&forged, &["verify"]).status.success());
    let o = verify(&forged, &line);
    assert_eq!(o.status.code(), Some(4), "{o:?}");
    assert!(stdout(&o).contains("REWRITTEN: traces record 3"));
    let o = run(&forged, &["verify", "--json", "--checkpoint", &line]);
    assert_eq!(o.status.code(), Some(4));
    let v: serde_json::Value = serde_json::from_str(&stdout(&o)).unwrap();
    assert_eq!(v["checkpoints"][0]["status"], "rewritten");
}

#[tokio::test]
async fn unusable_checkpoints_exit_2() {
    let db = db_with(&["a"]).await;
    let empty = db.with_extension("empty");
    std::fs::write(&empty, "# nothing here\n").unwrap();
    for bad in [
        "firstpass-checkpoint v1 traces 1 nothex",
        "/no/such/file",
        empty.to_str().unwrap(),
    ] {
        assert_eq!(verify(&db, bad).status.code(), Some(2), "{bad}");
    }
    assert_eq!(run(&db, &["verify", "--checkpoint"]).status.code(), Some(2));
}

#[test]
fn checkpoint_does_not_create_a_missing_store() {
    let db = std::env::temp_dir().join(format!("fp-checkpoint-none-{}.db", uuid::Uuid::now_v7()));
    assert!(!run(&db, &["checkpoint"]).status.success());
    assert!(!db.exists());
}

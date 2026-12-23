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

/// Store rotation: archive the live DB, start a fresh chain at genesis, verify each independently.
///
/// This proves the rotation runbook procedure:
///  1. Write receipts and checkpoint the live chain.
///  2. Move the DB to an archive path (simulating `mv firstpass.db archive/firstpass-DATE.db`).
///  3. Write more receipts to a NEW database at the original path (new chain, starts at genesis).
///  4. `verify --checkpoint <line>` on the ARCHIVE passes (complete chain, checkpoint matches).
///  5. Plain `verify` on the NEW store passes (genesis chain).
///
/// Nothing links the new chain to the old one — that is correct. An auditor with the published
/// checkpoint can verify the archive; they cannot cross-verify between the two stores.
#[tokio::test]
async fn rotation_archive_verifies_independently_of_new_store() {
    // --- Phase 1: write to the live DB and checkpoint it ---
    let live = std::env::temp_dir().join(format!("fp-rotate-live-{}.db", uuid::Uuid::now_v7()));
    append(&live, &["r1", "r2", "r3"]).await;
    let live_checkpoint = checkpoint(&live);
    assert!(
        live_checkpoint.starts_with("firstpass-checkpoint v1 traces 3 "),
        "unexpected checkpoint format: {live_checkpoint}"
    );

    // --- Phase 2: rotate — move the live DB to the archive path ---
    let archive = live.with_extension("archive.db");
    std::fs::rename(&live, &archive).expect("rename to archive failed");
    // WAL/SHM files should not exist after a clean writer shutdown (store::open drains), but
    // move them if present so the archive is self-contained.
    for ext in ["-wal", "-shm"] {
        let src = {
            let mut p = live.clone();
            p.set_extension(format!("db{ext}"));
            p
        };
        let dst = {
            let mut p = archive.clone();
            p.set_extension(format!("archive.db{ext}"));
            p
        };
        let _ = std::fs::rename(&src, &dst); // ok if absent
    }

    // --- Phase 3: start a fresh chain at the original path ---
    // `live` no longer exists; writing to it creates a new DB from genesis.
    append(&live, &["n1", "n2"]).await;

    // --- Phase 4: `verify --checkpoint` on the archive passes ---
    let o = verify(&archive, &live_checkpoint);
    assert!(
        o.status.success(),
        "archive verify --checkpoint failed:\n{}",
        String::from_utf8_lossy(&o.stdout)
    );
    assert!(
        stdout(&o).contains("OK: checkpoint holds for traces record 3"),
        "expected checkpoint-holds message in: {}",
        stdout(&o)
    );

    // --- Phase 5: plain `verify` on the new store passes (genesis chain) ---
    let o_new = run(&live, &["verify"]);
    assert!(
        o_new.status.success(),
        "new store verify failed:\n{}",
        String::from_utf8_lossy(&o_new.stdout)
    );

    // The two stores are independent: the archive's checkpoint does NOT validate the new store
    // (the new store started at genesis, so its record count and head hash differ).
    let o_cross = verify(&live, &live_checkpoint);
    assert_ne!(
        o_cross.status.code(),
        Some(0),
        "cross-store checkpoint should NOT pass"
    );
}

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

// --- Replica chains (ADR 0022) ------------------------------------------------------------------

/// A store of `n` receipts written by replica `id` of `of`, and its export.
async fn replica_store(id: &str, of: u32, n: usize) -> (PathBuf, String) {
    let db = std::env::temp_dir().join(format!("fp-set-{}.db", uuid::Uuid::now_v7()));
    append_as(&db, id, of, n).await;
    let export = db.with_extension("jsonl");
    std::fs::write(&export, run(&db, &["export"]).stdout).unwrap();
    (db, export.to_str().unwrap().to_owned())
}

async fn append_as(db: &Path, id: &str, of: u32, n: usize) {
    let replica = firstpass_core::ReplicaRef::new(id, of).unwrap();
    let mode = firstpass_proxy::config::ReceiptsMode::BestEffort;
    let (tx, _spill, writer) = store::open_as(db, mode, Some(replica)).unwrap();
    for i in 0..n {
        tx.send(trace(&format!("s{i}"))).await.unwrap();
    }
    drop(tx);
    writer.await.unwrap();
}

/// `verify` over `files`, with no store and no environment.
fn verify_set(files: &[&str], manifest: Option<&Path>) -> Output {
    let mut args = vec!["verify"];
    for f in files {
        args.extend(["--file", f]);
    }
    if let Some(m) = manifest {
        args.extend(["--checkpoint", m.to_str().unwrap()]);
    }
    run(Path::new("/nonexistent/fp.db"), &args)
}

#[tokio::test]
async fn a_set_of_replica_chains_verifies_only_when_whole() {
    let (db0, f0) = replica_store("fp-0", 3, 2).await;
    let (db1, f1) = replica_store("fp-1", 3, 3).await;
    let empty = db0.with_extension("empty");
    std::fs::write(&empty, "").unwrap();
    let empty = empty.to_str().unwrap();
    let f2 = format!("fp-2={empty}");

    let lines = [checkpoint(&db0), checkpoint(&db1)];
    assert!(
        lines[1].starts_with("firstpass-checkpoint v1 traces@fp-1 3 "),
        "{lines:?}"
    );
    let manifest = db0.with_extension("manifest");
    std::fs::write(&manifest, lines.join("\n")).unwrap();

    let whole = verify_set(&[&f0, &f1, &f2], Some(&manifest));
    assert_eq!(whole.status.code(), Some(0), "{}", stdout(&whole));
    assert!(stdout(&whole).contains("OK: fp-1: 3 receipts"));

    // An empty export with no name proves nothing about fp-2.
    for files in [&[&f0, &f1][..], &[&f0, &f1, &empty.to_owned()][..]] {
        let files: Vec<&str> = files.iter().map(|f| f.as_str()).collect();
        let o = verify_set(&files, None);
        assert_eq!(o.status.code(), Some(5), "{}", stdout(&o));
        assert!(
            stdout(&o).contains("MISSING: no chain given for replica fp-2"),
            "{}",
            stdout(&o)
        );
    }
    // Calling a chain that has a checkpoint empty is truncation, not absence.
    let f1_empty = format!("fp-1={empty}");
    let o = verify_set(&[&f0, &f1_empty, &f2], Some(&manifest));
    assert_eq!(o.status.code(), Some(3), "{}", stdout(&o));

    let twice = verify_set(&[&f0, &f1, &f1, &f2], None);
    assert_eq!(twice.status.code(), Some(1), "{}", stdout(&twice));
    assert!(stdout(&twice).contains("DUPLICATE: 2 chains claim to be replica fp-1"));

    let short = db1.with_extension("short.jsonl");
    let text = std::fs::read_to_string(&f1).unwrap();
    std::fs::write(&short, text.lines().next().unwrap()).unwrap();
    let short = short.to_str().unwrap();
    let o = verify_set(&[&f0, short, &f2], Some(&manifest));
    assert_eq!(o.status.code(), Some(3), "{}", stdout(&o));
    assert!(stdout(&o).contains("TRUNCATED: traces@fp-1 has 1 receipts"));

    // JSON says the same, and one replica's own store is one chain of three.
    let o = run(&db0, &["verify", "--json"]);
    assert_eq!(o.status.code(), Some(5));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!((&v["valid"], &v["replica"]), (&true.into(), &"fp-0".into()));
    assert_eq!(v["set"][0]["problem"], "missing");
}

/// A store that ran alone and then became replica 0 keeps the checkpoint name it had.
#[tokio::test]
async fn a_store_that_becomes_a_replica_keeps_its_old_checkpoint() {
    let db = db_with(&["a", "b"]).await;
    let old = checkpoint(&db);
    append_as(&db, "fp-0", 1, 1).await;
    let o = verify(&db, &old);
    assert_eq!(o.status.code(), Some(0), "{}", stdout(&o));
    assert!(checkpoint(&db).starts_with("firstpass-checkpoint v1 traces 3 "));
}

/// A verified edit to a label breaks the chain like any other edit.
#[tokio::test]
async fn editing_a_replica_label_breaks_the_chain() {
    let (_db, f) = replica_store("fp-0", 2, 2).await;
    let text = std::fs::read_to_string(&f).unwrap();
    std::fs::write(&f, text.replace("\"of\":2", "\"of\":1")).unwrap();
    let o = verify_set(&[&f], None);
    assert_eq!(o.status.code(), Some(1), "{}", stdout(&o));
    assert!(stdout(&o).contains("TAMPERED"));
}

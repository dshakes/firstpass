//! `firstpass verify` and the MCP tool-receipt chain (ADR 0018 D6), through the real binary.
//! No tool receipts => output byte-identical to before; receipts => one extra line, same exit
//! rules, `tool_receipts` in `--json`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::process::{Command, Output};

use firstpass_core::tool_receipt::{Decision, Outcome, SchemaCheck, ToolCallReceipt};
use firstpass_proxy::store::{self, ToolReceiptWriter};

fn rec(tool: &str) -> ToolCallReceipt {
    ToolCallReceipt {
        receipt_id: uuid::Uuid::now_v7(),
        prev_hash: String::new(),
        tenant_id: "acme".to_owned(),
        key_id: None,
        session_id: None,
        ts: jiff::Timestamp::UNIX_EPOCH,
        server_id: "github".to_owned(),
        protocol_version: None,
        tool: tool.to_owned(),
        args_hash: "ab".repeat(32),
        args_bytes: 2,
        tool_def_hash: None,
        schema_check: SchemaCheck::Full,
        decision: Decision::Forwarded,
        deny_reason: None,
        deny_rule: None,
        upstream_status: Some(200),
        outcome: Outcome::Complete,
        is_error: Some(false),
        latency_ms: 1,
    }
}

fn db(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("fp-verify-{tag}-{}.db", uuid::Uuid::now_v7()))
}

fn verify(db: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_firstpass"))
        .arg("verify")
        .args(extra)
        .env_clear()
        .env("FIRSTPASS_DB", db)
        .output()
        .unwrap()
}

fn text(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

const TRACE_OK: &str = "OK: 0 receipts, hash chain intact from genesis\n";

#[test]
fn without_tool_receipts_output_is_unchanged() {
    // Fresh database, never migrated: what a user who never enabled the gateway has.
    let fresh = db("fresh");
    let o = verify(&fresh, &[]);
    assert!(o.status.success());
    assert_eq!(text(&o), TRACE_OK);
    // Migrated (table exists, empty): identical, and --json has no tool_receipts key.
    store::ensure_migrated(&fresh).unwrap();
    let o = verify(&fresh, &[]);
    assert!(o.status.success());
    assert_eq!(text(&o), TRACE_OK);
    let o = verify(&fresh, &["--json"]);
    let v: serde_json::Value = serde_json::from_str(&text(&o)).unwrap();
    assert!(v.get("tool_receipts").is_none(), "{v}");
    assert_eq!(v["valid"], true);
}

#[test]
fn with_tool_receipts_a_second_line_is_added_and_json_gains_a_key() {
    let p = db("ok");
    let mut w = ToolReceiptWriter::open(&p).unwrap();
    for t in ["a", "b", "c"] {
        w.append(rec(t)).unwrap();
    }
    drop(w);
    let o = verify(&p, &[]);
    assert!(o.status.success());
    assert_eq!(
        text(&o),
        format!("{TRACE_OK}OK: 3 tool receipts, hash chain intact from genesis\n")
    );
    let v: serde_json::Value = serde_json::from_str(&text(&verify(&p, &["--json"]))).unwrap();
    assert_eq!(v["tool_receipts"]["count"], 3);
    assert_eq!(v["tool_receipts"]["valid"], true);
    assert!(v["tool_receipts"].get("broken_at").is_none());
}

#[test]
fn a_tampered_tool_receipt_exits_nonzero_and_names_the_row() {
    let p = db("bad");
    let mut w = ToolReceiptWriter::open(&p).unwrap();
    for t in ["a", "b", "c"] {
        w.append(rec(t)).unwrap();
    }
    drop(w);
    rusqlite::Connection::open(&p)
        .unwrap()
        .execute("UPDATE tool_call_receipts SET body = replace(body, '\"tool\":\"b\"', '\"tool\":\"x\"') WHERE seq = 2", [])
        .unwrap();
    let o = verify(&p, &[]);
    assert_eq!(o.status.code(), Some(1));
    let t = text(&o);
    assert!(
        t.starts_with(TRACE_OK),
        "trace chain is still reported OK: {t}"
    );
    assert!(
        t.contains("TAMPERED: tool-receipt chain broke at receipt 1"),
        "{t}"
    );
    let v: serde_json::Value = serde_json::from_str(&text(&verify(&p, &["--json"]))).unwrap();
    assert_eq!(v["tool_receipts"]["valid"], false);
    assert_eq!(v["tool_receipts"]["broken_at"], 1);
}

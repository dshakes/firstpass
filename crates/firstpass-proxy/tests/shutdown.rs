//! SIGTERM through the real binary: nothing the server starts keeps the receipt writer waiting.
#![cfg(unix)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{BufRead, BufReader, Read};
use std::process::{Command, Stdio};

/// With a config file set the SIGHUP listener runs and holds the proxy state, receipt sender
/// included; it must let go before the writer is waited for.
#[test]
fn sigterm_drains_the_receipt_writer_without_hitting_its_limit() {
    let dir = std::env::temp_dir().join(format!("fp-shutdown-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = dir.join("firstpass.toml");
    std::fs::write(
        &config,
        "[[route]]\nmode = \"enforce\"\nladder = [\"anthropic/claude-haiku-4-5\"]\n",
    )
    .unwrap();
    let mut proxy = Command::new(env!("CARGO_BIN_EXE_firstpass"))
        .arg("up")
        .env_clear()
        .env("FIRSTPASS_DB", dir.join("t.db"))
        .env("FIRSTPASS_CONFIG", &config)
        .env("FIRSTPASS_BIND", "127.0.0.1:0")
        .env("RUST_LOG", "info")
        .env("NO_COLOR", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut out = BufReader::new(proxy.stdout.take().unwrap());
    let mut log = String::new();
    while !log.contains("offboard:") {
        assert_ne!(out.read_line(&mut log).unwrap(), 0, "exited early: {log}");
    }
    let kill = Command::new("kill")
        .args(["-TERM", &proxy.id().to_string()])
        .status()
        .unwrap();
    assert!(kill.success());
    out.read_to_string(&mut log).unwrap();
    assert!(proxy.wait().unwrap().success(), "{log}");
    assert!(!log.contains("trace writer"), "{log}");
    let _ = std::fs::remove_dir_all(&dir);
}

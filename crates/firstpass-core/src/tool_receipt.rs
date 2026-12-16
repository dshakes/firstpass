//! MCP tool-call receipt (ADR 0018 D6): one record per tool call, including denials, chained in
//! its own global hash chain, separate from the trace chain so the trace chain and `firstpass
//! verify` stay byte-identical for anyone who never enables the gateway.
//!
//! **The serde field names are the wire/audit contract.** The hash is [`record_hash`] over the
//! canonical JSON of the whole record (including `prev_hash`), so an auditor re-derives it from
//! the stored JSON alone. Deserialization rejects unknown fields: a field a verifier does not
//! know would be dropped on re-serialisation and silently change the hash.

use crate::error::Result;
use crate::hashchain::{Chained, GENESIS_HASH, record_hash};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// How completely the call's arguments were checked against the tool's `inputSchema`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaCheck {
    /// Every keyword in the schema was validated.
    Full,
    /// The schema uses keywords the validator ignores.
    Partial,
    /// No check ran (e.g. the tool was unknown).
    Skipped,
}

/// Whether the call reached the upstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// Forwarded to the upstream.
    Forwarded,
    /// Refused by policy; nothing was forwarded.
    Denied,
}

/// Why a call was denied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenyReason {
    /// Tool not in the gateway's cache.
    UnknownTool,
    /// Matched a `deny_tools` rule.
    DenyList,
    /// `allow_tools` is set and did not match.
    NotAllowed,
    /// Definition changed under `on_tool_change = "deny"`.
    ToolChanged,
    /// Arguments violated the tool's schema.
    SchemaViolation,
    /// Schema is only partly checkable and `on_unsupported_schema = "deny"`.
    UnsupportedSchema,
    /// No receipt slot was available.
    AuditBacklog,
}

/// What happened to the call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// Upstream returned a normal result.
    Complete,
    /// Upstream returned a result with `isError: true`.
    ToolError,
    /// Upstream asked for input and it was relayed.
    InputRequired,
    /// Upstream asked for input and policy blocked it.
    InputRequestBlocked,
    /// Upstream returned a JSON-RPC error.
    RpcError,
    /// Upstream returned a non-2xx status.
    UpstreamHttpError,
    /// Upstream rejected the gateway credential.
    UpstreamAuthRejected,
    /// Upstream header or idle timeout.
    Timeout,
    /// Connection-level failure.
    TransportError,
    /// The caller went away mid-call.
    ClientDisconnected,
    /// A response or SSE event exceeded `max_response_bytes`.
    ResultTooLarge,
    /// Denied before forwarding.
    NotForwarded,
}

/// One tool call, as stored and hashed. Optional fields are omitted when `None` (they are part of
/// the canonical form, so "absent" and "null" must not both occur).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCallReceipt {
    /// Time-ordered unique id (UUIDv7).
    pub receipt_id: Uuid,
    /// Hash of the previous receipt, or [`GENESIS_HASH`]. Assigned by the single writer.
    pub prev_hash: String,
    /// Authenticated tenant.
    pub tenant_id: String,
    /// Virtual-key id (ADR 0017), if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_id: Option<String>,
    /// Salted session hash, as for traces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// When the call was decided (RFC 3339).
    pub ts: Timestamp,
    /// The `[[mcp_server]]` id.
    pub server_id: String,
    /// `MCP-Protocol-Version` header, if sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_version: Option<String>,
    /// Tool name.
    pub tool: String,
    /// `sha256(tenant_salt || canonical_json(arguments))`, hex. Arguments are never stored.
    pub args_hash: String,
    /// Size of the arguments, bytes.
    pub args_bytes: u64,
    /// Hash of the tool definition; absent for `unknown_tool`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_def_hash: Option<String>,
    /// How completely the arguments were checked.
    pub schema_check: SchemaCheck,
    /// Forwarded or denied.
    pub decision: Decision,
    /// Why, when denied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deny_reason: Option<DenyReason>,
    /// The matching pattern, when a rule decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deny_rule: Option<String>,
    /// Upstream HTTP status, if there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_status: Option<u16>,
    /// What happened.
    pub outcome: Outcome,
    /// Raw `result.isError`, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    /// Wall time from request to outcome, milliseconds.
    pub latency_ms: u64,
}

impl Chained for ToolCallReceipt {
    fn prev_hash(&self) -> &str {
        &self.prev_hash
    }
}

impl ToolCallReceipt {
    /// This receipt's hash: SHA-256 over its canonical JSON (covers `prev_hash`).
    ///
    /// # Errors
    /// [`crate::Error::Json`] if it cannot be serialized.
    pub fn hash(&self) -> Result<String> {
        record_hash(self)
    }
}

/// Verify `receipts` (in `seq` order) link unbroken from [`GENESIS_HASH`].
///
/// # Errors
/// [`crate::Error::ChainBroken`] at the first record whose `prev_hash` does not match the hash of
/// its predecessor. Note a field edit in record *i* surfaces at *i + 1*; callers holding the
/// stored `hash` column can pin it to *i*.
pub fn verify_tool_receipts(receipts: &[ToolCallReceipt]) -> Result<()> {
    crate::hashchain::verify_chain(receipts, GENESIS_HASH)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    fn rec(prev: &str, tool: &str) -> ToolCallReceipt {
        ToolCallReceipt {
            receipt_id: Uuid::now_v7(),
            prev_hash: prev.to_owned(),
            tenant_id: "acme".into(),
            key_id: None,
            session_id: None,
            ts: Timestamp::UNIX_EPOCH,
            server_id: "github".into(),
            protocol_version: None,
            tool: tool.into(),
            args_hash: "ab".repeat(32),
            args_bytes: 2,
            tool_def_hash: None,
            schema_check: SchemaCheck::Skipped,
            decision: Decision::Denied,
            deny_reason: Some(DenyReason::UnknownTool),
            deny_rule: None,
            upstream_status: None,
            outcome: Outcome::NotForwarded,
            is_error: None,
            latency_ms: 1,
        }
    }

    fn chain(n: usize) -> Vec<ToolCallReceipt> {
        let mut out: Vec<ToolCallReceipt> = Vec::new();
        for i in 0..n {
            let prev = out
                .last()
                .map_or_else(|| GENESIS_HASH.to_owned(), |r| r.hash().unwrap());
            out.push(rec(&prev, &format!("t{i}")));
        }
        out
    }

    /// The field names are the wire contract: a full record serialises to exactly this key set.
    #[test]
    fn wire_field_names_are_the_adr_d6_contract() {
        let mut r = rec(GENESIS_HASH, "t");
        r.key_id = Some("k".into());
        r.session_id = Some("s".into());
        r.protocol_version = Some("2026-07-28".into());
        r.tool_def_hash = Some("d".into());
        r.deny_rule = Some("x*".into());
        r.upstream_status = Some(200);
        r.is_error = Some(false);
        let v = serde_json::to_value(&r).unwrap();
        let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        let mut want = vec![
            "receipt_id",
            "prev_hash",
            "tenant_id",
            "key_id",
            "session_id",
            "ts",
            "server_id",
            "protocol_version",
            "tool",
            "args_hash",
            "args_bytes",
            "tool_def_hash",
            "schema_check",
            "decision",
            "deny_reason",
            "deny_rule",
            "upstream_status",
            "outcome",
            "is_error",
            "latency_ms",
        ];
        want.sort_unstable();
        assert_eq!(keys, want);
        assert_eq!(v["deny_reason"], "unknown_tool");
        assert_eq!(v["outcome"], "not_forwarded");
        // None fields are omitted, not null.
        let bare = serde_json::to_value(rec(GENESIS_HASH, "t")).unwrap();
        assert!(bare.get("key_id").is_none() && bare.get("is_error").is_none());
    }

    #[test]
    fn intact_chain_verifies_and_empty_is_ok() {
        assert!(verify_tool_receipts(&[]).is_ok());
        assert!(verify_tool_receipts(&chain(5)).is_ok());
    }

    #[test]
    fn edited_field_breaks_the_next_link_and_wrong_genesis_breaks_first() {
        let mut c = chain(4);
        c[1].tool = "evil".into();
        match verify_tool_receipts(&c) {
            Err(Error::ChainBroken { index, .. }) => assert_eq!(index, 2),
            other => panic!("expected ChainBroken, got {other:?}"),
        }
        let mut c = chain(2);
        c[0].prev_hash = "ff".repeat(32);
        assert!(matches!(
            verify_tool_receipts(&c),
            Err(Error::ChainBroken { index: 0, .. })
        ));
    }

    #[test]
    fn unknown_field_is_rejected_on_read() {
        let mut v = serde_json::to_value(rec(GENESIS_HASH, "t")).unwrap();
        v["extra"] = serde_json::json!(1);
        assert!(serde_json::from_value::<ToolCallReceipt>(v).is_err());
    }

    #[test]
    fn hash_survives_a_json_round_trip() {
        let r = rec(GENESIS_HASH, "t");
        let back: ToolCallReceipt =
            serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(back.hash().unwrap(), r.hash().unwrap());
    }
}

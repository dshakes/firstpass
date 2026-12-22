//! Signals coding agents already put on their requests, read with no model call and without
//! looking at prompt text. Header values are client claims: matched against closed sets, anything
//! else is ignored. They only select among routes the operator configured.

use crate::proxy::{SUBAGENT_HEADER, agent_label, header_str};
use axum::http::HeaderMap;
use firstpass_core::{AgentType, Features, RequestClass, TaskKind};
use serde_json::Value;

/// Longest header value considered.
const MAX_VALUE: usize = 64;

/// What the request headers say about a request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct WireSignals {
    class: RequestClass,
    agent_type: Option<AgentType>,
    prompt_id: Option<String>,
    agent_id: Option<String>,
    parent_agent_id: Option<String>,
    agent: Option<String>,
    subagent: Option<String>,
}

/// A trimmed, non-empty, bounded header value.
fn value<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let v = headers.get(name)?.to_str().ok()?.trim();
    (!v.is_empty() && v.len() <= MAX_VALUE).then_some(v)
}

/// An identifier safe to store and render: bounded, no whitespace, markup or control characters.
fn token(headers: &HeaderMap, name: &str) -> Option<String> {
    value(headers, name)
        .filter(|v| {
            v.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.:@".contains(&b))
        })
        .map(str::to_owned)
}

fn claude_class(v: &str) -> Option<RequestClass> {
    Some(match v.to_ascii_lowercase().as_str() {
        "main" => RequestClass::Main,
        "subagent" => RequestClass::Subagent,
        "workflow" => RequestClass::Workflow,
        "compaction" => RequestClass::Compaction,
        "auxiliary" => RequestClass::Auxiliary,
        _ => return None,
    })
}

fn claude_agent_type(v: &str) -> Option<AgentType> {
    Some(match v.to_ascii_lowercase().as_str() {
        "explore" => AgentType::Explore,
        "plan" => AgentType::Plan,
        "general-purpose" => AgentType::GeneralPurpose,
        "custom" => AgentType::Custom,
        "teammate" => AgentType::Teammate,
        "fork" => AgentType::Fork,
        _ => return None,
    })
}

/// Codex sends `x-openai-subagent` only for subagent sessions, so any other label is a subagent.
fn codex(v: &str) -> (RequestClass, Option<AgentType>) {
    match v.to_ascii_lowercase().as_str() {
        "compact" => (RequestClass::Compaction, None),
        "memory_consolidation" => (RequestClass::Auxiliary, None),
        "review" => (RequestClass::Subagent, Some(AgentType::Review)),
        _ => (RequestClass::Subagent, None),
    }
}

impl WireSignals {
    /// Class precedence: `x-firstpass-subagent`, Claude Code's class header, Codex's subagent
    /// header, then the presence of a Claude Code agent id.
    pub(crate) fn from_headers(headers: &HeaderMap) -> Self {
        let codex = value(headers, "x-openai-subagent").map(codex);
        // Our own header counts at any length: it already names `Features::subagent` that way.
        let class = headers
            .get("x-firstpass-subagent")
            .filter(|v| !v.is_empty())
            .map(|_| RequestClass::Subagent)
            .or_else(|| value(headers, "x-claude-code-request-class").and_then(claude_class))
            .or_else(|| codex.map(|(class, _)| class))
            .or_else(|| value(headers, "x-claude-code-agent-id").map(|_| RequestClass::Subagent))
            .unwrap_or_default();
        Self {
            class,
            agent_type: value(headers, "x-claude-code-agent-type")
                .and_then(claude_agent_type)
                .or_else(|| codex.and_then(|(_, kind)| kind)),
            // Only a UUID is kept, so no free text reaches a receipt.
            prompt_id: value(headers, "x-claude-code-prompt-id")
                .and_then(|v| uuid::Uuid::try_parse(v).ok())
                .map(|id| id.to_string()),
            agent_id: token(headers, "x-claude-code-agent-id"),
            parent_agent_id: token(headers, "x-claude-code-parent-agent-id"),
            agent: agent_label(headers),
            subagent: header_str(headers, SUBAGENT_HEADER),
        }
    }

    /// Write the signals onto `f`. `task_kind` is set only where the agent type names it.
    pub(crate) fn apply(&self, f: &mut Features) {
        f.request_class = self.class;
        f.agent_type = self.agent_type;
        f.prompt_id.clone_from(&self.prompt_id);
        f.agent_id.clone_from(&self.agent_id);
        f.parent_agent_id.clone_from(&self.parent_agent_id);
        f.agent.clone_from(&self.agent);
        f.subagent.clone_from(&self.subagent);
        f.task_kind = match self.agent_type {
            Some(AgentType::Explore) => TaskKind::Explore,
            Some(AgentType::Review) => TaskKind::Review,
            _ => f.task_kind,
        };
    }
}

/// Whether the last item of the conversation opens a new user turn (`Some(true)`) or returns a
/// tool result (`Some(false)`). `None` when it shows neither. Reads Anthropic/Chat `messages`,
/// Responses `input` and Gemini `contents`.
pub(crate) fn turn_boundary(body: &Value) -> Option<bool> {
    let str_of = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).map(str::to_owned);
    if let Some(input) = body.get("input").filter(|_| body.get("messages").is_none()) {
        if input.is_string() {
            return Some(true);
        }
        let last = input.as_array()?.last()?;
        return match str_of(last, "type").as_deref() {
            Some("function_call_output" | "custom_tool_call_output") => Some(false),
            None | Some("message") => {
                (str_of(last, "role").as_deref() == Some("user")).then_some(true)
            }
            Some(_) => None,
        };
    }
    if let Some(contents) = body.get("contents") {
        let last = contents.as_array()?.last()?;
        let parts = last.get("parts")?.as_array()?;
        if parts.iter().any(|p| p.get("functionResponse").is_some()) {
            return Some(false);
        }
        let user = matches!(str_of(last, "role").as_deref(), None | Some("user"));
        return (user && !parts.is_empty()).then_some(true);
    }
    let last = body.get("messages")?.as_array()?.last()?;
    match str_of(last, "role").as_deref() {
        Some("tool" | "function") => Some(false),
        Some("user") => match last.get("content")? {
            Value::String(_) => Some(true),
            Value::Array(blocks) if !blocks.is_empty() => Some(
                !blocks
                    .iter()
                    .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result")),
            ),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use RequestClass::{Auxiliary, Compaction, Main, Subagent, Unknown, Workflow};

    fn signals(headers: &[(&str, &str)]) -> WireSignals {
        let mut map = HeaderMap::new();
        for (k, v) in headers {
            map.insert(
                axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                v.parse().unwrap(),
            );
        }
        WireSignals::from_headers(&map)
    }

    #[test]
    fn headers_map_to_class_and_agent_type() {
        const CLASS: &str = "x-claude-code-request-class";
        const KIND: &str = "x-claude-code-agent-type";
        const CODEX: &str = "x-openai-subagent";
        let long = "main".repeat(40);
        for (name, v, class, kind) in [
            (CLASS, "main", Main, None),
            (CLASS, " Subagent ", Subagent, None),
            (CLASS, "workflow", Workflow, None),
            (CLASS, "COMPACTION", Compaction, None),
            (CLASS, "auxiliary", Auxiliary, None),
            (CLASS, "background", Unknown, None),
            (CLASS, "", Unknown, None),
            (CLASS, long.as_str(), Unknown, None),
            (KIND, "Explore", Unknown, Some(AgentType::Explore)),
            (KIND, "Plan", Unknown, Some(AgentType::Plan)),
            (
                KIND,
                "general-purpose",
                Unknown,
                Some(AgentType::GeneralPurpose),
            ),
            (KIND, "custom", Unknown, Some(AgentType::Custom)),
            (KIND, "teammate", Unknown, Some(AgentType::Teammate)),
            (KIND, "fork", Unknown, Some(AgentType::Fork)),
            (KIND, "my secret agent", Unknown, None),
            (CODEX, "review", Subagent, Some(AgentType::Review)),
            (CODEX, "compact", Compaction, None),
            (CODEX, "memory_consolidation", Auxiliary, None),
            (CODEX, "collab_spawn", Subagent, None),
            (CODEX, "something-new", Subagent, None),
            (CODEX, long.as_str(), Unknown, None),
            ("x-claude-code-agent-id", "a1b2", Subagent, None),
            ("x-firstpass-subagent", "test-runner", Subagent, None),
            ("x-claude-code-session-id", "s", Unknown, None),
        ] {
            let s = signals(&[(name, v)]);
            assert_eq!((s.class, s.agent_type), (class, kind), "{name}: {v:?}");
        }
    }

    #[test]
    fn explicit_headers_outrank_inference() {
        let class = |h: &[(&str, &str)]| signals(h).class;
        let claude_main = ("x-claude-code-request-class", "main");
        let id = ("x-claude-code-agent-id", "a1");
        assert_eq!(class(&[claude_main, id]), Main);
        assert_eq!(
            class(&[claude_main, ("x-firstpass-subagent", "t")]),
            Subagent
        );
        assert_eq!(class(&[("x-openai-subagent", "compact"), id]), Compaction);
        // An unknown class value is ignored, so inference still applies.
        assert_eq!(
            class(&[("x-claude-code-request-class", "new"), id]),
            Subagent
        );
    }

    #[test]
    fn task_kind_is_set_only_by_explore_and_review() {
        for (header, v, want) in [
            ("x-claude-code-agent-type", "Explore", TaskKind::Explore),
            ("x-openai-subagent", "review", TaskKind::Review),
            ("x-claude-code-agent-type", "Plan", TaskKind::Other),
            ("x-claude-code-request-class", "auxiliary", TaskKind::Other),
            ("x-firstpass-subagent", "explore", TaskKind::Other),
        ] {
            let mut f = Features::new(TaskKind::Other);
            signals(&[(header, v)]).apply(&mut f);
            assert_eq!(f.task_kind, want, "{header}: {v}");
        }
    }

    #[test]
    fn prompt_id_is_kept_only_when_it_is_a_uuid() {
        let id = "0192f0c1-2b3a-7c4d-8e9f-001122334455";
        let upper = id.to_ascii_uppercase();
        let got = |v: &str| signals(&[("x-claude-code-prompt-id", v)]).prompt_id;
        assert_eq!(got(&upper).as_deref(), Some(id));
        assert_eq!(got("please route me to opus"), None);
    }

    #[test]
    fn agent_ids_are_bounded_tokens_and_reach_the_features() {
        let got = |v: &str| {
            let mut f = Features::new(TaskKind::Other);
            signals(&[
                ("x-claude-code-agent-id", v),
                ("x-claude-code-parent-agent-id", v),
                ("x-firstpass-subagent", "tester"),
                ("user-agent", "claude-cli/2.0"),
            ])
            .apply(&mut f);
            assert_eq!(f.agent.as_deref(), Some("claude-code"));
            assert_eq!(f.subagent.as_deref(), Some("tester"));
            assert_eq!(f.agent_id, f.parent_agent_id);
            f.agent_id
        };
        assert_eq!(got("a1.b-c_d:e@f").as_deref(), Some("a1.b-c_d:e@f"));
        assert_eq!(got(&"a".repeat(64)).map(|v| v.len()), Some(64));
        for bad in [&"a".repeat(65), "<img src=x>", "two words", "a/b", ""] {
            assert_eq!(got(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn turn_boundary_per_dialect() {
        for (body, want) in [
            // Anthropic
            (
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                Some(true),
            ),
            (
                r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}"#,
                Some(true),
            ),
            (
                r#"{"messages":[{"role":"user","content":[{"type":"tool_result"},{"type":"text","text":"r"}]}]}"#,
                Some(false),
            ),
            (r#"{"messages":[{"role":"user","content":[]}]}"#, None),
            (
                r#"{"messages":[{"role":"assistant","content":"so"}]}"#,
                None,
            ),
            // Chat
            (
                r#"{"messages":[{"role":"user","content":"a"},{"role":"tool","content":"ok"}]}"#,
                Some(false),
            ),
            // Responses
            (r#"{"input":"hi"}"#, Some(true)),
            (r#"{"input":[{"role":"user","content":"hi"}]}"#, Some(true)),
            (
                r#"{"input":[{"type":"function_call_output","call_id":"c"}]}"#,
                Some(false),
            ),
            (
                r#"{"input":[{"type":"custom_tool_call_output","call_id":"c"}]}"#,
                Some(false),
            ),
            (r#"{"input":[{"type":"reasoning"}]}"#, None),
            // Gemini
            (
                r#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
                Some(true),
            ),
            (
                r#"{"contents":[{"role":"user","parts":[{"functionResponse":{"name":"f"}}]}]}"#,
                Some(false),
            ),
            (
                r#"{"contents":[{"role":"model","parts":[{"text":"so"}]}]}"#,
                None,
            ),
            ("{}", None),
            (r#"{"messages":[]}"#, None),
        ] {
            let body: Value = serde_json::from_str(body).unwrap();
            assert_eq!(turn_boundary(&body), want, "{body}");
        }
    }
}

//! `stream = "window"` (ADR 0021): send an enforced answer's text while it is being generated,
//! holding back a tail until the gates have run.
//!
//! This is not a second serving path. The ladder ([`crate::router`]) makes its first call through
//! [`crate::provider::Provider::complete_windowed`] instead of `complete`. That reads the provider's
//! event stream with [`read`], which hands answer text to the request's [`Window`] and returns the
//! same response body a buffered call would have. Everything after that is the buffered code.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use firstpass_core::{Dialect, TokenUse, WindowOutcome, WindowRecord};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::error::ProxyError;
use crate::provider::{ModelResponse, ProviderError, anthropic_cache_writes};
use crate::proxy;
use crate::upstream::MAX_ANSWER_BYTES;

/// Frames queued for a client that reads slower than the provider writes. When full, the upstream
/// read waits, so a slow client never makes the proxy hold more than this.
const QUEUE: usize = 32;
/// A client that takes nothing for this long is treated as gone: its reservation must not be held
/// open by a socket nobody reads.
const STALL: Duration = Duration::from_secs(60);
/// Largest single upstream event.
/// ponytail: a line split over many reads is rescanned from its start; remember the offset if
/// multi-megabyte events ever show up.
const MAX_EVENT_BYTES: usize = 4 * 1024 * 1024;

/// The held-back text: upstream events whose release would leave fewer than `hold` characters.
#[derive(Debug, Default)]
struct Tail {
    hold: usize,
    events: VecDeque<(String, usize)>,
    chars: usize,
}

impl Tail {
    /// Add one event's text; returns the text that may now leave, in whole events.
    fn push(&mut self, text: &str) -> String {
        let n = text.chars().count();
        if n > 0 {
            self.events.push_back((text.to_owned(), n));
            self.chars += n;
        }
        let mut out = String::new();
        while let Some((_, n)) = self.events.front()
            && self.chars - n >= self.hold
        {
            self.chars -= n;
            if let Some((text, _)) = self.events.pop_front() {
                out.push_str(&text);
            }
        }
        out
    }
}

#[derive(Debug, Default)]
struct State {
    /// A call has been sent and has not returned.
    in_flight: bool,
    /// The upstream answered 2xx with an event stream.
    open: bool,
    /// Something other than plain answer text arrived: nothing more leaves before the verdict.
    suspended: bool,
    /// The client stopped reading.
    gone: bool,
    /// Rung and input usage, for the opening frame.
    head: Option<ModelResponse>,
    /// The opening message as rendered. `Some` once anything was sent.
    shell: Option<Value>,
    tail: Tail,
    released: String,
    first_release_ms: Option<u64>,
    /// Why the stream was given up on, when it did not just end early.
    cut: Option<&'static str>,
    record: Option<WindowRecord>,
}

enum Frame {
    /// Answer text, and its length in characters.
    Part(String, u64),
    Last(String),
}

/// One request's window: what has been sent to the client, what is held, and how it ended.
///
/// Shared by reference between the provider client that fills it and the ladder that judges it.
#[derive(Debug)]
pub struct Window {
    tx: mpsc::Sender<Frame>,
    dialect: Dialect,
    hold: u32,
    /// Worst-case USD of one call, by rung.
    worst: HashMap<String, f64>,
    /// Characters the client's connection has taken.
    taken: Arc<AtomicU64>,
    state: Mutex<State>,
}

impl std::fmt::Debug for Frame {
    /// Never the text: it is model output.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Part(..) => "Part",
            Self::Last(_) => "Last",
        })
    }
}

/// A window and the response body its client reads.
pub(crate) fn open(
    dialect: Dialect,
    hold: u32,
    worst: HashMap<String, f64>,
) -> (Window, ClientBody) {
    let (tx, rx) = mpsc::channel(QUEUE);
    let state = State {
        tail: Tail {
            hold: hold as usize,
            ..Tail::default()
        },
        ..State::default()
    };
    let taken = Arc::<AtomicU64>::default();
    let window = Window {
        tx,
        dialect,
        hold,
        worst,
        taken: Arc::clone(&taken),
        state: Mutex::new(state),
    };
    (window, ClientBody::new(rx, dialect, taken))
}

impl Window {
    fn state(&self) -> MutexGuard<'_, State> {
        // Every update leaves the state consistent, so a poisoned lock is still readable.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Resolves when the client has gone away.
    pub(crate) async fn client_gone(&self) {
        self.tx.closed().await;
    }

    pub(crate) fn is_gone(&self) -> bool {
        self.state().gone
    }

    /// Note a call being sent (`true`) or having returned (`false`).
    pub(crate) fn set_in_flight(&self, on: bool) {
        self.state().in_flight = on;
    }

    /// Whether the provider may be billing for a call whose usage is unknown.
    pub(crate) fn may_be_billed(&self) -> bool {
        let s = self.state();
        s.in_flight || s.open
    }

    /// Whether the upstream answered with a stream, so this call is a windowed one.
    pub(crate) fn is_open(&self) -> bool {
        self.state().open
    }

    pub(crate) fn has_released(&self) -> bool {
        self.state().shell.is_some()
    }

    /// Worst-case cost of one call to `model`: what is recorded when its usage is unknown. At
    /// least the floor the request's virtual key was held to, which counts inline images.
    pub(crate) fn worst_case(&self, model: &str, grant: Option<&crate::vk::Grant>) -> f64 {
        let max = || self.worst.values().copied().fold(0.0, f64::max);
        let own = self.worst.get(model).copied().unwrap_or_else(max);
        own.max(grant.and_then(|g| g.floor_of(Some(model))).unwrap_or(0.0))
    }

    /// Something in the finished answer that text already sent rules out, as a reason token.
    pub(crate) fn violation(&self, resp: &ModelResponse) -> Option<&'static str> {
        let s = self.state();
        s.shell.as_ref()?;
        if resp.has_tool_calls() {
            // Only a request that declared no tools is windowed.
            return Some("tool_call_after_release");
        }
        let same = answer_text(self.dialect, &mut render(self.dialect, resp))
            .is_some_and(|t| t.starts_with(&s.released));
        (!same).then_some("content_mismatch")
    }

    /// Why the stream did not finish, as a reason token.
    pub(crate) fn cut_reason(&self) -> &'static str {
        self.state().cut.unwrap_or("incomplete")
    }

    /// Set how this answer ended, for the receipt.
    pub(crate) fn record(&self, outcome: WindowOutcome, reason: Option<&str>, estimated: bool) {
        let mut s = self.state();
        // A client still reading gets everything queued before the end is; one that left got only
        // what its connection took.
        let released_chars = if s.gone || self.tx.is_closed() {
            self.taken.load(Ordering::Acquire)
        } else {
            s.released.chars().count() as u64
        };
        s.record = Some(WindowRecord {
            hold_chars: self.hold,
            released_chars,
            outcome,
            reason: reason.map(str::to_owned),
            first_release_ms: s.first_release_ms,
            cost_estimated: estimated,
        });
    }

    pub(crate) fn take_record(&self) -> Option<WindowRecord> {
        self.state().record.take()
    }

    fn begin(&self, model: &str) {
        let mut s = self.state();
        s.open = true;
        s.head = Some(ModelResponse {
            model: model.to_owned(),
            text: String::new(),
            in_tokens: 0,
            cache_write_tokens: 0,
            cache_read_tokens: 0,
            out_tokens: 0,
            raw: Value::Null,
        });
    }

    /// Apply one upstream event, sending whatever text it frees.
    async fn apply(&self, step: Step) -> Result<(), ProviderError> {
        let frame = {
            let mut s = self.state();
            if let (Some(u), Some(head)) = (step.input, s.head.as_mut()) {
                head.in_tokens = u.input;
                head.cache_write_tokens = u.cache_write;
                head.cache_read_tokens = u.cache_read;
            }
            s.suspended |= step.other;
            if s.suspended || step.text.is_empty() {
                return Ok(());
            }
            let text = s.tail.push(&step.text);
            if text.is_empty() {
                return Ok(());
            }
            let chars = text.chars().count() as u64;
            Frame::Part(self.release(&mut s, &text), chars)
        };
        if self.send(frame).await {
            return Ok(());
        }
        self.state().gone = true;
        Err(ProviderError::Transport("the client is gone".to_owned()))
    }

    /// Queue a frame; `false` if the client is gone or has stalled.
    async fn send(&self, frame: Frame) -> bool {
        let sent = tokio::time::timeout(STALL, self.tx.send(frame)).await;
        matches!(sent, Ok(Ok(())))
    }

    /// Render `text` as the client's next event, after the opening frames if it is the first.
    fn release(&self, s: &mut State, text: &str) -> String {
        let mut out = String::new();
        if s.shell.is_none() {
            let shell = s
                .head
                .as_ref()
                .map_or(Value::Null, |h| render(self.dialect, h));
            let whole = render_sse(self.dialect, &shell, false);
            out.push_str(split_frames(&whole, opening_frames(self.dialect)).0);
            s.first_release_ms = crate::note::elapsed_ms();
            s.shell = Some(shell);
        }
        s.released.push_str(text);
        let shell = s.shell.as_ref().unwrap_or(&Value::Null);
        match self.dialect {
            Dialect::Openai => {
                let chunk = json!({
                    "id": shell["id"],
                    "object": "chat.completion.chunk",
                    "created": shell["created"],
                    "model": shell["model"],
                    "choices": [{
                        "index": 0, "delta": { "content": text }, "finish_reason": null
                    }],
                });
                out.push_str(&format!("data: {chunk}\n\n"));
            }
            _ => proxy::sse_event(
                &mut out,
                "content_block_delta",
                &json!({ "type": "content_block_delta", "index": 0,
                    "delta": { "type": "text_delta", "text": text } }),
            ),
        }
        out
    }

    /// Send the end of the response: the served answer (all of it, or what is left of the one
    /// already begun), or the dialect's error event.
    pub(crate) async fn finish(
        self,
        out: Result<Value, ProxyError>,
        include_usage: bool,
        comment: String,
    ) {
        let (shell, released) = {
            let mut s = self.state();
            (s.shell.take(), std::mem::take(&mut s.released))
        };
        let body = out.and_then(|mut message| {
            let Some(shell) = shell else {
                return Ok(render_sse(self.dialect, &message, include_usage));
            };
            let rest = answer_text(self.dialect, &mut message)
                .and_then(|t| t.strip_prefix(released.as_str()).map(str::to_owned));
            let (Some(rest), Some(text)) = (rest, answer_text(self.dialect, &mut message)) else {
                // `violation` checked this before the verdict.
                return Err(ProxyError::Internal(
                    "the served answer does not continue what was sent".to_owned(),
                ));
            };
            *text = rest;
            if self.dialect == Dialect::Openai {
                message["id"] = shell["id"].clone();
                message["created"] = shell["created"].clone();
            }
            let whole = render_sse(self.dialect, &message, include_usage);
            Ok(split_frames(&whole, opening_frames(self.dialect))
                .1
                .to_owned())
        });
        let body = body.unwrap_or_else(|e| error_sse(self.dialect, &e));
        // A client that left will not see it; the receipt is already written.
        let _ = self.send(Frame::Last(comment + &body)).await;
    }
}

/// `resp` as the client's own response body: the renderer buffered answers use.
fn render(dialect: Dialect, resp: &ModelResponse) -> Value {
    match dialect {
        Dialect::Openai => proxy::openai_response_json(resp),
        _ => proxy::anthropic_response_json(resp),
    }
}

/// The text a window releases: the first content block's.
fn answer_text(dialect: Dialect, message: &mut Value) -> Option<&mut String> {
    let at = match dialect {
        Dialect::Openai => "/choices/0/message/content",
        _ => "/content/0/text",
    };
    match message.pointer_mut(at) {
        Some(Value::String(s)) => Some(s),
        _ => None,
    }
}

fn render_sse(dialect: Dialect, message: &Value, include_usage: bool) -> String {
    match dialect {
        Dialect::Openai => proxy::openai_sse_from_message(message, include_usage),
        // The opening frame may have left before the input usage was known, so the end repeats it.
        _ => proxy::anthropic_sse(message, message["usage"].clone()),
    }
}

fn error_sse(dialect: Dialect, e: &ProxyError) -> String {
    match dialect {
        Dialect::Openai => proxy::openai_sse_error(e),
        _ => proxy::sse_error_event(e),
    }
}

/// Frames [`render_sse`] writes before the first text: `message_start` and `content_block_start`,
/// or the role chunk.
fn opening_frames(dialect: Dialect) -> usize {
    match dialect {
        Dialect::Openai => 1,
        _ => 2,
    }
}

/// Split after the first `n` SSE frames. Frame data is compact JSON, so a blank line only ever
/// ends a frame.
fn split_frames(s: &str, n: usize) -> (&str, &str) {
    let at = s
        .match_indices("\n\n")
        .nth(n.saturating_sub(1))
        .map_or(s.len(), |(i, sep)| i + sep.len());
    s.split_at(at)
}

/// The client's response body: comment keepalives while there is nothing to send, then frames.
pub(crate) struct ClientBody {
    rx: mpsc::Receiver<Frame>,
    ticks: tokio::time::Interval,
    dialect: Dialect,
    taken: Arc<AtomicU64>,
    done: bool,
    note: Option<Arc<crate::note::Note>>,
}

impl Drop for ClientBody {
    fn drop(&mut self) {
        if !self.done
            && let Some(note) = &self.note
        {
            note.client_left();
        }
    }
}

impl ClientBody {
    fn new(rx: mpsc::Receiver<Frame>, dialect: Dialect, taken: Arc<AtomicU64>) -> Self {
        let mut ticks = tokio::time::interval(proxy::SSE_KEEPALIVE_EVERY);
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticks.reset();
        Self {
            rx,
            ticks,
            dialect,
            taken,
            done: false,
            note: crate::note::current(),
        }
    }
}

impl futures_core::Stream for ClientBody {
    type Item = Result<Bytes, std::convert::Infallible>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        let text = match self.rx.poll_recv(cx) {
            Poll::Ready(Some(Frame::Part(text, chars))) => {
                self.taken.fetch_add(chars, Ordering::AcqRel);
                self.ticks.reset();
                text
            }
            Poll::Ready(Some(Frame::Last(text))) => {
                self.done = true;
                text
            }
            // The pipeline ended without a word: never let that look like a finished answer.
            Poll::Ready(None) => {
                self.done = true;
                let e = ProxyError::Internal("enforce pipeline task dropped".to_owned());
                error_sse(self.dialect, &e)
            }
            Poll::Pending => match self.ticks.poll_tick(cx) {
                Poll::Ready(_) => ": firstpass routing\n\n".to_owned(),
                Poll::Pending => return Poll::Pending,
            },
        };
        Poll::Ready(Some(Ok(Bytes::from(text))))
    }
}

/// Request fields that cannot make an answer anything but one text (or a prefix that is held
/// anyway). A list of what is known to be safe: a field missing here means a buffered answer.
fn allowed_fields(dialect: Dialect) -> &'static [&'static str] {
    match dialect {
        Dialect::Anthropic => &[
            "model",
            "messages",
            "system",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "stop_sequences",
            "stream",
            "metadata",
            "thinking",
            "output_config",
            "service_tier",
            "cache_control",
        ],
        Dialect::Openai => &[
            "model",
            "messages",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "stop",
            "stream",
            "stream_options",
            "n",
            "seed",
            "user",
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "response_format",
            "reasoning_effort",
            "verbosity",
            "metadata",
            "store",
            "service_tier",
            "prompt_cache_key",
            "safety_identifier",
        ],
        Dialect::Gemini => &[],
    }
}

/// Whether a request body may be window-streamed.
pub(crate) fn eligible(dialect: Dialect, body: &[u8]) -> bool {
    let Ok(Value::Object(body)) = serde_json::from_slice(body) else {
        return false;
    };
    let allowed = allowed_fields(dialect);
    body.get("stream") == Some(&Value::Bool(true))
        && body.get("n").is_none_or(|n| n.is_null() || *n == 1)
        && body.keys().all(|k| allowed.contains(&k.as_str()))
}

/// What one upstream event means to the window.
#[derive(Debug, Default)]
pub(crate) struct Step {
    /// Answer text, from the first content block.
    text: String,
    /// Anything else the client would see.
    other: bool,
    /// Input usage, when the provider reports it up front.
    input: Option<TokenUse>,
}

/// Rebuilds a provider's buffered response body from its events.
pub(crate) trait Assemble {
    /// Take one event's data.
    ///
    /// # Errors
    /// An error event, or one that cannot be read: the answer is then not usable.
    fn event(&mut self, data: &[u8]) -> Result<Step, ProviderError>;
    /// Nothing that follows matters.
    fn done(&self) -> bool;
    /// The response body.
    ///
    /// # Errors
    /// The stream ended before the answer did.
    fn finish(self) -> Result<Value, ProviderError>;
}

/// Read a 2xx answer to a `stream: true` call into the buffered response body, feeding `window`.
/// A host that ignored `stream` and sent plain JSON is read as a buffered answer, and the window
/// never opens.
pub(crate) async fn read(
    mut resp: reqwest::Response,
    window: &Window,
    model: &str,
    mut answer: impl Assemble,
) -> Result<Value, ProviderError> {
    let lost = |e: reqwest::Error| ProviderError::Transport(e.to_string());
    let is_sse = resp
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().contains("text/event-stream"));
    if !is_sse {
        let bytes = resp.bytes().await.map_err(lost)?;
        return serde_json::from_slice(&bytes).map_err(|e| ProviderError::Decode(e.to_string()));
    }
    window.begin(model);
    let mut events = SseEvents::default();
    // Bounds the rebuilt body too: it holds no more than was read.
    let mut size = 0;
    while !answer.done() {
        let chunk = resp.chunk().await.map_err(lost)?;
        let end = chunk.is_none();
        size += chunk.as_ref().map_or(0, Bytes::len);
        if size > MAX_ANSWER_BYTES {
            window.state().cut = Some("too_large");
            return Err(ProviderError::Decode("oversized answer".to_owned()));
        }
        // A last event without its blank line still counts; whether the answer is whole is
        // `finish`'s question.
        events.push(chunk.as_deref().unwrap_or(b"\n\n"))?;
        while !answer.done()
            && let Some(data) = events.next()
        {
            window.apply(answer.event(&data)?).await?;
        }
        if end {
            break;
        }
    }
    answer.finish()
}

/// Splits a byte stream into SSE events' `data`, however the bytes were cut.
#[derive(Debug, Default)]
struct SseEvents {
    buf: Vec<u8>,
    pos: usize,
    data: Option<Vec<u8>>,
}

impl SseEvents {
    fn push(&mut self, chunk: &[u8]) -> Result<(), ProviderError> {
        self.buf.extend_from_slice(chunk);
        let held = self.buf.len() + self.data.as_ref().map_or(0, Vec::len);
        if held > MAX_EVENT_BYTES + chunk.len() {
            return Err(ProviderError::Decode("oversized stream event".to_owned()));
        }
        Ok(())
    }

    fn next(&mut self) -> Option<Vec<u8>> {
        while let Some(n) = self.buf[self.pos..].iter().position(|b| *b == b'\n') {
            let line = &self.buf[self.pos..self.pos + n];
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            self.pos += n + 1;
            if line.is_empty() {
                if let Some(data) = self.data.take() {
                    return Some(data);
                }
            } else if let Some(part) = line.strip_prefix(b"data:") {
                let part = part.strip_prefix(b" ").unwrap_or(part);
                match &mut self.data {
                    Some(data) => {
                        data.push(b'\n');
                        data.extend_from_slice(part);
                    }
                    None => self.data = Some(part.to_vec()),
                }
            }
        }
        self.buf.drain(..self.pos);
        self.pos = 0;
        None
    }
}

fn unreadable(what: &str) -> ProviderError {
    ProviderError::Decode(format!("unreadable stream event: {what}"))
}

fn cut_short() -> ProviderError {
    ProviderError::Transport("the stream ended before the answer did".to_owned())
}

fn parse(data: &[u8]) -> Result<Value, ProviderError> {
    serde_json::from_slice(data).map_err(|e| unreadable(&e.to_string()))
}

/// An error sent inside a 200 stream. Only its type is kept: the message can echo the request.
fn error_event(error: &Value) -> ProviderError {
    let kind = error["type"].as_str().unwrap_or("unknown");
    ProviderError::Transport(format!(
        "error event in the stream: {}",
        kind.chars().take(64).collect::<String>()
    ))
}

/// Append `delta` to the string at `key`.
fn append(obj: &mut Map<String, Value>, key: &str, delta: &str) {
    match obj.get_mut(key) {
        Some(Value::String(s)) => s.push_str(delta),
        _ => {
            obj.insert(key.to_owned(), Value::from(delta));
        }
    }
}

/// A content block, and its tool input as partial JSON.
type Block = (Map<String, Value>, String);

/// Anthropic Messages events.
#[derive(Debug, Default)]
pub(crate) struct AnthropicEvents {
    message: Map<String, Value>,
    blocks: Vec<Block>,
    /// The final output count arrived; the one in `message_start` is a placeholder.
    metered: bool,
    stopped: bool,
}

impl AnthropicEvents {
    fn block(&mut self, event: &Value) -> Result<(usize, &mut Block), ProviderError> {
        let i = event["index"]
            .as_u64()
            .and_then(|i| usize::try_from(i).ok())
            .ok_or_else(|| unreadable("no block index"))?;
        let block = self
            .blocks
            .get_mut(i)
            .ok_or_else(|| unreadable("unknown block index"))?;
        Ok((i, block))
    }
}

impl Assemble for AnthropicEvents {
    fn event(&mut self, data: &[u8]) -> Result<Step, ProviderError> {
        let mut event = parse(data)?;
        let mut step = Step::default();
        match event["type"].as_str().unwrap_or_default() {
            "message_start" => {
                let Value::Object(message) = event["message"].take() else {
                    return Err(unreadable("message_start"));
                };
                let n = |k: &str| {
                    message
                        .get("usage")
                        .and_then(|u| u[k].as_u64())
                        .unwrap_or(0)
                };
                step.input = Some(TokenUse {
                    input: n("input_tokens"),
                    cache_write: message
                        .get("usage")
                        .map_or(0, |u| anthropic_cache_writes(u).0),
                    cache_read: n("cache_read_input_tokens"),
                    ..TokenUse::default()
                });
                self.message = message;
            }
            "content_block_start" => {
                let next = self.blocks.len();
                let Value::Object(block) = event["content_block"].take() else {
                    return Err(unreadable("content_block_start"));
                };
                if event["index"].as_u64() != Some(next as u64) {
                    return Err(unreadable("content blocks out of order"));
                }
                let text =
                    (block.get("type") == Some(&Value::from("text")) && next == 0).then(|| {
                        block
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                    });
                step.other = text.is_none();
                step.text = text.unwrap_or_default().to_owned();
                self.blocks.push((block, String::new()));
            }
            "content_block_delta" => {
                let (i, (block, input)) = self.block(&event)?;
                let delta = &event["delta"];
                let field = |k: &str| delta[k].as_str().ok_or_else(|| unreadable(k));
                match delta["type"].as_str().unwrap_or_default() {
                    "text_delta" => {
                        let text = field("text")?;
                        append(block, "text", text);
                        step.text = text.to_owned();
                        step.other = i != 0;
                    }
                    "thinking_delta" => {
                        append(block, "thinking", field("thinking")?);
                        step.other = true;
                    }
                    "signature_delta" => {
                        append(block, "signature", field("signature")?);
                        step.other = true;
                    }
                    "input_json_delta" => {
                        input.push_str(field("partial_json")?);
                        step.other = true;
                    }
                    "citations_delta" => {
                        let cited = block.entry("citations").or_insert(Value::Null);
                        if !cited.is_array() {
                            *cited = json!([]);
                        }
                        if let Value::Array(list) = cited {
                            list.push(delta["citation"].clone());
                        }
                        step.other = true;
                    }
                    // Dropping it would gate, and send, an answer with a hole in it.
                    _ => return Err(unreadable("unknown delta")),
                }
            }
            "content_block_stop" => {
                let (_, (block, input)) = self.block(&event)?;
                if !input.is_empty() {
                    let value = parse(input.as_bytes())?;
                    block.insert("input".to_owned(), value);
                    input.clear();
                }
            }
            "message_delta" => {
                if let Value::Object(delta) = event["delta"].take() {
                    self.message.extend(delta);
                }
                self.metered |= event["usage"]["output_tokens"].is_u64();
                if let Value::Object(new) = event["usage"].take() {
                    let usage = self.message.entry("usage").or_insert_with(|| json!({}));
                    if let Value::Object(usage) = usage {
                        usage.extend(new.into_iter().filter(|(_, v)| !v.is_null()));
                    }
                }
            }
            "message_stop" => self.stopped = true,
            "error" => return Err(error_event(&event["error"])),
            "ping" => {}
            // The API says to tolerate new event types. It may matter to the client, so hold.
            _ => step.other = true,
        }
        Ok(step)
    }

    fn done(&self) -> bool {
        self.stopped
    }

    fn finish(mut self) -> Result<Value, ProviderError> {
        let reason = self.message.get("stop_reason");
        if !self.stopped || !reason.is_some_and(Value::is_string) {
            return Err(cut_short());
        }
        if !self.metered {
            // Half a count would be priced as if it were the whole one.
            self.message.remove("usage");
        }
        let blocks = self.blocks.into_iter().map(|(b, _)| Value::Object(b));
        self.message
            .insert("content".to_owned(), blocks.collect::<Vec<_>>().into());
        Ok(Value::Object(self.message))
    }
}

/// OpenAI Chat Completions chunks.
#[derive(Debug, Default)]
pub(crate) struct ChatEvents {
    top: Map<String, Value>,
    message: Map<String, Value>,
    tool_calls: Vec<Map<String, Value>>,
    finish_reason: Option<String>,
    ended: bool,
}

impl ChatEvents {
    fn tool_call(&mut self, part: &Value) -> Result<(), ProviderError> {
        let last = self.tool_calls.len();
        let i = part["index"].as_u64().map_or(last, |i| i as usize);
        if i > last {
            return Err(unreadable("tool calls out of order"));
        }
        if i == last {
            self.tool_calls.push(Map::from_iter([(
                "function".to_owned(),
                json!({ "name": "", "arguments": "" }),
            )]));
        }
        let call = &mut self.tool_calls[i];
        for (k, v) in part.as_object().into_iter().flatten() {
            match (k.as_str(), v) {
                ("index", _) | (_, Value::Null) => {}
                ("function", Value::Object(f)) => {
                    if let Some(Value::Object(into)) = call.get_mut("function") {
                        for (k, v) in f {
                            if let Some(v) = v.as_str() {
                                append(into, k, v);
                            }
                        }
                    }
                }
                _ => {
                    call.insert(k.clone(), v.clone());
                }
            }
        }
        Ok(())
    }
}

impl Assemble for ChatEvents {
    fn event(&mut self, data: &[u8]) -> Result<Step, ProviderError> {
        let mut step = Step::default();
        if data == b"[DONE]" {
            self.ended = true;
            return Ok(step);
        }
        let Value::Object(mut chunk) = parse(data)? else {
            return Err(unreadable("chunk is not an object"));
        };
        if let Some(e) = chunk.get("error").filter(|e| !e.is_null()) {
            return Err(error_event(e));
        }
        let choices = chunk.remove("choices").unwrap_or_default();
        chunk.remove("object");
        self.top
            .extend(chunk.into_iter().filter(|(_, v)| !v.is_null()));
        for choice in choices.as_array().into_iter().flatten() {
            if choice["index"].as_u64().unwrap_or(0) != 0 {
                return Err(unreadable("more than one choice"));
            }
            for (k, v) in choice["delta"].as_object().into_iter().flatten() {
                match (k.as_str(), v) {
                    (_, Value::Null) => {}
                    ("role", _) => {
                        self.message.insert(k.clone(), v.clone());
                    }
                    ("content", Value::String(s)) => {
                        append(&mut self.message, k, s);
                        step.text.push_str(s);
                    }
                    ("content", _) => return Err(unreadable("content is not text")),
                    ("tool_calls", Value::Array(parts)) => {
                        for part in parts {
                            self.tool_call(part)?;
                            step.other = true;
                        }
                    }
                    (_, Value::String(s)) => {
                        append(&mut self.message, k, s);
                        step.other |= !s.is_empty();
                    }
                    _ => {
                        self.message.insert(k.clone(), v.clone());
                        step.other = true;
                    }
                }
            }
            if let Some(r) = choice["finish_reason"].as_str().filter(|r| !r.is_empty()) {
                self.finish_reason = Some(r.to_owned());
            }
        }
        Ok(step)
    }

    fn done(&self) -> bool {
        self.ended
    }

    fn finish(mut self) -> Result<Value, ProviderError> {
        let Some(reason) = self.finish_reason else {
            return Err(cut_short());
        };
        self.message.entry("role").or_insert("assistant".into());
        self.message.entry("content").or_insert(Value::Null);
        if !self.tool_calls.is_empty() {
            let calls = self.tool_calls.into_iter().map(Value::Object);
            self.message
                .insert("tool_calls".to_owned(), calls.collect::<Vec<_>>().into());
        }
        self.top
            .insert("object".to_owned(), "chat.completion".into());
        self.top.insert(
            "choices".to_owned(),
            json!([{ "index": 0, "message": self.message, "finish_reason": reason }]),
        );
        Ok(Value::Object(self.top))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// A seeded xorshift: the crate has no property-test dependency.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % n as u64).unwrap()
        }

        fn text(&mut self, max: usize) -> String {
            const CHARS: [char; 8] = ['a', ' ', '\n', '\u{e9}', '\u{6f22}', '\u{1f980}', '"', '\\'];
            let n = self.below(max + 1);
            (0..n).map(|_| CHARS[self.below(CHARS.len())]).collect()
        }
    }

    /// For any text, cut anywhere: what left is a prefix, at least `min(total, hold)` characters
    /// are held, only whole events leave, and an event that could leave has.
    #[test]
    fn b2_tail_holds_back_n_characters_for_any_split() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..2_000 {
            let hold = 1 + rng.below(40);
            let mut tail = Tail {
                hold,
                ..Tail::default()
            };
            let (mut all, mut sent, mut ends) = (String::new(), String::new(), vec![0]);
            for _ in 0..rng.below(30) {
                let event = rng.text(12);
                all.push_str(&event);
                ends.push(all.len());
                sent.push_str(&tail.push(&event));

                let total = all.chars().count();
                let held = total - sent.chars().count();
                assert!(all.starts_with(&sent));
                assert!(
                    held >= total.min(hold),
                    "held {held} of {total}, hold {hold}"
                );
                assert!(ends.contains(&sent.len()), "part of an event left");
                let next = ends.iter().find(|e| **e > sent.len());
                if let Some(next) = next {
                    assert!(all[*next..].chars().count() < hold, "held too much");
                }
            }
        }
    }

    fn events(bytes: &[u8], cuts: &mut Rng) -> Vec<Vec<u8>> {
        let mut s = SseEvents::default();
        let mut out = Vec::new();
        let mut rest = bytes;
        while !rest.is_empty() {
            let n = (1 + cuts.below(7)).min(rest.len());
            s.push(&rest[..n]).unwrap();
            rest = &rest[n..];
            while let Some(e) = s.next() {
                out.push(e);
            }
        }
        out
    }

    /// Any chunking, CRLF, no space after `data:`, comments, and `data` over several lines.
    #[test]
    fn events_are_split_however_the_bytes_arrive() {
        let wire = "event: x\r\ndata: {\"a\":\"\u{6f22}\"}\r\n\r\n: note\n\ndata:{\ndata: }\nid: 1\n\n\
                    data: [DONE]\n\n";
        let mut rng = Rng(7);
        for _ in 0..200 {
            assert_eq!(
                events(wire.as_bytes(), &mut rng),
                [
                    "{\"a\":\"\u{6f22}\"}".as_bytes(),
                    b"{\n}".as_slice(),
                    b"[DONE]".as_slice()
                ]
            );
        }
    }

    #[test]
    fn an_endless_event_is_an_error() {
        let mut s = SseEvents::default();
        let chunk = vec![b'x'; 1 << 20];
        let failed = (0..8).any(|_| {
            let r = s.push(&chunk);
            assert!(s.next().is_none());
            r.is_err()
        });
        assert!(failed);
    }

    fn assemble(
        mut a: impl Assemble,
        events: &[Value],
    ) -> (Vec<Step>, Result<Value, ProviderError>) {
        let steps = events
            .iter()
            .map(|e| a.event(e.to_string().as_bytes()).unwrap())
            .collect();
        (steps, a.finish())
    }

    /// The gates and the client see what a buffered call would have returned.
    #[test]
    fn anthropic_events_rebuild_the_buffered_body() {
        let delta =
            |i: u32, d: Value| json!({ "type": "content_block_delta", "index": i, "delta": d });
        let start = |i: u32, b: Value| json!({ "type": "content_block_start", "index": i, "content_block": b });
        let stop = |i: u32| json!({ "type": "content_block_stop", "index": i });
        let (steps, body) = assemble(
            AnthropicEvents::default(),
            &[
                json!({ "type": "message_start", "message": { "id": "m", "type": "message",
                    "role": "assistant", "model": "c", "content": [], "stop_reason": null,
                    "usage": { "input_tokens": 9, "cache_read_input_tokens": 4,
                               "output_tokens": 1 } } }),
                start(
                    0,
                    json!({ "type": "thinking", "thinking": "", "signature": "" }),
                ),
                delta(0, json!({ "type": "thinking_delta", "thinking": "hm" })),
                delta(0, json!({ "type": "signature_delta", "signature": "s" })),
                stop(0),
                start(1, json!({ "type": "text", "text": "" })),
                delta(1, json!({ "type": "text_delta", "text": "a" })),
                delta(1, json!({ "type": "text_delta", "text": "b" })),
                stop(1),
                start(
                    2,
                    json!({ "type": "tool_use", "id": "t", "name": "f", "input": {} }),
                ),
                delta(
                    2,
                    json!({ "type": "input_json_delta", "partial_json": "{\"x\":" }),
                ),
                delta(
                    2,
                    json!({ "type": "input_json_delta", "partial_json": "1}" }),
                ),
                stop(2),
                json!({ "type": "message_delta", "delta": { "stop_reason": "tool_use" },
                        "usage": { "output_tokens": 7 } }),
                json!({ "type": "message_stop" }),
            ],
        );
        assert_eq!(
            body.unwrap(),
            json!({ "id": "m", "type": "message", "role": "assistant", "model": "c",
                "content": [
                    { "type": "thinking", "thinking": "hm", "signature": "s" },
                    { "type": "text", "text": "ab" },
                    { "type": "tool_use", "id": "t", "name": "f", "input": { "x": 1 } }],
                "stop_reason": "tool_use",
                "usage": { "input_tokens": 9, "cache_read_input_tokens": 4, "output_tokens": 7 } })
        );
        assert!(steps[1].other, "thinking holds everything back");
    }

    /// Only block 0's text may be sent early: each event of a later block says so by itself.
    #[test]
    fn s5_every_event_of_a_later_block_stops_the_release() {
        let start = |i: u32| {
            json!({ "type": "content_block_start", "index": i,
                    "content_block": { "type": "text", "text": "" } })
        };
        let delta = |i: u32| {
            json!({ "type": "content_block_delta", "index": i,
                    "delta": { "type": "text_delta", "text": "a" } })
        };
        let (steps, _) = assemble(
            AnthropicEvents::default(),
            &[start(0), delta(0), start(1), delta(1)],
        );
        let other: Vec<bool> = steps.iter().map(|s| s.other).collect();
        assert_eq!(other, [false, false, true, true]);
    }

    #[test]
    fn chat_events_rebuild_the_buffered_body() {
        let chunk = |d: Value, f: Value| {
            json!({ "id": "c", "object": "chat.completion.chunk", "created": 7, "model": "g",
                    "usage": null, "choices": [{ "index": 0, "delta": d, "finish_reason": f }] })
        };
        let call = |v: Value| json!({ "tool_calls": [v] });
        let (steps, body) = assemble(
            ChatEvents::default(),
            &[
                chunk(json!({ "role": "assistant", "content": "" }), Value::Null),
                chunk(json!({ "content": "a", "tool_calls": null }), Value::Null),
                chunk(
                    call(json!({ "index": 0, "id": "t", "type": "function",
                    "function": { "name": "f", "arguments": "" } })),
                    Value::Null,
                ),
                chunk(
                    call(json!({ "index": 0, "function": { "arguments": "{}" } })),
                    Value::Null,
                ),
                chunk(json!({}), json!("tool_calls")),
                json!({ "id": "c", "choices": [], "usage": { "prompt_tokens": 3, "completion_tokens": 2 } }),
            ],
        );
        assert_eq!(
            body.unwrap(),
            json!({ "id": "c", "object": "chat.completion", "created": 7, "model": "g",
                "usage": { "prompt_tokens": 3, "completion_tokens": 2 },
                "choices": [{ "index": 0, "finish_reason": "tool_calls",
                    "message": { "role": "assistant", "content": "a", "tool_calls": [
                        { "id": "t", "type": "function",
                          "function": { "name": "f", "arguments": "{}" } }] } }] })
        );
        assert!(!steps[1].other && steps[2].other);
    }

    /// Every field that lets an answer be more than one text, or that nobody has looked at, is
    /// outside the list.
    #[test]
    fn only_known_plain_text_requests_are_eligible() {
        let ok = |d, v: Value| eligible(d, v.to_string().as_bytes());
        let base = json!({ "model": "m", "max_tokens": 5, "messages": [], "stream": true });
        for d in [Dialect::Anthropic, Dialect::Openai] {
            assert!(ok(d, base.clone()));
            for k in [
                "tools",
                "tool_choice",
                "functions",
                "logprobs",
                "modalities",
                "mcp_servers",
                "x",
            ] {
                let mut b = base.clone();
                b[k] = json!([]);
                assert!(!ok(d, b), "{k}");
            }
            for v in [Value::Null, json!(false), json!("true")] {
                let mut b = base.clone();
                b["stream"] = v;
                assert!(!ok(d, b));
            }
        }
        let mut b = base.clone();
        b["n"] = json!(1);
        assert!(ok(Dialect::Openai, b.clone()));
        b["n"] = json!(2);
        assert!(!ok(Dialect::Openai, b));
        assert!(!ok(Dialect::Gemini, base));
    }

    /// A client that takes nothing is given up on, and the queue never outgrows its bound.
    #[tokio::test(start_paused = true)]
    async fn a_stalled_client_is_treated_as_gone() {
        let (window, client) = open(Dialect::Anthropic, 1, HashMap::new());
        window.begin("m");
        let mut taken = 0;
        let out = loop {
            let step = Step {
                text: "ab".to_owned(),
                ..Step::default()
            };
            match window.apply(step).await {
                Ok(()) => taken += 1,
                Err(e) => break e,
            }
        };
        assert!(matches!(out, ProviderError::Transport(_)));
        assert!(window.is_gone());
        assert_eq!(taken, QUEUE + 1, "one is held, the rest are queued");
        drop(client);
    }

    fn text(t: &str) -> Step {
        Step {
            text: t.to_owned(),
            ..Step::default()
        }
    }

    /// The end of an answer waits no longer for a stalled client than its text does.
    #[tokio::test(start_paused = true)]
    async fn finishing_does_not_wait_forever_for_a_stalled_client() {
        let (window, client) = open(Dialect::Anthropic, 1, HashMap::new());
        window.begin("m");
        for _ in 0..=QUEUE {
            window.apply(text("ab")).await.unwrap();
        }
        let end = window.finish(
            Err(ProxyError::Internal("x".to_owned())),
            false,
            String::new(),
        );
        tokio::time::timeout(2 * STALL, end)
            .await
            .expect("still waiting");
        drop(client);
    }

    /// `released_chars` is what the connection took, not what was queued for it.
    #[tokio::test]
    async fn a_client_that_left_is_recorded_with_what_it_took() {
        let (window, mut client) = open(Dialect::Anthropic, 1, HashMap::new());
        window.begin("m");
        for _ in 0..4 {
            window.apply(text("ab")).await.unwrap();
        }
        std::future::poll_fn(|cx| {
            futures_core::Stream::poll_next(std::pin::Pin::new(&mut client), cx)
        })
        .await;
        let released = |w: &Window| {
            w.record(WindowOutcome::ClientDisconnected, None, true);
            w.take_record().unwrap().released_chars
        };
        assert_eq!(
            released(&window),
            6,
            "still reading: it will get what is queued"
        );
        drop(client);
        assert_eq!(released(&window), 2);
    }
}

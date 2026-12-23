//! `[budget]` caps and receipts when calls are concurrent, fail, or lose their client, through the
//! real router against a loopback upstream.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::http::StatusCode;
use axum::response::{IntoResponse as _, Response};
use firstpass_core::{BudgetCap, ServedFrom, Trace};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::sync::{Semaphore, mpsc};
use tower::ServiceExt as _;

use crate::breadth_tests::app_state;
use crate::loss::tests::{CHAT, HAIKU, MESSAGES, RESPONSES, SONNET};
use crate::proxy::{AppState, app};

const MINI: &str = "openai/gpt-4.1-mini";
const GEMINI: &str = "google/gemini-2.5-pro";
const EMBEDDER: &str = "openai/text-embedding-3-small";
const EMBEDDER_PRICE: &str = "[[price]]\nmodel = \"openai/text-embedding-3-small\"\n\
    input_per_mtok = 0.02\noutput_per_mtok = 0.0\n";
const OUT: u64 = 1000;

/// One inbound API on the un-gated path: what a client sends, what its vendor answers.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Api {
    Messages,
    Chat,
    Responses,
    Gemini,
    Embeddings,
}
use Api::{Chat, Embeddings, Gemini, Messages, Responses};

const CHATS: [Api; 4] = [Messages, Chat, Responses, Gemini];

impl Api {
    fn uri(self, stream: bool) -> &'static str {
        match self {
            Messages => MESSAGES,
            Chat => CHAT,
            Responses => RESPONSES,
            Gemini if stream => "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
            Gemini => "/v1beta/models/gemini-2.5-pro:generateContent",
            Embeddings => "/v1/embeddings",
        }
    }

    fn rung(self) -> &'static str {
        match self {
            Messages => HAIKU,
            Chat | Responses => MINI,
            Gemini => GEMINI,
            Embeddings => EMBEDDER,
        }
    }

    fn key(self) -> (&'static str, &'static str) {
        match self {
            Messages => ("x-api-key", "caller"),
            Gemini => ("x-goog-api-key", "caller"),
            _ => ("authorization", "Bearer caller"),
        }
    }

    fn body(self, stream: bool, max: u64, text: &str) -> String {
        let model = self.rung().split_once('/').unwrap().1;
        let turns = json!([{"role": "user", "content": text}]);
        match self {
            Messages | Chat => {
                json!({"model": model, "max_tokens": max, "stream": stream, "messages": turns})
            }
            Responses => {
                json!({"model": model, "max_output_tokens": max, "stream": stream, "input": text})
            }
            Gemini => json!({"contents": [{"role": "user", "parts": [{"text": text}]}],
                "generationConfig": {"maxOutputTokens": max}}),
            Embeddings => json!({"model": model, "input": text}),
        }
        .to_string()
    }

    /// The call the bursts are made of, and a small one with the same key.
    fn big(self, stream: bool) -> String {
        self.body(stream, OUT, &"word ".repeat(200))
    }

    fn worst(self, config: &crate::ProxyConfig, body: &str) -> f64 {
        crate::vk::floors(
            &config.prices,
            [self.rung()].into_iter(),
            body.as_bytes(),
            0,
        )
        .unwrap()[self.rung()]
    }

    /// A complete answer to `body`: every output token it allowed, or for embeddings every input
    /// token it can hold.
    fn answer(self, body: &str) -> Value {
        let model = self.rung().split_once('/').unwrap().1;
        let sent: Value = serde_json::from_str(body).unwrap();
        let out = [
            "/max_tokens",
            "/max_output_tokens",
            "/generationConfig/maxOutputTokens",
        ]
        .iter()
        .find_map(|p| sent.pointer(p)?.as_u64())
        .unwrap_or(0);
        match self {
            Messages => json!({"model": model, "type": "message", "role": "assistant",
                "stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 10, "output_tokens": out}}),
            Chat => json!({"model": model, "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": out}}),
            Responses => json!({"id": "r", "status": "completed", "model": model,
                "usage": {"input_tokens": 10, "output_tokens": out}}),
            Gemini => json!({"candidates": [{"finishReason": "STOP",
                "content": {"role": "model", "parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": out}}),
            Embeddings => json!({"model": model, "data": [],
                "usage": {"prompt_tokens": body.len(), "total_tokens": body.len()}}),
        }
    }

    /// The same as a finished event stream.
    fn events(self, body: &str) -> String {
        let a = self.answer(body);
        let data = |v: Value| format!("data: {v}\n\n");
        match self {
            Messages => {
                data(
                    json!({"type": "message_start", "message": {"model": a["model"],
                    "usage": {"input_tokens": 10}}}),
                ) + &data(
                    json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": a["usage"]["output_tokens"]}}),
                ) + &data(json!({"type": "message_stop"}))
            }
            Responses => data(json!({"type": "response.completed", "response": a})),
            _ => data(a),
        }
    }

    /// What arrives before the vendor is done: no final usage.
    fn first_event(self) -> &'static str {
        match self {
            Messages => {
                "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-haiku-4-5\",\
                 \"usage\":{\"input_tokens\":10}}}\n\n"
            }
            Gemini => "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}]}\n\n",
            Responses => "data: {\"type\":\"response.output_text.delta\",\"delta\":\"a\"}\n\n",
            _ => "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
        }
    }

    async fn post(self, state: &AppState, stream: bool, body: &str) -> StatusCode {
        let (name, value) = self.key();
        let request = axum::http::Request::post(self.uri(stream))
            .header("content-type", "application/json")
            .header("x-firstpass-mode", "observe")
            .header("x-firstpass-session", "s")
            .header(name, value)
            .body(Body::from(body.to_owned()))
            .unwrap();
        let answer = async {
            let response = app(state.clone()).unwrap().oneshot(request).await.unwrap();
            let status = response.status();
            // A stream settles when it has been read.
            let _ = axum::body::to_bytes(response.into_body(), 1 << 20).await;
            status
        };
        let answer = tokio::time::timeout(Duration::from_secs(5), answer).await;
        answer.expect("sent to a vendor that is not answering")
    }
}

/// A loopback vendor that counts calls and answers each with `reply(body)`.
async fn vendor<F>(
    reply: impl Fn(String) -> F + Clone + Send + Sync + 'static,
) -> (String, Arc<AtomicUsize>)
where
    F: Future<Output = Response> + Send + 'static,
{
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    let service = axum::Router::new().fallback(move |body: String| {
        count.fetch_add(1, Ordering::SeqCst);
        reply(body)
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, service).await });
    (url, calls)
}

fn sse(body: impl Into<Body>) -> Response {
    ([("content-type", "text/event-stream")], body.into()).into_response()
}

/// Answers in full after `delay`.
async fn prompt_vendor(api: Api, stream: bool, delay: Duration) -> (String, Arc<AtomicUsize>) {
    vendor(move |body| async move {
        tokio::time::sleep(delay).await;
        if stream {
            sse(api.events(&body))
        } else {
            axum::Json(api.answer(&body)).into_response()
        }
    })
    .await
}

fn capped(url: &str, cap: &str, usd: f64) -> (AppState, mpsc::Receiver<Trace>) {
    let extra = format!("{EMBEDDER_PRICE}[budget]\n{cap} = {usd:.12}\n");
    app_state(url, &[HAIKU], &extra)
}

fn worst_of(api: Api, body: &str) -> f64 {
    let (state, _rx) = app_state("http://127.0.0.1:9", &[HAIKU], EMBEDDER_PRICE);
    api.worst(&state.config, body)
}

/// Keep `state`'s day spend in a store of its own, as the server does.
fn remember(state: &mut AppState) {
    let mut config = (*state.config).clone();
    let db = std::env::temp_dir().join(format!("fp-caps-{}.db", uuid::Uuid::now_v7()));
    config.db_path = db.to_string_lossy().into_owned();
    state.config = Arc::new(config);
    state.byok = Arc::new(stored_days(state));
}

fn stored_days(state: &AppState) -> crate::byok::ByokMeter {
    let conn = crate::store::open_migrated(&state.config.db_path).unwrap();
    crate::byok::ByokMeter::stored(conn, jiff::Timestamp::now())
        .unwrap()
        .0
}

/// Start again as after a crash: all that is known of today is what the store has by now.
async fn restart(state: &mut AppState) {
    let spent = state.byok.spent();
    assert!(spent > 0.0, "nothing was charged");
    let mut stored = 0.0;
    for _ in 0..40 {
        let again = stored_days(state);
        stored = again.spent();
        if (stored - spent).abs() < 1e-12 {
            state.byok = Arc::new(again);
            return;
        }
        drop(again);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("a restart forgets spend: {stored} stored of {spent}");
}

async fn receipt(rx: &mut mpsc::Receiver<Trace>) -> Trace {
    tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("no receipt was written")
        .unwrap()
}

/// Every un-gated call: each chat API buffered and streamed, and embeddings.
fn every_call() -> impl Iterator<Item = (Api, bool)> {
    let chats = CHATS.into_iter().flat_map(|a| [(a, false), (a, true)]);
    chats.chain([(Embeddings, false)])
}

/// The review's scenario: after one small call, a burst of large ones on the same key. Only as many
/// are sent as the cap can pay for at their worst.
#[tokio::test]
async fn a_burst_cannot_pass_the_day_cap() {
    for (api, stream) in every_call() {
        let (url, calls) = prompt_vendor(api, stream, Duration::from_millis(150)).await;
        let big = api.big(stream);
        let cap = worst_of(api, &big) * 3.5;
        let (state, mut rx) = capped(&url, "per_day_usd", cap);
        let small = api.body(stream, 1, "a");
        assert_eq!(api.post(&state, stream, &small).await, 200, "{api:?}");
        let mut spent = receipt(&mut rx).await.final_.total_cost_usd;
        assert!(spent > 0.0, "{api:?} {stream}");

        let burst: Vec<_> = (0..20)
            .map(|_| {
                let (state, big) = (state.clone(), big.clone());
                tokio::spawn(async move { api.post(&state, stream, &big).await })
            })
            .collect();
        let mut served = 0;
        for call in burst {
            match call.await.unwrap() {
                StatusCode::OK => served += 1,
                other => assert_eq!(other, StatusCode::PAYMENT_REQUIRED, "{api:?} {stream}"),
            }
        }
        assert_eq!(served, 3, "{api:?} stream={stream}");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            4,
            "{api:?}: a refused call was sent"
        );
        for _ in 0..20 {
            let t = receipt(&mut rx).await;
            let refused = t.final_.budget_stop == Some(BudgetCap::PerDayUsd);
            assert_eq!(refused, t.attempts.is_empty(), "{api:?}");
            spent += t.final_.total_cost_usd;
        }
        assert!(spent <= cap, "{api:?}: {spent} of {cap}");
    }
}

/// The reservation is swapped for what the answer cost, so a cap that holds one worst case serves
/// any number of cheap calls one after another.
#[tokio::test]
async fn a_reservation_settles_to_the_actual_cost() {
    for (api, stream) in every_call() {
        // An answer far below the worst case.
        let (url, _calls) = vendor(move |_| async move {
            let small = api.body(stream, 1, "a");
            if stream {
                sse(api.events(&small))
            } else {
                axum::Json(api.answer(&small)).into_response()
            }
        })
        .await;
        let big = api.big(stream);
        let (state, mut rx) = capped(&url, "per_day_usd", worst_of(api, &big) * 1.5);
        for i in 0..5 {
            assert_eq!(
                api.post(&state, stream, &big).await,
                200,
                "{api:?} {stream} {i}"
            );
            assert_eq!(
                receipt(&mut rx)
                    .await
                    .ungated_reason
                    .as_deref()
                    .unwrap_or("mode_observe"),
                "mode_observe"
            );
        }
    }
}

/// A call the vendor refused, or that never reached it, costs nothing and gives its reservation
/// back; one that broke after it was sent may have been billed, and keeps it.
#[tokio::test]
async fn a_failed_call_is_charged_only_if_it_may_have_been_billed() {
    // Reads each request, then hangs up.
    let hangs_up = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let cut = format!("http://{}", hangs_up.local_addr().unwrap());
    tokio::spawn(async move {
        loop {
            let (mut socket, _) = hangs_up.accept().await.unwrap();
            let _ = socket.read(&mut [0; 1 << 16]).await;
        }
    });
    // A port nothing listens on.
    let closed = {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    for (api, stream) in every_call() {
        let big = api.big(stream);
        let worst = worst_of(api, &big);
        for status in [400, 429, 500, 529] {
            let (url, _calls) = vendor(move |_| async move {
                (StatusCode::from_u16(status).unwrap(), "{}").into_response()
            })
            .await;
            let (state, mut rx) = capped(&url, "per_day_usd", worst * 1.5);
            for _ in 0..3 {
                assert_eq!(
                    api.post(&state, stream, &big).await.as_u16(),
                    status,
                    "{api:?}"
                );
                assert_eq!(receipt(&mut rx).await.final_.total_cost_usd, 0.0);
            }
        }
        let (state, mut rx) = capped(&closed, "per_day_usd", worst * 1.5);
        for _ in 0..3 {
            assert_eq!(api.post(&state, stream, &big).await, 502, "{api:?}");
            assert_eq!(receipt(&mut rx).await.final_.total_cost_usd, 0.0);
        }
        for cap in ["per_day_usd", "per_session_usd"] {
            let (mut state, mut rx) = capped(&cut, cap, worst * 1.5);
            remember(&mut state);
            assert_eq!(api.post(&state, stream, &big).await, 502, "{api:?}");
            let t = receipt(&mut rx).await;
            let cost = t.final_.total_cost_usd;
            assert!(
                (cost - worst).abs() < 1e-12,
                "{api:?} {stream}: {cost} of {worst}"
            );
            assert_eq!(t.final_.served_from, ServedFrom::Error);
            let why = if api == Embeddings {
                "embeddings_cost_estimated"
            } else {
                "cost_estimated"
            };
            assert_eq!(t.ungated_reason.as_deref(), Some(why), "{api:?}");
            restart(&mut state).await;
            assert_eq!(api.post(&state, stream, &big).await, 402, "{api:?} {cap}");
        }
    }
}

/// Send `body` over a real connection, wait for `ready`, and hang up. With `first`, hang up once
/// that much of the answer has arrived.
async fn abandon(
    state: &AppState,
    api: Api,
    stream: bool,
    observe: bool,
    arrived: &Semaphore,
    first: Option<&str>,
) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = app(state.clone()).unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await });
    let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
    let body = api.big(stream);
    let (name, value) = api.key();
    let mode = if observe {
        "x-firstpass-mode: observe\r\n"
    } else {
        ""
    };
    let head = format!(
        "POST {} HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\n{mode}\
         x-firstpass-session: s\r\n{name}: {value}\r\ncontent-length: {}\r\n\r\n",
        api.uri(stream),
        body.len()
    );
    client.write_all(head.as_bytes()).await.unwrap();
    client.write_all(body.as_bytes()).await.unwrap();
    let long = Duration::from_secs(5);
    tokio::time::timeout(long, arrived.acquire())
        .await
        .unwrap()
        .unwrap()
        .forget();
    if let Some(first) = first {
        let mut got = String::new();
        while !got.contains(first.trim_end()) {
            let mut buf = [0; 4096];
            let n = tokio::time::timeout(long, client.read(&mut buf))
                .await
                .unwrap()
                .unwrap();
            assert!(n > 0, "closed early: {got}");
            got.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
    }
    drop(client);
    // Long enough for the server to see it.
    tokio::time::sleep(Duration::from_millis(100)).await;
}

/// The client hangs up while the vendor is still working on a buffered answer. The call is billed
/// all the same: the receipt has what it cost, says the client had gone, and the caps moved.
#[tokio::test]
async fn a_client_that_leaves_before_a_buffered_answer_leaves_a_receipt() {
    for api in CHATS.into_iter().chain([Embeddings]) {
        for cap in ["per_day_usd", "per_session_usd"] {
            let (arrived, release) = (Arc::new(Semaphore::new(0)), Arc::new(Semaphore::new(0)));
            let gates = (arrived.clone(), release.clone());
            let (url, calls) = vendor(move |body| {
                let (arrived, release) = gates.clone();
                async move {
                    arrived.add_permits(1);
                    release.acquire().await.unwrap().forget();
                    axum::Json(api.answer(&body)).into_response()
                }
            })
            .await;
            let big = api.big(false);
            let (mut state, mut rx) = capped(&url, cap, worst_of(api, &big) * 1.5);
            remember(&mut state);
            abandon(&state, api, false, true, &arrived, None).await;
            release.add_permits(1);
            let t = receipt(&mut rx).await;
            assert_eq!(
                t.ungated_reason.as_deref(),
                Some("client_disconnected"),
                "{api:?}"
            );
            assert!(
                t.final_.total_cost_usd > 0.0 && t.attempts[0].in_tokens > 0,
                "{api:?}"
            );
            restart(&mut state).await;
            assert_eq!(api.post(&state, false, &big).await, 402, "{api:?} {cap}");
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        }
    }
}

/// The same for a stream, before its first byte and in the middle. Its final usage never arrives,
/// so the caps are charged the worst case.
#[tokio::test]
async fn a_client_that_leaves_a_stream_leaves_a_receipt() {
    for api in CHATS {
        for early in [true, false] {
            let (arrived, release) = (Arc::new(Semaphore::new(0)), Arc::new(Semaphore::new(0)));
            let gates = (arrived.clone(), release.clone());
            let (url, calls) = vendor(move |_| {
                let (arrived, release) = gates.clone();
                async move {
                    arrived.add_permits(1);
                    if early {
                        release.acquire().await.unwrap().forget();
                    }
                    // The first event, then nothing, forever.
                    let (tx, rx) = mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(1);
                    tx.send(Ok(api.first_event().into())).await.unwrap();
                    std::mem::forget(tx);
                    sse(Body::from_stream(Chunks(rx)))
                }
            })
            .await;
            let big = api.big(true);
            let worst = worst_of(api, &big);
            let (mut state, mut rx) = capped(&url, "per_day_usd", worst * 1.5);
            remember(&mut state);
            let first = (!early).then(|| api.first_event());
            abandon(&state, api, true, true, &arrived, first).await;
            release.add_permits(1);
            let t = receipt(&mut rx).await;
            let case = format!("{api:?} early={early}");
            // Anthropic reports its input first, so mid-stream the receipt has that much.
            if api == Messages && !early {
                assert_eq!(
                    t.ungated_reason.as_deref(),
                    Some("client_disconnected"),
                    "{case}"
                );
                assert_eq!(t.attempts[0].in_tokens, 10, "{case}");
            } else {
                let why = Some("client_disconnected_cost_estimated");
                assert_eq!(t.ungated_reason.as_deref(), why, "{case}");
                assert!((t.final_.total_cost_usd - worst).abs() < 1e-12, "{case}");
            }
            restart(&mut state).await;
            assert_eq!(api.post(&state, true, &big).await, 402, "{case}");
            assert_eq!(calls.load(Ordering::SeqCst), 1, "{case}");
        }
    }
}

struct Chunks(mpsc::Receiver<Result<axum::body::Bytes, std::io::Error>>);

impl futures_core::Stream for Chunks {
    type Item = Result<axum::body::Bytes, std::io::Error>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

/// An enforced request whose client leaves is receipted like any other, and counts.
#[tokio::test]
async fn a_client_that_leaves_an_enforced_request_leaves_a_receipt() {
    let (arrived, release) = (Arc::new(Semaphore::new(0)), Arc::new(Semaphore::new(0)));
    let gates = (arrived.clone(), release.clone());
    let (url, calls) = vendor(move |body| {
        let (arrived, release) = gates.clone();
        async move {
            arrived.add_permits(1);
            release.acquire().await.unwrap().forget();
            axum::Json(Messages.answer(&body)).into_response()
        }
    })
    .await;
    let big = Messages.big(false);
    let (mut state, mut rx) = capped(&url, "per_day_usd", worst_of(Messages, &big) * 1.5);
    remember(&mut state);
    abandon(&state, Messages, false, false, &arrived, None).await;
    release.add_permits(1);
    let t = receipt(&mut rx).await;
    assert_eq!(t.final_.served_rung, Some(0));
    assert!(t.final_.total_cost_usd > 0.0);
    restart(&mut state).await;
    assert_eq!(Messages.post(&state, false, &big).await, 402);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

/// A client that leaves while its request waits for a concurrency slot was never served, so
/// nothing is sent for it.
#[tokio::test]
async fn a_client_that_leaves_the_queue_costs_nothing() {
    let (url, calls) = prompt_vendor(Embeddings, false, Duration::ZERO).await;
    let (mut state, _rx) = app_state(&url, &[HAIKU], EMBEDDER_PRICE);
    let mut config = (*state.config).clone();
    config.max_concurrency = 1;
    state.config = Arc::new(config);
    let limit = tower::limit::GlobalConcurrencyLimitLayer::new(1);
    let router = crate::proxy::app_with_limit(state, limit.clone()).unwrap();
    // Take the only slot.
    let mut slot = tower::Layer::layer(
        &limit,
        tower::service_fn(|()| std::future::pending::<Result<(), ()>>()),
    );
    std::future::poll_fn(|cx| tower::Service::poll_ready(&mut slot, cx))
        .await
        .unwrap();
    let request = axum::http::Request::post("/v1/embeddings")
        .body(Body::from(Embeddings.big(false)))
        .unwrap();
    let queued = tokio::time::timeout(Duration::from_millis(100), router.oneshot(request)).await;
    assert!(queued.is_err());
    drop(slot);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// `n` answers are billed `n` times.
#[tokio::test]
async fn a_request_for_several_answers_is_held_at_the_cost_of_all_of_them() {
    let (url, calls) = prompt_vendor(Chat, false, Duration::ZERO).await;
    let mut body: Value = serde_json::from_str(&Chat.big(false)).unwrap();
    let cap = worst_of(Chat, &body.to_string()) * 2.0;
    let (state, _rx) = capped(&url, "per_day_usd", cap);
    body["n"] = json!(8);
    assert_eq!(Chat.post(&state, false, &body.to_string()).await, 402);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// Calls that measure rather than serve are billed to somebody too: they are not made unless the
/// day cap can hold them, and what they cost counts against it.
#[tokio::test]
async fn shadow_paired_and_probe_calls_are_held_to_the_day_cap() {
    const ONE: Api = Messages;
    let big = ONE.big(false);
    let (state, _rx) = app_state("http://127.0.0.1:9", &[HAIKU], "");
    let rungs = [HAIKU, SONNET];
    let worst =
        crate::vk::floors(&state.config.prices, rungs.into_iter(), big.as_bytes(), 0).unwrap();
    let (haiku, sonnet) = (worst[HAIKU], worst[SONNET]);
    let shadow = "[route.rollout]\npercent = 0.0\n\
        [route.shadow]\nsample_rate = 1.0\nmax_usd_per_day = 100.0\n";
    let paired = format!(
        "[route.challenger]\nladder = [\"{SONNET}\"]\nmode = \"paired\"\nsample_rate = 1.0\n\
         max_usd_per_day = 100.0\n"
    );
    let probe = "[escalation.probe]\nk = 3\nsample_rate = 1.0\n";
    for (ladder, extra, measured, calls_made) in [
        (SONNET, shadow, sonnet, 1),
        (HAIKU, paired.as_str(), sonnet, 1),
        (HAIKU, probe, 3.0 * haiku, 3),
    ] {
        for fits in [false, true] {
            let (url, calls) = prompt_vendor(ONE, false, Duration::ZERO).await;
            let cap = if fits {
                (haiku + measured) * 1.01
            } else {
                haiku * 1.5
            };
            // Paired mode wants a gate that can fail.
            let toml = format!(
                "[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"{ladder}\"]\n\
                 gates = [\"non-empty\", \"tool-args-valid\"]\n{extra}\
                 [budget]\nper_day_usd = {cap:.12}\n"
            );
            let (mut state, _rx) = app_state(&url, &[ladder], "");
            let config = crate::ProxyConfig::from_lookup(|k| match k {
                "FIRSTPASS_CONFIG_TOML" => Some(toml.clone()),
                "FIRSTPASS_UPSTREAM_ANTHROPIC" => Some(url.clone()),
                _ => None,
            });
            state.config = Arc::new(config.unwrap());
            let routing = state.config.routing.as_ref().unwrap();
            state.experiments =
                Arc::new(crate::experiment::ExperimentMonitor::from_config(routing));
            remember(&mut state);
            let send = async |state: &AppState| {
                let request = axum::http::Request::post(MESSAGES)
                    .header("x-api-key", "caller")
                    .body(Body::from(big.clone()))
                    .unwrap();
                let response = app(state.clone()).unwrap().oneshot(request).await;
                let status = response.unwrap().status();
                // The measurement runs behind the answer.
                tokio::time::sleep(Duration::from_millis(300)).await;
                status
            };
            assert_eq!(send(&state).await, 200, "{extra}");
            let made = if fits { 1 + calls_made } else { 1 };
            assert_eq!(calls.load(Ordering::SeqCst), made, "{extra}");
            restart(&mut state).await;
            assert_eq!(send(&state).await, 402, "{extra}");
            assert_eq!(calls.load(Ordering::SeqCst), made, "{extra}");
        }
    }
}

/// A probe of a rung the caller's key pays for, on a ladder the operator pays for, is the only
/// charge to that key: nothing else would store it.
#[tokio::test]
async fn a_probe_is_still_counted_after_a_restart() {
    let (url, calls) = prompt_vendor(Messages, false, Duration::ZERO).await;
    let extra = "[escalation.probe]\nk = 2\nsample_rate = 1.0\n[budget]\nper_day_usd = 100.0\n";
    let (mut state, mut rx) = app_state(&url, &[HAIKU, MINI], extra);
    remember(&mut state);
    let request = axum::http::Request::post(MESSAGES)
        .header("x-api-key", "caller")
        .body(Body::from(Messages.big(false)))
        .unwrap();
    let response = app(state.clone()).unwrap().oneshot(request).await.unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    let served = receipt(&mut rx).await.final_.total_cost_usd;
    assert!(
        state.byok.spent() > served * 2.5,
        "the probe was not charged"
    );
    restart(&mut state).await;
}

/// An enforced rung whose connection is lost after the request was sent may have been billed.
#[tokio::test]
async fn an_enforced_call_that_is_lost_is_charged_to_the_caps() {
    for speculation in [0, 1] {
        for (sent, second) in [(true, 402), (false, 502)] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            if sent {
                tokio::spawn(async move {
                    loop {
                        let (mut socket, _) = listener.accept().await.unwrap();
                        let _ = socket.read(&mut [0; 1 << 16]).await;
                    }
                });
            } else {
                drop(listener);
            }
            let big = Messages.big(false);
            let extra = format!(
                "[escalation]\nspeculation = {speculation}\n[budget]\nper_day_usd = {:.12}\n",
                worst_of(Messages, &big) * 1.5
            );
            let (mut state, _rx) = app_state(&url, &[HAIKU], &extra);
            remember(&mut state);
            for want in [502, second] {
                let request = axum::http::Request::post(MESSAGES)
                    .header("x-api-key", "caller")
                    .body(Body::from(big.clone()))
                    .unwrap();
                let response = app(state.clone()).unwrap().oneshot(request).await.unwrap();
                assert_eq!(
                    response.status(),
                    want,
                    "speculation={speculation} sent={sent}"
                );
                if sent && want == 502 {
                    restart(&mut state).await;
                }
            }
        }
    }
}

/// A prefetch that is lost while the rung before it is still running may have been billed too.
#[tokio::test]
async fn a_prefetch_that_is_lost_is_charged_to_the_caps() {
    let (url, _calls) = vendor(|body| async move {
        if body.contains("claude-sonnet") {
            // Cut in the middle of its answer.
            let (cut, chunks) = mpsc::channel(1);
            let _ = cut.send(Err(std::io::Error::other("cut"))).await;
            return Body::from_stream(Chunks(chunks)).into_response();
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        axum::Json(Messages.answer(&body)).into_response()
    })
    .await;
    let big = Messages.big(false);
    let (state, _rx) = app_state(&url, &[HAIKU, SONNET], "");
    let floors = crate::vk::floors(
        &state.config.prices,
        [HAIKU, SONNET].into_iter(),
        big.as_bytes(),
        0,
    )
    .unwrap();
    let extra = format!(
        "[escalation]\nspeculation = 1\n[budget]\nper_day_usd = {:.12}\n",
        (floors[HAIKU] + floors[SONNET]) * 1.01
    );
    let (mut state, _rx) = app_state(&url, &[HAIKU, SONNET], &extra);
    remember(&mut state);
    for want in [200, 402] {
        let request = axum::http::Request::post(MESSAGES)
            .header("x-api-key", "caller")
            .body(Body::from(big.clone()))
            .unwrap();
        let response = app(state.clone()).unwrap().oneshot(request).await.unwrap();
        assert_eq!(response.status(), want);
        restart(&mut state).await;
    }
}

/// A cached answer to a similar prompt is gated again for this one. When it fails, no receipt
/// shows what the judge cost, but the caps do.
#[tokio::test]
async fn the_judge_of_a_rejected_cached_answer_is_charged_to_the_caps() {
    let (url, calls) = vendor(|body| async move {
        let text = if body.contains("the-judge") {
            "{\"score\": 1.0}"
        } else {
            "ok"
        };
        axum::Json(json!({"choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}))
        .into_response()
    })
    .await;
    let rejects = r#"if grep -q forbidden; then echo '{"verdict":"fail"}'; else echo '{"verdict":"pass"}'; fi"#;
    // Half a dollar per verdict: one for the first request, two for the second.
    let toml = format!(
        "[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"{MINI}\"]\ngates = [\"reads\", \"j\"]\n\
         [[gate]]\nid = \"reads\"\ncmd = [\"sh\", \"-c\", {rejects:?}]\n\
         [[gate]]\nid = \"j\"\njudge = {{ model = \"openai/the-judge\", threshold = 0.5 }}\n\
         [[price]]\nmodel = \"openai/the-judge\"\ninput_per_mtok = 0.0\n\
         output_per_mtok = 500000.0\n\
         [escalation.verified_cache.similar]\nthreshold = 0.7\n[budget]\nper_day_usd = 1.25\n"
    );
    let (mut state, mut rx) = app_state(&url, &[MINI], "");
    let config = crate::ProxyConfig::from_lookup(|k| match k {
        "FIRSTPASS_CONFIG_TOML" => Some(toml.clone()),
        _ => None,
    });
    state.config = Arc::new(config.unwrap());
    state.verified_cache = crate::proxy::build_verified_cache(&state.config)
        .await
        .unwrap();
    remember(&mut state);
    let ask = async |state: &AppState, last: &str| {
        let text = format!("please write a hello world program in rust {last}");
        let request = axum::http::Request::post(CHAT)
            .header("authorization", "Bearer caller")
            .body(Body::from(Chat.body(false, 9, &text)))
            .unwrap();
        let response = app(state.clone()).unwrap().oneshot(request).await.unwrap();
        response.status()
    };
    assert_eq!(ask(&state, "now").await, 200);
    assert_eq!(ask(&state, "forbidden").await, 200);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        5,
        "two answers, three verdicts"
    );
    let receipted =
        receipt(&mut rx).await.final_.total_cost_usd + receipt(&mut rx).await.final_.total_cost_usd;
    assert!(receipted < 1.01, "{receipted}");
    restart(&mut state).await;
    assert_eq!(ask(&state, "tomorrow").await, 402);
}

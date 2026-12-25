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
    // A port nothing listens on. Not one that was bound and freed: the vendors started below can
    // be given that port again, and then it answers (seen in CI as a 500 here).
    let closed = "http://127.0.0.1:1".to_owned();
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
            assert!(t.cost_estimated && !t.client_gone, "{api:?}");
            agrees(&state, &t, &format!("{api:?}"));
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
            assert!(t.client_gone && !t.cost_estimated, "{api:?}");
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
            assert!(t.client_gone && t.cost_estimated, "{case}");
            // Anthropic reports its input first, so mid-stream only the output is a guess.
            let cost = if api == Messages && !early {
                assert_eq!(t.attempts[0].in_tokens, 10, "{case}");
                let used = firstpass_core::TokenUse {
                    input: 10,
                    output: OUT,
                    ..Default::default()
                };
                state
                    .config
                    .prices
                    .cost_usd_with_cache(HAIKU, used)
                    .unwrap()
            } else {
                worst
            };
            assert!((t.final_.total_cost_usd - cost).abs() < 1e-12, "{case}");
            agrees(&state, &t, &case);
            restart(&mut state).await;
            assert_eq!(api.post(&state, true, &big).await, 402, "{case}");
            assert_eq!(calls.load(Ordering::SeqCst), 1, "{case}");
        }
    }
}

pub(crate) struct Chunks(pub(crate) mpsc::Receiver<Result<axum::body::Bytes, std::io::Error>>);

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
    assert!(t.final_.total_cost_usd > 0.0 && t.client_gone);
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
    let slots = crate::slots::Slots::new(1, Duration::ZERO);
    let router = crate::proxy::app_with_slots(state, slots.clone()).unwrap();
    // Take the only slot.
    let mut slot = tower::Layer::layer(
        &slots.limit,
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
// ── Clients that leave, and callers that cannot pay ──────────────────────────────────────────

/// `state` with this grace period, and a day ledger in a store.
fn with_grace(mut state: AppState, grace: Duration) -> AppState {
    let mut config = (*state.config).clone();
    config.disconnect_grace = grace;
    state.config = Arc::new(config);
    remember(&mut state);
    state
}

/// A server for `state` with `slots` request slots.
async fn serve(state: &AppState, slots: usize) -> std::net::SocketAddr {
    let slots = crate::slots::Slots::new(slots, state.config.disconnect_grace);
    let router = crate::proxy::app_with_slots(state.clone(), slots).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router).await });
    addr
}

/// Send a request; the connection is the client.
async fn send(
    addr: std::net::SocketAddr,
    uri: &str,
    headers: &str,
    body: &str,
) -> tokio::net::TcpStream {
    let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST {uri} HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\
         content-type: application/json\r\n{headers}content-length: {}\r\n\r\n",
        body.len()
    );
    client.write_all(head.as_bytes()).await.unwrap();
    client.write_all(body.as_bytes()).await.unwrap();
    client
}

/// The status it was answered with, or 0 after `wait`.
async fn status(mut client: tokio::net::TcpStream, wait: Duration) -> u16 {
    let mut got = Vec::new();
    let _ = tokio::time::timeout(wait, client.read_to_end(&mut got)).await;
    let line = String::from_utf8_lossy(&got).into_owned();
    line.get(9..12).and_then(|s| s.parse().ok()).unwrap_or(0)
}

async fn permit(s: &Semaphore) {
    let wait = tokio::time::timeout(Duration::from_secs(5), s.acquire());
    wait.await.unwrap().unwrap().forget();
}

fn enforced(url: &str, ladder: &[&str], gates: &str, extra: &str) -> crate::ProxyConfig {
    let toml = format!(
        "[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = {ladder:?}\ngates = [{gates}]\n{extra}"
    );
    crate::ProxyConfig::from_lookup(|k| match k {
        "FIRSTPASS_CONFIG_TOML" => Some(toml.clone()),
        "FIRSTPASS_UPSTREAM_ANTHROPIC" | "FIRSTPASS_UPSTREAM_OPENAI" => Some(url.to_owned()),
        _ => None,
    })
    .unwrap()
}

/// The ledger holds what the receipt says, to the cent.
fn agrees(state: &AppState, t: &Trace, case: &str) {
    let (spent, cost) = (state.byok.spent(), t.final_.total_cost_usd);
    assert!(
        (spent - cost).abs() < 1e-9,
        "{case}: charged {spent}, receipt {cost}"
    );
}

/// A vendor that never answers cannot hold a slot for longer than the grace period once the client
/// has given up, on any path. The call leaves a receipt, and is charged its worst case.
#[tokio::test]
async fn a_hung_vendor_gives_the_slot_back_after_the_grace_period() {
    let observe = "x-firstpass-mode: observe\r\n";
    let calls = every_call()
        .map(|(api, stream)| (api, stream, observe, ""))
        .chain([
            (Messages, false, "", ""),
            (Messages, true, "", ""),
            (Messages, false, "", "[escalation]\nspeculation = 1\n"),
        ]);
    for (api, stream, mode, extra) in calls {
        let case = format!("{api:?} stream={stream} {mode:?} {extra:?}");
        let arrived = Arc::new(Semaphore::new(0));
        let seen = arrived.clone();
        let (url, calls) = vendor(move |_| {
            seen.add_permits(1);
            std::future::pending()
        })
        .await;
        let body = api.big(stream);
        let worst = worst_of(api, &body);
        let extra = format!(
            "{EMBEDDER_PRICE}{extra}[budget]\nper_day_usd = {:.12}\n",
            worst * 1.5
        );
        let (state, mut rx) = app_state(&url, &[HAIKU], &extra);
        let mut state = with_grace(state, Duration::from_millis(300));
        let addr = serve(&state, 1).await;
        let (name, value) = api.key();
        let headers = format!("{mode}{name}: {value}\r\n");
        let client = send(addr, api.uri(stream), &headers, &body).await;
        permit(&arrived).await;
        drop(client);
        let t = receipt(&mut rx).await;
        assert!(t.client_gone && t.cost_estimated, "{case}");
        assert!((t.final_.total_cost_usd - worst).abs() < 1e-12, "{case}");
        assert_eq!(t.final_.served_from, ServedFrom::Error, "{case}");
        assert!(t.client_disconnected(), "{case}");
        agrees(&state, &t, &case);
        // One slot, and it is free again.
        let next = send(addr, "/v1/feedback", "", "{}").await;
        assert_ne!(status(next, Duration::from_secs(2)).await, 0, "{case}");
        assert_eq!(calls.load(Ordering::SeqCst), 1, "{case}");
        restart(&mut state).await;
    }
}

/// So does a gate: it is part of the request whose client has left.
#[tokio::test]
async fn a_hung_gate_gives_the_slot_back_after_the_grace_period() {
    let arrived = Arc::new(Semaphore::new(0));
    let seen = arrived.clone();
    let (url, _calls) = vendor(move |body| {
        seen.add_permits(1);
        async move { axum::Json(Messages.answer(&body)).into_response() }
    })
    .await;
    let (mut state, mut rx) = app_state(&url, &[HAIKU], "");
    let slow = "[[gate]]\nid = \"slow\"\ncmd = [\"sleep\", \"20\"]\ntimeout_ms = 30000\n";
    state.config = Arc::new(enforced(&url, &[HAIKU], "\"slow\"", slow));
    let state = with_grace(state, Duration::from_millis(300));
    let addr = serve(&state, 1).await;
    let client = send(
        addr,
        MESSAGES,
        "x-api-key: caller\r\n",
        &Messages.big(false),
    )
    .await;
    permit(&arrived).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    drop(client);
    let t = receipt(&mut rx).await;
    assert!(t.client_gone && !t.cost_estimated && t.final_.total_cost_usd > 0.0);
    let next = send(addr, "/v1/feedback", "", "{}").await;
    assert_ne!(status(next, Duration::from_secs(2)).await, 0);
}

/// Nobody hangs up here, so the limit on the call itself is what ends it.
#[tokio::test(start_paused = true)]
async fn a_buffered_relay_has_a_total_timeout() {
    for api in [Messages, Chat, Gemini, Embeddings] {
        let (url, _calls) = vendor(|_| std::future::pending()).await;
        let (state, mut rx) = app_state(&url, &[HAIKU], EMBEDDER_PRICE);
        let (name, value) = api.key();
        let request = axum::http::Request::post(api.uri(false))
            .header("x-firstpass-mode", "observe")
            .header(name, value)
            .body(Body::from(api.big(false)))
            .unwrap();
        let started = tokio::time::Instant::now();
        let answer = app(state).unwrap().oneshot(request);
        let answer = tokio::time::timeout(Duration::from_secs(3600), answer).await;
        assert!(
            answer.expect("no limit").unwrap().status().as_u16() >= 400,
            "{api:?}"
        );
        assert!(
            started.elapsed() <= Duration::from_secs(620),
            "{api:?} {:?}",
            started.elapsed()
        );
        assert!(rx.recv().await.unwrap().final_.total_cost_usd > 0.0);
    }
}

/// With every slot taken, what an operator looks at still answers.
#[tokio::test]
async fn probes_and_metrics_answer_while_every_slot_is_taken() {
    let (url, _calls) = vendor(|_| std::future::pending()).await;
    let (mut state, _rx) = app_state(&url, &[HAIKU], "");
    remember(&mut state);
    let slots = crate::slots::Slots::new(1, Duration::ZERO);
    let router = crate::proxy::app_with_slots(state, slots).unwrap();
    let hung = axum::http::Request::post(MESSAGES)
        .header("x-api-key", "caller")
        .body(Body::from(Messages.big(false)))
        .unwrap();
    let hung = tokio::spawn(router.clone().oneshot(hung));
    let get = async |path: &str| {
        let request = axum::http::Request::get(path).body(Body::empty()).unwrap();
        let answer = tokio::time::timeout(Duration::from_secs(5), router.clone().oneshot(request));
        let answer = answer.await.expect(path).unwrap();
        let status = answer.status().as_u16();
        let body = axum::body::to_bytes(answer.into_body(), 1 << 20).await;
        (status, String::from_utf8_lossy(&body.unwrap()).into_owned())
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    // By hand: the clock does not run on by itself while the store's thread is up.
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(10)).await;
    assert_eq!(get("/readyz").await.0, 200, "busy is not stuck");
    tokio::time::advance(Duration::from_secs(60)).await;
    let (status, why) = get("/readyz").await;
    assert_eq!(status, 503);
    assert!(why.contains("slot"), "{why}");
    assert_eq!(get("/healthz").await.0, 200);
    let (status, metrics) = get("/metrics").await;
    assert_eq!(status, 200);
    for gauge in [
        "firstpass_request_slots",
        "firstpass_request_slots_in_use",
        "firstpass_detached_calls",
    ] {
        assert!(metrics.contains(&format!("\n{gauge} ")), "{gauge}");
    }
    hung.abort();
}

/// The client of an `@batch` rung leaves: the batch is cancelled at the vendor and its slot given
/// back. What it is charged depends on what the vendor then says.
#[tokio::test]
async fn an_abandoned_batch_rung_is_cancelled() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Ends {
        Cancelled,
        Answered,
        Never,
    }
    let batch_rung = "anthropic/claude-haiku-4-5@batch";
    for ends in [Ends::Cancelled, Ends::Answered, Ends::Never] {
        let cancels = Arc::new(AtomicUsize::new(0));
        let polled = Arc::new(Semaphore::new(0));
        let (seen, polls) = (cancels.clone(), polled.clone());
        let service = axum::Router::new().fallback(move |uri: axum::http::Uri| {
            let (seen, polls) = (seen.clone(), polls.clone());
            async move {
                let path = uri.path();
                if path.ends_with("/cancel") {
                    seen.fetch_add(1, Ordering::SeqCst);
                }
                let over = ends != Ends::Never && seen.load(Ordering::SeqCst) > 0;
                if path.ends_with("/results") {
                    let answer = Messages.answer(&Messages.big(false));
                    return if ends == Ends::Answered {
                        json!({"result": {"type": "succeeded", "message": answer}})
                    } else {
                        json!({"result": {"type": "canceled"}})
                    }
                    .to_string();
                }
                if !path.ends_with("/batches") {
                    polls.add_permits(1);
                }
                let status = if over { "ended" } else { "in_progress" };
                json!({"id": "b", "processing_status": status}).to_string()
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, service).await });

        let (state, mut rx) = app_state(&url, &[batch_rung], "[budget]\nper_day_usd = 100.0\n");
        let state = with_grace(state, Duration::from_millis(1500));
        let addr = serve(&state, 1).await;
        let headers = "x-api-key: caller\r\nx-firstpass-latency: 24h\r\n";
        let client = send(addr, MESSAGES, headers, &Messages.big(false)).await;
        permit(&polled).await;
        drop(client);
        let t = receipt(&mut rx).await;
        assert_eq!(cancels.load(Ordering::SeqCst), 1, "{ends:?}");
        assert!(t.client_gone, "{ends:?}");
        let cost = t.final_.total_cost_usd;
        match ends {
            Ends::Cancelled => assert_eq!(cost, 0.0),
            Ends::Answered => assert!(cost > 0.0 && t.attempts[0].out_tokens == OUT),
            Ends::Never => assert!(cost > 0.0 && t.attempts[0].out_tokens == 0),
        }
        agrees(&state, &t, &format!("{ends:?}"));
        let next = send(addr, "/v1/feedback", "", "{}").await;
        assert_ne!(status(next, Duration::from_secs(2)).await, 0, "{ends:?}");
    }
}

/// Anyone can send calls that carry no credential. The vendor will refuse them, and until it does
/// they hold nothing that operator-paid traffic needs, relayed or enforced.
#[tokio::test]
async fn calls_without_a_credential_cannot_refuse_paid_ones() {
    let arrived = Arc::new(Semaphore::new(0));
    let seen = arrived.clone();
    let (url, _calls) = vendor(move |body| {
        let seen = seen.clone();
        async move {
            if body.contains("free") {
                seen.add_permits(1);
                std::future::pending::<()>().await;
            }
            axum::Json(Chat.answer(&body)).into_response()
        }
    })
    .await;
    let free = Messages.body(false, OUT, "free");
    let cap = format!(
        "[budget]\nper_day_usd = {:.12}\n",
        worst_of(Messages, &free) * 1.01
    );
    // The server's own key pays here. Any variable that is always set will do for one.
    let provider = |id: &str, key: &str| {
        format!(
            "[[provider]]\nid = \"{id}\"\ndialect = \"openai\"\nbase_url = \"{url}\"\n\
             api_key_env = \"{key}\"\n[[price]]\nmodel = \"{id}/m\"\n\
             input_per_mtok = 1.0\noutput_per_mtok = 5.0\n{cap}"
        )
    };
    let (state, _rx) = app_state(&url, &["paid/m"], &provider("paid", "PATH"));
    let addr = serve(&state, 8).await;
    let held = send(addr, MESSAGES, "x-firstpass-mode: observe\r\n", &free).await;
    permit(&arrived).await;
    let paid = send(
        addr,
        MESSAGES,
        "x-api-key: someone\r\n",
        &Messages.body(false, 9, "hi"),
    )
    .await;
    assert_eq!(status(paid, Duration::from_secs(5)).await, 200);
    drop(held);

    // The same on a ladder that has no key at all: the calls are made, for the vendor's own 401.
    let provider = provider("nokey", "FIRSTPASS_TEST_UNSET");
    for speculation in ["", "[escalation]\nspeculation = 1\n"] {
        let (state, _rx) = app_state(&url, &["nokey/m"], &format!("{provider}{speculation}"));
        let addr = serve(&state, 8).await;
        let mut held = Vec::new();
        for _ in 0..3 {
            held.push(send(addr, MESSAGES, "x-api-key: someone\r\n", &free).await);
            permit(&arrived).await;
        }
    }
}

/// A vendor that refuses a large body before it has all of it never ran the call. Its 401 is free
/// everywhere. Where the transport instead reports the upload itself as broken, that is free too.
#[tokio::test]
async fn a_large_body_refused_part_way_is_free() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = socket.read(&mut [0; 1 << 14]).await;
            let refusal = "HTTP/1.1 401 Unauthorized\r\ncontent-length: 2\r\n\r\n{}";
            let _ = socket.write_all(refusal.as_bytes()).await;
            // Closed with the rest unread, which resets the connection.
        }
    });
    let big = Messages.body(false, 9, &"a".repeat(12 << 20));
    // A window the body fits: with the catalog's, the pre-flight check would never send it.
    let extra = format!(
        "[budget]\nper_day_usd = 1000.0\n[[price]]\nmodel = \"{HAIKU}\"\ninput_per_mtok = 1.0\n\
         output_per_mtok = 5.0\ncontext_window = 10000000\n"
    );
    let (state, mut rx) = app_state(&url, &[HAIKU], &extra);
    for mode in ["observe", "balanced"] {
        // Which of the two happens is a race that only macOS loses: on Linux the 401 arrives.
        let macos = cfg!(target_os = "macos");
        let mut broke = 0;
        for _ in 0..if macos { 100 } else { 5 } {
            let request = axum::http::Request::post(MESSAGES)
                .header("x-api-key", "caller")
                .header("x-firstpass-mode", mode)
                .body(Body::from(big.clone()))
                .unwrap();
            let answer = app(state.clone()).unwrap().oneshot(request).await.unwrap();
            let t = receipt(&mut rx).await;
            assert_eq!(t.final_.total_cost_usd, 0.0);
            broke += usize::from(answer.status() == 502);
            if broke == 3 {
                break;
            }
        }
        assert!(!macos || broke == 3, "{mode}: never broke off");
        assert_eq!(state.byok.spent(), 0.0, "{mode}");
    }
}

/// A probe of a rung that cannot carry the request is not made, so it costs nothing.
#[tokio::test]
async fn a_probe_that_is_not_sent_is_not_charged() {
    let (url, calls) = prompt_vendor(Messages, false, Duration::ZERO).await;
    let mut body: Value = serde_json::from_str(&Messages.big(false)).unwrap();
    // Only an Anthropic rung can take this.
    body["tools"] = json!([{"type": "web_search_20250305", "name": "web_search"}]);
    let extra = "[escalation.probe]\nk = 5\nsample_rate = 1.0\n[budget]\nper_day_usd = 100.0\n";
    let (state, mut rx) = app_state(&url, &[MINI, HAIKU], extra);
    let request = axum::http::Request::post(MESSAGES)
        .header("x-api-key", "caller")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app(state.clone()).unwrap().oneshot(request).await.unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    agrees(&state, &receipt(&mut rx).await, "probe");
}

/// A client that has left is answered by nobody: the call in flight finishes, and no further rung,
/// probe or paired challenger is called for it.
#[tokio::test]
async fn nothing_new_is_called_for_a_client_that_has_left() {
    let probe = "[escalation.probe]\nk = 3\nsample_rate = 1.0\n";
    let paired = format!(
        "[route.challenger]\nladder = [\"{SONNET}\"]\nmode = \"paired\"\nsample_rate = 1.0\n\
         max_usd_per_day = 100.0\n"
    );
    // A gate that fails, so the ladder would climb; or one that passes, so only extras are left.
    for (gates, extra, served) in [
        ("\"json-valid\"", "", false),
        ("\"json-valid\"", "[escalation]\nspeculation = 1\n", false),
        ("\"non-empty\"", probe, true),
        ("\"non-empty\", \"tool-args-valid\"", paired.as_str(), true),
    ] {
        for stream in [false, true] {
            let case = format!("{gates} {extra:?} stream={stream}");
            let (arrived, release) = (Arc::new(Semaphore::new(0)), Arc::new(Semaphore::new(0)));
            let gated = (arrived.clone(), release.clone());
            let (url, calls) = vendor(move |body| {
                let (arrived, release) = gated.clone();
                async move {
                    arrived.add_permits(1);
                    if body.contains("claude-haiku") {
                        release.acquire().await.unwrap().forget();
                    }
                    axum::Json(Messages.answer(&body)).into_response()
                }
            })
            .await;
            let (mut state, mut rx) = app_state(&url, &[HAIKU, SONNET], "");
            let extra = format!("{extra}[budget]\nper_day_usd = 100.0\n");
            state.config = Arc::new(enforced(&url, &[HAIKU, SONNET], gates, &extra));
            let routing = state.config.routing.as_ref().unwrap();
            state.experiments =
                Arc::new(crate::experiment::ExperimentMonitor::from_config(routing));
            let state = with_grace(state, Duration::from_secs(5));
            let addr = serve(&state, 4).await;
            let client = send(
                addr,
                MESSAGES,
                "x-api-key: caller\r\n",
                &Messages.big(stream),
            )
            .await;
            permit(&arrived).await;
            // A prefetch goes out with the first call.
            let first = if extra.contains("speculation") { 2 } else { 1 };
            tokio::time::sleep(Duration::from_millis(150)).await;
            drop(client);
            tokio::time::sleep(Duration::from_millis(150)).await;
            release.add_permits(100);
            let t = receipt(&mut rx).await;
            tokio::time::sleep(Duration::from_millis(300)).await;
            assert_eq!(calls.load(Ordering::SeqCst), first, "{case}");
            assert!(t.client_gone, "{case}");
            assert!(t.probe.is_none());
            assert_eq!(t.final_.served_rung, served.then_some(0), "{case}");
            assert_eq!(t.client_disconnected(), !served, "{case}");
            assert_eq!(t.attempts.len(), 1, "{case}");
            assert_eq!(t.attempts[0].out_tokens, OUT, "its cost is known: {case}");
        }
    }
}

/// Why a call was not gated, that its client left, and that its cost is an estimate are three
/// facts, and the receipt keeps all of them.
#[tokio::test]
async fn a_receipt_keeps_why_it_was_not_gated_when_the_client_leaves() {
    let arrived = Arc::new(Semaphore::new(0));
    let seen = arrived.clone();
    let (url, _calls) = vendor(move |_| {
        seen.add_permits(1);
        std::future::pending()
    })
    .await;
    let (state, mut rx) = app_state(&url, &[MINI], "");
    let state = with_grace(state, Duration::ZERO);
    let mut body: Value = serde_json::from_str(&Messages.big(false)).unwrap();
    body["tools"] = json!([{"type": "web_search_20250305", "name": "web_search"}]);
    let addr = serve(&state, 4).await;
    let client = send(addr, MESSAGES, "x-api-key: k\r\n", &body.to_string()).await;
    permit(&arrived).await;
    drop(client);
    let t = receipt(&mut rx).await;
    let why = t.ungated_reason.as_deref();
    assert_eq!(why, Some("untranslatable_server_tool"));
    assert!(t.client_gone && t.cost_estimated);
}

/// Every way a window-streamed answer can end is charged what its receipt says, in the stored day
/// ledger, against this replica's share of the cap.
#[tokio::test]
async fn every_window_outcome_is_charged_to_the_stored_ledger() {
    use firstpass_core::WindowOutcome as W;
    const PIECE: &str = "words of an answer that is not json ";
    let event = |v: Value| axum::body::Bytes::from(format!("data: {v}\n\n"));
    let text = move |t: &str| {
        event(json!({"type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": t}}))
    };
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum End {
        Whole,
        Cut,
        Hang,
        Endless,
        TooLarge,
    }
    for (case, gate, hold, end, want) in [
        ("pass", "non-empty", 20, End::Whole, W::Completed),
        ("failed, held", "json-valid", 9000, End::Whole, W::Held),
        (
            "failed, shown",
            "json-valid",
            20,
            End::Whole,
            W::FailedAfterRelease,
        ),
        ("cut", "non-empty", 20, End::Cut, W::UpstreamCut),
        (
            "too large",
            "non-empty",
            9000,
            End::TooLarge,
            W::UpstreamCut,
        ),
        ("left", "non-empty", 20, End::Hang, W::ClientDisconnected),
        (
            "stalled",
            "non-empty",
            20,
            End::Endless,
            W::ClientDisconnected,
        ),
    ] {
        let (url, calls) = vendor(move |_| async move {
            let (tx, rx) = mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(4);
            tokio::spawn(async move {
                let start = json!({"type": "message_start", "message": {"id": "m",
                    "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
                    "content": [], "usage": {"input_tokens": 10, "output_tokens": 1}}});
                let block = json!({"type": "content_block_start", "index": 0,
                    "content_block": {"type": "text", "text": ""}});
                for e in [event(start), event(block), text(PIECE), text(PIECE)] {
                    let _ = tx.send(Ok(e)).await;
                }
                match end {
                    End::Whole => {
                        let delta = json!({"type": "message_delta",
                            "delta": {"stop_reason": "end_turn"},
                            "usage": {"output_tokens": OUT}});
                        for v in [
                            json!({"type": "content_block_stop", "index": 0}),
                            delta,
                            json!({"type": "message_stop"}),
                        ] {
                            let _ = tx.send(Ok(event(v))).await;
                        }
                    }
                    End::Cut => {
                        let _ = tx.send(Err(std::io::Error::other("cut"))).await;
                    }
                    End::Hang => std::future::pending().await,
                    End::Endless => while tx.send(Ok(text(PIECE))).await.is_ok() {},
                    End::TooLarge => {
                        let ping = event(json!({"type": "ping", "pad": "x".repeat(3 << 20)}));
                        while tx.send(Ok(ping.clone())).await.is_ok() {}
                    }
                }
            });
            sse(Body::from_stream(Chunks(rx)))
        })
        .await;
        let body = Messages.big(true);
        let worst = worst_of(Messages, &body);
        // One of two replicas: the cap below is for both.
        let toml = format!(
            "[[route]]\nmatch = {{}}\nmode = \"enforce\"\nladder = [\"{HAIKU}\"]\n\
             gates = [\"{gate}\"]\nstream = \"window\"\nstream_window_chars = {hold}\n\
             [escalation.eprocess]\nalpha = 0.1\ndelta = 0.05\n\
             [budget]\nper_day_usd = {:.12}\n",
            worst * 1.5 * 2.0
        );
        let config = crate::ProxyConfig::from_lookup(|k| match k {
            "FIRSTPASS_CONFIG_TOML" => Some(toml.clone()),
            "FIRSTPASS_UPSTREAM_ANTHROPIC" => Some(url.clone()),
            "FIRSTPASS_REPLICA_ID" => Some("fp-0".to_owned()),
            "FIRSTPASS_REPLICAS" => Some("2".to_owned()),
            "FIRSTPASS_PROMPT_SALT" => Some("salt".to_owned()),
            _ => None,
        });
        let (mut state, _rx) = app_state(&url, &[HAIKU], "");
        state.config = Arc::new(config.unwrap());
        state.eprocess = crate::run::build_eprocess(&state.config);
        remember(&mut state);
        let db = state.config.db_path.clone();
        let mode = state.config.receipts_mode;
        let (traces, _spill, _writer) =
            crate::store::open_as(&db, mode, state.config.replica.clone()).unwrap();
        state.traces = traces;

        let ask = |state: &AppState| {
            let request = axum::http::Request::post(MESSAGES)
                .header("x-api-key", "caller")
                .body(Body::from(body.clone()))
                .unwrap();
            app(state.clone()).unwrap().oneshot(request)
        };
        let receipts = async |n: usize| {
            for _ in 0..400 {
                let found = crate::store::load_all_traces(&db).unwrap();
                if found.len() >= n {
                    return found;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            panic!("{case}: no receipt");
        };
        let mut answer = ask(&state).await.unwrap().into_body();
        match end {
            // Read what there is, then hang up.
            End::Hang => {
                use futures_core::Stream as _;
                let mut stream = std::pin::pin!(std::mem::take(&mut answer).into_data_stream());
                let first = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await;
                assert!(first.unwrap().is_ok());
            }
            // Take nothing until the proxy has given up on this client.
            End::Endless => {
                tokio::time::sleep(Duration::from_millis(500)).await;
                tokio::time::pause();
                tokio::time::advance(Duration::from_secs(61)).await;
                tokio::time::resume();
            }
            _ => drop(axum::body::to_bytes(std::mem::take(&mut answer), 1 << 24).await),
        }
        let t = receipts(1).await.pop().unwrap();
        drop(answer);
        let w = t.stream_window.clone().unwrap();
        assert_eq!(w.outcome, want, "{case}");
        assert_eq!(t.cost_estimated, w.cost_estimated, "{case}");
        assert!(t.final_.total_cost_usd > worst * 0.5, "{case}");
        agrees(&state, &t, case);

        // Several replicas (ADR 0022): the receipt says which, and the controller this outcome is
        // counted by runs at its share of delta.
        assert_eq!(t.replica.as_ref().unwrap().of, 2, "{case}");
        {
            let e = state.eprocess.as_ref().unwrap().lock().unwrap();
            assert!((e.delta() - 0.025).abs() < 1e-12);
            assert_eq!(e.rounds(), u64::from(t.charged_as_shown()), "{case}");
        }

        restart(&mut state).await;
        drop(axum::body::to_bytes(ask(&state).await.unwrap().into_body(), 1 << 24).await);
        let t = receipts(2).await.pop().unwrap();
        assert_eq!(t.final_.budget_stop, Some(BudgetCap::PerDayUsd), "{case}");
        assert_eq!(calls.load(Ordering::SeqCst), 1, "{case}");
    }
}

/// A task that dies mid-call may have been billed: a prefetch and a probe sample alike.
#[tokio::test]
async fn a_task_that_panics_is_charged_its_worst_case() {
    #[derive(Debug)]
    struct Dies(&'static str, AtomicUsize);
    #[async_trait::async_trait]
    impl crate::provider::Provider for Dies {
        async fn complete(
            &self,
            req: &crate::provider::ModelRequest,
            _auth: &crate::provider::Auth,
        ) -> Result<crate::provider::ModelResponse, crate::provider::ProviderError> {
            // The call that is served does not die.
            let n = self.1.fetch_add(1, Ordering::SeqCst);
            assert!(req.model != self.0 || (self.0 == HAIKU && n == 0));
            Ok(crate::provider::ModelResponse {
                model: req.model.clone(),
                text: "fine".to_owned(),
                in_tokens: 0,
                cache_write_tokens: 0,
                cache_read_tokens: 0,
                out_tokens: 0,
                raw: Value::Null,
            })
        }
        fn id(&self) -> &str {
            "anthropic"
        }
    }
    let probe = "[escalation.probe]\nk = 2\nsample_rate = 1.0\n";
    let prefetch = "[escalation]\nspeculation = 1\n";
    let body = Messages.big(false);
    for (extra, dies, ladder, calls) in [
        (probe, HAIKU, vec![HAIKU], 2.0),
        (prefetch, SONNET, vec![SONNET], 1.0),
    ] {
        let extra = format!("{extra}[budget]\nper_day_usd = 100.0\n");
        let (mut state, _rx) = app_state("http://127.0.0.1:9", &ladder, &extra);
        let provider: Arc<dyn crate::provider::Provider> =
            Arc::new(Dies(dies, AtomicUsize::new(0)));
        state.providers = crate::provider::ProviderRegistry::from_map(
            [("anthropic".to_owned(), provider)].into(),
        );
        let request = axum::http::Request::post(MESSAGES)
            .header("x-api-key", "caller")
            .body(Body::from(body.clone()))
            .unwrap();
        let _ = app(state.clone()).unwrap().oneshot(request).await.unwrap();
        let floors = crate::vk::floors(
            &state.config.prices,
            ladder.iter().copied(),
            body.as_bytes(),
            0,
        );
        let worst = floors.unwrap()[ladder[0]];
        let want = worst * calls;
        for _ in 0..100 {
            if state.byok.spent() >= want * 0.999 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let spent = state.byok.spent();
        assert!(
            (spent - want).abs() < worst * 0.01,
            "{dies}: {spent} {want}"
        );
    }
}

/// A client that sends its headers and never its body gives its slot back, and until it does the
/// proxy does not call itself stuck: no vendor is involved.
#[tokio::test]
async fn a_client_that_never_sends_its_body_loses_its_slot() {
    let (url, calls) = prompt_vendor(Messages, false, Duration::ZERO).await;
    let (state, _rx) = app_state(&url, &[HAIKU], "");
    let state = with_grace(state, Duration::from_secs(1));
    let addr = serve(&state, 1).await;
    let headers = |method: &str, uri: &str, more: &str| {
        let head = format!("{method} {uri} HTTP/1.1\r\nhost: x\r\nconnection: close\r\n{more}\r\n");
        async move {
            let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
            s.write_all(head.as_bytes()).await.unwrap();
            s
        }
    };
    let slow = headers("POST", MESSAGES, "x-api-key: k\r\ncontent-length: 100\r\n").await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(61)).await;
    tokio::time::resume();
    let ready = headers("GET", "/readyz", "").await;
    assert_eq!(status(ready, Duration::from_secs(5)).await, 200);
    assert_eq!(status(slow, Duration::from_secs(5)).await, 408);
    let next = send(addr, MESSAGES, "x-api-key: k\r\n", &Messages.big(false)).await;
    assert_eq!(status(next, Duration::from_secs(5)).await, 200);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

/// Who can read the store must not be able to check a guess at a caller's key against it.
#[tokio::test]
async fn the_day_ledger_does_not_confirm_a_guessed_key() {
    let (url, _calls) = prompt_vendor(Messages, false, Duration::ZERO).await;
    let (state, _rx) = app_state(&url, &[HAIKU], "[budget]\nper_day_usd = 100.0\n");
    let mut state = with_grace(state, Duration::ZERO);
    assert_eq!(
        Messages.post(&state, false, &Messages.big(false)).await,
        200
    );
    restart(&mut state).await;
    let conn = crate::store::open_migrated(&state.config.db_path).unwrap();
    let today = crate::shadow::day_of(jiff::Timestamp::now());
    let rows = crate::store::day_spend(&conn, today).unwrap();
    let (_, key) = Messages.key();
    let plain = firstpass_core::hashchain::sha256_hex(key.as_bytes());
    assert_eq!(rows.len(), 1);
    assert!(rows[0].principal.starts_with("key:"), "{rows:?}");
    assert!(!rows[0].principal.contains(&plain));
    // What a build before this one stored that way is not kept.
    let old = crate::store::DaySpend {
        principal: plain,
        ..rows[0].clone()
    };
    let mut conn = conn;
    crate::store::save_day_spend(&mut conn, [&old].into_iter()).unwrap();
    drop(stored_days(&state));
    assert_eq!(crate::store::day_spend(&conn, today).unwrap(), rows);
}

/// With no cap at all, a request that asks for more output than any model has must not leave a
/// receipt that says it may have cost more money than exists. Relayed on each API, and enforced on a
/// model whose window nobody knows (one that is known refuses the request before any call).
#[tokio::test]
async fn an_absurd_output_cap_does_not_make_an_absurd_receipt() {
    const UNLISTED: &str = "anthropic/unlisted";
    let price =
        "[[price]]\nmodel = \"anthropic/unlisted\"\ninput_per_mtok = 1.0\noutput_per_mtok = 5.0\n";
    let observe = "x-firstpass-mode: observe\r\n";
    let calls = every_call()
        .filter(|(api, _)| *api != Embeddings)
        .map(|(api, stream)| (api, stream, observe, u64::MAX))
        // An enforced request is parsed, and one that asks for more than a u32 is refused there.
        .chain([false, true].map(|s| (Messages, s, "", u64::from(u32::MAX))));
    for (api, stream, mode, most) in calls {
        let case = format!("{api:?} stream={stream} {mode:?}");
        let arrived = Arc::new(Semaphore::new(0));
        let seen = arrived.clone();
        let (url, _calls) = vendor(move |_| {
            seen.add_permits(1);
            std::future::pending()
        })
        .await;
        let rung = if mode.is_empty() { UNLISTED } else { HAIKU };
        let (state, mut rx) = app_state(&url, &[rung], price);
        let state = with_grace(state, Duration::from_millis(300));
        let addr = serve(&state, 1).await;
        let (name, value) = api.key();
        let headers = format!("{mode}{name}: {value}\r\n");
        let body = api.body(stream, most, "hi");
        let client = send(addr, api.uri(stream), &headers, &body).await;
        permit(&arrived).await;
        drop(client);
        let t = receipt(&mut rx).await;
        let cost = t.final_.total_cost_usd;
        assert!(t.client_gone && t.cost_estimated, "{case}");
        assert!(cost > 0.0 && cost < 1e3, "{case}: receipt says ${cost}");
    }
}

/// Under a cap the receipt of a call nobody saw the end of is what the cap held, every answer the
/// request asked for: were it cut down, the day's budget would admit calls a vendor may bill for.
#[tokio::test]
async fn a_capped_call_is_receipted_at_what_was_held_however_much_it_asked_for() {
    let price = "[[price]]\nmodel = \"openai/big\"\ninput_per_mtok = 0.0\noutput_per_mtok = 10.0\n";
    // More answers than a receipt without a cap would count.
    let body = json!({"model": "big", "n": 200, "max_tokens": 128_000, "stream": true,
        "messages": [{"role": "user", "content": "hi"}]})
    .to_string();
    let worst = 200.0 * 128_000.0 * 10.0 / 1e6;
    let cap = worst * 2.2;
    let (url, calls) = vendor(move |_| async move {
        let (tx, rx) = mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(1);
        tx.send(Ok(Chat.first_event().into())).await.unwrap();
        std::mem::forget(tx);
        sse(Body::from_stream(Chunks(rx)))
    })
    .await;
    let budget = format!("{price}[budget]\nper_day_usd = {cap}\n");
    let (state, mut rx) = app_state(&url, &[HAIKU], &budget);
    let addr = serve(&state, 4).await;
    let headers = "x-firstpass-mode: observe\r\nauthorization: Bearer caller\r\n";
    for sent in 1..=4 {
        let mut client = send(addr, CHAT, headers, &body).await;
        let mut buf = [0; 4096];
        let _ = client.read(&mut buf).await.unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        drop(client);
        if sent <= 2 {
            let t = receipt(&mut rx).await;
            assert!((t.final_.total_cost_usd - worst).abs() < 1e-9, "{sent}");
        }
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2, "the cap is for two");
}

/// So does a relayed stream that had begun: with no cap, its receipt is bounded too.
#[tokio::test]
async fn an_absurd_output_cap_does_not_make_an_absurd_receipt_of_a_stream_that_began() {
    let (url, _calls) = vendor(move |_| async move {
        let (tx, rx) = mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(1);
        tx.send(Ok(Messages.first_event().into())).await.unwrap();
        std::mem::forget(tx);
        sse(Body::from_stream(Chunks(rx)))
    })
    .await;
    let (state, mut rx) = app_state(&url, &[HAIKU], "");
    let addr = serve(&state, 1).await;
    let headers = "x-firstpass-mode: observe\r\nx-api-key: caller\r\n";
    let mut asked = serde_json::from_str::<Value>(&Messages.body(true, u64::MAX, "hi")).unwrap();
    asked["n"] = json!(u64::MAX);
    let mut client = send(addr, MESSAGES, headers, &asked.to_string()).await;
    let mut got = String::new();
    while !got.contains("message_start") {
        let mut buf = [0; 4096];
        let n = client.read(&mut buf).await.unwrap();
        assert!(n > 0);
        got.push_str(&String::from_utf8_lossy(&buf[..n]));
    }
    drop(client);
    let t = receipt(&mut rx).await;
    let cost = t.final_.total_cost_usd;
    assert!(
        t.cost_estimated && cost > 0.0 && cost < 1e5,
        "receipt says ${cost}"
    );
}

/// And an enforced stream that goes through a window (ADR 0021), cut off by its client.
#[tokio::test]
async fn an_absurd_output_cap_does_not_make_an_absurd_receipt_of_a_window() {
    let (url, _calls) = vendor(move |_| async move {
        let (tx, rx) = mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(8);
        let words = "words words words words words words";
        for event in [
            json!({"type": "message_start", "message": {"id": "m", "type": "message",
                "role": "assistant", "model": "claude-haiku-4-5", "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1}}}),
            json!({"type": "content_block_start", "index": 0,
                "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0,
                "delta": {"type": "text_delta", "text": words}}),
        ] {
            tx.send(Ok(format!("data: {event}\n\n").into()))
                .await
                .unwrap();
        }
        std::mem::forget(tx);
        sse(Body::from_stream(Chunks(rx)))
    })
    .await;
    let (mut state, mut rx) = app_state(&url, &[HAIKU], "");
    let window = "stream = \"window\"\nstream_window_chars = 20\n";
    state.config = Arc::new(enforced(&url, &[HAIKU], "\"non-empty\"", window));
    let addr = serve(&state, 1).await;
    let mut asked = serde_json::from_str::<Value>(&Messages.body(true, 1000, "hi")).unwrap();
    asked["thinking"] = json!({"type": "enabled", "budget_tokens": u64::MAX});
    let mut client = send(addr, MESSAGES, "x-api-key: caller\r\n", &asked.to_string()).await;
    let mut buf = [0; 4096];
    assert!(client.read(&mut buf).await.unwrap() > 0);
    tokio::time::sleep(Duration::from_millis(300)).await;
    drop(client);
    let t = receipt(&mut rx).await;
    let cost = t.final_.total_cost_usd;
    assert!(
        t.cost_estimated && cost > 0.0 && cost < 1e5,
        "receipt says ${cost}"
    );
}

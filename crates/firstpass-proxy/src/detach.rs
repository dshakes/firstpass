//! What happens to a request whose client hangs up.
//!
//! One rule for every path. **Nothing new is started for a client that has left. A call whose
//! answer the client reads as it arrives ends with it. Any other call in flight gets
//! `FIRSTPASS_DISCONNECT_GRACE_SECS` (default 30) to finish, so that what it cost is known, and is
//! then dropped. Every model call that was sent leaves a receipt, and its caps are settled at what
//! that receipt says.**
//!
//! | When the client leaves | The call in flight | Charged |
//! |---|---|---|
//! | queued for a slot, or before the route has [`begin`]-ed | none; the request is cancelled | nothing, no receipt |
//! | un-gated, buffered | gets the grace | its usage; its worst case if dropped |
//! | un-gated, a stream | cancelled, or if its response headers have not come, when they do or the grace ends | the input the vendor reported plus the output cap; its worst case if it reported none |
//! | enforced, buffered (also a streaming client waiting for the gated answer) | gets the grace, its gates included; no further rung, retry, relay, probe or paired challenger | its usage; its worst case if dropped |
//! | enforced, `stream = "window"`, on the first rung | cancelled | its worst case |
//! | the same route on a later rung, or one that cannot stream | as enforced, buffered | as enforced, buffered |
//! | enforced, an `@batch` rung | the batch is cancelled at the vendor, then polled for the grace | nothing if none of it ran, its usage if it did; its worst case if that is not known in time |
//! | `/v1/embeddings` | gets the grace | its usage; the estimate if dropped |
//! | other relays (batches, stored responses) | get the grace until response headers, then are cancelled | nothing: no cap holds them |
//! | `/mcp` and every other route | cancelled | nothing: not a model call |
//!
//! A virtual key is charged at least its floor for a call whose usage was not read to its end.
//! Shadow and paired-challenger runs belong to no client and hold no slot: they run to their end.
//!
//! The server drops a request's future when its connection closes, so [`detach`] runs the request
//! on a task of its own, and [`within_grace`] bounds each call that task makes.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse as _, Response};
use tokio::sync::Notify;
use tokio::time::Instant;

use crate::note;

const BEGUN: u8 = 1;
const GONE: u8 = 2;

/// Whether a request has begun, and whether its client is still there.
#[derive(Debug, Default)]
pub(crate) struct Client {
    state: AtomicU8,
    grace: Duration,
    /// When a call in flight is given up on: `grace` after the client left.
    deadline: OnceLock<Instant>,
    left: Notify,
}

impl Client {
    /// The client hung up before its response was complete.
    pub(crate) fn is_gone(&self) -> bool {
        self.state.load(Ordering::Acquire) & GONE != 0
    }

    /// Note that the client hung up; whether its request had begun.
    pub(crate) fn leave(&self) -> bool {
        self.deadline.get_or_init(|| Instant::now() + self.grace);
        let begun = self.set(GONE, BEGUN);
        self.left.notify_waiters();
        begun
    }

    /// Resolves once the client has hung up, with when to give up on a call in flight.
    async fn gone(&self) -> Instant {
        loop {
            let left = self.left.notified();
            tokio::pin!(left);
            // Registered before the check, so a client leaving in between is not missed.
            left.as_mut().enable();
            if self.is_gone()
                && let Some(deadline) = self.deadline.get()
            {
                return *deadline;
            }
            left.await;
        }
    }

    /// Record `flag`; whether `other` was already set.
    fn set(&self, flag: u8, other: u8) -> bool {
        self.state.fetch_or(flag, Ordering::AcqRel) & other != 0
    }
}

/// `call`'s output, or `None` when its client left and it did not finish within the grace period.
/// It is then dropped, which closes its connection. Work that has no client just runs.
pub(crate) async fn within_grace<F: Future>(call: F) -> Option<F::Output> {
    struct Detached;
    impl Drop for Detached {
        fn drop(&mut self) {
            metrics::gauge!("firstpass_detached_calls").decrement(1.0);
        }
    }
    let Some(client) = note::client() else {
        return Some(call.await);
    };
    tokio::pin!(call);
    let deadline = tokio::select! {
        biased;
        out = &mut call => return Some(out),
        deadline = client.gone() => deadline,
    };
    metrics::gauge!("firstpass_detached_calls").increment(1.0);
    let _detached = Detached;
    tokio::time::timeout_at(deadline, call).await.ok()
}

/// Resolves when this request's client has hung up; never for work that has no client.
pub(crate) async fn client_left() {
    match note::client() {
        Some(client) => {
            client.gone().await;
        }
        None => std::future::pending().await,
    }
}

/// Middleware, outside the concurrency limit so the task holds its slot until it ends. The state is
/// the grace period.
pub(crate) async fn detach(
    State(grace): State<Duration>,
    mut request: Request,
    next: Next,
) -> Response {
    struct Connection {
        client: Arc<Client>,
        task: tokio::task::JoinHandle<Response>,
    }
    impl Drop for Connection {
        fn drop(&mut self) {
            if !self.task.is_finished() && !self.client.leave() {
                self.task.abort();
            }
        }
    }
    let client = Arc::new(Client {
        grace,
        ..Client::default()
    });
    request.extensions_mut().insert(client.clone());
    let task = tokio::spawn(next.run(request));
    let mut connection = Connection { client, task };
    match (&mut connection.task).await {
        Ok(response) => response,
        Err(e) if e.is_panic() => std::panic::resume_unwind(e.into_panic()),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

/// Middleware on the routes that call a vendor: from here on the request is not cancelled.
pub(crate) async fn begin(request: Request, next: Next) -> Response {
    if let Some(client) = request.extensions().get::<Arc<Client>>()
        && client.set(BEGUN, GONE)
    {
        // Nobody will read this.
        return StatusCode::REQUEST_TIMEOUT.into_response();
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use tower::ServiceExt as _;

    use super::*;

    /// `/mcp`, `/v1/receipts` and anything still queued end with their client; a route past
    /// [`begin`] does not.
    #[tokio::test]
    async fn a_request_that_has_not_begun_is_cancelled_with_its_client() {
        for begun in [false, true] {
            let (tx, mut running) = tokio::sync::mpsc::channel::<()>(1);
            let handler = move || {
                let running = tx.clone();
                async move {
                    std::future::pending::<()>().await;
                    drop(running);
                }
            };
            let mut app = axum::Router::new().route("/", axum::routing::get(handler));
            if begun {
                app = app.layer(axum::middleware::from_fn(begin));
            }
            let app = app.layer(axum::middleware::from_fn_with_state(Duration::ZERO, detach));
            let short = Duration::from_millis(200);
            let request = Request::new(axum::body::Body::empty());
            let answer = tokio::time::timeout(short, app.oneshot(request)).await;
            assert!(answer.is_err());
            // Closed once nothing holds the handler's sender.
            let ended = tokio::time::timeout(short, running.recv()).await.is_ok();
            assert_eq!(ended, !begun);
        }
    }
}

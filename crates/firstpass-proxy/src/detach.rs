//! A model request runs to its end even when its client hangs up.
//!
//! The server drops a request's future when the connection closes. The vendor bills the call all
//! the same, so dropping it would lose the receipt and leave the `[budget]` caps to guess. Here the
//! request runs on its own task: a client that leaves before [`begin`] cancels it as before, one
//! that leaves later does not.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use axum::extract::Request;
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse as _, Response};

const BEGUN: u8 = 1;
const GONE: u8 = 2;

/// Whether a request has begun, and whether its client is still there.
#[derive(Debug, Default)]
pub(crate) struct Client(AtomicU8);

impl Client {
    /// The client hung up before its response was ready.
    pub(crate) fn is_gone(&self) -> bool {
        self.0.load(Ordering::Acquire) & GONE != 0
    }

    /// Record `flag`; whether `other` was already set.
    fn set(&self, flag: u8, other: u8) -> bool {
        self.0.fetch_or(flag, Ordering::AcqRel) & other != 0
    }
}

/// Middleware, outside the concurrency limit so the task holds its slot until it ends.
pub(crate) async fn detach(mut request: Request, next: Next) -> Response {
    struct Connection {
        client: Arc<Client>,
        task: tokio::task::JoinHandle<Response>,
    }
    impl Drop for Connection {
        fn drop(&mut self) {
            if !self.task.is_finished() && !self.client.set(GONE, BEGUN) {
                self.task.abort();
            }
        }
    }
    let client = Arc::new(Client::default());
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

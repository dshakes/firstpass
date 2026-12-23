//! The global limit on requests in flight, and whether it is stuck.
//!
//! `/readyz` needs the second: a limit whose every slot is held serves nobody, while the liveness
//! and store checks stay green.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{FromRequest as _, Request, State};
use axum::middleware::Next;
use axum::response::{IntoResponse as _, Response};
use tokio::time::Instant;
use tower::limit::GlobalConcurrencyLimitLayer;

use crate::error::ProxyError;

/// Every slot held by a request that has arrived, and none given back, for this long: not ready.
const STUCK_AFTER: Duration = Duration::from_secs(60);

/// One process's request slots, shared by the routers a config reload builds.
#[derive(Debug)]
pub(crate) struct Slots {
    /// Requests queue here.
    pub(crate) limit: GlobalConcurrencyLimitLayer,
    max: usize,
    stuck_after: Duration,
    used: Mutex<Used>,
}

#[derive(Debug, Default)]
struct Used {
    /// Requests holding a slot.
    n: usize,
    /// Those of them whose body has arrived. Only these say anything about the proxy: how long the
    /// others take is up to their clients.
    arrived: usize,
    /// Since when they have held every slot without one of them being over.
    full: Option<Instant>,
}

impl Slots {
    /// `max` slots. A call whose client has left ends within `grace`, so only after that is a slot
    /// that is still held a sign of trouble.
    pub(crate) fn new(max: usize, grace: Duration) -> Arc<Self> {
        Arc::new(Self {
            limit: GlobalConcurrencyLimitLayer::new(max),
            max,
            stuck_after: STUCK_AFTER.max(grace + STUCK_AFTER / 2),
            used: Mutex::default(),
        })
    }

    /// Export the limit. Only once the metrics recorder is installed.
    pub(crate) fn publish(&self) {
        metrics::gauge!("firstpass_request_slots").set(self.max as f64);
    }

    fn used(&self) -> MutexGuard<'_, Used> {
        self.used.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether requests have been queueing behind a limit that gives nothing back.
    pub(crate) fn stuck(&self) -> bool {
        let full = self.used().full;
        full.is_some_and(|t| t.elapsed() >= self.stuck_after)
    }
}

/// Middleware just inside [`Slots::limit`]: count the slot this request holds.
pub(crate) async fn occupy(
    State(slots): State<Arc<Slots>>,
    request: Request,
    next: Next,
) -> Response {
    struct Slot(Arc<Slots>);
    impl Drop for Slot {
        fn drop(&mut self) {
            let mut used = self.0.used();
            used.n -= 1;
            metrics::gauge!("firstpass_request_slots_in_use").set(used.n as f64);
        }
    }
    {
        let mut used = slots.used();
        used.n += 1;
        metrics::gauge!("firstpass_request_slots_in_use").set(used.n as f64);
    }
    let _slot = Slot(slots);
    next.run(request).await
}

/// Middleware just outside the handlers, so after the auth check: read the whole body, within `limit`
/// (408 after that), and count the request as arrived.
pub(crate) async fn arrive(
    State((slots, limit)): State<(Arc<Slots>, Duration)>,
    request: Request,
    next: Next,
) -> Response {
    struct Arrived(Arc<Slots>);
    impl Drop for Arrived {
        fn drop(&mut self) {
            let mut used = self.0.used();
            used.arrived -= 1;
            used.full = None;
        }
    }
    let (parts, body) = request.into_parts();
    let mut read = Request::new(body);
    // `DefaultBodyLimit` is in here.
    read.extensions_mut().clone_from(&parts.extensions);
    let body = match tokio::time::timeout(limit, Bytes::from_request(read, &())).await {
        Ok(Ok(body)) => Body::from(body),
        Ok(Err(rejected)) => return rejected.into_response(),
        Err(_) => return ProxyError::BodyTimeout.into_response(),
    };
    {
        let mut used = slots.used();
        used.arrived += 1;
        if used.arrived >= slots.max {
            used.full = Some(Instant::now());
        }
    }
    let _arrived = Arrived(slots);
    next.run(Request::from_parts(parts, body)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO_GRACE: Duration = Duration::ZERO;

    fn slot(slots: &Arc<Slots>) -> tokio::task::JoinHandle<Response> {
        request(slots, Body::empty())
    }

    fn request(slots: &Arc<Slots>, body: Body) -> tokio::task::JoinHandle<Response> {
        use tower::ServiceExt as _;
        let hang = axum::routing::get(std::future::pending::<()>);
        let count = axum::middleware::from_fn_with_state(slots.clone(), occupy);
        let limit = (slots.clone(), STUCK_AFTER * 10);
        let app = axum::Router::new()
            .route("/", hang)
            .layer(axum::middleware::from_fn_with_state(limit, arrive))
            .layer(count);
        let request = Request::new(body);
        tokio::spawn(async move { app.oneshot(request).await.unwrap_or_default() })
    }

    #[tokio::test(start_paused = true)]
    async fn only_a_limit_that_gives_nothing_back_is_stuck() {
        let tick = Duration::from_millis(1);
        let slots = Slots::new(2, NO_GRACE);
        let first = slot(&slots);
        tokio::time::sleep(STUCK_AFTER * 2).await;
        assert!(!slots.stuck(), "one is free");
        let _second = slot(&slots);
        tokio::time::sleep(STUCK_AFTER - Duration::from_secs(1)).await;
        assert!(!slots.stuck(), "busy, not yet stuck");
        // Full again at once, but a request was finished: the queue moves.
        first.abort();
        tokio::time::sleep(tick).await;
        let third = slot(&slots);
        tokio::time::sleep(STUCK_AFTER / 2).await;
        assert!(!slots.stuck());
        tokio::time::sleep(STUCK_AFTER).await;
        assert!(slots.stuck());
        third.abort();
        tokio::time::sleep(tick).await;
        assert!(!slots.stuck());
    }

    /// How long a body takes is up to the client, so it says nothing about the proxy.
    #[tokio::test(start_paused = true)]
    async fn a_request_that_has_not_arrived_does_not_make_the_limit_stuck() {
        struct Never;
        impl futures_core::Stream for Never {
            type Item = Result<Bytes, std::io::Error>;
            fn poll_next(
                self: std::pin::Pin<&mut Self>,
                _: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Self::Item>> {
                std::task::Poll::Pending
            }
        }
        let slots = Slots::new(1, NO_GRACE);
        let slow = request(&slots, Body::from_stream(Never));
        tokio::time::sleep(STUCK_AFTER * 5).await;
        assert_eq!(slots.used().n, 1);
        assert!(!slots.stuck());
        let answer = slow.await.unwrap();
        assert_eq!(answer.status(), axum::http::StatusCode::REQUEST_TIMEOUT);
        assert_eq!(slots.used().n, 0);
    }

    /// Calls whose clients have left are over before the limit counts as stuck.
    #[tokio::test(start_paused = true)]
    async fn a_long_grace_period_is_not_a_stuck_limit() {
        let grace = Duration::from_secs(600);
        let slots = Slots::new(1, grace);
        let _hung = slot(&slots);
        tokio::time::sleep(grace + Duration::from_secs(1)).await;
        assert!(!slots.stuck());
        tokio::time::sleep(STUCK_AFTER).await;
        assert!(slots.stuck());
    }
}

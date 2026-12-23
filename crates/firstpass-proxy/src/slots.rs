//! The global limit on requests in flight, and whether it is stuck.
//!
//! `/readyz` needs the second: a limit whose every slot is held serves nobody, while the liveness
//! and store checks stay green.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::Response;
use tokio::time::Instant;
use tower::limit::GlobalConcurrencyLimitLayer;

/// Every slot taken, and none given back, for this long: not ready. Longer than the default
/// `FIRSTPASS_DISCONNECT_GRACE_SECS`, so calls whose clients have left are over first.
const STUCK_AFTER: Duration = Duration::from_secs(60);

/// One process's request slots, shared by the routers a config reload builds.
#[derive(Debug)]
pub(crate) struct Slots {
    /// Requests queue here.
    pub(crate) limit: GlobalConcurrencyLimitLayer,
    max: usize,
    used: Mutex<Used>,
}

#[derive(Debug, Default)]
struct Used {
    n: usize,
    /// Since when every slot has been taken without one being given back.
    full: Option<Instant>,
}

impl Slots {
    pub(crate) fn new(max: usize) -> Arc<Self> {
        Arc::new(Self {
            limit: GlobalConcurrencyLimitLayer::new(max),
            max,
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
        self.used().full.is_some_and(|t| t.elapsed() >= STUCK_AFTER)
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
            used.full = None;
            metrics::gauge!("firstpass_request_slots_in_use").set(used.n as f64);
        }
    }
    {
        let mut used = slots.used();
        used.n += 1;
        if used.n >= slots.max {
            used.full = Some(Instant::now());
        }
        metrics::gauge!("firstpass_request_slots_in_use").set(used.n as f64);
    }
    let _slot = Slot(slots);
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(slots: &Arc<Slots>) -> tokio::task::JoinHandle<Response> {
        use tower::ServiceExt as _;
        let hang = axum::routing::get(std::future::pending::<()>);
        let count = axum::middleware::from_fn_with_state(slots.clone(), occupy);
        let app = axum::Router::new().route("/", hang).layer(count);
        let request = Request::new(axum::body::Body::empty());
        tokio::spawn(async move { app.oneshot(request).await.unwrap_or_default() })
    }

    #[tokio::test(start_paused = true)]
    async fn only_a_limit_that_gives_nothing_back_is_stuck() {
        let tick = Duration::from_millis(1);
        let slots = Slots::new(2);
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
}

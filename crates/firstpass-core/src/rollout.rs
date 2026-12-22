//! Percentage rollout: deciding which slice of matched traffic actually enforces (ADR 0009 D1).
//!
//! The whole mechanism is one pure function, and the reason it is a *function of a stable key*
//! rather than a random draw is the point of the module. Drawing per request would:
//!
//!   * flip a multi-turn conversation between enforced and observed mid-thread, so a user sees
//!     the model change for no reason they can perceive; and, worse,
//!   * make the served population unstable. The distribution-free bound Firstpass publishes is
//!     computed over *the population that was served* — if membership is re-drawn every request,
//!     that population is not a stable sample of anything and the bound describes a cohort that
//!     never existed.
//!
//! So assignment is `hash(salt || key_kind || key_value)`: deterministic for a fixed salt,
//! identical across restarts and across replicas sharing config, needing no coordination, and
//! leaking nothing — the same salted-hash discipline [`crate::features::repo_fingerprint`] uses.

use serde::Deserialize;

/// Buckets per rollout space. 10 000 gives two decimal places of percent, which is finer than
/// any operator needs and keeps the modulo bias negligible against a 32-bit draw.
pub const BUCKETS: u32 = 10_000;

/// Which stable identity a rollout holds constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RolloutKey {
    /// The `x-firstpass-session` header — a whole agent run moves together.
    ///
    /// The default, because a conversation is the unit a user experiences, so it is the unit
    /// that should be held constant. Falls back to [`RolloutKey::Request`] when absent.
    #[default]
    Session,
    /// The request's own identity. For stateless single-shot traffic with no session.
    Request,
    /// The tenant — for hosted deployments ramping tenant by tenant.
    Tenant,
}

impl RolloutKey {
    /// Domain-separator tag mixed into the hash, so the same value under two different key kinds
    /// lands in unrelated buckets (a tenant id that happens to equal a session id must not
    /// inherit its assignment).
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Session => "session",
            Self::Request => "request",
            Self::Tenant => "tenant",
        }
    }
}

/// Rollout settings for a route. Absent means "all matched traffic", i.e. today's behaviour.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rollout {
    /// Percent of matched traffic that actually enforces, in `[0, 100]`. The remainder takes the
    /// ordinary observe path. Rollout only ever *subtracts* from what `mode` already allows.
    pub percent: f64,
    /// Which identity is held constant.
    #[serde(default)]
    pub key: RolloutKey,
}

impl Rollout {
    /// Whether this rollout is configured coherently.
    ///
    /// # Errors
    /// If `percent` is not finite or falls outside `[0, 100]`.
    pub fn validate(&self) -> Result<(), String> {
        if !self.percent.is_finite() || !(0.0..=100.0).contains(&self.percent) {
            return Err(format!(
                "route.rollout.percent must be finite and within [0, 100], got {}",
                self.percent
            ));
        }
        Ok(())
    }
}

/// Shadow scoring settings for a route (ADR 0009 D2).
///
/// Observe mode records what traffic looked like; it never runs the ladder, so it cannot answer
/// the one question it exists for — *what would Firstpass have served, and what would it have
/// cost?* Shadow answers that by scoring a sample of observed requests off the hot path.
///
/// It makes real model calls, so there is deliberately no default-on sample rate and a hard daily
/// ceiling is required. A measurement that quietly runs up a bill is worse than no measurement.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shadow {
    /// Fraction of observed requests scored counterfactually, in `[0, 1]`.
    pub sample_rate: f64,
    /// Hard ceiling on shadow spend per UTC day, in USD. Shadow stops when exhausted, and the
    /// fact that it stopped is recorded — silently degrading a measurement is its own bug.
    pub max_usd_per_day: f64,
}

impl Shadow {
    /// Whether this shadow config is coherent.
    ///
    /// # Errors
    /// If `sample_rate` is outside `[0, 1]` or `max_usd_per_day` is negative or non-finite.
    pub fn validate(&self) -> Result<(), String> {
        if !self.sample_rate.is_finite() || !(0.0..=1.0).contains(&self.sample_rate) {
            return Err(format!(
                "route.shadow.sample_rate must be finite and within [0, 1], got {}",
                self.sample_rate
            ));
        }
        if !self.max_usd_per_day.is_finite() || self.max_usd_per_day < 0.0 {
            return Err(format!(
                "route.shadow.max_usd_per_day must be finite and >= 0, got {}",
                self.max_usd_per_day
            ));
        }
        Ok(())
    }

    /// Whether this request is in the shadow sample.
    ///
    /// Uses the same salted bucketing as rollout, under its own domain tag, so shadow sampling is
    /// deterministic and — critically — *independent* of the rollout arm. If the two shared a
    /// hash, the shadow sample would be a biased subset of one arm and the projection it produces
    /// would not describe the traffic an operator is about to enforce on.
    #[must_use]
    pub fn sampled(&self, salt: &str, key_value: &str) -> bool {
        if self.sample_rate <= 0.0 {
            return false;
        }
        if self.sample_rate >= 1.0 {
            return true;
        }
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(salt.as_bytes());
        h.update([0u8]);
        h.update(b"shadow"); // distinct tag: shadow sampling must not correlate with the arm
        h.update([0u8]);
        h.update(key_value.as_bytes());
        let d = h.finalize();
        let bucket = u32::from_be_bytes([d[0], d[1], d[2], d[3]]) % BUCKETS;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "sample_rate is validated finite in [0,1]"
        )]
        let cutoff = (self.sample_rate * f64::from(BUCKETS)) as u32;
        bucket < cutoff
    }
}

/// Randomized session-level audit slice (ADR 0019 §D). Off unless `[escalation.audit]` is present.
///
/// A share of *sessions*, chosen by salted hash of the session id, is marked on its receipts. They
/// are served exactly like every other session; the mark says which sessions form a random sample,
/// so outcomes posted for them estimate the gate's false-accept rate on all gated traffic.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditConfig {
    /// Probability that a session is audited, in `[0, 1]`, to a resolution of `0.0001`.
    pub rate: f64,
}

impl AuditConfig {
    /// Buckets out of [`BUCKETS`] that are audited. Rounded, not truncated: `0.0003` as a float is
    /// just under 3 buckets.
    fn cutoff(self) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "rate is validated finite in [0,1]"
        )]
        let cutoff = (self.rate * f64::from(BUCKETS)).round() as u32;
        cutoff
    }

    /// Whether this config is coherent.
    ///
    /// # Errors
    /// If `rate` is outside `[0, 1]`, or positive but too small to select any bucket.
    pub fn validate(&self) -> Result<(), String> {
        if !self.rate.is_finite() || !(0.0..=1.0).contains(&self.rate) {
            return Err(format!(
                "escalation.audit.rate must be finite and within [0, 1], got {}",
                self.rate
            ));
        }
        if self.rate > 0.0 && self.cutoff() == 0 {
            return Err(format!(
                "escalation.audit.rate {} is below the resolution of 0.0001, so no session would \
                 ever be audited",
                self.rate
            ));
        }
        Ok(())
    }

    /// The audit mark for a session, or `None` when it is not audited. A pure function of the salt
    /// and the session id. The propensity is the probability actually applied (whole buckets), not
    /// the configured number.
    #[must_use]
    pub fn assign(&self, salt: &str, session_id: &str) -> Option<crate::trace::AuditRecord> {
        // Distinct tag: independent of rollout, shadow and challenger assignment.
        let bucket = tagged_bucket(salt, "audit", session_id);
        let cutoff = self.cutoff();
        (bucket < cutoff).then(|| crate::trace::AuditRecord {
            propensity: f64::from(cutoff) / f64::from(BUCKETS),
            bucket,
        })
    }
}

/// Whether a challenger runs as a live arm or as a paired shadow (ADR 0014).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChallengerMode {
    /// (Default) A randomized fraction of *sessions* is served by the challenger ladder through
    /// the normal enforce path. Task outcomes arrive through the feedback API. Only valid on
    /// routes where the task outcome is a meaningful signal; not suitable for agent sessions
    /// when no per-session outcome gate is available.
    #[default]
    Live,
    /// The challenger ladder runs on the **same request** in a detached task after the incumbent
    /// response has been returned, comparing gate verdicts rather than task outcomes. No session
    /// is ever served by the challenger, so this is safe for single-turn routes. Requires at
    /// least one gate other than `non-empty` (a pass-everything gate makes gate-pass
    /// non-inferiority meaningless — finding 1 of ADR 0014) and a daily spend ceiling
    /// (`max_usd_per_day`). Certifies **gate-pass** non-inferiority, not outcome.
    Paired,
}

/// A challenger ladder under evaluation on live traffic (ADR 0014).
///
/// A randomized `percent` of *sessions* is served by `ladder` instead of the route's own ladder,
/// through the ordinary enforce path (gates still run). Task outcomes arrive through the feedback
/// API and a sequential non-inferiority test ([`crate::select::Experiment`]) decides whether the
/// challenger is certified, halted, or still undecided. Certification never promotes anything by
/// itself: adopting the ladder is a human edit of the config.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Challenger {
    /// The ladder under evaluation, cheapest first, as `provider/model` strings. Same shape as
    /// `Route.ladder`; every rung must resolve to a price and a provider.
    pub ladder: Vec<String>,
    /// **Live mode**: percent of *sessions* served by the challenger, in `(0, 100)` exclusive.
    /// The rest are the incumbent arm; at 100 there would be no control and the test could never
    /// form a pair. **Paired mode**: unused — set to `0` or omit (defaults to `0`).
    #[serde(default)]
    pub percent: f64,
    /// Non-inferiority margin: how much worse the challenger may be and still be certified.
    /// See [`crate::select::DEFAULT_MARGIN`].
    #[serde(default = "default_challenger_margin")]
    pub margin: f64,
    /// Error rate of each conclusion (certify / halt). See [`crate::select::DEFAULT_ALPHA`].
    #[serde(default = "default_challenger_alpha")]
    pub alpha: f64,
    /// How this challenger collects evidence. `"live"` (default) assigns sessions to an arm by
    /// salted hash. `"paired"` runs the challenger off-path on every (sampled) incumbent request.
    #[serde(default)]
    pub mode: ChallengerMode,
    /// **Paired mode only**: fraction of enforce requests sampled for pairing, in `[0, 1]`.
    /// `1.0` (default) pairs every enforce request. Values below `1.0` reduce challenger spend
    /// at the cost of slower convergence. Ignored in `"live"` mode.
    #[serde(default = "default_sample_rate")]
    pub sample_rate: f64,
    /// **Paired mode only**: hard ceiling on challenger spend per UTC day, in USD. Required when
    /// `mode = "paired"` (the challenger makes real model calls off the hot path; a silent spend
    /// would be worse than a visible one). Ignored in `"live"` mode.
    #[serde(default)]
    pub max_usd_per_day: Option<f64>,
    /// Optional Redis URL for sharing experiment state across replicas.
    ///
    /// When set, all replicas append outcomes / pairs to a shared Redis list and rebuild their
    /// local `Experiment` incrementally from it, so the halt/certify decision is global rather
    /// than per-process. Requires the `redis-cache` build feature in `firstpass-proxy`; a URL
    /// without that feature is rejected at startup rather than silently ignored.
    #[serde(default)]
    pub redis_url: Option<String>,
}

fn default_challenger_margin() -> f64 {
    crate::select::DEFAULT_MARGIN
}

fn default_challenger_alpha() -> f64 {
    crate::select::DEFAULT_ALPHA
}

fn default_sample_rate() -> f64 {
    1.0
}

impl Challenger {
    /// Whether this challenger is in paired mode.
    #[must_use]
    pub fn is_paired(&self) -> bool {
        self.mode == ChallengerMode::Paired
    }

    /// Whether this challenger config is coherent on its own. Cross-checks against the route and
    /// the price table happen in `Config::parse`.
    ///
    /// # Errors
    /// - Live mode: if `percent` is not in `(0, 100)`.
    /// - Paired mode: if `sample_rate` is not in `[0, 1]`, or `max_usd_per_day` is absent / invalid.
    /// - Either mode: if the ladder is empty, or `margin`/`alpha` are refused by
    ///   [`crate::select::Experiment::new`].
    pub fn validate(&self) -> Result<(), String> {
        if self.ladder.is_empty() {
            return Err("route.challenger.ladder must not be empty".to_owned());
        }
        match self.mode {
            ChallengerMode::Live => {
                if !self.percent.is_finite() || self.percent <= 0.0 || self.percent >= 100.0 {
                    return Err(format!(
                        "route.challenger.percent must be finite and within (0, 100) exclusive — \
                         at 100 there is no incumbent control and the test can never pair — got {}",
                        self.percent
                    ));
                }
            }
            ChallengerMode::Paired => {
                if !self.sample_rate.is_finite() || !(0.0..=1.0).contains(&self.sample_rate) {
                    return Err(format!(
                        "route.challenger.sample_rate must be finite and within [0, 1], got {}",
                        self.sample_rate
                    ));
                }
                let max = self.max_usd_per_day.ok_or_else(|| {
                    "route.challenger.max_usd_per_day is required in paired mode — the challenger \
                     makes real model calls off the hot path; a ceiling prevents silent spend"
                        .to_owned()
                })?;
                if !max.is_finite() || max < 0.0 {
                    return Err(format!(
                        "route.challenger.max_usd_per_day must be finite and >= 0, got {max}"
                    ));
                }
            }
        }
        crate::select::Experiment::new(self.margin, self.alpha)
            .map(|_| ())
            .map_err(|e| format!("route.challenger: {e}"))
    }

    /// Whether a given request falls in the paired sample (paired mode only).
    ///
    /// Uses the same salted-bucketing discipline as shadow sampling, under a `"paired"` domain tag
    /// so the sample is independent of rollout and shadow membership. `request_id` should be the
    /// trace id of the served request (a stable, per-request identity that does not repeat).
    #[must_use]
    pub fn paired_sampled(&self, salt: &str, request_id: &str) -> bool {
        if self.sample_rate <= 0.0 {
            return false;
        }
        if self.sample_rate >= 1.0 {
            return true;
        }
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(salt.as_bytes());
        h.update([0u8]);
        h.update(b"paired"); // distinct tag: independent of rollout and shadow sampling
        h.update([0u8]);
        h.update(request_id.as_bytes());
        let d = h.finalize();
        let bucket = u32::from_be_bytes([d[0], d[1], d[2], d[3]]) % BUCKETS;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "sample_rate is validated finite in [0,1]"
        )]
        let cutoff = (self.sample_rate * f64::from(BUCKETS)) as u32;
        bucket < cutoff
    }

    /// Identity of this experiment's configuration: the first 16 hex of SHA-256 over the canonical
    /// JSON `[incumbent_ladder, challenger_ladder, margin, alpha]`. Stamped on every receipt so
    /// that evidence gathered under a different configuration is never pooled with the current
    /// one — editing either ladder, the margin or alpha starts a fresh experiment.
    #[must_use]
    pub fn fingerprint(&self, incumbent_ladder: &[String]) -> String {
        use sha2::{Digest, Sha256};
        let canonical = serde_json::json!([incumbent_ladder, self.ladder, self.margin, self.alpha]);
        let digest = Sha256::digest(canonical.to_string().as_bytes());
        hex::encode(&digest[..8])
    }

    /// Fingerprint of `family[ix]` among the challengers registered together on one route.
    ///
    /// Alone it is [`Self::fingerprint`], unchanged. In a family of several it also covers every
    /// member's ladder and margin: the Holm thresholds depend on how many are tested, so adding or
    /// dropping one after looking at the data must start over rather than loosen the bar for the
    /// rest. Order in the config does not matter. `None` if `ix` is out of range.
    #[must_use]
    pub fn family_fingerprint(
        family: &[Self],
        ix: usize,
        incumbent_ladder: &[String],
    ) -> Option<String> {
        use sha2::{Digest, Sha256};
        let own = family.get(ix)?.fingerprint(incumbent_ladder);
        if family.len() == 1 {
            return Some(own);
        }
        let mut members: Vec<String> = family
            .iter()
            .map(|c| c.fingerprint(incumbent_ladder))
            .collect();
        members.sort_unstable();
        let digest = Sha256::digest(serde_json::json!([own, members]).to_string().as_bytes());
        Some(hex::encode(&digest[..8]))
    }

    /// The bucket `session_key` falls in, within `0..`[`BUCKETS`], under the `challenger` domain
    /// tag.
    #[must_use]
    pub fn bucket(salt: &str, session_key: &str) -> u32 {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(salt.as_bytes());
        h.update([0u8]);
        // Distinct tag: arm assignment must be independent of rollout and shadow sampling, or
        // the challenger arm would be a biased subset of whatever those select.
        h.update(b"challenger");
        h.update([0u8]);
        h.update(session_key.as_bytes());
        let d = h.finalize();
        u32::from_be_bytes([d[0], d[1], d[2], d[3]]) % BUCKETS
    }

    /// The arm for a bucket under this config's `percent`.
    #[must_use]
    pub fn arm_of(&self, bucket: u32) -> crate::select::Arm {
        if in_rollout(bucket, self.percent) {
            crate::select::Arm::Challenger
        } else {
            crate::select::Arm::Incumbent
        }
    }

    /// Which arm a session is in. Deterministic for a fixed `salt`, so a whole session stays in
    /// one arm — outcomes are one per session and pairing assumes the arm never changes mid-run.
    #[must_use]
    pub fn arm(&self, salt: &str, session_key: &str) -> crate::select::Arm {
        self.arm_of(Self::bucket(salt, session_key))
    }
}

/// The bucket `key_value` falls in, within `0..`[`BUCKETS`].
///
/// Deterministic for a fixed `salt`. The salt is the per-deployment secret already used for
/// feature fingerprints, so bucket assignment cannot be reconstructed — or gamed — by a caller
/// who can choose their own session id.
#[must_use]
pub fn bucket_of(salt: &str, key: RolloutKey, key_value: &str) -> u32 {
    tagged_bucket(salt, key.tag(), key_value)
}

fn tagged_bucket(salt: &str, tag: &str, key_value: &str) -> u32 {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(salt.as_bytes());
    h.update([0u8]); // separator: salt||tag must not collide with a different split
    h.update(tag.as_bytes());
    h.update([0u8]);
    h.update(key_value.as_bytes());
    let d = h.finalize();
    u32::from_be_bytes([d[0], d[1], d[2], d[3]]) % BUCKETS
}

/// Whether a bucket is inside a `percent` rollout.
///
/// Strictly `<` so that `percent = 0` enforces nothing and `percent = 100` enforces everything —
/// both endpoints exact, which matters because "ramp to 0" is how an operator backs out.
#[must_use]
pub fn in_rollout(bucket: u32, percent: f64) -> bool {
    if percent <= 0.0 {
        return false;
    }
    if percent >= 100.0 {
        return true;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "percent is validated finite in [0,100]; the product is within u32"
    )]
    let cutoff = (percent / 100.0 * f64::from(BUCKETS)) as u32;
    bucket < cutoff
}

/// A stable identity for one request, for use as bucketing input when there is no session to key
/// on. Hashes the request bytes, so the same request always lands in the same arm.
///
/// The digest is truncated and the input is never retained — this exists so rollout can bucket
/// stateless traffic without Firstpass holding on to prompt content.
#[must_use]
pub fn request_identity(body: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(body);
    hex::encode(&h.finalize()[..8])
}

/// The decision recorded on the trace, so an auditor can re-derive which arm a request was in.
///
/// Without this a mixed-population receipt log cannot be split back into the enforced and
/// observed arms, and every savings or failure figure computed over it silently blends two
/// different regimes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RolloutDecision {
    /// Configured percent at decision time.
    pub percent: f64,
    /// Which identity was held constant.
    pub key: RolloutKey,
    /// The bucket this request landed in.
    pub bucket: u32,
    /// Whether it enforced.
    pub enforced: bool,
}

/// Decide the arm for one request.
#[must_use]
pub fn decide(salt: &str, rollout: &Rollout, key_value: &str) -> RolloutDecision {
    let bucket = bucket_of(salt, rollout.key, key_value);
    RolloutDecision {
        percent: rollout.percent,
        key: rollout.key,
        bucket,
        enforced: in_rollout(bucket, rollout.percent),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The property the whole design rests on: the same key always lands in the same arm, so a
    /// conversation cannot flip mid-thread and the served population stays a stable sample.
    #[test]
    fn assignment_is_stable_for_a_key() {
        let r = Rollout {
            percent: 5.0,
            key: RolloutKey::Session,
        };
        let first = decide("salt-a", &r, "session-123");
        for _ in 0..1000 {
            assert_eq!(decide("salt-a", &r, "session-123"), first);
        }
    }

    /// Different salts must reshuffle, or two deployments would enforce on exactly the same
    /// sessions and a caller who learned one deployment's arm would know the other's.
    #[test]
    fn salt_reshuffles_assignment() {
        let differing = (0..200)
            .filter(|i| {
                let k = format!("session-{i}");
                bucket_of("salt-a", RolloutKey::Session, &k)
                    != bucket_of("salt-b", RolloutKey::Session, &k)
            })
            .count();
        assert!(
            differing > 190,
            "salt barely changed assignment: {differing}/200"
        );
    }

    /// The same value under two key kinds must not inherit one assignment.
    #[test]
    fn key_kind_is_domain_separated() {
        let v = "same-identifier";
        let s = bucket_of("salt", RolloutKey::Session, v);
        let t = bucket_of("salt", RolloutKey::Tenant, v);
        let q = bucket_of("salt", RolloutKey::Request, v);
        assert!(s != t || t != q, "key kinds collapsed to one bucket");
    }

    /// A skewed hash would silently ramp to the wrong percentage — the operator would ask for 10%
    /// and get 3%, and only notice through a savings number that never moved.
    #[test]
    fn buckets_are_roughly_uniform() {
        for pct in [1.0, 5.0, 10.0, 50.0] {
            let r = Rollout {
                percent: pct,
                key: RolloutKey::Session,
            };
            let n = 20_000;
            let hits = (0..n)
                .filter(|i| decide("salt", &r, &format!("s{i}")).enforced)
                .count();
            let observed = hits as f64 / f64::from(n) * 100.0;
            assert!(
                (observed - pct).abs() < 1.0,
                "{pct}% rollout produced {observed:.2}% of {n} keys"
            );
        }
    }

    /// Both endpoints must be exact: 0 is how an operator backs out, 100 is full enforcement.
    #[test]
    fn endpoints_are_exact() {
        for i in 0..500 {
            let k = format!("s{i}");
            assert!(
                !decide(
                    "salt",
                    &Rollout {
                        percent: 0.0,
                        key: RolloutKey::Session
                    },
                    &k
                )
                .enforced
            );
            assert!(
                decide(
                    "salt",
                    &Rollout {
                        percent: 100.0,
                        key: RolloutKey::Session
                    },
                    &k
                )
                .enforced
            );
        }
    }

    /// Ramping up must never eject a key that was already enforcing — an operator going 5% → 25%
    /// expects to add traffic, not to reshuffle who is in the experiment.
    #[test]
    fn ramping_up_is_monotonic() {
        let keys: Vec<String> = (0..2000).map(|i| format!("s{i}")).collect();
        let arm = |pct: f64| -> Vec<bool> {
            keys.iter()
                .map(|k| {
                    decide(
                        "salt",
                        &Rollout {
                            percent: pct,
                            key: RolloutKey::Session,
                        },
                        k,
                    )
                    .enforced
                })
                .collect()
        };
        let (small, large) = (arm(5.0), arm(25.0));
        for (i, (s, l)) in small.iter().zip(&large).enumerate() {
            assert!(!*s || *l, "key {i} enforced at 5% but not at 25%");
        }
    }

    #[test]
    fn validate_rejects_impossible_percentages() {
        for bad in [-0.1, 100.1, f64::NAN, f64::INFINITY] {
            assert!(
                Rollout {
                    percent: bad,
                    key: RolloutKey::Session
                }
                .validate()
                .is_err()
            );
        }
        for good in [0.0, 0.01, 50.0, 100.0] {
            assert!(
                Rollout {
                    percent: good,
                    key: RolloutKey::Session
                }
                .validate()
                .is_ok()
            );
        }
    }

    /// Shadow sampling must be INDEPENDENT of the rollout arm. If both hashed the same input
    /// under the same tag, every shadow-sampled request would sit in the same arm, and the
    /// projection would describe a biased subset of traffic rather than the traffic an operator
    /// is about to enforce on.
    #[test]
    fn shadow_sampling_is_independent_of_the_rollout_arm() {
        let roll = Rollout {
            percent: 50.0,
            key: RolloutKey::Session,
        };
        let shadow = Shadow {
            sample_rate: 0.5,
            max_usd_per_day: 5.0,
        };
        let (mut both, mut only_shadow, mut only_arm, mut neither) = (0, 0, 0, 0);
        for i in 0..4000 {
            let k = format!("s{i}");
            match (
                decide("salt", &roll, &k).enforced,
                shadow.sampled("salt", &k),
            ) {
                (true, true) => both += 1,
                (false, true) => only_shadow += 1,
                (true, false) => only_arm += 1,
                (false, false) => neither += 1,
            }
        }
        // Independent 50/50 splits put ~25% in each cell; a shared hash would empty two of them.
        for (name, n) in [
            ("both", both),
            ("shadow-only", only_shadow),
            ("arm-only", only_arm),
            ("neither", neither),
        ] {
            let pct = f64::from(n) / 4000.0 * 100.0;
            assert!(
                (pct - 25.0).abs() < 3.0,
                "{name} cell held {pct:.1}% — shadow sampling correlates with the rollout arm"
            );
        }
    }

    #[test]
    fn shadow_sample_rate_endpoints_are_exact() {
        for i in 0..300 {
            let k = format!("s{i}");
            assert!(
                !Shadow {
                    sample_rate: 0.0,
                    max_usd_per_day: 1.0
                }
                .sampled("salt", &k)
            );
            assert!(
                Shadow {
                    sample_rate: 1.0,
                    max_usd_per_day: 1.0
                }
                .sampled("salt", &k)
            );
        }
    }

    #[test]
    fn shadow_validate_rejects_impossible_settings() {
        for bad in [-0.1, 1.1, f64::NAN] {
            assert!(
                Shadow {
                    sample_rate: bad,
                    max_usd_per_day: 1.0
                }
                .validate()
                .is_err()
            );
        }
        for bad in [-1.0, f64::INFINITY] {
            assert!(
                Shadow {
                    sample_rate: 0.1,
                    max_usd_per_day: bad
                }
                .validate()
                .is_err()
            );
        }
        assert!(
            Shadow {
                sample_rate: 0.1,
                max_usd_per_day: 5.0
            }
            .validate()
            .is_ok()
        );
    }

    fn challenger(percent: f64) -> Challenger {
        Challenger {
            ladder: vec!["anthropic/claude-haiku-4-5".to_owned()],
            percent,
            margin: crate::select::DEFAULT_MARGIN,
            alpha: crate::select::DEFAULT_ALPHA,
            mode: ChallengerMode::Live,
            sample_rate: 1.0,
            max_usd_per_day: None,
            redis_url: None,
        }
    }

    fn paired_challenger() -> Challenger {
        Challenger {
            ladder: vec!["anthropic/claude-haiku-4-5".to_owned()],
            percent: 0.0,
            margin: crate::select::DEFAULT_MARGIN,
            alpha: crate::select::DEFAULT_ALPHA,
            mode: ChallengerMode::Paired,
            sample_rate: 1.0,
            max_usd_per_day: Some(5.0),
            redis_url: None,
        }
    }

    #[test]
    fn challenger_arm_is_deterministic_and_matches_percent() {
        use crate::select::Arm;
        let c = challenger(20.0);
        for i in 0..200 {
            let k = format!("s{i}");
            assert_eq!(c.arm("salt", &k), c.arm("salt", &k));
        }
        let n = 10_000;
        let hits = (0..n)
            .filter(|i| c.arm("salt", &format!("s{i}")) == Arm::Challenger)
            .count();
        let observed = hits as f64 / f64::from(n) * 100.0;
        assert!((observed - 20.0).abs() < 1.5, "got {observed:.2}%");
        // The pure function still handles the endpoint (validation is what forbids it).
        assert!(
            (0..300).all(|i| challenger(100.0).arm("salt", &format!("s{i}")) == Arm::Challenger)
        );
    }

    /// Arm assignment must be independent of shadow sampling at the same salt.
    #[test]
    fn challenger_arm_is_uncorrelated_with_shadow_sampling() {
        use crate::select::Arm;
        let c = challenger(50.0);
        let shadow = Shadow {
            sample_rate: 0.5,
            max_usd_per_day: 1.0,
        };
        let mut cells = [0u32; 4];
        for i in 0..4000 {
            let k = format!("s{i}");
            let a = usize::from(c.arm("salt", &k) == Arm::Challenger);
            let b = usize::from(shadow.sampled("salt", &k));
            cells[a * 2 + b] += 1;
        }
        for (i, n) in cells.iter().enumerate() {
            let pct = f64::from(*n) / 4000.0 * 100.0;
            assert!((pct - 25.0).abs() < 3.0, "cell {i} held {pct:.1}%");
        }
    }

    #[test]
    fn challenger_validate_rejects_incoherent_settings() {
        for bad in [0.0, -1.0, 100.0, 100.1, f64::NAN, f64::INFINITY] {
            assert!(challenger(bad).validate().is_err(), "percent {bad}");
        }
        for good in [0.01, 10.0, 99.99] {
            assert!(challenger(good).validate().is_ok(), "percent {good}");
        }
        let mut c = challenger(10.0);
        c.ladder.clear();
        assert!(c.validate().is_err());
        let mut c = challenger(10.0);
        c.margin = 0.0;
        assert!(c.validate().is_err());
        let mut c = challenger(10.0);
        c.alpha = 0.5;
        assert!(c.validate().is_err());
    }

    #[test]
    fn paired_challenger_validate_rejects_incoherent_settings() {
        assert!(paired_challenger().validate().is_ok(), "base paired ok");
        // Missing max_usd_per_day in paired mode.
        let mut c = paired_challenger();
        c.max_usd_per_day = None;
        assert!(c.validate().is_err(), "missing max_usd_per_day");
        // Negative max_usd_per_day.
        let mut c = paired_challenger();
        c.max_usd_per_day = Some(-1.0);
        assert!(c.validate().is_err(), "negative max_usd_per_day");
        // sample_rate out of range.
        let mut c = paired_challenger();
        c.sample_rate = 1.5;
        assert!(c.validate().is_err(), "sample_rate > 1");
        let mut c = paired_challenger();
        c.sample_rate = -0.1;
        assert!(c.validate().is_err(), "sample_rate < 0");
        // Empty ladder.
        let mut c = paired_challenger();
        c.ladder.clear();
        assert!(c.validate().is_err(), "empty ladder");
    }

    #[test]
    fn paired_sampled_is_deterministic_and_approximately_rate() {
        let c = paired_challenger();
        // sample_rate = 1.0: all sampled.
        for i in 0..100 {
            assert!(c.paired_sampled("salt", &format!("r{i}")));
        }
        // sample_rate = 0.0: none sampled.
        let mut c0 = paired_challenger();
        c0.sample_rate = 0.0;
        for i in 0..100 {
            assert!(!c0.paired_sampled("salt", &format!("r{i}")));
        }
        // sample_rate = 0.5: approximately 50%.
        let mut c5 = paired_challenger();
        c5.sample_rate = 0.5;
        let n = 10_000u32;
        let hits = (0..n)
            .filter(|i| c5.paired_sampled("salt", &format!("r{i}")))
            .count();
        let observed = hits as f64 / f64::from(n) * 100.0;
        assert!((observed - 50.0).abs() < 2.0, "got {observed:.2}%");
        // Deterministic: same result on repeated calls.
        for i in 0..100 {
            let key = format!("req-{i}");
            assert_eq!(
                c5.paired_sampled("salt", &key),
                c5.paired_sampled("salt", &key)
            );
        }
    }

    #[test]
    fn fingerprint_tracks_ladders_margin_and_alpha() {
        let inc = vec!["anthropic/claude-sonnet-5".to_owned()];
        let base = challenger(10.0);
        let fp = base.fingerprint(&inc);
        assert_eq!(fp.len(), 16);
        assert_eq!(fp, challenger(10.0).fingerprint(&inc), "deterministic");
        // percent is not part of the identity: ramping must not reset the evidence.
        assert_eq!(fp, challenger(25.0).fingerprint(&inc));
        let mut c = challenger(10.0);
        c.ladder = vec!["anthropic/claude-opus-4-8".to_owned()];
        assert_ne!(fp, c.fingerprint(&inc));
        let mut c = challenger(10.0);
        c.margin = 0.04;
        assert_ne!(fp, c.fingerprint(&inc));
        let mut c = challenger(10.0);
        c.alpha = 0.01;
        assert_ne!(fp, c.fingerprint(&inc));
        assert_ne!(
            fp,
            base.fingerprint(&["anthropic/claude-opus-4-8".to_owned()])
        );
    }

    #[test]
    fn audit_assignment_is_deterministic_and_logs_the_applied_propensity() {
        let audit = |rate| AuditConfig { rate };
        assert_eq!(audit(0.0).assign("salt", "s"), None);
        assert!((audit(1.0).assign("salt", "s").unwrap().propensity - 1.0).abs() < 1e-12);

        // 0.0003 * 10_000 is 2.9999… in floating point; truncating would apply 0.0002.
        let hits = |rate, salt: &str| {
            (0..200_000)
                .filter_map(|i| audit(rate).assign(salt, &format!("s{i}")))
                .collect::<Vec<_>>()
        };
        for rate in [0.0003, 0.05] {
            let h = hits(rate, "salt");
            assert!(h.iter().all(|a| (a.propensity - rate).abs() < 1e-12));
            let n = h.len() as f64;
            let want = 200_000.0 * rate;
            assert!(
                (n - want).abs() < 4.0 * want.sqrt(),
                "{rate}: {n} vs {want}"
            );
            assert_eq!(h, hits(rate, "salt"), "same salt and session, same draw");
        }
        assert_ne!(hits(0.05, "salt"), hits(0.05, "other"));

        // Independent of the challenger arm: a shared hash would put the slice inside one arm.
        let same = (0..1_000)
            .filter(|i| {
                let s = format!("s{i}");
                audit(1.0).assign("salt", &s).unwrap().bucket == Challenger::bucket("salt", &s)
            })
            .count();
        assert!(same < 5, "{same}");
    }
}

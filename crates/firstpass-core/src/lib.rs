//! # firstpass-core
//!
//! The Firstpass domain contract — pure, with **no I/O** (no filesystem, network, clock, or
//! env access). Everything here is deterministic so the audit hash chain and feature
//! extraction are reproducible and testable in isolation; all I/O lives in `firstpass-proxy`.
//!
//! This crate is the versioned thing every other component (gates, bandit, CLI, auditors)
//! depends on. The serde field names on [`Trace`], [`Config`], [`Verdict`], and friends are
//! the wire/audit contract — see each module for the "don't rename silently" rule.
//!
//! ## Modules
//! - [`verdict`] — [`Verdict`], validated [`Score`], [`GateResult`] (the unit of ground truth).
//! - [`features`] — the versioned, privacy-preserving request [`Features`] vector.
//! - [`trace`] — the [`Trace`] audit record (SPEC §9.1).
//! - [`hashchain`] — tamper-evident, auditor-re-derivable hashing.
//! - [`tool_receipt`] — the MCP tool-call receipt and its separate hash chain (ADR 0018 D6).
//! - [`config`] — declarative routing [`Config`] (SPEC §8.4).
//! - [`cost`] — model pricing and the counterfactual baseline.
//! - [`switch`] — break-even arithmetic for leaving a warm prompt cache.
//! - [`conformal`] — split-conformal risk control on the gate threshold (SPEC §10.1).
//! - [`ltt`] — Learn-then-Test threshold calibration (RCPS, Angelopoulos et al. 2021).
//! - [`prior`] — verified predictive routing: maps a decision-model's per-rung answer to a
//!   cumulative gate-pass prior over the ladder.
//! - [`eprocess`] — anytime-valid risk control: a bound that holds at *every* round, for the
//!   continuously-recalibrated regime where the fixed-sample guarantees above do not compose.
//! - [`error`] — the crate [`Error`] type.

#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
#![doc(html_root_url = "https://docs.rs/firstpass-core")]

pub mod catalog;
pub mod config;
pub mod conformal;
pub mod cost;
pub mod drift;
pub mod eprocess;
pub mod error;
pub mod features;
pub mod guardrail;
pub mod hashchain;
pub mod ltt;
pub mod predictor;
pub mod prior;
pub mod rollout;
pub mod select;
pub mod switch;
pub mod tool_receipt;
pub mod trace;
pub mod verdict;

pub use config::{
    AbstainPolicy, AuthScheme, BanditAlgorithm, BanditConfig, Breaker, Budget, Config,
    ConsistencyDef, DecisionDef, Dialect, DowngradePolicy, Escalation, GateDef, JudgeDef,
    McpServerDef, Mode, ModePreset, ModelAlias, ModelRef, OnExhausted, OnRefusal, PredictorConfig,
    PriceDef, PriorConfig, ProbeConfig, ProviderDef, Route, RoutingMode, SessionConfig,
    SessionPolicy, SessionPromotion, UpgradeSignal,
};
pub use conformal::{ConformalResult, calibrate, served_failure_rate};
pub use cost::{ModelPrice, PriceSource, PriceTable, TokenUse};
pub use error::{Error, Result};
pub use features::{AgentType, FEATURE_VERSION, Features, RequestClass, TaskKind};
pub use guardrail::{Guardrail, GuardrailAction, GuardrailVerdict};
pub use hashchain::{
    Chained, Checkpoint, CheckpointStatus, GENESIS_HASH, ReplicaChain, SetProblem,
    TOOL_RECEIPT_CHAIN, TRACE_CHAIN, canonical_json, check_replica_set, record_hash,
    trace_chain_name, verify_chain,
};
pub use ltt::{LttDiagnostic, LttResult};
pub use predictor::PassPredictor;
pub use prior::cumulative_pass;
pub use rollout::{AuditConfig, Challenger, Rollout, RolloutDecision, RolloutKey};
pub use select::{
    Arm, Experiment, FamilyCertificate, GuaranteeDescriptor, OutcomeSource,
    Report as ExperimentReport, Status as ExperimentStatus, clopper_pearson_95, holm_step_down,
};
pub use switch::{BreakEven, SwitchCost, SwitchDecision, SwitchTraffic, switch_cost};
pub use trace::{
    Attempt, AuditRecord, BreakerAction, BreakerKind, BreakerTrip, BudgetCap, DeferredVerdict,
    ElasticAction, ElasticDecision, ExperimentRecord, FamilyRecord, FinalOutcome, LossDirection,
    LossEntry, LossKind, MAX_REPLICAS, PinRule, PolicyRef, ProbeRegime, ProbeSignal, ReplicaRef,
    RequestInfo, ServedFrom, SessionPinDecision, SkippedRung, SwitchArithmetic, Trace,
    WindowOutcome, WindowRecord, split_replica_id,
};
pub use verdict::{GateResult, Score, Verdict};

# Metrics reference

Every metric the proxy exports at `GET /metrics`. A test
([`metrics_reference.rs`](../../crates/firstpass-proxy/tests/metrics_reference.rs)) compares this
page with the source and fails on a metric, type or label that is in one and not the other. The same
test checks that the [dashboard](../../deploy/observability/grafana-firstpass.json) and the
[alert rules](../../deploy/observability/firstpass-alerts.yml) only name metrics listed here.

Four things to know before you write a query:

- **Histograms are exported as summaries.** Read `name{quantile="0.95"}`, plus `name_sum` and
  `name_count`. There are no `_bucket` series, so `histogram_quantile` returns nothing. Quantiles
  cover recent samples and cannot be averaged across replicas.
- **USD totals are gauges**, because counters are integers here. They only go up, so `rate()` and
  `increase()` work.
- **A series appears when its event first happens.** The exceptions are the loss, spill, guardrail and
  OpenTelemetry counters, which start at zero so alerts can see the first event.
- **Everything resets on restart** and is per process. For totals that survive, use the receipts:
  `firstpass scorecard`, `savings`, `spend`.

No metric carries a tenant, session or prompt.

## Quality

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `firstpass_realized_served_failure` | gauge | | Share of served answers later reported wrong through `/v1/feedback`. Only with adaptive serving on. Absent means unmeasured. |
| `firstpass_served_failure_target` | gauge | | The target that rate is held to. Appears with it. |
| `firstpass_serve_threshold` | gauge | | Gate score adaptive serving currently requires. |
| `firstpass_eprocess_rounds_total` | counter | | Outcomes fed to the anytime-valid controller. |
| `firstpass_eprocess_certified_threshold` | gauge | | Threshold that controller has certified. Absent until it certifies one. |
| `firstpass_eprocess_e_value` | gauge | | Evidence behind the certified threshold. |
| `firstpass_guardrail_breaches_total` | counter | | Served-failure bound went over target; routing left unchanged. |
| `firstpass_guardrail_demotions_total` | counter | | Served-failure bound went over target; the route was moved to observe. |
| `firstpass_experiment_status` | gauge | `route` | Certified model selection: 0 undecided, 1 certified, 2 halted. The worst across tenants and challengers. |

## Gates

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `firstpass_gate_verdict_total` | counter | `gate_id`, `verdict` | Verdicts: `pass`, `fail` or `abstain`. |
| `firstpass_gate_auto_disabled_total` | counter | `gate_id` | Gate switched off for erroring too often. It stays off until a restart. |
| `firstpass_gate_latency_ms` | histogram | `gate_id` | Time one gate took. |
| `firstpass_gate_wall_ms` | histogram | | Total gate time per routed request. |
| `firstpass_gate_cost_by_id_usd_total` | gauge | `gate_id` | USD spent on one gate. |
| `firstpass_gate_pass_rate` | gauge | `route`, `model`, `window` | Pass rate in the frozen `reference` window and the `recent` one. See [gate drift](gate-drift.md). |
| `firstpass_gate_drift_alarm` | gauge | `route`, `model` | 1 once those two rates differ significantly. |
| `firstpass_guard_blocked_total` | counter | `gate` | Answers an output guard refused. |
| `firstpass_decision_gate_errors_total` | counter | | `decision` gate calls that failed and became an abstain. |
| `firstpass_ungated_total` | counter | `reason` | Answers served with no gate check, and why. |

## Routing

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `firstpass_served_total` | counter | `served_from` | Requests by outcome: `attempt`, `best_attempt`, `cache`, `error`, or `client_disconnected` (window streaming only). |
| `firstpass_stream_window_total` | counter | `outcome` | Requests on a `stream = "window"` route: `completed`, `held` (failed with nothing sent), `failed_after_release` (part of a failed answer was shown), `upstream_cut`, `client_disconnected`, or `buffered` (a streaming request that could not be windowed). |
| `firstpass_served_rung_total` | counter | `rung`, `model` | Answers by the rung and model that served them. |
| `firstpass_escalations_total` | counter | | Rungs climbed. One request can add several. |
| `firstpass_attempt_total` | counter | `provider`, `rung` | Model calls. |
| `firstpass_preflight_skips_total` | counter | `reason` | Rungs skipped before a call: the request could not fit, could not be translated, or the provider has no key. Also rungs that rejected a translation before a relay (`rejected_400`, `rejected_422`). |
| `firstpass_translation_losses_total` | counter | `kind`, `direction` | Fields dropped or rewritten between API dialects. |
| `firstpass_reported_model_mismatch_total` | counter | `provider` | Provider reported a different model than the one requested. |
| `firstpass_model_sunset_days` | gauge | `model` | Days until a configured model is retired. Negative once past. |
| `firstpass_bandit_start_rung` | counter | `rung` | Start rungs picked by the learned policy. |
| `firstpass_speculation_skipped_total` | counter | | Speculative calls not made because the outcome was near certain. |
| `firstpass_predictor_pass_prob` | histogram | | Predicted chance the start rung passes. Recorded, never acted on. |
| `firstpass_prior_errors_total` | counter | | Decision-model prior calls that failed. The request went on without it. |
| `firstpass_probe_regime_total` | counter | `regime` | Shadow probe outcomes: `confident_pass`, `confident_fail` or `ambiguous`. |

## Latency

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `firstpass_proxy_overhead_ms` | histogram | | Time the proxy itself added. Model and gate time excluded. |
| `firstpass_enforce_latency_ms` | histogram | | Total model time per routed request. Its `_count` is the number of routed requests. |
| `firstpass_attempt_latency_ms` | histogram | `provider`, `rung` | Time one model call took. |

## Money and limits

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `firstpass_cost_usd_total` | gauge | | USD spent on models and gates. |
| `firstpass_baseline_usd_total` | gauge | | Estimated USD if every request had used the top rung. |
| `firstpass_savings_usd_total` | gauge | | Baseline minus cost. Goes down when routing costs more. |
| `firstpass_gate_cost_usd_total` | gauge | | USD spent on gates. |
| `firstpass_attempt_cost_usd_total` | gauge | `provider`, `rung` | USD spent on model calls. |
| `firstpass_probe_cost_usd_total` | gauge | | USD spent on shadow probes. |
| `firstpass_spend_usd_total` | gauge | `class`, `agent_type` | USD by request class and kind of agent. |
| `firstpass_spend_tokens_total` | counter | `class`, `agent_type`, `kind` | Tokens: `input`, `cache_read`, `cache_write` or `output`. |
| `firstpass_spend_drain_alerts_total` | counter | | Sessions whose spend rate grew well past their own baseline. |
| `firstpass_budget_stops_total` | counter | `budget` | Requests refused, or escalations stopped, by a spend cap. |
| `firstpass_breaker_trips_total` | counter | `breaker`, `action` | Circuit breaker trips: `refuse` or `warn`. |
| `firstpass_byok_over_budget_total` | counter | | Requests refused because their worst case did not fit the caller's daily cap. |
| `firstpass_vk_over_budget_total` | counter | | Requests refused because a virtual key was over its cap. |
| `firstpass_vk_verify_shed_total` | counter | | Requests answered 429 because too many key checks were running. |
| `firstpass_vk_store_unavailable_total` | counter | | Virtual-key requests answered 503 because the shared Redis gave no answer. |
| `firstpass_vk_floor_surcharge_usd_total` | gauge | | USD charged to virtual keys above their receipts, for calls with unknown usage. |
| `firstpass_switch_penalty_estimated_usd_total` | gauge | | Estimated prompt-cache cost of switching models mid-session. |
| `firstpass_switch_penalty_billed_usd_total` | gauge | | The same, from billed tokens where known. |

## Capacity

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `firstpass_request_slots` | gauge | | `FIRSTPASS_MAX_CONCURRENCY`. Probes and `/metrics` take none. |
| `firstpass_request_slots_in_use` | gauge | | Requests holding a slot. When it stays equal to the limit, others are queueing. |
| `firstpass_detached_calls` | gauge | | Requests still running after their client left. Each ends within `FIRSTPASS_DISCONNECT_GRACE_SECS`. |
| `firstpass_shared_store_up` | gauge | | Several replicas with virtual keys: 1 while this one is in touch with the shared Redis and every replica has confirmed its state. At 0 every virtual key is refused: see the [runbook](../runbooks/shared-redis.md). |

## Upstream

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `firstpass_upstream_failures_total` | counter | `provider` | Requests that ended in an error, by the last provider tried. |
| `firstpass_rate_limit_retries_total` | counter | `provider` | Retries after a 429. |

## Verified cache

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `firstpass_cache_hits_total` | counter | `kind` | Answers replayed from the cache, by kind of match. |
| `firstpass_cache_stores_total` | counter | | Answers stored after passing their gate. |
| `firstpass_cache_regate_rejections_total` | counter | | Similar matches refused because the gates failed for the new request. |
| `firstpass_cache_retractions_total` | counter | | Stored answers removed after a bad outcome was reported. |

## Receipts, export and configuration

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `firstpass_traces_dropped_total` | counter | | Receipts lost: queue full, writer gone, or the database refused the write. |
| `firstpass_receipts_spilled_total` | counter | | Receipts sent to the overflow file. They are written later. |
| `firstpass_otel_spans_dropped_total` | counter | | Spans dropped because the export queue was full. |
| `firstpass_otel_export_failures_total` | counter | | Export batches the collector refused or never received. |
| `firstpass_config_reloads_total` | counter | `result` | Config reloads: `ok` or `error`. |
| `firstpass_config_last_reload_timestamp_seconds` | gauge | | Unix time of the last successful reload. |
| `firstpass_config_info` | gauge | `sha256` | 1 on the hash of the active config. |

## MCP gateway

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `firstpass_mcp_store_unavailable_total` | counter | | MCP requests answered 503 because the shared Redis gave no answer. |
| `firstpass_mcp_receipts_healthy` | gauge | | 1 while tool receipts can be written. At 0 tool calls are refused until a restart. |
| `firstpass_mcp_receipt_append_failures_total` | counter | | Tool receipts that could not be written. |
| `firstpass_mcp_tool_changed_total` | counter | | Tools whose definition changed since first seen. |
| `firstpass_mcp_sse_events_dropped_total` | counter | | Stream events dropped as malformed or unexpected. |
| `firstpass_mcp_server_requests_dropped_total` | counter | | Server-to-client requests, which are not relayed. |

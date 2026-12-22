# OpenTelemetry trace export

Each finished request can be exported to your OpenTelemetry collector or APM as spans carrying the
model, tokens, cost and routing decision, inside your own distributed trace. Off by default. Unset
the endpoint and nothing is built, spawned or computed.

## Quick start

```sh
printf '%s\n' 'receivers: {otlp: {protocols: {http: {endpoint: 0.0.0.0:4318}}}}' 'exporters: {debug: {verbosity: detailed}}' \
  'service: {pipelines: {traces: {receivers: [otlp], exporters: [debug]}}}' > otel.yaml
docker run -d -p 127.0.0.1:4318:4318 -v "$PWD/otel.yaml:/etc/otelcol/config.yaml" otel/opentelemetry-collector
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 firstpass up
```

## Configuration

Standard environment variables only, read at startup (a SIGHUP reload does not re-read them).

| Variable | Meaning |
|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Collector base URL; `/v1/traces` is appended. `http` or `https` only. |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | Full traces URL, used as is. Wins over the above. |
| `OTEL_EXPORTER_OTLP_HEADERS` | `k=v,k2=v2` (values percent-encoded), e.g. collector auth. Treated as secrets; never logged. |
| `OTEL_SERVICE_NAME` | `service.name`; default `firstpass`. |
| `OTEL_RESOURCE_ATTRIBUTES` | Extra resource attributes, `k=v,k2=v2`. |

The transport is **OTLP/HTTP with JSON encoding** (usually port 4318). gRPC and protobuf are not
supported, and `OTEL_EXPORTER_OTLP_PROTOCOL`, sampler and timeout variables are not read. Redirects
are not followed. Every request is exported; there is no sampling, including when the inbound
`traceparent` says the parent was not sampled.

## Delivery

Export never blocks or fails a request. Spans queue in a bounded buffer (1024 requests), are sent in
batches (up to 512 spans or 1 s) with a 5 s deadline, and are never retried. Watch:

- `firstpass_otel_spans_dropped_total`: spans discarded because the queue was full.
- `firstpass_otel_export_failures_total`: batches discarded after a failed POST (details at
  `RUST_LOG=debug`, at most once a minute).

On Ctrl-C (SIGINT) the queue is flushed with a 3 s deadline. The proxy has no SIGTERM handler, so
under Docker or Kubernetes **the last batch can be lost** at shutdown. The SQLite receipt, not the
span, is the record of truth.

## Span model

- `firstpass.route` (kind `SERVER`): one per receipt.
- `{gen_ai.operation.name} {gen_ai.request.model}` (kind `CLIENT`), e.g. `chat claude-sonnet-5`: one
  child per upstream attempt on the receipt.

A valid inbound W3C `traceparent` (version `00`) is continued: the root span becomes a child of your
span. Otherwise the trace id is the receipt id without hyphens. Timestamps are reconstructed from
the receipt's finish time and durations: attempts are laid end to end, so rungs that ran
concurrently (speculation) appear sequential. Gate-only and shadow work has no span of its own.

## Attributes (`firstpass.schema_version` = 1)

| Attribute | Type | Span | Meaning |
|---|---|---|---|
| `firstpass.schema_version` | int | both | Version of this table. |
| `firstpass.receipt_id` | string | root | The receipt's `trace_id`; look it up to reach the hash-chained record. |
| `firstpass.tenant` | string | root | Operator-defined tenant id (not a secret). |
| `firstpass.route` | int | root | Matched route index, when a route matched. |
| `firstpass.rung` | int | both | Served rung (root) or this attempt's rung. |
| `firstpass.served` | bool | both | An answer was served (root) / this attempt's answer was the one (child). |
| `firstpass.reason` | string | root | Same token as the `x-firstpass-reason` header. |
| `firstpass.gate.verdict` | string | both | `pass` / `fail` / `abstain`, of the served (root) or this attempt. |
| `firstpass.gate.ids` | string | both | Comma-separated gate ids. |
| `firstpass.cost_usd` | double | both | Total including gates (root) / model call only (child). |
| `firstpass.cache.read_tokens` | int | both | Prompt tokens read from the provider cache. |
| `firstpass.cache.write_tokens` | int | both | Prompt tokens written to the provider cache. |
| `firstpass.request_class` | string | root | `main`, `subagent`, ... when the client said. |
| `firstpass.agent_type` | string | root | `explore`, `plan`, ... when the client said. |
| `firstpass.session_id_hash` | string | root | Salted SHA-256 (`FIRSTPASS_PROMPT_SALT`) of the session id, 32 hex. |
| `firstpass.budget_stop` | string | root | The spend cap that stopped the request. |
| `firstpass.breaker` | string | root | The circuit breaker that tripped. |
| `firstpass.ungated_reason` | string | root | Why the answer was not gated. |
| `gen_ai.operation.name` | string | child | `chat`, or `generate_content` for Google models. |
| `gen_ai.provider.name` | string | child | `anthropic`, `openai`, `gcp.gemini`, ... |
| `gen_ai.request.model` | string | child | Requested model. |
| `gen_ai.response.model` | string | child | Model the provider reported. |
| `gen_ai.usage.input_tokens` | int | child | Input tokens, including cached ones. |
| `gen_ai.usage.output_tokens` | int | child | Output tokens. |
| `error.type` | string | both | `provider_error`, `context_overflow`, ... ; on the root when nothing was served. |

The `gen_ai.*` names and provider values follow the OpenTelemetry GenAI semantic conventions as
understood at the time of writing. They were **not validated against the live registry**
(UNVERIFIED), and those conventions are still evolving, hence the schema version.

The receipt's chain hash is **not** on the span: it is assigned by the store writer after the span
is queued. Join on `firstpass.receipt_id`.

## Privacy

Prompt text, completion text, tool arguments, gate evidence, credentials and raw session or agent
ids are never exported. Model strings that do not look like model ids (they can be client-supplied)
are replaced by `unknown`. Tenant ids, gate ids and your resource attributes are sent as written.

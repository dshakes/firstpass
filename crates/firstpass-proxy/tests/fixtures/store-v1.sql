-- A schema-version-1 store with three receipts, written by the firstpass binary built at commit 5172655
-- (before receipts could name a replica) against a local mock upstream, dumped with sqlite3 .dump.
PRAGMA foreign_keys=OFF;
BEGIN TRANSACTION;
CREATE TABLE traces (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            prev_hash TEXT NOT NULL,
            hash TEXT NOT NULL,
            tenant TEXT NOT NULL,
            session TEXT NOT NULL,
            body TEXT NOT NULL
        , key_id TEXT);
INSERT INTO traces VALUES(1,'01a2a2e9-dad2-70b3-8f04-40b48eb6db84','2026-12-23T12:39:24.626732Z','0000000000000000000000000000000000000000000000000000000000000000','97ea3a3904e83a7bf7e51dde1ada81cc4dac86efe51e86664e888a6e5328b5eb','default','s1','{"trace_id":"01a2a2e9-dad2-70b3-8f04-40b48eb6db84","prev_hash":"0000000000000000000000000000000000000000000000000000000000000000","tenant_id":"default","session_id":"s1","ts":"2026-12-23T12:39:24.626732Z","mode":"enforce","policy":{"id":"static-ladder@v0","explore":false},"request":{"api":"anthropic.messages","prompt_hash":"d5c1fe9261120c4316fcebdf98b6808285d0fb3c2c3ba5302bd8660f2caa3587","features":{"version":4,"task_kind":"other","turn_boundary":true,"client_model":"claude-haiku-4-5","prompt_token_bucket":6,"tool_count":0,"has_images":false,"session_failure_count":0,"hour_bucket":12}},"attempts":[{"rung":0,"model":"anthropic/claude-haiku-4-5","provider":"anthropic","in_tokens":1234,"cache_read_tokens":11,"out_tokens":217,"cost_usd":0.0023201,"latency_ms":3,"gate_ms":0,"gates":[{"gate_id":"non-empty","verdict":"fail","cost_usd":0.0,"ms":0}],"verdict":"fail","reported_model":"claude-haiku-4-5"},{"rung":1,"model":"anthropic/claude-sonnet-5","provider":"anthropic","in_tokens":1234,"cache_read_tokens":11,"out_tokens":217,"cost_usd":0.0069603,"latency_ms":1,"gate_ms":0,"gates":[{"gate_id":"non-empty","verdict":"pass","cost_usd":0.0,"ms":0}],"verdict":"pass","reported_model":"claude-sonnet-5"}],"final":{"served_rung":1,"served_from":"attempt","total_cost_usd":0.0092804,"gate_cost_usd":0.0,"total_latency_ms":4,"ttfb_ms":5,"escalations":1,"counterfactual_baseline_usd":0.0069603,"savings_usd":-0.0023200999999999994},"route_ix":0}',NULL);
INSERT INTO traces VALUES(2,'01a2a2e9-dae3-75b0-8867-d422514e7737','2026-12-23T12:39:24.643579Z','97ea3a3904e83a7bf7e51dde1ada81cc4dac86efe51e86664e888a6e5328b5eb','09f44a99b34ea5292c9cfa59b65e5ba47a73f56dc134c12edbd022895385ad65','default','s2','{"trace_id":"01a2a2e9-dae3-75b0-8867-d422514e7737","prev_hash":"97ea3a3904e83a7bf7e51dde1ada81cc4dac86efe51e86664e888a6e5328b5eb","tenant_id":"default","session_id":"s2","ts":"2026-12-23T12:39:24.643579Z","mode":"enforce","policy":{"id":"static-ladder@v0","explore":false},"request":{"api":"anthropic.messages","prompt_hash":"d5c1fe9261120c4316fcebdf98b6808285d0fb3c2c3ba5302bd8660f2caa3587","features":{"version":4,"task_kind":"other","turn_boundary":true,"client_model":"claude-haiku-4-5","prompt_token_bucket":6,"tool_count":0,"has_images":false,"session_failure_count":0,"hour_bucket":12}},"attempts":[{"rung":0,"model":"anthropic/claude-haiku-4-5","provider":"anthropic","in_tokens":1234,"cache_read_tokens":11,"out_tokens":217,"cost_usd":0.0023201,"latency_ms":0,"gate_ms":0,"gates":[{"gate_id":"non-empty","verdict":"fail","cost_usd":0.0,"ms":0}],"verdict":"fail","reported_model":"claude-haiku-4-5"},{"rung":1,"model":"anthropic/claude-sonnet-5","provider":"anthropic","in_tokens":1234,"cache_read_tokens":11,"out_tokens":217,"cost_usd":0.0069603,"latency_ms":0,"gate_ms":0,"gates":[{"gate_id":"non-empty","verdict":"pass","cost_usd":0.0,"ms":0}],"verdict":"pass","reported_model":"claude-sonnet-5"}],"final":{"served_rung":1,"served_from":"attempt","total_cost_usd":0.0092804,"gate_cost_usd":0.0,"total_latency_ms":0,"ttfb_ms":2,"escalations":1,"counterfactual_baseline_usd":0.0069603,"savings_usd":-0.0023200999999999994},"route_ix":0}',NULL);
INSERT INTO traces VALUES(3,'01a2a2e9-daf6-70d3-8955-b57ba393e773','2026-12-23T12:39:24.662856Z','09f44a99b34ea5292c9cfa59b65e5ba47a73f56dc134c12edbd022895385ad65','11eec5bbf1094b853ae5025b061c43f72e2dbc3a144272a7cb1cca36032b0983','default','s3','{"trace_id":"01a2a2e9-daf6-70d3-8955-b57ba393e773","prev_hash":"09f44a99b34ea5292c9cfa59b65e5ba47a73f56dc134c12edbd022895385ad65","tenant_id":"default","session_id":"s3","ts":"2026-12-23T12:39:24.662856Z","mode":"enforce","policy":{"id":"static-ladder@v0","explore":false},"request":{"api":"anthropic.messages","prompt_hash":"d5c1fe9261120c4316fcebdf98b6808285d0fb3c2c3ba5302bd8660f2caa3587","features":{"version":4,"task_kind":"other","turn_boundary":true,"client_model":"claude-haiku-4-5","prompt_token_bucket":6,"tool_count":0,"has_images":false,"session_failure_count":0,"hour_bucket":12}},"attempts":[{"rung":0,"model":"anthropic/claude-haiku-4-5","provider":"anthropic","in_tokens":1234,"cache_read_tokens":11,"out_tokens":217,"cost_usd":0.0023201,"latency_ms":1,"gate_ms":0,"gates":[{"gate_id":"non-empty","verdict":"fail","cost_usd":0.0,"ms":0}],"verdict":"fail","reported_model":"claude-haiku-4-5"},{"rung":1,"model":"anthropic/claude-sonnet-5","provider":"anthropic","in_tokens":1234,"cache_read_tokens":11,"out_tokens":217,"cost_usd":0.0069603,"latency_ms":0,"gate_ms":0,"gates":[{"gate_id":"non-empty","verdict":"pass","cost_usd":0.0,"ms":0}],"verdict":"pass","reported_model":"claude-sonnet-5"}],"final":{"served_rung":1,"served_from":"attempt","total_cost_usd":0.0092804,"gate_cost_usd":0.0,"total_latency_ms":1,"ttfb_ms":2,"escalations":1,"counterfactual_baseline_usd":0.0069603,"savings_usd":-0.0023200999999999994},"route_ix":0}',NULL);
CREATE TABLE deferred_verdicts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL,
            gate_id TEXT NOT NULL,
            verdict TEXT NOT NULL,
            score REAL,
            reported_at TEXT NOT NULL,
            reporter TEXT NOT NULL
        );
CREATE TABLE experiment_pairs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tenant TEXT NOT NULL,
            route_ix INTEGER NOT NULL,
            fingerprint TEXT NOT NULL,
            trace_id TEXT NOT NULL,
            x_inc REAL NOT NULL,
            x_ch REAL NOT NULL,
            challenger_cost_usd REAL NOT NULL,
            ch_error INTEGER NOT NULL DEFAULT 0,
            ch_truncated INTEGER NOT NULL DEFAULT 0,
            ts TEXT NOT NULL,
            -- DEFAULT 2 = InLogStatus::Unknown: a missed write surfaces as Unknown,
            -- not as InLog (1) or NotInLog (0), so tests can detect missing explicit writes.
            -- Production code always writes this field explicitly.
            in_log INTEGER NOT NULL DEFAULT 2,
            -- Session dedup key (ADR 0019 B), the u64 stored as its i64 bit pattern. 0 = unknown.
            session_hash INTEGER NOT NULL DEFAULT 0
        );
CREATE TABLE tool_call_receipts (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            receipt_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            prev_hash TEXT NOT NULL,
            hash TEXT NOT NULL,
            tenant TEXT NOT NULL,
            server_id TEXT NOT NULL,
            body TEXT NOT NULL
        );
CREATE TABLE virtual_keys (
            key_id         TEXT PRIMARY KEY,
            tenant         TEXT NOT NULL,
            secret_hash    TEXT NOT NULL,
            daily_usd      REAL NOT NULL CHECK (daily_usd > 0),
            rps            INTEGER,
            max_inflight   INTEGER NOT NULL DEFAULT 8 CHECK (max_inflight > 0),
            allowed_models TEXT NOT NULL DEFAULT '[]',
            label          TEXT,
            created_at     TEXT NOT NULL,
            expires_at     TEXT,
            revoked_at     TEXT
        );
CREATE TABLE virtual_key_teams (
            tenant    TEXT PRIMARY KEY,
            daily_usd REAL NOT NULL CHECK (daily_usd > 0)
        );
CREATE INDEX traces_session_idx ON traces(session);
CREATE INDEX traces_tenant_seq_idx ON traces(tenant, seq);
CREATE INDEX deferred_trace_idx ON deferred_verdicts(trace_id);
CREATE INDEX exp_pairs_tenant_idx ON experiment_pairs(tenant, route_ix, fingerprint);
CREATE INDEX tool_call_receipts_tenant_seq_idx ON tool_call_receipts(tenant, seq);
CREATE INDEX traces_key_ts_idx ON traces(key_id, ts) WHERE key_id IS NOT NULL;
COMMIT;
PRAGMA user_version = 1;

# ADR 0016 — Verified cache: canonical key, and similarity that is always re-gated

Status: **accepted** · 2026-12-15 (number 0015 is taken by another change in flight)

## Context

The verified cache (`[escalation.verified_cache]`) replays an answer only if it provably passed its
gates, and keys it on tenant + ladder + a salted hash of the **raw request bytes**. Two weaknesses
follow from the raw key:

1. Requests that mean the same thing but differ in JSON key order, or in transport-only fields
   (`stream`, `metadata`, ...), never share an entry.
2. A prompt that differs by one word from a cached one misses entirely.

The cache's guarantee is "nothing is served without a check that applies to it". Any extension has
to keep that sentence true.

## Decision

### Part 1 — `key = "canonical"` (default `"raw"`, byte-identical to before)

The key is a salted SHA-256 over `firstpass_core::canonical_json` (the hash chain's function) of
the parsed body with the **closed, documented list** `TRANSPORT_ONLY_FIELDS` removed:
`stream`, `stream_options`, `metadata`, `user`. Everything else stays in the key: model, messages /
input, system, tools, tool_choice, response format, every sampling parameter, `max_tokens`,
reasoning settings, and **any field we do not recognise** (dropping an unknown field could merge
two requests that mean different things). Message content is never altered: no trimming, case
folding or whitespace collapsing. A body that is not a JSON object falls back to the raw key.

- `cache_control` lives inside content blocks, so removing it would mean editing content; we leave
  it in the key. That can only cost a hit, never merge two different requests.
- `stream`: enforce buffers the full response to gate it, and the cached entry is the normalized
  `ModelResponse`, not wire bytes. A hit is shaped by the caller's own dialect code, and a streaming
  caller gets the same buffered-then-re-emitted SSE a fresh streaming request gets (`handle_enforce`
  spawns the same pipeline either way). So a response cached from a non-streaming request is served
  to a streaming one correctly, and `stream` is removable. Covered by an HTTP test that asserts the
  SSE event sequence.
- Receipt: `RequestInfo.cache_key` (optional, skipped when absent) records the key on the decision
  that fills the cache and on every hit, so an auditor can match them when the key is no longer
  `prompt_hash`. Only set when `key != "raw"`. Old receipts re-derive the same hash.

### Part 2 — `[escalation.verified_cache.similar]` (absent = off)

`threshold` (required, in (0, 1]) and `max_candidates` (default 256).

**What it does.** Only after the exact/canonical lookup misses. Two requests are comparable only if
they are identical in everything except the text of the final user message: same tenant, same
ladder, same canonical projection once that text is replaced by a fixed placeholder (the *frame
key*). Entries are bucketed by frame key; a lookup compares the new final-user text only against
its own bucket, most recent `max_candidates` first. Similarity is Jaccard over word 3-shingles
(lowercased, split on Unicode whitespace; under 3 words, the set of words; two empty texts score
0). Shingle sets are computed once at insertion. Lookup is O(max_candidates x shingles).

**Re-gating.** A candidate at or above the threshold is **not served**. The route's gates are re-run
against the cached answer for the **new** request, with the same serve rule a fresh attempt faces
(`should_serve`, fail-closed policy included; elastic skipping is not applied, a skipped gate would
weaken the check). At least one request-reading gate must have run and returned Pass: if it was
auto-disabled by its error budget or abstained, the candidate is refused even though the remaining
gates pass. Pass: served as `ServedFrom::Cache`. Fail: a miss, and the normal ladder runs.
The receipt carries the re-gate as one attempt (cached model id, zero model cost, the real gate
results, any gate cost in `total_cost_usd` / `gate_cost_usd`).

**Why re-gate.** The measure is lexical. Reworded prompts will not match, and two prompts that
differ in one decisive word ("ascending" / "descending") can score above any usable threshold.
Similarity can therefore only nominate a candidate; a check that applies to the new request has to
decide.

**Why response-only routes are excluded.** `non-empty`, `json-valid`, `schema`, `tool-args-valid`
and `judge` return the same verdict for a cached answer whatever the new prompt says (tools are
pinned identical by the frame; the judge sees rubric + candidate, never the request). Re-gating
with them proves nothing about fit. Request-dependent gates are `cmd` (the child receives the
messages on stdin), `consistency` (re-samples the new request) and `decision` (sends the query
text). `Gate::reads_request_text` encodes this, `GateDef::reads_request_text` mirrors it for
config. `Config::parse` rejects the table when no enforce route has such a gate; at request time
the lookup additionally requires the matched route's resolved gates to include one (per-route).

**Receipt.** A similar hit is `ServedFrom::Cache` plus the optional
`FinalOutcome.cache_similarity: Option<f64>`. No new `ServedFrom` variant: that would change an
enum every consumer matches on; an optional skipped field is hash-compatible. `cache_source` still
names the decision that originally passed.

**Metrics.** `firstpass_cache_hits_total` gains a `kind` label (`exact` / `canonical` / `similar`);
nothing in the repo reads the unlabelled series. `firstpass_cache_regate_rejections_total` counts
candidates the re-gate refused.

**Scope limits.** In-memory store only. With `redis_url` set the similarity path is disabled and a
warning is logged at startup (Redis has no bucketed lookup; adding one is not a trivial change).
Retraction removes an entry from both the exact map and the similarity index, so a retracted source
is never served through either.

## What this does not guarantee

A similar hit is verified only as well as the route's request-reading gates can verify it. If those
gates are weak the hit is weak. It is not a semantic cache.

## Rejected

- **Embedding-based matching.** A paid network call on every request and a second provider
  dependency in the hot path, for a candidate generator that still needs the same re-gate.
- **Serving a similar hit directly above a high threshold.** No threshold makes a lexical score a
  correctness check.
- **Dropping `cache_control` / `prompt_cache_key` from the canonical key.** Not provably
  response-irrelevant; a lost hit is cheap, a merged pair of different requests is not.

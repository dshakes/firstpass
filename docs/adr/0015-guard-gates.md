# ADR 0015 — Output guard gates: record by default, block only on request

Status: **accepted** · 2026-12-15

Related: [ADR 0009](0009-progressive-delivery.md) (the *guardrail* of that ADR is route demotion on
served-failure rate; unrelated to this feature, hence `[guard]` and not `[guardrail]`),
[ADR 0011](0011-anytime-valid-risk-control.md), `crates/firstpass-proxy/src/output_guard.rs`,
`crates/firstpass-proxy/src/router.rs`.

## Context

Firstpass gates check whether a response is *good enough to serve*. Operators also want to know
whether a response contains something it should never contain: a credential the model echoed from
context, an email address or card number, an instruction aimed at a downstream agent. These are
output properties, checkable without a model, and the receipt is the natural place to record them.

Two facts about the serving path shape the design:

1. When every rung fails its gates, `route_enforce` still serves the best attempt. A failing gate
   today means "escalate", not "withhold". A guard gate that only failed would therefore not stop
   a leak on the last rung.
2. The receipt is a hash-chained, long-lived record. A guard that copied the matched secret into
   `GateResult.reason` would turn the audit log into the leak.

## Decision

**1. Three deterministic built-in gates** (ids in `BUILTIN_GATES`, resolved in `gate.rs`, rules in
`output_guard.rs`; the name `guard.rs` was already taken by the ADR 0009 guardrail state):

| gate | rule ids |
|---|---|
| `no-secrets` | `secret:aws-access-key-id`, `secret:anthropic-api-key`, `secret:openai-api-key`, `secret:github-token`, `secret:github-fine-grained-pat`, `secret:slack-token`, `secret:google-api-key`, `secret:pem-private-key`, `secret:jwt` |
| `no-pii` | `pii:email`, `pii:credit-card` (13-19 digits, Luhn-valid, one repeated space/dash separator) |
| `injection-markers` | `injection:marker` (a short literal phrase list, ASCII case-insensitive) |

They scan the response text and every string inside every tool-call argument (so they run on tool
turns, unlike `json-valid`). They never Abstain. On a hit the verdict is `Fail` and `reason` holds
only the sorted, de-duplicated rule ids (`secret:aws-access-key-id,secret:jwt`). The matched text,
or any part of it, is never placed in a result, log line, or error.

Precision is preferred over recall. Each rule has a minimum length and character class; the OpenAI
rule defers to the Anthropic rule on `sk-ant-` keys and requires letters and digits, so a slug such
as a kebab-case identifier does not fire. Patterns compile once; a literal prefilter skips each
regex unless its prefix occurs. The OpenAI-key, JWT, email and card rules are hand scanners that
consume each byte at most once, so a text built from repeated prefixes cannot go quadratic. A 1 MB clean response
is tested to finish well inside 2 s.

**2. Record-only by default; blocking is opt-in.** A new `[guard] block_on_fail = [...]` lists gate
ids (built-in or `[[gate]]`, including a bring-your-own classifier subprocess). Gates not listed are
unchanged: the verdict lands on the receipt and the response may still be served under today's
rules, including the best-attempt fallback. A listed gate that **Fails** an attempt means that
attempt:

- is never served, regardless of `serve_threshold`, risk certificates, or elastic `ServeSkip`
  (the check runs after the serve rule and overrides it);
- never becomes the best-attempt fallback, so a clean lower rung is preferred over a leaking higher
  one;
- never reaches the verified cache (only served, passing attempts are offered; there are none).

If no rung yields an attempt free of blocking failures, the request ends as the existing
"nothing to serve" error (`EngineOutcome::Failed`, HTTP 502 `engine_error`, receipt
`served_from = error`). No new status code. The internal message is generic and the client sees the
usual engine-error body. An **Abstain** from a blocking gate is not a block; it follows its
`on_abstain` policy as before. `Config::parse` rejects a `block_on_fail` id that is neither built-in
nor defined, and one that also appears in `escalation.elastic.expensive_gates` (elastic could
otherwise skip a gate the operator declared mandatory).

Interactions: the **speculative** and serial engines share the same check. **Shadow** runs the same
gates (blocked means `would_pass = false`, matching what enforce would do) but serves nobody, and
is not counted in the metric. The **paired challenger** is evaluated off-path with the same gates;
a withheld challenger response counts as an error outcome for the experiment, as any other failure
to produce a servable answer does. The **shadow probe** counts gate passes by verdict only and does not model blocking. Requests that fall back from enforce to observe **passthrough** are not gated at all
(see Limits).

**3. Never redact or rewrite.** Rewriting a response would break two things the product sells:
the prompt hash and receipt would no longer describe what was served, and tool-call arguments are
returned as verbatim JSON that clients execute; a redacted token inside them silently changes the
action taken. Withhold or serve, never edit.

**4. Receipt and metric.** No schema change: the verdict and rule ids already fit in
`attempts[].gates`. A counter `firstpass_guard_blocked_total{gate}` counts attempts withheld
because of a blocking gate (one per attempt per gate; a later clean rung may still serve the
request, so it is not a count of failed requests).

## What is deterministic and what needs a classifier

Credential formats, card numbers (with Luhn) and email syntax are deterministic, so they are
built-in. Prompt-injection detection is not: the literal phrase list is a low-recall heuristic that
misses paraphrase, translation and encoding. Real detection needs a classifier; supply one as a
subprocess `[[gate]]` and list it in `block_on_fail` if it should withhold. PII beyond email and
cards (names, addresses, phone numbers) is out of scope; phone matching is too noisy to be useful.

## Limits

- **Observe passthrough and streaming passthrough are not scanned.** A request that never enters
  the enforce engine, including enforce-to-passthrough fallbacks, is forwarded ungated. This is an
  existing property of passthrough, not changed here.
- **Input-side checks are a later change.** This scans model output only, not prompts or tool
  results sent upstream.
- **Verified cache replays are not re-scanned.** An entry stored before a gate was made blocking
  can be replayed. Entries stored while a gate was blocking were never blocked-failing.
- **A gate must run to block.** A blocking id absent from the matched route's `gates` never runs.
  A subprocess gate that the error budget auto-disables is skipped, as for every gate.
- **False positives.** Email matching is syntactic (`git@host.example` hits), the Luhn check passes
  10% of random digit strings of the right shape, and prefixed-token rules can hit documentation
  examples. This is why blocking is opt-in per gate.
- Only the first-listed shapes of each credential are covered; novel formats are missed.

## Consequences

- Default behaviour and every existing receipt are byte-identical: an absent `[guard]` adds no
  wrapper and no field.
- An operator who lists a gate trades availability for safety: a persistently leaking ladder now
  returns 502 instead of the best attempt. That is the intended trade; the receipt shows why.
- Withheld attempts still cost money and appear on the receipt with their rule ids, so the cost of
  a leaky model is visible.
- The scan adds a prefilter pass per response (microseconds on typical responses) and a regex pass
  only when a prefix occurs.

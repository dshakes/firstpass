# ADR 0021 — Streaming while verifying (`stream = "window"`)

- **Status:** Accepted (2026-12-23); implemented in `feat/stream-window-2`.
- **Relates:** ADR 0011 (anytime-valid risk control), ADR 0014 (certified model selection),
  ADR 0015 (guard gates), ADR 0017 (virtual keys), ADR 0020 (session pinning).
- **Replaces:** a first attempt that was reviewed and not merged. Its defects are the test list
  in `crates/firstpass-proxy/tests/stream_window.rs`.

## Context

An enforced answer is generated whole, gated, then sent. A person watching a stream sees nothing until
the gates have run. `stream = "window"` was reserved for sending text earlier and rejected at parse,
because enforce mode had no streaming upstream call.

A gate judges a finished answer. Anything sent before the answer is finished was sent unjudged, and it
cannot be taken back. So this feature is a trade, and the trade has to be stated.

## Decision

On an `enforce` route with `stream = "window"`, a streaming client gets the answer text as it is
generated, except the last `stream_window_chars` characters. Those are held until the gates have run.

### What is promised

Let *served* mean "the client received any of this answer's text".

- **Buffered mode** (`buffer`, the default): no text of an answer is sent before its gates have run. The
  bound on the served-failure rate covers answers that passed and turned out wrong.
- **Window mode**: text can be sent before its gates have run. An answer whose prefix was sent and which
  then failed a gate **is a served failure**, whatever its score. No serve threshold can prevent one,
  because the text left before a score existed. The bound therefore covers *gate-passed answers that
  were wrong* plus *prefixes shown and then failed*. For the same models, gates and threshold that is a
  weaker promise than buffered mode.
- **What the held tail guarantees**: at least `min(stream_window_chars, length so far)` characters of
  the text received so far are unsent until the verdict. An answer no longer than the window is
  therefore never partly shown, and behaves as in buffered mode. It does not guarantee that the part
  that fails is in the tail.

### Outcomes

| What happened | Client | Receipt (`stream_window.outcome`) |
|---|---|---|
| (a) Gates pass | rest of the answer, normal end | `completed` |
| (b) A gate fails, nothing sent yet | escalation, as in buffered mode | `held` |
| (c) A gate fails after text was sent | the dialect's error event; never a second model's answer | `failed_after_release`, `served_from: best_attempt` |
| (d) The route runs a `[guard] block_on_fail` gate | the config is rejected at parse | — |
| (e) Upstream cut, or it ended without its final event | nothing sent: next rung. Text sent: error event | `upstream_cut`, never a pass |
| (f) Client disconnects | upstream call cancelled | `client_disconnected`, never a pass |

An answer the ladder would hand over without a pass, a refusal with `on_refusal = "serve"` or a paused
turn, is finished as buffered mode finishes it (`completed`).

For (c) the OpenAI stream ends with the `error` chunk and no `[DONE]`: `[DONE]` says the answer is
complete.

### Built on the enforce pipeline

There is no second serving path. The ladder walk makes one call differently: the first rung it calls
goes through `Provider::complete_windowed`, which reads the provider's event stream, assembles the same
response body the buffered call would have returned, and hands answer text to the window as it arrives.
Credentials, `[budget]` holds, virtual-key grants, prices, translation, gates, bookkeeping and the
receipt are the existing code. Text is rendered in the client's dialect by the renderer buffered
answers use, so a rung of the other dialect needs no special case.

- Only the first rung called can stream. Later rungs are buffered.
- Only text in the first content block is ever released early. When a tool call, thinking or anything
  else arrives, release stops until the verdict.
- A request that declares tools is buffered, since any answer to it may become a tool call. A tool call
  that nobody declared, arriving after text was sent, is a gate failure (c).

### What falls back to buffered

Requests that are not streaming; request bodies with a field outside a short list of ones known to be
safe (`tools`, `functions`, `logprobs`, `n > 1` and unknown fields are outside it); `/v1/responses` and
Gemini requests; `speculation > 0`; `@batch` rungs; Gemini, Bedrock and Vertex rungs; every rung after
the first; verified-cache replays; the retry after `condense`. The response header
`x-firstpass-stream-mode` says `window` only when the request was eligible, and the receipt has
`stream_window` only when the upstream actually streamed.

### Money

The reservation is taken before the call and settled from the receipt, as for any rung. A stream that
finished is priced from its reported usage at the ladder rung's price. When usage is unknown (cut,
cancelled, or never reported) the attempt is recorded at the call's worst case, the same figure the
caps reserved, and the receipt says `cost_estimated: true`. A virtual key is charged that figure once.

### Risk control

A `failed_after_release` answer is a resolved failure at once, with no feedback needed. It is fed to
adaptive conformal, and to the e-process with score 1.0: every candidate threshold is charged, because
none would have prevented it. `firstpass calibrate` and the
scorecard count it the same way (the scorecard lists it apart when its rate comes from the audit slice), and
`evals` prints it as its own line, since it is not a gate false accept. If
too many prefixes fail, no threshold is certified, which is the truth about that route. Later feedback
on such an answer is stored but not counted a second time.

These failures are counted always and other answers only when someone reports an outcome, so on a
route with sparse feedback the measured rate is biased upward.

The guardrail (ADR 0009) is **not** fed: by design it only sees outcomes from outside Firstpass, and its
reaction, demoting the route to `observe`, would send every answer ungated.

A cut or a disconnect is not a verdict on the answer and is not a served failure.

A session that promotes or pins on gate failure treats (c) as an escalation, so a client's retry starts
one rung higher instead of streaming the same failure again.

## Consequences

- Time to first text falls to roughly the time to generate `stream_window_chars` characters. Time to the
  end does not change. `stream_window.first_release_ms` records the first; `ttfb_ms` keeps its meaning,
  the time the verdict was ready.
- A slow client slows the upstream read. One that accepts nothing for 60 seconds is treated as gone.
- Clients must handle a stream that ends in an error after text. Most SDKs raise.
- Not run against a live provider.

## Alternatives considered

- **Continue with the next model's answer after a failure.** Two different answers spliced into one
  message, with no way for the client to tell. Rejected.
- **Gate the prefix while it streams.** The gates take whole answers. A `json-valid` prefix is not valid
  JSON. Rejected.
- **Allow `block_on_fail` and hope the tail holds the secret.** A blocking gate promises the text never
  leaves. Rejected at parse instead.
- **Relay the provider's own events.** Works only when rung and client share a dialect, and what the
  client sees could then differ from what the gates judged.

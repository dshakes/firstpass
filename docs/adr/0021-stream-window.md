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
  because the text left before a score existed. The bound therefore covers three kinds of answer:
  - *passed and turned out wrong*, as in buffered mode, when an outcome is reported;
  - *shown and then failed*: always a failure;
  - *shown and then abandoned* (the client left, or the upstream broke off, before a verdict): charged
    as a failure although nobody knows. People leave more often when the text is bad, so leaving these
    out would make the measured rate look better than it is.

  An abandoned answer cannot be judged instead: the call is cancelled, and gates take whole answers. For
  the same models, gates and threshold this is a weaker promise than buffered mode.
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
A call cancelled before the upstream answered never streamed, so it has no `stream_window`; its attempt
has the reason `client_disconnected` and the same worst-case cost.

Only a call that streams is cancelled when the client leaves. An `@batch` rung, or one whose provider has
no windowed client, is treated as in buffered mode. It gets `FIRSTPASS_DISCONNECT_GRACE_SECS`; the batch
is cancelled at the vendor and polled for its outcome in that time, because one already processed is
still billed. The rule for every path is the table in SPEC §8.4, "A client that hangs up".

A stream over 64 MiB is given up on (`upstream_cut`, reason `too_large`) and charged like any cut. The
buffered provider clients have no such limit.

### Risk control

A `failed_after_release` or shown-then-abandoned answer is charged at once, with no feedback needed: to
the e-process with score 1.0, so every candidate threshold is charged, because none would have prevented
it. `firstpass calibrate` charges both the same way. If too many prefixes fail, no threshold is
certified, which is the truth about that route. Later feedback on such an answer is stored but not
counted a second time.

`evals` and the scorecard count what is known. `failed_after_release` is in the scorecard's failure rate.
`shown_unjudged` is printed beside it and is in no rate.

**Adaptive conformal is not fed.** It raises the threshold on every failure, and here a higher threshold
causes failures: an answer that passed its gates and scored just under it ends in an error after text was
shown. Fed back, that ran to a threshold of 1.0 in a few requests with no feedback from anyone, and one
controller serves every route and tenant. It keeps learning from reported outcomes on other answers.

The same loop was looked for elsewhere:

- *E-process.* A charge multiplies every threshold's evidence by the same factor, so it can only withdraw
  certificates. The certified threshold can step up once to a stricter one that is still certified, and
  then to none, where the route's configured threshold applies. It cannot run away, and it recovers once
  enough good outcomes are reported.
- *Calibrate.* A charge is added at every threshold. That can move the result one step to a stricter
  threshold that is still feasible, and beyond that gives "no feasible threshold", not a high one. An
  operator applies the result by hand.
- *Session promotion and pinning.* A session starts one rung higher after a failure, as buffered mode
  would after escalating. It is held to that session, stops at the top rung, and promotion probes back
  down.
- *Bandit, predictor, drift alarm, gate health.* They see gate verdicts, which do not depend on the
  threshold, exactly as in buffered mode.

**The audit slice includes window answers.** Sessions are drawn before anything is generated, so a drawn
session's window failure is a failure in a random sample, and an answer shown and never judged is an
answer without an outcome, which keeps the estimate labelled as partial. Leaving window routes out was the
alternative. It would have reported a rate for the buffered routes under a name that says all served
answers. A session counts its first *labelled* answer, and window failures label themselves, so
unlabelled answers earlier in a session push the estimate up. Sessions with no outcome at all can push it
either way, which is why both reports say how many there are.

Changing `stream` or `stream_window_chars` on a reload resets what a change of gates resets: evidence
gathered while serving one way says nothing about the other.

The guardrail (ADR 0009) is **not** fed: by design it only sees outcomes from outside Firstpass, and its
reaction, demoting the route to `observe`, would send every answer ungated.

A cut or a disconnect with nothing shown is not a served answer and is charged nowhere.

A session that promotes or pins on gate failure treats (c) as an escalation, so a client's retry starts
one rung higher instead of streaming the same failure again.

## Consequences

- Time to first text falls to roughly the time to generate `stream_window_chars` characters. Time to the
  end does not change. `stream_window.first_release_ms` records the first; `ttfb_ms` keeps its meaning,
  the time the verdict was ready.
- A slow client slows the upstream read. One that accepts nothing for 60 seconds, at the end of the
  answer as well as during it, is treated as gone and its virtual key's slot is freed.
- Leaving early is charged the worst case, which is usually more than the provider bills. Callers who
  share a budget can use it up that way.
- `released_chars` counts what the client's connection took when the client left, otherwise what was
  queued for it before the verdict. Neither proves a person saw it.
- Clients must handle a stream that ends in an error after text. Most SDKs raise.
- Run by hand against Anthropic and OpenAI (2026-12-23); not under load.

## Alternatives considered

- **Continue with the next model's answer after a failure.** Two different answers spliced into one
  message, with no way for the client to tell. Rejected.
- **Gate the prefix while it streams.** The gates take whole answers. A `json-valid` prefix is not valid
  JSON. Rejected.
- **Allow `block_on_fail` and hope the tail holds the secret.** A blocking gate promises the text never
  leaves. Rejected at parse instead.
- **Relay the provider's own events.** Works only when rung and client share a dialect, and what the
  client sees could then differ from what the gates judged.

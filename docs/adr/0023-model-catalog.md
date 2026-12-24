# ADR 0023 — A bundled, dated model catalog

- **Status:** Proposed (2026-12-23).
- **Relates:** SPEC §8.4 (config), §9.1 (receipts), ADR 0017 (virtual keys).

## Context

Every ladder rung must resolve to a price, or the config is refused at parse. That rule stays: an
unpriced rung records a false `$0.00` and leaves `[budget]` caps with nothing to count. The built-in
table knew 8 models, as Rust literals with no source and no date, so naming nearly any other model
meant writing a `[[price]]` block. Checked against the vendors' pages on 2026-12-23, several of the 8
were wrong, and nothing on a receipt said where its price came from.

## Decision

1. **The catalog is a data file**, `crates/firstpass-core/data/model-catalog.json`, compiled in. Each
   entry has the vendor's published rates, limits, the `source` page and the `as_of` day it was read.
   Core parses it with no network and no clock.
2. **Precedence: an operator's `[[price]]` block, then the catalog, then refusal at parse.** A
   suffixed rung (`@low`, `@batch`) follows the same order through its base model. A `[[price]]` block
   that omits a cache multiplier or `context_window` keeps the catalog's.
3. **The receipt says which applied.** `price_sources` maps a model to `operator` or `catalog:<date>`.
   An enforce receipt names every rung of the ladder, which covers the model the savings baseline is
   priced at; a passthrough receipt names the model it was billed as. It is inside the hash and absent
   when empty, so earlier receipts keep their hashes.
4. **Age is judged by the proxy, which has a clock.** `firstpass doctor` and startup warn when a
   configured model's catalog price was read more than 90 days ago, or carries a `note`.
5. **The proxy never fetches prices.** A maintainer refreshes the file and the diff is reviewed
   ([runbook](../runbooks/model-catalog.md)).
6. **An unpublished rate is not guessed.** With no published cache price, cached tokens bill as plain
   input. A price that one rate and one long-prompt tier cannot express (it depends on the time of
   day, has more tiers, or a per-request fee) is left out, and the operator prices that model.

## Two entries held at a value known to be wrong

| Model | Shipped before, and still | Vendor's page, 2026-12-23 |
|---|---|---|
| `anthropic/claude-sonnet-5` | $3 in, $15 out | $2 in, $10 out |
| `anthropic/claude-opus-4-8` | $15 in, $75 out | $5 in, $25 out |

The benchmark scorecard prices its simulated ladder with this table. With the vendor's rates its
simulated cost per success against always-top goes from -65% to -47%, which its own check rejects as
a regression. Correcting a published number is a decision for a maintainer, not a side effect of
adding a catalog. Until it is made, both entries carry a `note`, so `doctor`, startup and
`firstpass models check` say so. **Receipts for these two models overstate cost, and savings measured
against opus are overstated too,** unless a `[[price]]` block gives the real rate. To close it:
correct the two entries, then either regenerate the scorecard or give the benchmark its own frozen
prices.

## Consequences

- A receipt records where a price came from, not the rates. With the date and the released binary's
  catalog an auditor can look them up; for `operator` they need the operator's config.
- Models used by a judge or consistency gate are priced by the same rule but are not in
  `price_sources`.
- An older `firstpass verify` drops fields it does not know before hashing, and reports a chain with
  `price_sources` in it as tampered. Auditors upgrade first.
- Paths that refuse an unpriced model (virtual keys, embeddings) now accept every catalog model. Key
  allow-lists and spend caps apply as before.
- Catalog context windows feed the pre-flight fit check, so a request too large for a rung now skips
  it without `context_window` being set.
- List prices only: batch is the existing 0.5x; regional uplifts, priority tiers, audio input and
  cache storage are not modelled.

## Alternatives

- **Fetch prices at run time.** Current, but the proxy would call a third party unasked, and two
  receipts a minute apart could use different prices with no reviewed change between them.
- **Drop the built-in prices.** No stale price is possible, but every user writes blocks by hand, and
  a hand-copied price has no source or date either.

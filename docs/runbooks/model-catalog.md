# Runbook: refreshing the model catalog

The bundled prices are `crates/firstpass-core/data/model-catalog.json`: one entry per line, sorted by
model ([ADR 0023](../adr/0023-model-catalog.md)). The proxy never fetches them. Refresh before a
release, and at least every 90 days, when `firstpass doctor` starts to warn.

## OpenRouter entries

```bash
curl -fsS https://openrouter.ai/api/v1/models -o /tmp/openrouter.json     # public, no key
scripts/refresh-openrouter-catalog.py --self-test
scripts/refresh-openrouter-catalog.py --input /tmp/openrouter.json --as-of "$(date -u +%F)"
```

The script replaces the `openrouter/` entries only, and the same input gives the same bytes. It skips
what the catalog cannot express: aliases that move between models, batch variants, routers with no
fixed price, models with output other than text, per-request fees, prices that depend on the time of
day, and more than one long-prompt tier.

## Every other vendor

By hand, from the vendor's own page. Open each entry's `source`, compare, edit the entry, and set
`as_of` to the day you read it. Never write a price from memory or from a third party's table. If a
page cannot be read, leave the entry and its date alone.

- Rates are USD per 1,000,000 tokens. Leave out a cache rate the vendor does not publish.
- `long_context_threshold` is the largest prompt still billed at the base rates.
- `context_window` counts input plus output.
- `note` is for what a user must know. `doctor` prints it as a warning.
- Entries whose `note` gives an end date are due then: the Google Flash prices, and OpenRouter's
  copies of them, change on 2027-01-01.

## Check

```bash
cargo test -p firstpass-core catalog        # parses, sorted, no duplicates, priced, sourced, dated
cargo test -p firstpass-proxy --lib models  # the counts in README.md and the providers guide
cargo run -q --release -p firstpass-bench -- --suite --check docs/benchmarks/scorecard.json
```

If the scorecard check fails, a price the benchmark uses has changed. Regenerate both scorecard files in
the same change, update every page that quotes them, and add a row to Corrections in
`docs/benchmarks/README.md` for each artifact whose costs no longer hold. Never keep an old price to
keep an old number. If a figure got worse, CI's comparison with the base branch fails: explain it in the PR.

Read the diff before committing. A price that moved by more than half is as likely to be a changed
page layout or unit as a new price.

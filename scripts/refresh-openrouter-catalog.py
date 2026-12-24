#!/usr/bin/env python3
"""Regenerate the `openrouter/...` entries of the bundled model catalog (ADR 0023).

    scripts/refresh-openrouter-catalog.py                       # fetch, dated today (UTC)
    scripts/refresh-openrouter-catalog.py --input models.json --as-of 2026-12-23
    scripts/refresh-openrouter-catalog.py --self-test

For maintainers. The proxy never runs this and never fetches prices. Other vendors' entries are
left exactly as they are. The same input and date always write the same bytes, so a refresh is a
diff to review. Runbook: docs/runbooks/model-catalog.md. Standard library only; no key needed.
"""

import argparse
import datetime
import json
import pathlib
import sys
import urllib.request
from decimal import Decimal

SOURCE = "https://openrouter.ai/api/v1/models"
CATALOG = pathlib.Path(__file__).parent.parent / "crates/firstpass-core/data/model-catalog.json"
RATES = {
    "input_per_mtok": "prompt",
    "output_per_mtok": "completion",
    "cache_read_per_mtok": "input_cache_read",
    "cache_write_per_mtok": "input_cache_write",
    "cache_write_1h_per_mtok": "input_cache_write_1h",
}


def per_mtok(per_token: str):
    """USD per token, as a decimal string, to USD per million tokens."""
    value = Decimal(per_token) * 1_000_000
    return int(value) if value == value.to_integral() else float(value)


def skip_reason(model: dict):
    """Why one flat price (plus one long-prompt tier) would misstate this model, or None."""
    price = model["pricing"]
    tiers = price.get("overrides", [])
    if model["id"].startswith("~"):
        return "moving alias: its price changes with its target"
    if model["id"].endswith(":batch"):
        return "batch variant"
    if Decimal(price["prompt"]) < 0 or Decimal(price["completion"]) < 0:
        return "router: the price depends on the model it picks"
    if model["architecture"]["output_modalities"] != ["text"]:
        return "does not answer in text only"
    if Decimal(price.get("request", "0")) != 0:
        return "charges per request"
    if price.get("internal_reasoning", price["completion"]) != price["completion"]:
        return "reasoning tokens have their own price"
    if any("utc_start" in t or "utc_days" in t for t in tiers):
        return "price depends on the time of day"
    if any(set(t) - {"min_prompt_tokens"} - set(price) for t in tiers):
        return "tier with an unknown rate"
    if len(tiers) > 1:
        return "more than one long-prompt tier"
    return None


def entry(model: dict, as_of: str) -> dict:
    price = model["pricing"]
    out = {"model": "openrouter/" + model["id"]}
    out.update({ours: per_mtok(price[theirs]) for ours, theirs in RATES.items() if theirs in price})
    for tier in price.get("overrides", []):
        # `min_prompt_tokens` is the first size billed at the tier; ours is the last size that is not.
        out["long_context_threshold"] = tier["min_prompt_tokens"] - 1
        out["long_context_input_per_mtok"] = per_mtok(tier["prompt"])
        out["long_context_output_per_mtok"] = per_mtok(tier["completion"])
    if model.get("context_length"):
        out["context_window"] = model["context_length"]
    if model["top_provider"].get("max_completion_tokens"):
        out["max_output"] = model["top_provider"]["max_completion_tokens"]
    return out | {"source": SOURCE, "as_of": as_of}


def render(entries: list) -> str:
    """One entry per line, sorted by model, so a refresh reads as a line diff."""
    lines = [json.dumps(e, separators=(", ", ": ")) for e in sorted(entries, key=lambda e: e["model"])]
    return "[\n" + ",\n".join(lines) + "\n]\n"


def self_test() -> None:
    base = {
        "id": "a/b",
        "architecture": {"output_modalities": ["text"]},
        "context_length": 1000,
        "top_provider": {"max_completion_tokens": 100},
        "pricing": {
            "prompt": "0.0000003",
            "completion": "0.000015",
            "input_cache_read": "0.00000003",
            "overrides": [{"min_prompt_tokens": 200, "prompt": "0.0000006", "completion": "0.00003"}],
        },
    }
    assert skip_reason(base) is None
    got = entry(base, "2026-01-02")
    assert got["input_per_mtok"] == 0.3 and got["output_per_mtok"] == 15, got
    assert got["long_context_threshold"] == 199 and got["long_context_output_per_mtok"] == 30, got
    for change in (
        {"id": "~a/b"},
        {"id": "a/b:batch"},
        {"architecture": {"output_modalities": ["text", "image"]}},
        {"pricing": base["pricing"] | {"prompt": "-1"}},
        {"pricing": base["pricing"] | {"request": "0.1"}},
        {"pricing": base["pricing"] | {"internal_reasoning": "0.1"}},
        {"pricing": base["pricing"] | {"overrides": [{"utc_start": 0, "prompt": "1", "completion": "1"}]}},
        {"pricing": base["pricing"] | {"overrides": base["pricing"]["overrides"] * 2}},
    ):
        assert skip_reason(base | change), change
    assert render([got, got | {"model": "a"}]).index('"a"') < render([got, got | {"model": "a"}]).index('"openrouter')
    print("ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--input", type=pathlib.Path, help="a saved API response instead of fetching")
    parser.add_argument("--as-of", help="YYYY-MM-DD the response was fetched; required with --input")
    parser.add_argument("--catalog", type=pathlib.Path, default=CATALOG)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.input and not args.as_of:
        parser.error("--input needs --as-of: the date the response was fetched")
    if args.input:
        raw = args.input.read_text()
    else:
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            raw = response.read()
    as_of = args.as_of or datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    datetime.date.fromisoformat(as_of)

    fetched, skipped = [], {}
    for model in json.loads(raw)["data"]:
        if why := skip_reason(model):
            skipped.setdefault(why, []).append(model["id"])
        else:
            fetched.append(entry(model, as_of))
    if not fetched:
        sys.exit("no usable models in the response; catalog not written")
    kept = json.loads(args.catalog.read_text())
    kept = [e for e in kept if not e["model"].startswith("openrouter/")]
    args.catalog.write_text(render(kept + fetched))
    print(f"openrouter: {len(fetched)} entries as of {as_of}; {len(kept)} entries of other vendors kept")
    for why, ids in sorted(skipped.items()):
        print(f"skipped {len(ids)} ({why}): {', '.join(sorted(ids)[:5])}{' ...' if len(ids) > 5 else ''}")


if __name__ == "__main__":
    main()

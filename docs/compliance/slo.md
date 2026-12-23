# The Firstpass served-failure SLO

Firstpass can state a **served-failure rate** with a statistical bound and a live gauge. This
document states the bound and its conditions precisely enough to write into an SLA.

## The guarantee

> Of the requests Firstpass **serves** (i.e. an output cleared the gate at or above the serve
> threshold), no more than **α** are wrong, at confidence **1 − δ**, for a threshold calibrated
> with `--method ltt` on labelled outcomes exchangeable with the traffic served.

The default `conformal` method adds a Hoeffding slack at each candidate threshold without a
multiple-testing correction, so quote the confidence level for `ltt`.

- **α** (target served-failure rate) and **δ** (confidence) are yours to set. The published
  benchmark uses α = 0.10, δ = 0.05. On 974 real MBPP tasks served failure was 7.7%, measured on
  the set used to calibrate, not held out ([artifact](../benchmarks/mbpp-live-base.txt),
  [correction](../benchmarks/README.md#corrections)).
- **Distribution-free** means no assumption about the shape of the distribution. It does assume
  the calibration outcomes look like the traffic served; drift breaks that.
- "Wrong" is defined by the outcome labels you calibrate and report with. A label source that
  is weaker than your quality bar weakens the statement by the same amount.

## How it is set, and how it holds under drift

1. **Calibrate** the serve threshold from your own labeled receipts:
   `firstpass calibrate --method ltt` gives the distribution-free, finite-sample
   (risk-controlling) threshold and reports the gate's observed false-accept rate at that
   point.
2. **Enforce** at that threshold (`serve_threshold` in config).
3. **Track it live**: `[escalation.adaptive]` runs adaptive conformal inference against the
   realized-served-failure gauge, nudging the threshold toward a long-run served-failure rate of
   α as traffic drifts. That is not a bound on any one window. Two Prometheus gauges make it observable:
   `firstpass_serve_threshold` and `firstpass_realized_served_failure`.

## Making it contractual

- **Instrument the SLO**: alert when `firstpass_realized_served_failure` exceeds
  `firstpass_served_failure_target` (the shipped
  [alert rules](../../deploy/observability/firstpass-alerts.yml) do this, and the
  [Grafana dashboard](../../deploy/observability/grafana-firstpass.json) plots both).
- **Check after the fact**: the decisions are in hash-chained receipts an auditor can verify
  (`firstpass export` + `firstpass verify`, see [receipt-audit.md](receipt-audit.md)). The
  outcomes reported to `/v1/feedback` that the rate is computed from are stored beside the
  chain, not in it, so verification does not cover them.

## Honest limits

- The bound is only as meaningful as the gate. A gate that rubber-stamps everything yields a
  vacuous guarantee; `calibrate --method ltt` surfaces the false-accept rate precisely so this
  cannot hide.
- Calibration needs enough labeled outcomes to be feasible; below that, `calibrate` reports
  infeasible rather than inventing a threshold.
- An imperfect verifier over-optimizes if you sample without bound — sample counts are capped,
  by design (see the roadmap's verifier-imperfection rails).

# Scenario Measurement Specification

**Schema version:** `measurement_v1`

This specification defines deterministic, point-in-time evaluation of XAU/USD price scenarios. It is a research and paper-testing contract, not an authorization to execute live trades.

## 1. Point-in-time rule

For a scenario with `as_of = T`, every input used to create or calibrate the scenario must be timestamped no later than `T`. Data after `T` may only be used to resolve the scenario outcome after its forecast horizon has elapsed.

The registry preserves the original scenario and input fingerprints. Outcome records are append-only observations of what happened later.

## 2. Horizon resolution

The horizon is resolved in trading observations using the existing deterministic mapping:

- `daily`: 1 observation
- `monthly`: 21 observations
- `3m`: 63 observations
- `6m`: 126 observations
- `12m`: 252 observations

The endpoint is the close at the `bars`-th future observation after the anchor observation.

## 3. Outcome metrics

For an anchor close `A`, scenario bounds `L` and `H`, and endpoint close `Y`:

- `endpoint_hit`: `L <= Y <= H`.
- `range_width_pct`: `(H - L) / A * 100`.
- `implied_midpoint_return_pct`: `(((L + H) / 2) / A - 1) * 100`.
- `realized_endpoint_return_pct`: `(Y / A - 1) * 100`.
- `midpoint_error_pct`: realized endpoint return minus implied midpoint return.
- `abs_midpoint_error_pct`: absolute midpoint error.

For `path_definition = close_only`, `path_hit` is true when at least one future close in the horizon is inside `[L, H]`.

`envelope_hit` is true when the observed future close minimum is at least `L` and the observed future close maximum is at most `H`. It is a strict secondary measure and must not replace endpoint coverage.

## 4. Interval score

The primary interval score is calculated on returns, not raw prices. Let `l`, `h`, and `y` be the lower bound, upper bound, and endpoint return in decimal units, and let `alpha = 0.20`:

```text
score = (h - l)
        + (2 / alpha) * (l - y) if y < l
        + (2 / alpha) * (y - h) if y > h
```

Only one penalty branch applies. Lower scores are better. The raw-price score may also be stored for interpretability, but price and return scores must not be compared as if they were the same metric.

## 5. Probabilistic interpretation

A scenario interval may declare a `nominal_coverage` such as `0.80`, but this is an assertion to be tested, not a calibrated probability. Actual coverage is estimated only from resolved historical scenarios and must be shown with sample size and uncertainty.

Coverage calibration should later be evaluated at multiple nominal levels, such as 50%, 70%, 80%, 90%, and 95%.

## 6. Aggregation and uncertainty

Every binary rate must include:

- `successes`
- `n`
- `rate`
- 95% Wilson lower and upper bounds
- `sample_reliability`

Reliability states:

- `BLOCKED`: `n < 10`
- `PRELIMINARY`: `10 <= n < 30`
- `USABLE`: `30 <= n < 100`
- `STRONGER_EVIDENCE`: `n >= 100`

No rate is evidence of future success by itself. Small or dependent samples require additional caution.

## 7. Versions and lineage

Every registry and outcome record must retain:

- `schema_version`
- `metric_version`
- `evaluator_version`
- `price_sha256` when available
- anchor and resolution dates
- path definition

Changing a definition requires a new version and a separately labelled report; historical values must not be silently rewritten.

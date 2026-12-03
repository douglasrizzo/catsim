---
title: Let WarmLikelihoodEstimator report irtlib's corrected and sandwich standard errors
kind: feature
status: ready
priority: 3
effort: S
blocked_by: []
raised_by: [technique-wave report on the WLE standard error]
---

# Let WarmLikelihoodEstimator report irtlib's corrected and sandwich standard errors

## Problem

`WarmLikelihoodEstimator` always reports the Fisher standard error, $1/\sqrt{I(\hat{\theta})}$.
The WLE has no single standard error: irtlib's `weighted_likelihood` offers three formulas through
its `se` argument (`irtlib.ability.WleStandardError`):

- `"fisher"`: Warm's (1989) asymptotic variance, catR's default;
- `"corrected"`: $1/\sqrt{I - F}$, the curvature mirt's numerical Hessian gives on items without
  guessing or slipping;
- `"sandwich"`: Magis's (2016, Equation 19), catR's `sem.type = "new"`.

The three agree from about 20 items on, but not on short tests, and catsim's stoppers read the
standard error. So the formula changes how long a test runs under a standard-error stopper. A
researcher cannot compare a WLE-based test with one that used another formula, or study the
formula's effect.

## Evidence

- irtlib's Weighted Likelihood page measured each formula against the WLE's spread at a known
  ability (2026-11-24). At 5 items, `"fisher"` overestimates the error by 10% under the 2PL and by
  28% under the 3PL, so a standard-error stopper runs a few items longer than needed. `"corrected"`
  roughly halves that gap. `"sandwich"` is closest under the 3PL but underestimates the error by 8%
  under the 2PL, which would stop tests too early.
- The same page found `"corrected"` undefined, NaN, where $I - F < 0$. That happened on 13 of 3,920
  sets of responses (0.4% of their probability) on random 3PL tests of 2 to 8 items, and on none of
  4,560 on 2PL tests.
- Raised in the report on the technique wave, 2026-12-03. The maintainer decided the same day to
  expose the option.

## What catsim has now

- `WarmLikelihoodEstimator(tol=1e-6, bounds=(THETA_MIN_EXTENDED, THETA_MAX_EXTENDED))` in
  `src/catsim/estimation/wle.py`. It calls `ability.weighted_likelihood` without `se`, so it gets
  irtlib's default, `"fisher"`. Its `estimate` docstring states that formula.
- The irtlib commit catsim pins (`pyproject.toml`) already has `WleStandardError` and the `se`
  argument.
- `catsim.Estimate` rejects a standard error that is not positive, NaN included: `Estimate` in
  `src/catsim/context.py` calls `_check_se`, from `src/catsim/checks.py`. A NaN from `"corrected"`
  would raise a `ValueError` mid-simulation.
- The WLE technique page (`sphinx/api/techniques/estimation/warm-wle.md`) states the Fisher
  standard error in its Definition, its Behavior and Comparison section and Guarantee 6. Its catR
  dropdown names catR's `sem.type` settings.

## Proposal

- `WarmLikelihoodEstimator(tol, bounds, se="fisher")`: `se` takes a `WleStandardError` or its
  value, imported from `irtlib.ability` (catsim re-exports nothing of irtlib's), and is passed to
  irtlib. The repr names it.
- With `"corrected"` undefined ($I - F < 0$), the estimate reports the Fisher standard error,
  $1/\sqrt{I}$, and the docstring and the page say so (Open Question 1).
- The technique page links irtlib's comparison of the three formulas rather than repeating it
  (one home per topic). It states their effect on a standard-error stopper and adds the matching
  catR settings to the dropdown.

## Tests

- Each formula's standard error equals irtlib's `weighted_likelihood` with the same `se`, on the
  same responses, bit for bit.
- `"sandwich"` matches catR 3.17's `semTheta(..., method = "WL", sem.type = "new")` in catsim's
  recorded parity contexts. That needs a recorded value in `tests/parity/catr/`.
- A 3PL session where $I - F < 0$, found by enumerating the responses to a few items as irtlib's
  measurement did, gives the Fisher standard error under `"corrected"` and raises nothing.
- A standard-error stopper ends the same session at different lengths under `"fisher"` and
  `"sandwich"` on a short 3PL test. A hand-picked case shows the formula reaches the stopper.

## Open Questions

1. **A `"corrected"` standard error that does not exist:**
   - (a) fall back to the Fisher standard error;
   - (b) report `math.inf`, which keeps a standard-error stopper running and leaves an infinite
     standard error in a fixed-length test's results;
   - (c) raise, which ends a simulation on 0.4% of short 3PL sessions;
   - (d) offer only `"fisher"` and `"sandwich"`, catR's two.

   The card assumes (a). Fisher is the formula the corrected one corrects, and catR's default.
2. **The default:** `"fisher"` (assumed), which keeps every seeded result unchanged and matches
   catR's default.

## References

- Magis, D. (2016). Efficient standard error formulas of ability estimators with dichotomous item
  response models. *Psychometrika*, 81(1), 184–200. https://doi.org/10.1007/s11336-015-9443-3.
- Warm, T. A. (1989). Weighted likelihood estimation of ability in item response theory.
  *Psychometrika*, 54(3), 427–450. https://doi.org/10.1007/BF02294627.

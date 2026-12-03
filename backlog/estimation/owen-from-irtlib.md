---
title: Take Owen's sequential estimate from irtlib
kind: maintenance
status: blocked
priority: 3
effort: S
blocked_by: []
raised_by: [technique-wave report on the Owen estimator]
---

# Take Owen's sequential estimate from irtlib

**Blocked** by irtlib's card
[`estimation/owen-sequential-bayes`](https://github.com/douglasrizzo/irtlib/blob/dev/backlog/estimation/owen-sequential-bayes.md),
which adds Owen's estimate to `irtlib.ability`. On 2026-12-03 the maintainer decided that irtlib
does that work first, then catsim calls it.

## Problem

`OwenEstimator` is the one catsim estimator whose mathematics is catsim's. It chains irtlib's EAP
estimate of one response at a time on local grids that it places itself. Its definition, standard
error and computation live on catsim's technique page, where every other estimator's live on
irtlib's method page (ADR-0024). That took exceptions in three places:

- ADR-0024: a Decision bullet on the order of the responses, and an Alternatives entry that rejects
  Owen's estimator in irtlib;
- the documentation charter (`sphinx/AGENTS.md`): "Where a formula lives", and the map's row for an
  estimator's definition;
- the estimator's page, which holds a Definition and a Computation that no other catsim estimator
  page has.

The Alternatives entry rejected the move because Owen's estimate depends on the order in which the
items were given, while irtlib estimates fixed forms. A fixed form is also given in an order, so the
column order of irtlib's response matrix can carry it. One owner then validates the formula once.

## Evidence

On 2026-12-03, 100 examinees per ability took 30-item maximum-information tests driven by EAP on a
generated 300-item bank, then were scored by both estimators on the same responses. Near the middle
of the scale the two were about as accurate, and each standard error matched its error. Owen's mean
standard error understated its root mean squared error at $\theta = -2.5$ on a 3PL bank, 0.22
against 0.52, where EAP's were 0.32 and 0.35. It also understated it at $\theta = \pm 2.5$ on a 2PL
bank, 0.20 against 0.27 and 0.26. At $\theta = 2.5$ on the 3PL bank it overstated it, 0.29 against
0.26. This is expected of the method rather than a defect: each update replaces the posterior, which
is skewed at the extremes, by a normal distribution. Weiss and McBride (1984) found the estimates
drawn toward the prior's mean. The tests had a fixed length. A standard-error stopper that reads an
understated standard error would end tests early where it is understated, an inference these runs
did not measure.

## What catsim has now

- `OwenEstimator(prior_mean=0.0, prior_sd=1.0, n_nodes=21, half_width=5.0)` in
  `src/catsim/estimation/bayesian.py`. `estimate` replays the session's responses from the prior
  through `_update`, which calls `ability.expected_a_posteriori` on grids that `_first_grid` and
  the recentring loop place (`_MAX_GRIDS`, `_MAX_WIDTH_RATIO`, `_MIN_SD`, `_MIN_LOCAL_NODES`). It
  keeps the estimate within the extended ability scale.
- `TestOwenEstimator` in `tests/test_estimation.py` checks the updates against chained exact
  integrals (`_owen_moments`), closed forms and the order of the responses.
- The technique page, `sphinx/api/techniques/estimation/owen-estimator.md`, holds the Definition,
  the Computation and its accuracy measurements.

## Proposal

Once irtlib's function is merged and catsim pins that commit (ADR-0024):

1. `OwenEstimator.estimate` passes the session's responses, in administration order, and their
   items to irtlib's function, and returns the result through `_session_estimate`, like the other
   estimators. The private grid code and its constants go. The constructor keeps its parameters and
   defaults if irtlib's function takes the same settings, and checks only what irtlib does not
   check (ADR-0009). catsim keeps the estimate within $[-6, 6]$ (ADR-0018), as it does for every
   estimator.
2. The tests of the update's mathematics move to irtlib with the function. catsim keeps the session
   tests: the estimate with no item, the order of the responses through a session, the estimate
   within the scale, the repr and pickling. One more test checks that the estimate equals irtlib's
   function on the session's responses.
3. The technique page keeps the motivation, the behaviour in a test and the guarantees, and links
   irtlib's method page for the definition and the computation. The behaviour section gains where
   Owen's standard error understates its error (Evidence).
4. ADR-0024 loses the Alternatives entry and the Decision bullet's clause on Owen. catsim still
   passes the responses in the order given, as every estimator does. The charter loses its two
   exceptions. The stored irtlib inventory is refreshed with the command in `CONTRIBUTING.md`.

## Tests

- Before and after the move, the estimates, standard errors and evaluation counts of the current
  test contexts are identical to rounding. Record them before the change, as the MEPV PR recorded
  78 outputs of the posterior selectors.
- The session tests above still pass, and the estimator stays picklable.

## References

- Weiss, D. J., & McBride, J. R. (1984). Bias and information of Bayesian adaptive testing.
  *Applied Psychological Measurement*, 8(3), 273–285. https://doi.org/10.1177/014662168400800303.
  Open copy: https://hdl.handle.net/11299/107561.

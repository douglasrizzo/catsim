# Warm Weighted Likelihood Estimator

:Class: {py:class}`catsim.estimation.WarmLikelihoodEstimator`
:Sources: {cite:t}`Warm1989`

## Motivation

Maximum-likelihood estimates are biased outward on short tests, which is exactly
the regime encountered in early CAT administration. Warm's weighted likelihood
estimator corrects that first-order bias while staying close to MLE in cost and
asymptotic precision.

This makes WLE a pragmatic upgrade path from plain MLE: it keeps the same basic
optimization workflow, avoids quadrature, and is specifically motivated by the
short-test behavior that matters most in adaptive testing.

## Definition

The estimate is irtlib's weighted likelihood estimate within `bounds`,
{py:func}`irtlib.ability.weighted_likelihood`: the root of Warm's modified score equation, the
maximum of the likelihood times a weight that cancels the maximum likelihood estimate's first-order
bias, found to within `tol`. Where the equation has several roots in the bounds, as can happen with
guessing, the estimate is the maximum with the largest weighted likelihood; where the modified score never
changes sign, it is the bound the score points to. Its standard error is the Fisher standard error at
the estimate, $1/\sqrt{I(\hat{\theta})}$, infinite where the information is 0. irtlib's
{external+irtlib:doc}`Weighted Likelihood <methods/ability/wle>` page defines the equation, the
search and the choice of standard error. With no administered item, the estimate and its standard
error are the session's, unchanged.

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default
     - Description
   * - ``tol``
     - ``1e-6``
     - Absolute tolerance of the Brent root refinement. Must be positive.
   * - ``bounds``
     - ``(THETA_MIN_EXTENDED, THETA_MAX_EXTENDED)``
     - Search range of the estimate. Must be finite, with the lower bound below the upper one.
```

## Behavior and Comparison

On short tests the Fisher standard error overestimates the WLE's error, which irtlib's Weighted
Likelihood page measures. That is conservative: a standard-error stopper runs a few items longer than
needed.

:::{dropdown} Comparison with catR

The estimator is catR's `thetaEst` with `method = "WL"`, and its standard error
is that of catR's `semTheta` with its default `sem.type = "classic"`, which
catR has given the WLE since version 3.0, because the corrected formula sometimes
led to mathematical problems ([catR's
NEWS](https://github.com/cran/catR/blob/master/NEWS)); its `sem.type = "new"` is
the sandwich formula of {cite:t}`Magis2016`. irtlib's parity tests compare the
estimate with catR's on fixed responses, as irtlib's
{external+irtlib:doc}`Weighted Likelihood <methods/ability/wle>` page says. With
`bounds=(-4, 4)`, catR's default range, catsim's parity tests
({doc}`ADR-0020 </adr/0020-catr-as-the-reference>`) find the same estimates and
standard errors in whole tests on recorded responses under MFI, bOpt and MLWI
selection, with one departure, which they keep as an expected failure.

When the modified score has several roots in the range, catR's `uniroot` returns
whichever root its search converges to, and catsim the one of largest weighted
likelihood (see Definition); no setting makes catsim follow catR. Two items
with guessing, one answered correctly and the other incorrectly, can give three
roots, two maxima and a minimum: on one such pattern, a case of irtlib's parity
tests, catR returns −0.59 and catsim 0.66. In a whole test with MLWI selection,
the roots after the first two items are −0.44, 0.63 and 0.84, and catR returns
0.84 and catsim −0.44; the test's items are the same in both, and the estimates
agree again from the third response on.
:::

## Guarantees

1. Every interior estimate is a root of the modified score equation, including for items with guessing.
2. For items without guessing or slipping, the estimate maximizes the likelihood under a Jeffreys prior.
3. The estimate is finite and inside the search interval for any responses, including
   all-correct and all-incorrect patterns where the MLE diverges.
4. Relative to a finite MLE, the WLE is pulled toward the abilities at which the administered items are most informative.
5. On a short test without guessing, the exact expected bias (by enumeration of every possible set of responses)
   is small, and smaller than the MLE's first-order bias wherever that bias is
   non-negligible. With guessing and few items, the WLE at low ability is pulled upward, toward
   the items, so no unconditional bias guarantee is made for that case.
6. The standard error is the Fisher standard error at the returned estimate, or `math.inf` where the information is 0.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.estimation.WarmLikelihoodEstimator
   :members:
   :show-inheritance:
```

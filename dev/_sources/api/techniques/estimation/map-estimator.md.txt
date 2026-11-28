# Maximum A Posteriori Estimator

:Class: {py:class}`catsim.estimation.MAPEstimator`
:Sources: {cite:t}`Bock1982`

## Motivation

MAP, also called the Bayes modal estimator, is the posterior mode: the
maximum-likelihood estimate with a prior added to the objective. The prior keeps
the estimate finite for all-correct and all-incorrect patterns, where the MLE
does not exist, while the computation stays a one-dimensional search like the
MLE's, with no quadrature grid.

It is not necessarily cheaper than EAP: {cite:t}`Bock1982{p. 432}` argue
the opposite for adaptive testing, since EAP's quadrature sums accumulate item by
item while MAP needs a new optimization after every response.

## Definition

The estimate is irtlib's maximum a posteriori estimate within `bounds`,
{py:func}`irtlib.ability.maximum_a_posteriori`: the ability that maximizes the prior density,
`log_prior`, times the likelihood of the responses to the administered items, found to within
`tol`. Its standard error is $1/\sqrt{I(\hat{\theta}) - (\log p)''(\hat{\theta})}$, the test
information plus the prior's negative curvature at the mode, infinite where that sum is not
positive. irtlib's {external+irtlib:doc}`Maximum A Posteriori <methods/ability/map>` page defines
both and describes the search, which under a prior from `normal_log_prior` is that of irtlib's
{external+irtlib:doc}`Maximum Likelihood <methods/ability/ml>` estimate. The evaluation count is irtlib's,
the number of evaluations of the log-posterior or of its derivatives.

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default
     - Description
   * - ``log_prior``
     - ``normal_log_prior(0, 1)``
     - Prior used to regularize the likelihood objective.
   * - ``tol``
     - ``1e-6``
     - Absolute tolerance of the refinement, in the ability scale.
   * - ``bounds``
     - ``(THETA_MIN_EXTENDED, THETA_MAX_EXTENDED)``
     - Search range for the penalized objective.
```

## Behavior and Comparison

The prior draws the estimate toward its center, most on short tests; irtlib's Maximum A Posteriori
page compares the estimate with the MLE and with EAP's.

:::{dropdown} Comparison with catR

The estimator is catR's Bayes modal estimator, `thetaEst` with `method = "BM"`,
and its standard error is that of catR's `semTheta`. With `bounds=(-4, 4)`,
catR's default range, and the matching prior, the parity tests
({doc}`ADR-0020 </adr/0020-catr-as-the-reference>`) find the same estimates and
standard errors on fixed responses, all-correct and all-incorrect ones
included, under a standard normal prior, a normal prior of mean 0.5 and standard
deviation 1.5 and a uniform prior on $[-3, 3]$, and in whole tests on recorded
responses under MFI, bOpt and MLWI selection. They find no departure. catR's
Jeffreys prior has no `log_prior` counterpart, since it depends on the
administered items.
:::

## Guarantees

1. The estimate is finite for all-correct and all-incorrect responses, because the prior keeps the objective bounded.
2. Under the 1PL and 2PL models with a normal prior, the MAP estimate lies between the prior mean and the MLE, so it is closer to the prior mean than the MLE.
3. Shifting the prior mean while holding the response data fixed shifts the MAP estimate in the same direction.
4. The estimate lies inside the prior's support.
5. The standard error is $1/\sqrt{I(\hat{\theta}) + 1/\sigma^2}$ with a normal prior of variance $\sigma^2$, the Fisher standard error with a uniform prior, and `math.inf` where the information plus the prior's negative curvature is not positive.
6. With no administered items, the estimate is the mode of the prior over the search range, to within `tol`.

## References

```{bibliography}
:filter: docname in docnames
```

:::{seealso}
{doc}`/api/techniques/estimation/eap-estimator`
:::

## API Reference

```{eval-rst}
.. autoclass:: catsim.estimation.MAPEstimator
   :members:
   :show-inheritance:
```

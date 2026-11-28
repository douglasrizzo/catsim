# Expected A Posteriori Estimator

:Class: {py:class}`catsim.estimation.EAPEstimator`
:Sources: {cite:t}`Bock1982`

## Motivation

EAP estimates ability by taking the mean of the posterior distribution rather
than the maximizer of a likelihood. In CAT practice this is attractive because
it always returns a finite value, even for all-correct or all-incorrect patterns
where the MLE does not exist, so no heuristic such as Dodd's is needed early in
the test; {cite:t}`Bock1982{p. 443}` conclude that it is stable at all
adaptive test lengths, including the first few items.

The posterior also gives the estimate's standard error, its standard deviation, at no extra cost,
and the precision stoppers judge it.

## Definition

The estimate is irtlib's expected a posteriori estimate,
{py:func}`irtlib.ability.expected_a_posteriori`: the mean of the posterior, the prior density
`log_prior` times the likelihood of the responses to the administered items, over the nodes of the
quadrature grid `grid`, an {py:class}`irtlib.quadrature.QuadratureGrid`. Its standard error is the
posterior standard deviation. irtlib's
{external+irtlib:doc}`Expected A Posteriori <methods/ability/eap>` page defines both, and its
{external+irtlib:doc}`Quadrature and Ability Priors <methods/models/quadrature>` page the grid and
the priors. With no administered item the posterior is the prior, so the estimate and its standard
error are the prior's mean and standard deviation on the grid.

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default
     - Description
   * - ``grid``
     - ``QuadratureGrid.uniform()``
     - Discrete integration grid used to approximate posterior moments.
   * - ``log_prior``
     - ``normal_log_prior(0, 1)``
     - Prior density on :math:`\theta`; changing it changes both shrinkage and zero-data behavior.
```

## Behavior and Comparison

The estimate depends on the prior and on the grid. By default the grid has 121 equally spaced nodes
on $[-6, 6]$, 0.1 apart, and the prior is $\mathcal{N}(0, 1)$. The grid is accurate while it
resolves the posterior, down to a posterior standard deviation of about 0.065, which takes a test
information of about 240; irtlib's Expected A Posteriori page measures it. Since that standard
deviation is the estimate's standard error, a precision stopper with a threshold below about 0.065
needs a finer grid than the default.

:::{dropdown} Comparison with catR

The estimator is catR's `thetaEst` with `method = "EAP"`, and its standard error
is that of catR's `semTheta`, the posterior standard deviation. catR integrates
by the trapezoid rule on its `parInt` grid, by default 33 nodes on $[-4, 4]$,
which halves the weights of the two end nodes; catsim's default grid has 121
equally weighted nodes on $[-6, 6]$
({doc}`ADR-0020 </adr/0020-catr-as-the-reference>`). A grid with catR's nodes and
weights reproduces catR's estimator:

```python
import numpy
from catsim.estimation import EAPEstimator
from irtlib.quadrature import QuadratureGrid

weights = numpy.full(33, 8 / 32)
weights[[0, -1]] /= 2
catr_eap = EAPEstimator(grid=QuadratureGrid(nodes=numpy.linspace(-4, 4, 33), weights=weights))
```

On such grids irtlib's parity tests find catR's estimates and standard errors,
to a relative $10^{-10}$, on fixed responses, as irtlib's
{external+irtlib:doc}`Expected A Posteriori <methods/ability/eap>` page says, and
catsim's parity tests find them in whole tests on recorded responses.
The simulations that check the randomized selectors against catR estimate with
this estimator too. They find no departure.
:::

## Guarantees

1. The estimate is finite for all-correct and all-incorrect responses.
2. The standard error is the posterior standard deviation on the grid.
3. Relative to a flatter prior, a centered normal prior produces stronger shrinkage of extreme short-test estimates toward the prior mean.

## References

```{bibliography}
:filter: docname in docnames

Wang1998
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.estimation.EAPEstimator
   :members:
   :show-inheritance:
```

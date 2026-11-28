# Maximum Likelihood Estimator

:Class: {py:class}`catsim.estimation.MLEstimator`
:Sources: {cite:t}`Dod90`

## Motivation

The maximum likelihood (ML) estimator is the package's frequentist ability
estimator. Given administered items and observed binary responses, it
finds the ability value that maximizes the item-response-theory log-likelihood.

It searches the ability scale for the highest maximum of the likelihood,
and includes Dodd's heuristic to handle all-correct and all-incorrect
responses, so every estimate is finite and inside the search bounds.

## Definition

For mixed responses the estimate is irtlib's maximum likelihood estimate within `bounds`,
{py:func}`irtlib.ability.maximum_likelihood`: the ability that maximizes the log-likelihood of the
responses to the administered items, found to within `tol`. Its standard error is
$1/\sqrt{I(\hat{\theta})}$, infinite where the test information $I$ is 0. irtlib's
{external+irtlib:doc}`Maximum Likelihood <methods/ability/ml>` page defines both and describes the
search. The bounds default to $[-6, 6]$ (`THETA_MIN_EXTENDED`, `THETA_MAX_EXTENDED`).

When every response is identical, the unconstrained MLE is not finite. In that
case the implementation takes Dodd's heuristic step from the current estimate
$\hat{\theta}_t$: half the distance to the largest item difficulty in the bank
after correct answers, or to the smallest after incorrect ones,

$$
\hat{\theta}_{t+1} =
\begin{cases}
\max\left(\hat{\theta}_t,\ \hat{\theta}_t + \dfrac{b_{\max} - \hat{\theta}_t}{2}\right)
  & \text{if every response is correct,} \\[1ex]
\min\left(\hat{\theta}_t,\ \hat{\theta}_t - \dfrac{\hat{\theta}_t - b_{\min}}{2}\right)
  & \text{if every response is incorrect,}
\end{cases}
$$

clipped to $[\theta_{\min}, \theta_{\max}]$. {cite:t}`Dod90{p. 359}` introduced this
"variable stepsize" for the rating scale model: after a response in the upper
categories the estimate is incremented by half the distance to the highest scale
value in the item bank, and after one in the lower categories it is decreased by
half the distance to the lowest. The dichotomous form, with the bank's largest
and smallest $b$, is the one {cite:t}`Barrada2008{p. 499}` use. Dodd's estimates
start near the middle of the pool (p. 360), so the step always points the way
the responses do. catsim's estimates can start anywhere: beyond the bank's
hardest item, half the distance to it would move the estimate down after a
correct answer, so the $\max$ and $\min$ keep it where it is instead. Dodd also
studied fixed steps of 0.4 and 0.7, which catsim does not implement.

After Dodd's step the standard error is the same formula at the stepped estimate. With no
administered item, the estimate and its standard error are the session's, unchanged. The evaluation
count is irtlib's, the number of evaluations of the log-likelihood or of its derivatives, and 0 after
Dodd's step or with no administered item.

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``tol``
     - ``1e-6``
     - Absolute tolerance of the search, in the ability scale. Must be positive.
   * - ``bounds``
     - ``(THETA_MIN_EXTENDED, THETA_MAX_EXTENDED)``
     - Range of the estimate: the search interval, and the interval Dodd's step is clipped to.
       Must be finite, with the lower bound below the upper one.
```

## Behavior and Comparison

With guessing, the likelihood can have several local maxima, and the estimate is the highest of
the maxima that the search's points tell apart, which irtlib's Maximum Likelihood page measures.
With guessing or slipping parameters, the likelihood of a mixed pattern can also still be rising at
a bound, and the estimate is then within `tol` of that bound.

:::{dropdown} Comparison with catR

The estimator is catR's `thetaEst` with `method = "ML"`, and its standard error
is that of catR's `semTheta`. irtlib's parity tests compare the estimate with
catR's on fixed mixed responses, as irtlib's
{external+irtlib:doc}`Maximum Likelihood <methods/ability/ml>` page says. With
`bounds=(-4, 4)`, catR's default range, catsim's parity tests
({doc}`ADR-0020 </adr/0020-catr-as-the-reference>`) find the same estimates and
standard errors in whole tests on recorded responses under MFI, bOpt and MLWI
selection, except for the standard errors of constant patterns below. For
all-correct and all-incorrect patterns, catR's `constantPatt = "var"`, with
`bRange` set to the bank's range of difficulties, takes the same step as catsim,
which catsim's parity tests check. catsim departs from catR in four places,
which catsim's parity tests keep as expected failures, and irtlib's for the
last:

- **catR's default for constant patterns.** Without `constantPatt`, catR returns
  the bound of its range, where the likelihood of an all-correct or all-incorrect
  pattern is largest. catsim always takes Dodd's step, which moves the estimate
  the way the responses point without jumping to the end of the scale
  ({doc}`ADR-0018 </adr/0018-ability-scale-and-extreme-patterns>`).
  `MAPEstimator(log_prior=uniform_log_prior(-4, 4), bounds=(-4, 4))` gives
  catR's bound and its standard error.
- **Dodd's step beyond the bank's hardest item.** After another correct answer,
  catR moves an estimate that already lies above the hardest item halfway back
  to that item's difficulty, from 2.5 to 2.2 in the parity case; catsim keeps it
  where it is, so that the step never moves against the responses (ADR-0018).
  Below the easiest item the same holds after incorrect answers.
- **The standard error after Dodd's step.** catR's `semTheta` reports an
  infinite standard error while the pattern is constant; catsim reports the
  Fisher standard error at the stepped estimate, by the Definition's formula. A
  standard-error stopper can therefore end a test whose responses are still all
  correct or all incorrect, which catR's infinite error does not allow; the
  `min_items` of a {class}`~catsim.stopping.StopRule` holds it back for the first
  items.
- **A likelihood with a minimum inside the range.** With guessing, a mixed
  pattern's likelihood can fall to a local minimum between the bounds. catR
  solves the likelihood equation with `uniroot`, which can converge to that
  minimum, while catsim maximizes the likelihood. In irtlib's two parity cases
  catR returns minima at −0.53 and −0.01, and catsim a maximum at 1.79 and the
  upper bound, 4, where the likelihood still rises.
:::

## Guarantees

1. For mixed responses, the estimate is a local maximum of the log-likelihood inside `bounds`, to within `tol`, and none of the search's equally spaced abilities has a higher log-likelihood; when every administered item has $c_i = 0$ and $d_i = 1$, it is the maximum within `bounds`.
2. For all-correct and all-incorrect patterns, the estimate is Dodd's step: finite, inside `bounds`, and never moved against the responses.
3. The standard error is $1/\sqrt{I(\hat{\theta})}$ at the returned estimate, and `math.inf` where the test information is 0.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.estimation.MLEstimator
   :members:
   :show-inheritance:
```

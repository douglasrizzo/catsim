# Owen Sequential Bayesian Estimator

:Class: {py:class}`catsim.estimation.OwenEstimator`
:Sources: {cite:t}`Owen1975`; {cite:t}`Jensema1977`; {cite:t}`McBride1977`; {cite:t}`Weiss1984`

## Motivation

Owen's sequential Bayesian procedure {cite:p}`Owen1975` carries only two numbers from one
response to the next, a mean and a variance: after each response the posterior is replaced by the
normal distribution with its mean and variance, which serves as the prior for the next item
{cite:p}`McBride1977{p. 122}`. The EAP estimator, by contrast, computes the posterior of all the
responses so far at every step.

catsim reproduces Owen's procedure to compare it with the full posterior, or to replicate the
studies that used it. Its estimate depends on the order of the responses, and differs from the EAP
estimate of the same responses under the same prior. It is no faster than EAP in catsim: each
estimate repeats the updates from the prior.

## Definition

The estimate is irtlib's sequential Bayesian estimate, {py:func}`irtlib.ability.sequential_bayes`,
of the responses in the order they were given. A normal approximation of the posterior, at first the
normal prior of mean `prior_mean` and standard deviation `prior_sd`, is updated by each response in
turn: the response's likelihood times the approximation is replaced by the normal distribution with
the same mean and variance. The estimate is the last approximation's mean, and its standard error is
that approximation's standard deviation. irtlib's
{external+irtlib:doc}`Sequential Bayesian Estimate <methods/ability/sequential-bayes>` page gives
the update's formulas and sources, how each update is summed over a grid of nodes that `n_nodes` and
`half_width` set, and the accuracy those settings give.

Owen's procedure also selects the next item, the one of smallest expected posterior variance
{cite:p}`Jensema1977{pp. 112–113, Equations 19 to 22}`; this estimator can be paired with any
selector.

The estimate is kept within $[-6, 6]$, the ability scale of every catsim estimator
({ref}`estimation-scale`), while the next update starts from the mean itself, which hard,
discriminating items can carry past 6. Each estimate repeats the updates from the prior, so it does
not depend on the estimates reported before it ({doc}`ADR-0007 </adr/0007-strategy-contracts>`).

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``prior_mean``
     - ``0.0``
     - Mean of the normal prior, :math:`\mu_0`; within :math:`[-6, 6]`.
   * - ``prior_sd``
     - ``1.0``
     - Standard deviation of the normal prior, :math:`\sigma_0`; finite and at least
       :math:`10^{-5}`, the least standard error an estimate reports.
   * - ``n_nodes``
     - ``21``
     - Number of nodes of a grid over an update's mean plus or minus ``half_width`` of its standard
       deviations, both ends included; at least 5.
   * - ``half_width``
     - ``5.0``
     - How many standard deviations a grid reaches at least either side of an update's mean; finite
       and at least 1.
```

## Behavior and Comparison

Because each update replaces the posterior by a normal distribution, the estimate depends on the
order of the responses. A correct response to an item at $b = 1.5$ and an incorrect one to an item
at $b = -1.5$, both of $a = 2.5$, mirror each other about the mean of a $\mathcal{N}(0, 1)$ prior,
so their EAP estimate is 0 in either order. Owen's estimate is 0.17 when the correct response comes
first, and −0.17 when it comes second.

The estimate parts from EAP's where the posterior is far from normal, which guessing and upper
asymptotes below 1 make more likely; where Owen's standard error is the smaller, a precision
stopper ends the test sooner than with EAP.

Its standard error can understate its error at the ends of the scale. In 30-item maximum-information
tests driven by EAP on generated 300-item banks, 100 examinees per ability, the two estimators
scored the same responses. Between $\theta = -1.25$ and $1.25$ they were about as accurate, and each
mean standard error was within 0.025 of its root mean squared error. At $\theta = -2.5$ on a 3PL
bank, Owen's mean standard error was 0.23 against a root mean squared error of 0.52, where EAP's
were 0.32 and 0.38. On a 2PL bank, Owen's were 0.20 against 0.25 at $\theta = -2.5$ and 0.19 against
0.26 at $\theta = 2.5$, where EAP's were 0.23 and 0.24, and 0.22 and 0.23. A precision stopper
reading Owen's standard error there would stop on a precision the estimate does not have.

With one prior for every examinee, the estimates are drawn toward its mean. In simulations of
Owen's strategy with a $\mathcal{N}(0, 1)$ prior and tests ending at a posterior variance of 0.10,
the bias at $\theta = -3$ was about 0.6 to 1.45, more with more discriminating items; with each
examinee's true ability as the prior's mean, no bias exceeded 0.10
{cite:p}`Weiss1984{pp. 278–282, Figures 1, 3 and 5}`. {cite:t}`Weiss1984{p. 284}` attribute the
bias to the incorrect prior, not to guessing or to the distribution of the $a$ and $b$ parameters,
and, citing other studies, conclude that maximum likelihood estimation may be preferable when no
prior information distinguishes the examinees, or when it might be inaccurate.

## Guarantees

1. With no administered item, the estimate is the prior's mean, kept within $[-6, 6]$, and its
   standard error is the prior's standard deviation.
2. After each response, the estimate is the mean of one update of the approximation after the
   responses before it, kept within $[-6, 6]$, and its standard error is that update's standard
   deviation.
3. The same responses in the same order always give the same estimate, whichever estimator produced
   the session's earlier estimates; in another order they can give another.
4. The estimate is finite and within $[-6, 6]$ for any responses, all-correct and all-incorrect
   included, and its standard error is finite and positive.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.estimation.OwenEstimator
   :members:
   :show-inheritance:
```

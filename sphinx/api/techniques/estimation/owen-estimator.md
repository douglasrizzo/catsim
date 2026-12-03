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

Write the approximation after $n$ responses as the normal distribution
$\mathcal{N}(\mu_n, \sigma_n^2)$, of mean $\mu_n$ and standard deviation $\sigma_n$. It starts from
the prior, $\mathcal{N}(\mu_0, \sigma_0^2)$; {cite:t}`Jensema1977{p. 113}` starts from
$\mathcal{N}(0, 1)$, the ability distribution assumed for the population. The next response, $u_i$
to item $i$, updates the approximation by Bayes' theorem
{cite:p}`Jensema1977{pp. 111–112, Equations 3 and 10}`:

$$
p(\theta \mid u_i)
\propto
\phi\left(\frac{\theta - \mu_n}{\sigma_n}\right)
P_i(\theta)^{u_i}\, Q_i(\theta)^{1 - u_i},
$$

where $\phi$ is the standard normal density, and the approximation after it is the normal
distribution with the same mean and variance:

$$
\mu_{n+1} = \mathrm{E}[\theta \mid u_i],
\qquad
\sigma_{n+1}^2 = \mathrm{Var}[\theta \mid u_i].
$$

The responses enter in the order they were given. The estimate after $n$ responses is
$\hat{\theta} = \mu_n$, and its standard error is $\sigma_n$ {cite:p}`Jensema1977{p. 113}`.

Owen's procedure assumes normal-ogive item characteristic curves with a guessing parameter
{cite:p}`Jensema1977{p. 111, Equations 1 and 2}`, for which both moments have closed forms
{cite:p}`Jensema1977{p. 112, Equations 7 to 18}`. catsim keeps Owen's update but not his model:
$P_i(\theta)$ is the four-parameter logistic of {py:func}`irtlib.irt.icc`, whose moments have no
closed form, so catsim computes them numerically.
Owen's procedure also selects the next item, the one of smallest expected posterior variance
{cite:p}`Jensema1977{pp. 112–113, Equations 19 to 22}`; this estimator can be paired with any
selector.

### Computation

Each update is irtlib's EAP estimate of the one response,
{py:func}`irtlib.ability.expected_a_posteriori`, under the prior $\mathcal{N}(\mu_n, \sigma_n^2)$,
on `n_nodes` equally spaced nodes; irtlib's
{external+irtlib:doc}`Expected A Posteriori <methods/ability/eap>` page defines the sums. The
log-likelihood's slope lies between 0 and $a_i$, so the response moves the mean by at most
$a_i\sigma_n^2$, and not much past $b_i$, where the likelihood levels off. The first grid, with $h$
for `half_width`, runs $h\sigma_n$ either side of $\mu_n$, and further on the response's side (above
after a correct response) by $\min(a_i\sigma_n^2, \delta + \sigma_n)$, where $\delta \ge 0$ is how far
$b_i$ lies beyond $\mu_n$ on that side. Until a grid holds the update's mean $\pm h$ of its standard
deviations, to within half a node spacing, and is at most 1.5 times that wide, the update is computed again on a grid around its
mean, $2h$ of its standard deviations wide or half the last grid's width if that is wider, up to 30
grids.

With the defaults, 21 nodes and $h = 5$, each update's mean and standard deviation were within
$2 \times 10^{-3}\,\sigma_n$ of their values by numerical integration for items with
$a_i\sigma_n \le 4$, $|b_i - \mu_n| \le 3\sigma_n$, $c_i \le 0.25$ and $d_i$ of 0.95 or 1, and within
$10^{-3}\,\sigma_n$ for $a_i\sigma_n$ from 4 to 8 and $b_i$ from 5 to $40\sigma_n$ away. A nearly
vertical curve, such as $a_i = 1000$, is a step that 21 nodes resolve to about $0.05\,\sigma_n$.
More nodes reduce the error.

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
     - Number of nodes of each grid, both ends included; at least 5.
   * - ``half_width``
     - ``5.0``
     - How many standard deviations, :math:`h`, a grid reaches either side of the mean; finite and
       at least 1.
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

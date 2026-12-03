# Owen Sequential Bayesian Estimator

:Class: {py:class}`catsim.estimation.OwenEstimator`
:Sources: {cite:t}`Owen1975`; {cite:t}`Jensema1977`; {cite:t}`McBride1977`; {cite:t}`Weiss1984`

## Motivation

Owen's sequential Bayesian procedure {cite:p}`Owen1975` estimates ability after each response
while carrying only two numbers from one response to the next, a mean and a variance. After each
response the posterior is replaced by a normal distribution with that mean and variance, which
serves as the prior for the next item {cite:p}`McBride1977{p. 122}`. The EAP estimator, by
contrast, computes the posterior of all the responses so far at every step.

catsim reproduces Owen's procedure to compare it with the full posterior, or to replicate the
studies that used it. Its estimate depends on the order in which the responses were given, and
differs from the EAP estimate of the same responses under the same prior. It is no faster than EAP
in catsim: each estimate repeats the updates from the prior, so its cost grows with the test
length.

The estimates depend on the prior: in simulations of Owen's adaptive testing strategy, which
pairs this estimator with its own item selection, they were biased and unequally precise across
ability levels unless an accurate prior was used for each examinee
{cite:p}`Weiss1984{p. 273}`; {cite:p}`McBride1977{p. 121}`.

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

Owen's procedure assumes normal-ogive item characteristic curves with a guessing parameter,
$P_i(\theta) = c_i + (1 - c_i)\,\Phi(a_i(\theta - b_i))$, where $\Phi$ is the standard normal
distribution function {cite:p}`Jensema1977{p. 111, Equations 1 and 2}`, and both moments then have
closed forms. Without guessing, let $s^2 = a_i^{-2} + \sigma_n^2$ and $z = (\mu_n - b_i)/s$, so that
$\Phi(z)$ is the probability of a correct response under the current approximation. With
$r = \phi(z)/\Phi(z)$ after a correct response and $r = -\phi(z)/[1 - \Phi(z)]$ after an incorrect
one,

$$
\mu_{n+1} = \mu_n + \frac{\sigma_n^2}{s}\,r,
\qquad
\sigma_{n+1}^2
=
\sigma_n^2\left[1 - \frac{\sigma_n^2}{s^2}\,r\,(r + z)\right].
$$

These are Jensema's Equations 7 to 9, 11 and 12 (p. 112), written with $\Phi$ in place of his
error function: his $D = (b_i - \mu_n)/\sqrt{2 s^2}$ is $-z/\sqrt{2}$, so his
$\tfrac{1}{2}(1 - \operatorname{erf} D)$ is $\Phi(z)$ (Equation 5, p. 111). With guessing, a
correct response has the closed form of his Equations 13 to 18, and an incorrect one keeps
Equations 10 to 12 (p. 112): its likelihood, $(1 - c_i)[1 - \Phi(a_i(\theta - b_i))]$, is
proportional to the one without guessing.

catsim keeps Owen's update but not his model: $P_i(\theta)$ is the four-parameter logistic of
{py:func}`irtlib.irt.icc`, whose moments have no closed form, so catsim computes them numerically.
Owen's procedure also selects the next item, the one of smallest expected posterior variance
{cite:p}`Jensema1977{pp. 112–113, Equations 19 to 22}`; this estimator can be paired with any
selector.

### Computation

Each update is irtlib's EAP estimate of the one response,
{py:func}`irtlib.ability.expected_a_posteriori`, under the prior $\mathcal{N}(\mu_n, \sigma_n^2)$,
on `n_nodes` equally spaced nodes from $\mu_n - h\sigma_n$ to $\mu_n + h\sigma_n$, where $h$ is
`half_width`; irtlib's {external+irtlib:doc}`Expected A Posteriori <methods/ability/eap>` page
defines the sums. The grid moves and narrows with the approximation. With the defaults, 21 nodes
over five standard deviations either side, each update's mean and standard deviation were within
$3.1 \times 10^{-4}\,\sigma_n$ of their values by numerical integration, for items with
$a_i \sigma_n$ up to 4, difficulties within $3\sigma_n$ of $\mu_n$, guessing parameters up to 0.25,
and either response. The error grows when a steep item far from the mean is answered against the
odds: a correct response to an item with $a_i \sigma_n = 4$, $5\sigma_n$ above $\mu_n$, leaves an
error of $0.02\,\sigma_n$. More nodes or a wider grid reduce it.

The approximation has no bounds, and correct responses to hard, discriminating items can carry its
mean past 6. The estimate is kept within $[-6, 6]$, the ability scale of every catsim estimator
({ref}`estimation-scale`), while the next update starts from the mean itself. Each estimate repeats
the updates from the prior, in the order the items were administered, so it does not depend on the
estimates reported before it ({doc}`ADR-0007 </adr/0007-strategy-contracts>`).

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
     - Mean of the normal prior, :math:`\mu_0`; finite.
   * - ``prior_sd``
     - ``1.0``
     - Standard deviation of the normal prior, :math:`\sigma_0`; finite and positive.
   * - ``n_nodes``
     - ``21``
     - Number of nodes of each update's grid, both ends included; at least 5.
   * - ``half_width``
     - ``5.0``
     - Half the width of each update's grid, in standard deviations of the approximation it
       updates; finite and positive.
```

## Behavior and Comparison

Because each update replaces the posterior by a normal distribution, the estimate depends on the
order of the responses. A correct response to an item at $b = 1.5$ and an incorrect one to an item
at $b = -1.5$, both of $a = 2.5$, mirror each other about the mean of a $\mathcal{N}(0, 1)$ prior,
so their EAP estimate is 0 in either order. Owen's estimate is 0.17 when the correct response comes
first, and −0.17 when it comes second.

On short tests the estimate stays close to EAP's under the same prior. Over every set of responses
to five items, on 20 banks from {py:meth}`irtlib.ItemBank.generate`, the two differed by at most
0.077, and by at most 0.082 of EAP's standard error. On longer tests they part where the posterior is far from normal.
In 200 simulated tests of 30 items, chosen by maximum information from 300 such items, whose
guessing parameters are near 0.25, and estimated by each estimator from the same responses, the
median difference was 0.015 and the largest 0.68. It was for an examinee of true ability −2.43,
whose guessed correct responses leave a wide, skewed posterior: Owen's estimate was −1.83, with a
standard error of 0.32, and EAP's −2.51, with 0.50. On a bank without guessing the largest
difference was 0.14. Where Owen's standard error is the smaller, a precision stopper ends the test
sooner than it would with EAP.

With one prior for every examinee, the estimates are drawn toward its mean. In simulations of
Owen's strategy with a $\mathcal{N}(0, 1)$ prior, examinees below the mean were overestimated and
those above it underestimated, by about 1.4 at $\theta = -3$ when tests ended at a posterior
variance of 0.10; with each examinee's true ability as the prior's mean, no bias exceeded 0.10
{cite:p}`Weiss1984{pp. 278–280, Figures 1, 3 and 5}`. {cite:t}`Weiss1984{p. 284}` attribute the
bias to the prior, not to guessing or to the items' parameters, and find maximum likelihood
estimation preferable when no accurate prior is available for each examinee.

## Guarantees

1. With no administered item, the estimate is the prior's mean, kept within $[-6, 6]$, and its
   standard error is the prior's standard deviation.
2. After each response, the estimate and its standard error are the mean and standard deviation of
   one update of the approximation after the responses before it.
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

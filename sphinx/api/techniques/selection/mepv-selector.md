# Minimum Expected Posterior Variance Selector

:Class: {py:class}`catsim.selection.MEPVSelector`
:Sources: {cite:t}`vanderLinden1998`; {cite:t}`vanderLinden2000`; {cite:t}`Choi2009`

## Motivation

MEPV selects the item expected to leave the least uncertainty about $\theta$
once it is answered. For each candidate item, it updates the posterior of the
responses so far with a correct and with an incorrect response, and averages
the variances of the two updated posteriors, each weighted by how probable its
response is. {cite:t}`vanderLinden1998{p. 203}` traces the criterion to Owen,
who mentioned minimizing the preposterior risk under quadratic loss as an
alternative item selection rule.

Where the {doc}`MEI <mei-selector>` and {doc}`MPWI <mpwi-selector>` selectors
score information, MEPV scores the posterior variance itself. The reciprocal
of the information only approximates the posterior variance in large samples,
so van der Linden offers MEPV as the small-sample alternative to MEI (p. 206).
In his simulation with two-parameter logistic items, the mean squared errors
of the final estimates under MEPV and MEI differed negligibly on tests of 5,
10, 20 and 30 items (p. 209).

## Definition

Let $p(\theta \mid \mathbf{u})$ be the posterior density of $\theta$ given the
responses $\mathbf{u}$, and let

$$
\tilde{P}_i
=
\int P_i(\theta)\, p(\theta \mid \mathbf{u})\, d\theta
$$

be the probability the posterior predicts for a correct response to candidate
item $i$, where $P_i(\theta)$ is the item's probability of a correct response,
{py:func}`irtlib.irt.icc`. With $\mathrm{Var}(\theta \mid \mathbf{u}, U_i = u)$
the variance of the posterior updated with response $u$ to item $i$, the
criterion is

$$
\mathrm{MEPV}_i
=
\tilde{P}_i\, \mathrm{Var}(\theta \mid \mathbf{u}, U_i = 1)
+
(1 - \tilde{P}_i)\, \mathrm{Var}(\theta \mid \mathbf{u}, U_i = 0).
$$

This is item $i$'s expected posterior variance, which irtlib's
{external+irtlib:doc}`Quadrature and Ability Priors <methods/models/quadrature>`
page defines. The selector chooses the item, neither administered nor
excluded, with the smallest $\mathrm{MEPV}_i$. Before any response the
posterior is the prior. The selector does not use the current estimate
$\hat{\theta}$.

This is van der Linden's minimum expected posterior variance criterion
{cite:p}`vanderLinden1998{p. 206, Equation 15}`, which weights the variance
after each response by the probability the posterior of the previous responses
predicts for it (p. 206, Equation 13), as
{cite:t}`vanderLinden2000{pp. 15–16, Equations 26 and 28}` and
{cite:t}`Choi2009{Equation 4, for dichotomous items}` do. The
{cite:year}`vanderLinden1996` research report that preceded the article calls
the criterion minimum predicted expected variance and weights the two
variances by the probabilities of the responses at the current estimate,
$P_i(\hat{\theta})$ and $1 - P_i(\hat{\theta})$ (p. 12, Equation 14); it
mentions replacing them by expectations over the posterior as a possible
variant (p. 13). The two weights can rank items differently. The report's and
Choi and Swartz's equations print a maximum; the article's prints the minimum
that the criterion's name and purpose call for, as catsim does.

### Computation

catsim computes the posterior on a quadrature grid at every selection, and
each candidate's expected posterior variance from it with
{py:func}`irtlib.quadrature.expected_posterior_variance`.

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
     - The quadrature grid of the posteriors, an irtlib
       :class:`~irtlib.quadrature.QuadratureGrid`. The default has 121 equally
       weighted nodes on :math:`[-6, 6]`.
   * - ``log_prior``
     - ``normal_log_prior()``
     - The log-density of the prior, such as irtlib's
       :func:`~irtlib.quadrature.normal_log_prior`. The default is the standard
       normal.
   * - ``r_max``
     - ``1.0``
     - Maximum exposure rate, in :math:`(0, 1]`. Items at or above it are left
       out before the expected variances are computed, unless every remaining
       item is.
```

## Behavior and Comparison

Before the first response the posterior is the prior, so under the default
standard normal prior MEPV prefers items that discriminate near the prior's
center. As responses accumulate, the posterior narrows around the abilities
they leave plausible, and MEPV prefers the items that discriminate there.

Two sessions with the same administered items and responses get the same item
from MEPV, ties aside, whatever their estimates, as from
{doc}`MPWI <mpwi-selector>` and from {doc}`MEI <mei-selector>` with its
default look-ahead estimator. A look-ahead estimator that reads the current
estimate, such as maximum likelihood on responses all correct or all
incorrect, makes MEI's choice depend on it.

:::{dropdown} Comparison with catR

The selector is catR's `nextItem` with `criterion = "MEPV"`
([`EPV.R`](https://github.com/cran/catR/blob/master/R/EPV.R), called from
[`nextItem.R`](https://github.com/cran/catR/blob/master/R/nextItem.R)) with
other weights. catR takes each response's variance as the square of the
posterior standard deviation from
[`eapSem.R`](https://github.com/cran/catR/blob/master/R/eapSem.R), around the
EAP estimate from
[`eapEst.R`](https://github.com/cran/catR/blob/master/R/eapEst.R) after the
response, as catsim does. It weights them by the response probabilities at the
current estimate {cite:p}`Magis12{p. 9, Table 1}`, as van der Linden's research
report does (see the Definition), where catsim, like the article, weights them
by the probabilities the posterior predicts; no `MEPVSelector` setting weights
them at the estimate. catR integrates by the trapezoid rule on its grid
`parInt`, by default 33 nodes on $[-4, 4]$, with the standard normal prior by
default.

The parity tests ({doc}`ADR-0020 </adr/0020-catr-as-the-reference>`) run
`MEPVSelector` on catR's nodes with the trapezoid rule's weights, in four
contexts. Its scores equal catR's variances after each response, weighted by
the probabilities the posterior predicts. catR's `EPV` values differ from
them, and its ranking of every remaining item differs in two of the contexts:
departures the tests keep as strict expected failures. catsim's default grid,
121 nodes on $[-6, 6]$, gives slightly different scores.
:::

## Guarantees

1. Before any response, it selects, among the items below the exposure cap,
   the item whose response is expected to leave the smallest posterior variance
   under the prior.
2. Its choice depends on the responses and the prior, not on the current estimate.
3. It never returns an item that was already administered or excluded.
4. When every remaining item is at or above the exposure cap, it falls back to the
   remaining item with the smallest expected posterior variance.
5. When no item remains, it raises `NoItemsAvailableError`.

## References

```{bibliography}
:filter: docname in docnames
```

:::{seealso}
{doc}`/api/techniques/selection/mpwi-selector`, which weights information by the posterior
:::

## API Reference

```{eval-rst}
.. autoclass:: catsim.selection.MEPVSelector
   :members:
   :inherited-members:
   :show-inheritance:
```

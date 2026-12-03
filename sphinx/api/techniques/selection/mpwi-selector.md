# Maximum Posterior Weighted Information Selector

:Class: {py:class}`catsim.selection.MPWISelector`
:Sources: {cite:t}`vanderLinden1998`; {cite:t}`vanderLinden2000`; {cite:t}`Choi2009`

## Motivation

MPWI is the Bayesian counterpart of the {doc}`MLWI selector <mlwi-selector>`:
it weights each item's information by the posterior of the responses so far
rather than by their likelihood. Like MLWI it needs no point estimate, and
averages information over the abilities the responses leave plausible. The
posterior adds the prior, which can carry what is known about the examinee
before the test, such as background variables related to ability: the
advantage {cite:t}`vanderLinden1998{p. 205}` gives for the criterion.

{cite:t}`Choi2009{Equation 5 and Appendix}` prove that the maximum expected
posterior weighted information criterion, which also averages over the
candidate item's possible responses, selects the same item as MPWI for any
parametric IRT model whose log-likelihood has a second derivative, as long as
the items are locally independent given $\theta$, so the simpler criterion
gives the same tests. In van der Linden's simulation with two-parameter
logistic items, the final estimates under MPWI had twice the mean squared error
of those under the maximum expected posterior weighted information criterion
after 30 items {cite:p}`vanderLinden1998{p. 209}`. Since, by Choi and Swartz's proof, the two
criteria select the same items, that difference does not come from the
criteria.

## Definition

For a candidate item $i$, MPWI is

$$
\mathrm{MPWI}_i
=
\int I_i(\theta)\, p(\theta \mid \mathbf{u})\, d\theta,
$$

where $I_i(\theta)$ is the item's Fisher information,
{py:func}`irtlib.irt.information`, and $p(\theta \mid \mathbf{u})$ is the
posterior density of $\theta$ given the responses $\mathbf{u}$: the prior
density times the likelihood $L(\theta)$, normalized
{cite:p}`vanderLinden1998{p. 203, Equation 8}`. Before any response it is the
prior. The selector chooses the item, neither administered nor excluded, with
the largest $\mathrm{MPWI}_i$. It does not use the current estimate
$\hat{\theta}$.

This is van der Linden's maximum posterior-weighted information criterion
{cite:p}`vanderLinden1998{p. 205, Equation 12}`. He weights the observed
information (p. 205, Equation 10), which equals Fisher information under the
two-parameter logistic model he assumes (p. 202, Equation 1; p. 205,
Equation 11). catsim weights Fisher information, as
{cite:t}`vanderLinden2000{p. 15, Equation 25}` and
{cite:t}`Choi2009{Equation 2}` do; the two differ for items with guessing or
slipping. The {cite:year}`vanderLinden1996` research report that preceded the
article calls it the maximum posterior expected information criterion (p. 10,
Equation 12), and introduces it with "minimize"; its equation, the article and
catsim maximize. {cite:t}`Magis12{p. 9, Table 1}`
give the same criterion with the posterior unnormalized, which ranks the items
the same way.

### Computation

catsim computes the posterior over the nodes $\theta_q$ of a quadrature grid
at every selection, as {py:func}`irtlib.quadrature.posterior` does, and sums

$$
\mathrm{MPWI}_i
\approx
\sum_{q=1}^{Q} I_i(\theta_q)\, p_q,
$$

where $p_q$, the posterior probability of node $\theta_q$, is the node's
weight times the prior density and the likelihood there, divided by their sum
over the grid.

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
     - The quadrature grid of the posterior, an irtlib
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
       out before the weighted information is computed, unless every remaining
       item is.
```

## Behavior and Comparison

MPWI and MLWI differ only by the prior in the weight. Before the first
response MLWI's weight is flat over its grid, so it prefers the item with the
most information in total, wherever that information lies. MPWI's weight is
the prior, so under the default standard normal prior it prefers items that
are informative near the prior's center. As responses accumulate, the
likelihood takes over the weight, and the prior's influence fades.

Two sessions with the same administered items and responses get the same item
from MPWI, ties aside, whatever their estimates, since the estimate does not
enter the criterion. The
{doc}`KLP selector <klp-selector>` also weights by the posterior, but it
weights the divergence from the current estimate, so its choice depends on the
estimator the test uses.

:::{dropdown} Comparison with catR

The selector is catR's `nextItem` with `criterion = "MPWI"`
([`MWI.R`](https://github.com/cran/catR/blob/master/R/MWI.R), called from
[`nextItem.R`](https://github.com/cran/catR/blob/master/R/nextItem.R)), with
the same criterion: Fisher information weighted by the prior density times the
likelihood, and by default the same prior, the standard normal. catR
integrates without dividing by the posterior's normalizing constant, by the
trapezoid rule on its grid `parInt`, by default 33 nodes on $[-4, 4]$. The
constant is the same for every candidate, so it does not change the selected
item. On those nodes with the trapezoid rule's weights, `MPWISelector`
computes catR's integral divided by that constant: the parity tests
({doc}`ADR-0020 </adr/0020-catr-as-the-reference>`) find catR's
`MWI(type = "MPWI")` values, each divided by the largest, and catR's ranking
of every remaining item in four contexts. catsim's default grid, 121 nodes on
$[-6, 6]$, gives slightly different scores.
:::

## Guarantees

1. Before any response, it selects the item with the most information integrated
   against the prior.
2. Its choice depends on the responses and the prior, not on the current estimate.
3. It never returns an item that was already administered or excluded.
4. When every remaining item is at or above the exposure cap, it falls back to the
   remaining item with the largest weighted information.
5. When no item remains, it raises `NoItemsAvailableError`.

## References

```{bibliography}
:filter: docname in docnames
```

:::{seealso}
{doc}`/api/techniques/selection/mlwi-selector`, which weights information by the likelihood alone
:::

## API Reference

```{eval-rst}
.. autoclass:: catsim.selection.MPWISelector
   :members:
   :inherited-members:
   :show-inheritance:
```

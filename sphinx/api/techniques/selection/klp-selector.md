# Posterior Kullback-Leibler Selector

:Class: {py:class}`catsim.selection.KLPSelector`
:Sources: {cite:t}`Chang1996`

## Motivation

The {doc}`KL selector <kl-selector>` averages each item's Kullback-Leibler
divergence from the current estimate over a window around it, whose width
follows a schedule set in advance. KLP averages the same divergence under the
posterior of the responses so far: the prior and the responses decide which
abilities count, and how much. Chang and Ying allow any probability measure on
the ability scale in place of the window {cite:p}`Chang1996{p. 221, Equation 21}`
and give the posterior as the Bayesian choice (p. 222).

Chang and Ying argue that a short test calls for global information and a long
one for local information (p. 219). While the posterior is wide, KLP rewards
items that tell apart abilities far from the estimate as well as near it; as the
responses narrow the posterior, it ranks items as maximum information does at
the estimate. It moves from one to the other with no window constant to tune.

## Definition

For a candidate item $i$, the divergence of its response at ability $\theta$
from its response at the current estimate $\hat{\theta}$ is
{cite:p}`Chang1996{p. 217, Definition 2.1 and Equation 12}`

$$
K_i(\theta \,\|\, \hat{\theta})
=
P_i(\hat{\theta}) \log \frac{P_i(\hat{\theta})}{P_i(\theta)}
+
Q_i(\hat{\theta})
\log \frac{Q_i(\hat{\theta})}{Q_i(\theta)}.
$$

It is nonnegative, zero at $\theta = \hat{\theta}$, and its curvature there is
the item's Fisher information (p. 219, Equation 16). KLP is Chang and Ying's
Bayesian information index (p. 222, Equation 22):

$$
\mathrm{KLP}_i
=
\int K_i(\theta \,\|\, \hat{\theta})\, p(\theta \mid \mathbf{u})\, d\theta,
$$

where $p(\theta \mid \mathbf{u})$ is the posterior density of $\theta$ given
the responses $\mathbf{u}$: the prior density times the likelihood
$L(\theta)$, normalized. Before any response it is the prior. The selector
chooses the item, neither administered nor excluded, with the largest
$\mathrm{KLP}_i$.

Chang and Ying print the integrand of Equations 21 and 22 as $K^{(n)}$, the
divergence of the whole test (p. 217, Equation 13). Equation 21 contains the
single-item index of Equation 17 as a special case (p. 221), so catsim reads
it as the item's divergence $K_i$. Read as the divergence of the test with the
candidate added, the administered items add the same term to every
candidate's index, and the same item is selected.

### Computation

Chang and Ying found the posterior too costly to update during a test and
approximated it by a normal density centered at $\hat{\theta}$ with variance
$1/I(\hat{\theta})$ (p. 222, Equations 23 and 24). catsim does not approximate
it: it computes the posterior over the nodes $\theta_q$ of a quadrature grid
at every selection, as {py:func}`irtlib.quadrature.posterior` does, and sums

$$
\mathrm{KLP}_i
\approx
\sum_{q=1}^{Q} K_i(\theta_q \,\|\, \hat{\theta})\, p_q,
$$

where $p_q$, the posterior probability of node $\theta_q$, is the node's
weight times the prior density and the likelihood there, divided by their sum
over the grid. The reference point $\hat{\theta}$ is the session's current
estimate, from whichever estimator the test uses; the posterior is the
selector's own, from its grid and prior, which need not be the estimator's.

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
       out before the KLP scores are computed, unless every remaining item is.
```

## Behavior and Comparison

How global the first selections are depends on the prior. Chang and Ying's
Figure 3 shows two items at $\hat{\theta} = 0$: Item 1 ($a = 2$, $b = -0.1$,
$c = 0.1$) has the larger Fisher information there, and Item 2 ($a = 1.5$,
$b = 0$, $c = 0$) the larger divergence away from it, which makes it the
choice of the KL index over a wide interval (pp. 219–221). With no responses
and a normal prior of standard deviation 2, KLP selects Item 2; under the
default standard normal prior it already selects Item 1.

As the responses narrow the posterior, the score is governed by the curvature
of the divergence at $\hat{\theta}$, the Fisher information, as Chang and Ying
show for a narrow window (p. 220), and the choices approach those of the
{doc}`maximum-information selector <max-info-selector>`. After twenty
alternate right and wrong responses to items of difficulty 0, at
$\hat{\theta} = 0$, KLP selects Item 1 even under the wide prior.

Like the {doc}`KL selector <kl-selector>`, KLP compares response
distributions at two abilities rather than measuring information at one; it
replaces the window $\hat{\theta} \pm c/\sqrt{n}$ by the posterior. The
{doc}`MLWI selector <mlwi-selector>` also weights by the responses, through
the likelihood alone, and it weights Fisher information rather than the
divergence from an estimate.

:::{dropdown} Comparison with catR

The selector is catR's `nextItem` with `criterion = "KLP"`
([`KL.R`](https://github.com/cran/catR/blob/master/R/KL.R), called from
[`nextItem.R`](https://github.com/cran/catR/blob/master/R/nextItem.R);
{cite:t}`Magis2017{p. 4, Equation 7}`), with the same divergence and reference
point and, by default, the same prior, the standard normal. catR integrates the
divergence times the likelihood times the prior density, without dividing by
the posterior's normalizing constant, by the trapezoid rule on its grid
`parInt`, by default 33 nodes on $[-4, 4]$. The constant is the same for every
candidate, so it does not change the selected item. On those nodes with the
trapezoid rule's weights, `KLPSelector` computes catR's integral divided by
that constant: the parity tests ({doc}`ADR-0020 </adr/0020-catr-as-the-reference>`)
find catR's `KL(type = "KLP")` values, each divided by the largest, and catR's
ranking of every remaining item in four contexts. catsim's default grid,
121 nodes on $[-6, 6]$, gives slightly different scores.

Magis and Barrada print the rule as an arg min (p. 4, Equation 7); `nextItem`
selects the largest value, as Chang and Ying do. catR's `KL` criterion is the
same integral without the prior (p. 5, Equation 9), not the window of the KL
selector.
:::

## Guarantees

1. Before any response, it weights the divergence by the prior alone.
2. It never returns an item that was already administered or excluded.
3. When every remaining item is at or above the exposure cap, it falls back to the
   remaining item with the largest KLP score.
4. When no item remains, it raises `NoItemsAvailableError`.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.selection.KLPSelector
   :members:
   :inherited-members:
   :show-inheritance:
```

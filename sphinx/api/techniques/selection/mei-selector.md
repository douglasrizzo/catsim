# Maximum Expected Information Selector

:Class: {py:class}`catsim.selection.MEISelector`
:Sources: {cite:t}`vanderLinden1998`; {cite:t}`vanderLinden2000`; {cite:t}`Choi2009`

## Motivation

Maximum-information selectors look only at the present estimate. MEI asks
which candidate item is expected to produce the most informative next test
state after the next response is observed.

That one-step-ahead view makes MEI stronger than plain Fisher selection in cases
where the current estimate is likely to move substantially after the next item.
It is therefore a forward-looking selector rather than a purely local one.

## Definition

Let $p(\theta \mid \mathbf{u})$ be the posterior density of $\theta$ given
the responses $\mathbf{u}$, and let

$$
\tilde{P}_i
=
\int P_i(\theta)\, p(\theta \mid \mathbf{u})\, d\theta
$$

be the probability the posterior predicts for a correct response to candidate
item $i$, where $P_i(\theta)$ is the item's probability of a correct response,
{py:func}`irtlib.irt.icc`. Let $\hat{\theta}_i^{(1)}$ and
$\hat{\theta}_i^{(0)}$ be the updated ability estimates after a hypothetical
correct or incorrect response to item $i$. Then

$$
\mathrm{MEI}_i
=
\tilde{P}_i\,I(\hat{\theta}_i^{(1)})
+
(1-\tilde{P}_i)\,I(\hat{\theta}_i^{(0)}),
$$

where $I(\cdot)$ is the information of the administered test extended by
the candidate item. The selector chooses the item, neither administered nor
excluded, with the largest expected information value. Before any response
the posterior is the prior.

This is van der Linden's maximum expected information criterion
{cite:p}`vanderLinden1998{p. 206, Equations 13 and 14}`, as
{cite:t}`vanderLinden2000{pp. 15–16, Equations 26 and 27}` and
{cite:t}`Choi2009{Equation 3, extended to polytomous items}` give it. It uses
the information of **every response**, to the administered items and the
candidate's predicted one, each evaluated at its updated estimate, so it
re-evaluates the information of the items already administered
{cite:p}`vanderLinden1998{p. 206}`. The article names maximum a posteriori and
expected a posteriori estimation for the updated estimates (p. 206), and its
simulation uses the maximum a posteriori estimate (p. 209), the selector's
default. It uses the observed information (p. 205, Equation 10), where catsim
uses Fisher information; the two are equal under the two-parameter logistic
model of the article (p. 202, Equation 1; p. 205, Equation 11) and differ with
guessing or slipping. The
{cite:year}`vanderLinden1996` research report that preceded the article
weights the two branches by the response probabilities at the current estimate
instead, $P_i(\hat{\theta})$ and $1 - P_i(\hat{\theta})$ (p. 11,
Equation 13). The two weights can rank items differently.

### Computation

catsim computes the posterior over the nodes of a quadrature grid at every
selection, as {py:func}`irtlib.quadrature.posterior` does, and the predicted
probability $\tilde{P}_i$ as the sum of $P_i$ over the nodes, each weighted by
its posterior probability.

Each selection estimates ability twice for every candidate item, once per
hypothetical response, so MEI is the slowest selector in catsim and its cost
grows in proportion to the bank. With the default estimator, one selection
after 20 items takes about 0.12 s on a bank of 500 items and 1.3 s on a bank
of 5,000, measured on one core of an Apple M4 Pro. A simulation of 1,000 examinees
taking 20 items each from a 500-item bank spends about half an hour in item
selection.

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default
     - Description
   * - ``estimator``
     - ``MAPEstimator()``
     - Estimator used to compute the hypothetical one-step-ahead ability updates. Any estimator can be
       passed; maximum likelihood has the limitation described below. It may be the engine's own
       estimator: the selector reads only ``.theta`` from its look-ahead estimates, and the session
       never records them. It keeps its own prior, which need not be ``log_prior``.
   * - ``grid``
     - ``QuadratureGrid.uniform()``
     - irtlib's quadrature grid over which the posterior that predicts the responses is computed:
       121 equally spaced nodes on :math:`[-6, 6]` by default.
   * - ``log_prior``
     - ``normal_log_prior()``
     - Log-density of that posterior's prior, the standard normal by default, which is also the
       default estimator's prior.
   * - ``r_max``
     - ``1.0``
     - Maximum exposure rate, in :math:`(0, 1]`. Items at or above it are left
       out before the expected information is computed, unless every remaining
       item is.
```

## Behavior and Comparison

With {py:class}`~catsim.estimation.MLEstimator` as the look-ahead estimator,
while the responses so far are all correct, the hypothetical correct branch is
still an all-correct pattern, so Dodd's heuristic returns the same updated
estimate for every candidate; the same happens on the incorrect branch while
all responses are incorrect. On that branch the look-ahead is a fixed jump
rather than an estimate. The default maximum a posteriori estimator, EAP and
WLE give a genuine updated estimate on both branches from the first item.

The selector's posterior and the look-ahead estimator each have a prior. When
they differ, the responses are predicted under one prior and the estimates
updated under the other.

:::{dropdown} Comparison with catR

`catR` departs from van der Linden's definition in two ways. Its
[`MEI.R`](https://github.com/cran/catR/blob/master/R/MEI.R) uses only the
**candidate item's** information at each updated estimate
{cite:p}`Magis12{p. 9, Table 1}`, observed information by default (p. 17),
and weights the two responses by their probabilities at the current estimate,
as van der Linden's research report does (see the Definition). The forms can
rank items differently. catsim keeps the whole-pattern measure and the
predicted probabilities of the definition it follows, and no `MEISelector`
setting scores the candidate alone or weights at the estimate.

The parity tests ({doc}`ADR-0020 </adr/0020-catr-as-the-reference>`) run catR's
MEI with `infoType = "Fisher"` and its Bayes modal estimator on $[-4, 4]$, which
`MEISelector(estimator=MAPEstimator(bounds=(-4, 4)))` matches in its look-ahead
estimates. Before the first response, where the administered test adds no
information, the tests weight catsim's look-ahead information at the estimate,
as catR does, and get catR's values. Before the first response catsim's own
scores and ranking differ from catR's, departures the tests keep as expected
failures. After two responses the scores differ too, but the two rank the
items alike. No whole test compares the two.
:::

## Guarantees

1. It never returns an item that was already administered or excluded.
2. When every remaining item is at or above the exposure cap, it falls back to the
   remaining item with the largest expected information.
3. When no item remains, it raises `NoItemsAvailableError`.
4. Its look-ahead estimates never enter the session, so it may share the engine's
   estimator.

## References

```{bibliography}
:filter: docname in docnames
```

:::{seealso}
{doc}`/api/techniques/selection/mlwi-selector`, the likelihood-weighted information criterion
:::

## API Reference

```{eval-rst}
.. autoclass:: catsim.selection.MEISelector
   :members:
   :inherited-members:
   :show-inheritance:
```

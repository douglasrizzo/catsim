# Stochastic Curtailment Stopper

:Class: {py:class}`catsim.stopping.StochasticCurtailmentStopper`
:Sources: {cite:t}`Finkelman2008`; {cite:t}`Huebner2016`; {cite:t}`Finkelman2010`; {cite:t}`Sie2015`

## Motivation

With a maximum test length, the truncated
{doc}`SPRT </api/techniques/stopping/sprt-stopper>` can keep administering items
whose responses cannot change its final classification
{cite:p}`Finkelman2008{pp. 446-447, Table 1}`. Stochastic curtailment, introduced
for clinical trials, stops the test as soon as that classification is unlikely to
change {cite:p}`Finkelman2008{pp. 447-448}`. In Finkelman's first simulation, the
curtailed test was 7.64 to 10.41 items shorter on average than the truncated
SPRT, and its proportion of correct decisions never differed from the SPRT's by
more than .009 {cite:p}`Finkelman2008{pp. 457-459, Table 2}`.

## Definition

Let $n_{\max}$ be the maximum test length, $\Lambda_n$ the SPRT's log-likelihood
ratio after $n$ items, $A$ and $B$ its upper and lower bounds, and
$\kappa = (A + B)/2$ their midpoint. After item $n_{\max}$, the truncated SPRT
classifies above the cut if $\Lambda_{n_{\max}} \ge \kappa$ and below it otherwise
{cite:p}`Finkelman2008{p. 446, Equation 10}`; the interim decision $D_n^*$ is the
one the same rule gives after $n$ items {cite:p}`Finkelman2008{p. 448}`. Finkelman
writes $N$, $k$, $\log\lambda_k$ and $C$ for $n_{\max}$, $n$, $\Lambda_n$ and
$\kappa$; his $A$ is the lower bound, and his $\alpha$ is the $\beta$ of these pages
(pp. 444-446).

A ratio exactly at $\kappa$ is thus classified above the cut, where the SPRT stopper,
which classifies by the sign of the ratio, places a ratio of 0 below it; the two
stoppers also disagree when $\alpha \ne \beta$ and the ratio lies between 0 and
$\kappa$.

The key probability $p_n(\theta)$ is the probability, at ability $\theta$, that
the final decision agrees with $D_n^*$. After $n < n_{\max}$ items, the stopper
{cite:p}`Finkelman2008{p. 448, Equations 11 and 12}`:

1. stops with the SPRT's decision if $\Lambda_n \ge A$ or $\Lambda_n \le B$;
2. otherwise stops with $D_n^*$ if $\Lambda_n \ne \kappa$ and $p_n(\theta_c - \delta)$
   and $p_n(\theta_c + \delta)$ both reach the threshold of $D_n^*$: $\gamma'$
   for a decision above the cut, $\gamma$ for one below, with
   $.5 < \gamma, \gamma' \le 1$;
3. otherwise administers another item.

With $\gamma = \gamma' = 1$, it stops only once no responses can change the
decision {cite:p}`Finkelman2008{p. 449}`. With exact probabilities and the item
order fixed in advance, its rate of misclassifying an examinee at
$\theta_c + \delta$ is at most the truncated SPRT's divided by $\gamma$, and at
$\theta_c - \delta$ at most the SPRT's divided by $\gamma'$
{cite:p}`Finkelman2008{p. 453, Theorem 1}`.

### Computation

Under $\theta$, each item $i$ to come adds to the ratio an independent increment
with mean and variance

$$
\mu_i = P_i(\theta)\,r_i^{(1)} + Q_i(\theta)\,r_i^{(0)},
\qquad
\sigma_i^2 = P_i(\theta)\,\big[r_i^{(1)}\big]^2 + Q_i(\theta)\,\big[r_i^{(0)}\big]^2 - \mu_i^2,
$$

where $r_i^{(1)} = \log[P_i(\theta_c + \delta)/P_i(\theta_c - \delta)]$ and
$r_i^{(0)} = \log[Q_i(\theta_c + \delta)/Q_i(\theta_c - \delta)]$.
$\Lambda_{n_{\max}}$ is then approximately normal with mean
$m = \Lambda_n + \sum_i \mu_i$ and standard deviation
$s = (\sum_i \sigma_i^2)^{1/2}$, so $p_n \approx 1 - \Phi[(\kappa - m)/s]$ for a
decision above the cut and $\Phi[(\kappa - m)/s]$ for one below
{cite:p}`Finkelman2008{pp. 449-450, Equations 13-15}`. Near $n_{\max}$ the
probability can instead be computed exactly
{cite:p}`Huebner2016{"Computation of PExact and PCLT"}`.

When items are selected adaptively, the items to come are unknown. For selection
by information at the maximum-likelihood estimate, Finkelman puts in their place
the $n_{\max} - n$ items most informative at the current estimate, and raises the
thresholds to $\gamma + \xi(1 - \gamma)$ and $\gamma' + \xi(1 - \gamma')$;
$\xi = 0.5$ worked well with $\gamma = \gamma' = .95$, which gives the defaults of
.975 {cite:p}`Finkelman2008{p. 451}`.

The stopper departs from {cite:t}`Finkelman2008` in three ways:

- **Representative set.** The items to come are always that set, as many as
  $n_{\max} - n$ or as the bank has left, so the error bounds above do not apply
  as proved.
- **Normal approximation throughout.** The stopper never computes the exact
  probability, which {cite:t}`Huebner2016{"Discussion"}` cautiously suggest when
  five to eight items remain.
- **Curtailment.** It also stops when the decision cannot change over the
  representative items, as Finkelman's simulated test did (p. 457): when the
  responses least favorable to it, every one incorrect for a decision above the
  cut and every one correct for one below, leave $\Lambda_{n_{\max}}$ on the same
  side of $\kappa$.

{cite:t}`Finkelman2010{abstract}` estimates the key probability "more
aggressively", and {cite:t}`Sie2015` curtail confidence-interval stopping rules;
the stopper keeps the standard formulation.

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``cut_score``
     - required
     - Cut score :math:`\theta_c`, finite.
   * - ``indifference``
     - ``0.2``
     - Half-width :math:`\delta` of the indifference region, positive and finite.
       The default is the .2 of :cite:t:`Finkelman2008{p. 457}`,
       who chose it following :cite:t:`Eggen1999`.
   * - ``alpha``, ``beta``
     - ``0.05``
     - Nominal error rates :math:`\alpha` and :math:`\beta`, as for the SPRT
       stopper.
   * - ``max_items``
     - required
     - Maximum test length :math:`n_{\max}`, at least 1. Keyword-only.
   * - ``gamma_above``
     - ``0.975``
     - Threshold :math:`\gamma'` of a decision above the cut, in (0.5, 1].
   * - ``gamma_below``
     - ``0.975``
     - Threshold :math:`\gamma` of a decision below the cut, in (0.5, 1].
```

## Behavior and Comparison

The stopper holds at `max_items` items by itself, so its
{class}`~catsim.stopping.StopRule` needs no
{class}`~catsim.stopping.MaxLengthStopper`, as in
`StopRule(StochasticCurtailmentStopper(0.0, max_items=30), min_items=5)`. Keep
`min_items` at or below `max_items`: the rule holds every test to `min_items`
items, past the stopper's `max_items` if need be. A stopper in the same rule that
ends a test earlier, such as a shorter length cap, does not change what the
stopper predicts, which is the decision forced at `max_items` items; a test ended
earlier never reaches it. `classify` gives each session's interim decision, the
forced one at `max_items` ({ref}`classifying-examinees`). A bank that runs out
before `max_items` items does not by itself make the stopper hold: the engine
ends such a session ({doc}`ADR-0010 </adr/0010-how-a-session-ends>`).

The computed probability can be off in either direction: too low when the items
given carry less information about the region around the cut score than the
representative set, as under exposure control, and too high when they carry
more, as under selection by information at the cut score.

## Guarantees

1. The stopper holds whenever the {class}`~catsim.stopping.SPRTStopper` with the
   same cut score, region and error rates holds, and once `max_items` items have
   been administered.
2. Before that, with items left in the bank and the ratio off the midpoint, it
   also holds when no responses to the items to come could change the forced
   decision, or when the agreement probability reaches the interim decision's
   threshold at both ends of the region; and only then.
3. Before `max_items`, it never holds with the ratio exactly at the midpoint, nor,
   unless the SPRT holds, with no item left in the bank.
4. `classify` gives the side of the midpoint on which the ratio lies, a ratio at
   the midpoint above the cut, whichever stopper ended the test.
5. The same items, responses, bank and estimate give the same decision; the
   classification does not depend on the estimate.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.stopping.StochasticCurtailmentStopper
   :members:
   :show-inheritance:
```

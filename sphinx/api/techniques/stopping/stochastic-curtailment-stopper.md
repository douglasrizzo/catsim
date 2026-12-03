# Stochastic Curtailment Stopper

:Class: {py:class}`catsim.stopping.StochasticCurtailmentStopper`
:Sources: {cite:t}`Finkelman2008`; {cite:t}`Huebner2016`; {cite:t}`Finkelman2010`; {cite:t}`Sie2015`

## Motivation

The {doc}`SPRT stopper </api/techniques/stopping/sprt-stopper>` stops only when
its statistic reaches a bound. With a maximum test length, the truncated SPRT can
keep administering items whose responses cannot change its final classification:
in {cite:t}`Finkelman2008{pp. 446-447, Table 1}`'s Example 1, the sixth and last
item leaves the decision unchanged whichever way it is answered. Stochastic
curtailment, introduced for clinical trials, stops the test as soon as the
probability that the classification would change before the end of the test is
low {cite:p}`Finkelman2008{pp. 447-448}`.

{cite:t}`Finkelman2008` applied it to the truncated SPRT. The curtailed test
stops whenever the SPRT does, so it never administers more items. In his first
simulation, with 1,136 operational three-parameter logistic items selected and
ordered by their information at the cut score, the stochastically curtailed test
was 7.64 to 10.41 items shorter on average than the truncated SPRT, at 13
abilities from $\theta_c - 0.6$ to $\theta_c + 0.6$, and its proportion of
correct decisions never differed from the SPRT's by more than .009
{cite:p}`Finkelman2008{pp. 457-459, Table 2}`. With content balancing and
Sympson-Hetter exposure control, it was 9.95 to 14.76 items shorter, again within
.009 {cite:p}`Finkelman2008{pp. 458-460, Table 3}`.

## Definition

Let $n_{\max}$ be the maximum test length, $\Lambda_n$ the SPRT's log-likelihood
ratio after $n$ items, $A$ and $B$ its upper and lower bounds (see the
{doc}`SPRT stopper's page </api/techniques/stopping/sprt-stopper>`), and
$C = (A + B)/2$ their midpoint. The truncated SPRT forces a decision after item
$n_{\max}$: above the cut if $\Lambda_{n_{\max}} \ge C$, below it otherwise
{cite:p}`Finkelman2008{p. 446, Equation 10}`. After $n$ items, the interim
decision $D_n^*$ is the one the same rule gives now: above the cut if
$\Lambda_n \ge C$, below it otherwise {cite:p}`Finkelman2008{p. 448}`.
Finkelman writes $N$ for $n_{\max}$, $k$ for $n$ and $\log\lambda_k$ for
$\Lambda_n$, and names the bounds and the error rates the other way round: his
$A$ is the lower bound and his $\alpha$ the probability of classifying below the
cut an examinee at $\theta_c + \delta$ (pp. 444-446). The definitions agree.

A ratio exactly at the midpoint is classified above the cut, as Finkelman's
Equation 10 does. The SPRT stopper puts a ratio of exactly 0 below the cut,
after {cite:t}`Bartroff2008{Equations 6 and 7}`, and classifies a test that a
cap ended by the sign of the ratio rather than by $C$, so the two stoppers can
classify the same session differently when the ratio is exactly at the midpoint,
or when $\alpha \ne \beta$ and the ratio lies between 0 and $C$.

The key probability is

$$
p_n(\theta) = \Pr_{\theta}\left[ D = D_n^* \mid \Lambda_n \right],
$$

the probability, at ability $\theta$, that the truncated SPRT's final decision
$D$ agrees with the interim one, given the statistic so far. After $n < n_{\max}$
items, the stopper {cite:p}`Finkelman2008{p. 448, Equations 11 and 12}`:

1. stops with the SPRT's decision if $\Lambda_n \ge A$ or $\Lambda_n \le B$;
2. otherwise stops with $D_n^*$ if $\Lambda_n \ne C$ and $p_n(\theta_c - \delta)$
   and $p_n(\theta_c + \delta)$ are both at least the threshold of $D_n^*$:
   $\gamma'$ for a decision above the cut, $\gamma$ for one below, with
   $.5 < \gamma, \gamma' \le 1$;
3. otherwise administers another item.

After item $n_{\max}$ the decision is forced by $C$. Usually the probability of a
decision above the cut grows with ability, so the binding point is the one least
favorable to the interim decision, $\theta_c - \delta$ for a decision above the
cut and $\theta_c + \delta$ for one below; this is the conservative "conditional
power" approach of clinical trials {cite:p}`Finkelman2008{p. 448}`. With
$\gamma = \gamma' = 1$ the rule stops only once no responses to the items to come
can change the decision, the curtailed truncated SPRT
{cite:p}`Finkelman2008{p. 449}`.

The error rates of the stochastically curtailed test at $\theta_c \pm \delta$ are
at most those of the truncated SPRT divided by $\gamma$ and $\gamma'$
{cite:p}`Finkelman2008{p. 453, Theorem 1}`, and it is weakly admissible, which
the truncated SPRT is not {cite:p}`Finkelman2008{pp. 455-456, Theorem 4}`. Both
results assume that the probabilities are computed exactly and that the order of
the items is known in advance {cite:p}`Finkelman2008{p. 452}`.

### Computation

$p_n$ depends on the $n_{\max} - n$ items still to come. It can be computed
exactly when $n$ is close to $n_{\max}$, and by the central limit theorem when
$n_{\max} - n$ is large {cite:p}`Finkelman2008{pp. 449-450, Equations 13-15}`.
The exact computation enumerates the $2^{n_{\max} - n}$ possible sets of
responses {cite:p}`Huebner2016{"Computation of PExact and PCLT"}`. Under $\theta$,
each item $i$ still to come adds to $\Lambda$ an independent increment with mean
and variance

$$
\mu_i = P_i(\theta)\,r_i^{(1)} + Q_i(\theta)\,r_i^{(0)},
\qquad
\sigma_i^2 = P_i(\theta)\,\big[r_i^{(1)}\big]^2 + Q_i(\theta)\,\big[r_i^{(0)}\big]^2 - \mu_i^2,
$$

where $r_i^{(1)} = \log[P_i(\theta_c + \delta)/P_i(\theta_c - \delta)]$ and
$r_i^{(0)} = \log[Q_i(\theta_c + \delta)/Q_i(\theta_c - \delta)]$.
$\Lambda_{n_{\max}}$ is then approximately normal with mean
$m = \Lambda_n + \sum_i \mu_i$ (Equation 14) and standard deviation
$s = (\sum_i \sigma_i^2)^{1/2}$ (Equation 15), so
$p_n \approx 1 - \Phi[(C - m)/s]$ when $D_n^*$ is above the cut and
$p_n \approx \Phi[(C - m)/s]$ when it is below (Equation 13). The approximation
looks only at $\Lambda_{n_{\max}}$, ignoring the response patterns for which the
SPRT would stop at a bound earlier with the other decision, which are generally
improbable {cite:p}`Finkelman2008{p. 450}`.

When items are selected adaptively, the items to come are not known after $n$
items. {cite:t}`Finkelman2008{p. 451}` puts a representative set in their place:
for selection by Fisher information at the maximum-likelihood estimate, the
$n_{\max} - n$ items most informative at the current estimate. Because the
representative set adds imprecision, he recommends raising the thresholds to
$\gamma + \xi(1 - \gamma)$ and $\gamma' + \xi(1 - \gamma')$, with $0 < \xi < 1$,
and found $\xi = 0.5$ to work well with $\gamma = \gamma' = .95$, which gives the
stopper's defaults of .975. His simulations, with items in an order fixed in
advance, used $\gamma = .95$ and $\gamma' = .9475$
{cite:p}`Finkelman2008{p. 457}`.

The stopper departs from {cite:t}`Finkelman2008` in three ways:

- **Representative set.** The items to come are always the representative set:
  the most informative remaining items at the current estimate, as many as
  $n_{\max} - n$ or as the bank has left. The stopper judges both the probability
  and the curtailment on them, not on the items the selector will choose.
- **Normal approximation throughout.** The stopper never enumerates the response
  patterns, where {cite:t}`Huebner2016{"Discussion"}` cautiously suggest
  switching from the normal approximation to the exact probability when five to
  eight items remain.
- **Curtailment.** It also stops whenever the curtailed test would, as
  Finkelman's simulated stochastically curtailed test did
  {cite:p}`Finkelman2008{p. 457}`: over the representative items, the decision
  cannot change when the responses least favorable to it, every one incorrect
  for a decision above the cut and every one correct for one below, leave
  $\Lambda_{n_{\max}}$ on the same side of $C$.

Finkelman's error bounds are proved for exact probabilities and a known item
order, which the stopper does not have, so they do not apply to it as proved.
{cite:t}`Finkelman2010` estimates the key probability "more aggressively" than
this standard formulation, which shortens tests further, and
{cite:t}`Sie2015` apply stochastic curtailment to the confidence-interval rule,
evaluating the probability at the current estimate or at an end point of its
confidence interval
{cite:p}`Sie2015{"Probability Calculations of the Stochastically Curtailed CI Stopping Rule"}`.
The stopper keeps the standard formulation of {cite:t}`Finkelman2008`.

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
       :cite:t:`Finkelman2008{p. 457}` used .2.
   * - ``alpha``
     - ``0.05``
     - Nominal probability :math:`\alpha` of classifying above the cut an examinee
       at :math:`\theta_c - \delta`, as for the SPRT stopper.
   * - ``beta``
     - ``0.05``
     - Nominal probability :math:`\beta` of classifying below the cut an examinee
       at :math:`\theta_c + \delta`, as for the SPRT stopper.
   * - ``max_items``
     - required
     - Maximum test length :math:`n_{\max}`, at least 1: the decision is forced
       there, and the key probability looks ahead to it. Keyword-only.
   * - ``gamma_above``
     - ``0.975``
     - Threshold :math:`\gamma'`, in (0.5, 1], of an interim decision above the
       cut: Finkelman's raised threshold with his :math:`\gamma' = .95` and
       :math:`\xi = 0.5`.
   * - ``gamma_below``
     - ``0.975``
     - Threshold :math:`\gamma`, in (0.5, 1], of an interim decision below the
       cut, from :math:`\gamma = .95` and :math:`\xi = 0.5`.
```

## Behavior and Comparison

The stopper stops at `max_items` items by itself, since no item is left to come,
so a {class}`~catsim.stopping.MaxLengthStopper` in the same
{class}`~catsim.stopping.StopRule` is optional; give one the same length, as in
`StopRule(StochasticCurtailmentStopper(0.0, max_items=30), MaxLengthStopper(30), min_items=5)`.
The stopper's `classify` method gives each session's interim decision, which is
the forced one at `max_items` ({ref}`classifying-examinees`). A bank that runs
out before `max_items` items does not make the stopper hold: the engine ends such
a session itself ({doc}`ADR-0010 </adr/0010-how-a-session-ends>`), and
`classify` then gives the interim decision. With fewer items left than
`max_items` allows, the stopper looks ahead over the items left.

The representative set mirrors selection by information at the current estimate,
such as {class}`~catsim.selection.MaxInfoSelector`'s. With another selector, or
with exposure control, the items administered can be less informative than the
set, and the probability is then too high; Finkelman raised the thresholds for
this imprecision {cite:p}`Finkelman2008{p. 451}`, as the defaults do. The
statistic reads only the responses, as the SPRT's does; the estimate only
chooses the representative items.

With thresholds of 1 the normal approximation stops only where it rounds to 1, at
about 8.3 standard deviations, so the stopper is then the curtailed truncated SPRT
over the representative items, up to that rounding.

## Guarantees

1. The stopper holds whenever the {class}`~catsim.stopping.SPRTStopper` with the
   same cut score, region and error rates holds, and once `max_items` items have
   been administered.
2. Before `max_items`, with items left in the bank and the ratio off the
   midpoint, it also holds when no responses to the items to come could change
   the decision forced at `max_items`, or when the agreement probability reaches
   the interim decision's threshold at both ends of the indifference region; and
   only then.
3. Before `max_items`, it never holds with the ratio exactly at the midpoint,
   which, with equal error rates, includes the state before the first response,
   nor with no item left in the bank.
4. `classify` gives the side of the midpoint on which the ratio lies, a ratio at
   the midpoint above the cut, whichever stopper ended the test.
5. The same items, responses, bank and estimate give the same decision and
   classification; the classification does not depend on the estimate.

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

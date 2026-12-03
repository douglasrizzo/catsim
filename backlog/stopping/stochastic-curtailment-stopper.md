---
title: Stochastic Curtailment Stopper
kind: technique
status: ready
priority: 3
effort: M
blocked_by: []
raised_by: []
---

**Module:** `catsim.stopping.classification.StochasticCurtailmentStopper` (planned)
**Reference:** Finkelman (2008)
**Last validated:** 2026-12-02, against Finkelman (2008); 2026-11-23, against Huebner & Finkelman (2016) and Sie, Finkelman, Bartroff & Thompson (2015) (PubMed Central full texts), the abstract of Finkelman (2010) and catR 3.17.
**Implementation guidance:** written against the strategy contract of ADR-0007 (`StepContext` in, a pure `classify(context)`, a single criterion for `StopRule`) on 2026-12-02.

# Stochastic Curtailment Stopper

## Motivation

SPRT and GLR stop only when their decision statistic already crosses a stopping
boundary. With a maximum test length, the truncated SPRT can keep administering
items whose responses cannot change the final classification: in Finkelman's
(2008, pp. 446-447, Table 1) Example 1, the sixth and last item leaves the
decision unchanged whichever way it is answered. Stochastic curtailment,
introduced for clinical trials, stops as soon as the probability that the
classification would change before the end of the test is small (Finkelman,
2008, pp. 447-448).

Finkelman (2008) applied it to the truncated SPRT. The curtailed test stops
whenever the SPRT does, so it never administers more items. In his first
simulation, with 1,136 operational three-parameter logistic items selected and
ordered by their information at the cut score, the stochastically curtailed test
was 7.64 to 10.41 items shorter on average than the truncated SPRT, at 13
abilities from $\theta_c - 0.6$ to $\theta_c + 0.6$, and its proportion of
correct decisions never differed from the SPRT's by more than .009
(pp. 457-459, Table 2). With content balancing and Sympson-Hetter exposure
control, it was 9.95 to 14.76 items shorter (pp. 458-460, Table 3).

## Definition

Let $J$ be the maximum test length, $\Lambda_k$ the SPRT log-likelihood ratio
after $k$ items, $A$ and $B$ the SPRT's upper and lower bounds (see the SPRT
stopper's page), and $C = (A + B)/2$ their midpoint, at which the truncated SPRT forces a
decision after item $J$: above the cut if $\Lambda_J \ge C$, below otherwise
(Finkelman, 2008, p. 446, Equation 10). After $k$ items, the interim decision
$D_k^*$ is the one the same rule gives now: above the cut if $\Lambda_k \ge C$,
below otherwise (p. 448). Finkelman names the bounds and the error rates the
other way round: his $A$ is the lower bound, and his $\alpha$ the false-negative
rate (pp. 444-446). The definitions agree.

The key probability is

$$
p_k(\theta) = \Pr_{\theta}\left[ D_J = D_k^* \mid \Lambda_k \right],
$$

the probability, at ability $\theta$, that the decision forced after item $J$
agrees with the interim decision, given the statistic so far and the responses
to the $J - k$ items still to come. After $k < J$ items, the stopper (Finkelman,
2008, p. 448, Equations 11 and 12):

1. stops with the SPRT's decision if $\Lambda_k \ge A$ or $\Lambda_k \le B$;
2. otherwise stops with $D_k^*$ if $\Lambda_k \ne C$ and $p_k(\theta_c - \delta)$
   and $p_k(\theta_c + \delta)$ are both at least the threshold of $D_k^*$:
   $\gamma'$ for a decision above the cut, $\gamma$ for one below, with
   $.5 < \gamma, \gamma' \le 1$;
3. otherwise administers another item.

After item $J$ the decision is forced by $C$. The probability of a decision above
the cut usually grows with ability, so the binding point is the one least
favorable to the interim decision: $\theta_c - \delta$ for a decision above the
cut and $\theta_c + \delta$ for one below (p. 448). This is the conservative
"conditional power" approach of clinical trials (p. 448). With
$\gamma = \gamma' = 1$ the rule stops only once no responses to the items to come
can change the decision, the curtailed truncated SPRT (p. 449).

The error rates of the stochastically curtailed test at $\theta_c \pm \delta$
are at most those of the truncated SPRT divided by $\gamma$ and $\gamma'$
(Theorem 1, p. 453), and it is weakly admissible, which the truncated SPRT is not
(Theorem 4, pp. 455-456). Both results assume that the probabilities are
computed exactly and that the order of the items is known in advance (p. 452).

### Computation

$p_k$ depends on the $J - k$ items still to come. Finkelman (2008, p. 449)
computes it exactly when $k$ is close to $J$, by enumerating the $2^{J-k}$
possible sets of responses (Huebner & Finkelman, 2016, "Computation of
$P_{Exact}$ and $P_{CLT}$"), and by the central limit theorem when $J - k$ is
large (pp. 449-450, Equations 13-15). Under $\theta$, each item $i$ still to come
adds to $\Lambda$ an independent increment with mean and variance

$$
\mu_i = P_i(\theta)\,r_i^{(1)} + Q_i(\theta)\,r_i^{(0)},
\qquad
\sigma_i^2 = P_i(\theta)\,\big[r_i^{(1)}\big]^2 + Q_i(\theta)\,\big[r_i^{(0)}\big]^2 - \mu_i^2,
$$

where $Q_i = 1 - P_i$,
$r_i^{(1)} = \log[P_i(\theta_c + \delta)/P_i(\theta_c - \delta)]$ and
$r_i^{(0)} = \log[Q_i(\theta_c + \delta)/Q_i(\theta_c - \delta)]$. $\Lambda_J$ is
then approximately normal with mean $m = \Lambda_k + \sum_i \mu_i$ (Equation 14)
and standard deviation $s = (\sum_i \sigma_i^2)^{1/2}$ (Equation 15), so
$p_k \approx 1 - \Phi[(C - m)/s]$ when $D_k^*$ is above the cut and
$p_k \approx \Phi[(C - m)/s]$ when it is below (Equation 13).

When items are selected adaptively, the items to come are not known at stage $k$.
Finkelman (2008, p. 451) puts a representative set in their place: for selection
by Fisher information at the maximum-likelihood estimate, the $J - k$ items most
informative at the current estimate. Because the representative set adds
imprecision, he recommends raising the thresholds to $\gamma + \xi(1 - \gamma)$
and $\gamma' + \xi(1 - \gamma')$, with $0 < \xi < 1$, and found $\xi = 0.5$ to work
well with $\gamma = \gamma' = .95$ (p. 451), which gives the planned defaults of
.975. His simulations, with items in an order fixed in advance, used $\gamma = .95$
and $\gamma' = .9475$ (p. 457).

The planned stopper uses the representative set and the normal approximation at
every stage. It also stops whenever the curtailed test would, as Finkelman's
simulated stochastically curtailed test did (p. 457): over the representative
items, the decision cannot change when the responses least favorable to it,
every one incorrect for a decision above the cut and every one correct for one
below, leave $\Lambda_J$ on the same side of $C$. It departs from Finkelman in
computing no exact probabilities near $J$, and in judging both the probability
and the curtailment on the representative items rather than the items the
selector will choose.

Finkelman (2010, abstract) estimates the key probability "more aggressively"
than the standard formulation, which shortens tests further; Sie et al. (2015,
"Probability Calculations of the Stochastically Curtailed CI Stopping Rule") use
variations from it that evaluate the probability at the current estimate or at
an end point of its confidence interval. The planned stopper keeps Finkelman's
(2008) formulation. His error bounds above are proved for exact probabilities
and a known item order, which the planned stopper does not have, so they do not
apply to it as proved; Finkelman raises the thresholds for the imprecision of
the representative set (p. 451). Sie et al.
(2015) apply stochastic curtailment to the confidence-interval rule, catsim's
confidence-interval stopper, as well.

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
     - Classification cut point inherited from the SPRT base.
   * - ``indifference``
     - ``0.2``
     - Indifference half-width.
   * - ``alpha``
     - ``0.05``
     - Type I error rate for the underlying SPRT rule.
   * - ``beta``
     - ``0.05``
     - Type II error rate for the underlying SPRT rule.
   * - ``max_items``
     - required
     - Maximum test length :math:`J`; the decision is forced there, and the key probability looks
       ahead to it.
   * - ``gamma_above``
     - ``0.975``
     - Threshold :math:`\gamma'`, in (0.5, 1]: an interim decision above the cut stops the test when
       the probability that the decision forced at ``max_items`` agrees with it is at least this
       under both boundary points. The default is Finkelman's (2008, p. 451) raised threshold
       for adaptive selection, :math:`\gamma' + \xi(1 - \gamma')`, with his :math:`\gamma' = .95`
       and :math:`\xi = 0.5`.
   * - ``gamma_below``
     - ``0.975``
     - Threshold :math:`\gamma`, in (0.5, 1], for an interim decision below the cut. The default is
       the same raised threshold, from :math:`\gamma = .95` and :math:`\xi = 0.5`.
```

## Behavioral Contracts

Any correct implementation must satisfy the following properties:

1. If the underlying SPRT rule already stops, stochastic curtailment must respect that decision immediately.
2. Before `max_items`, the rule stops when no responses to the representative items to come could change the decision forced at `max_items`.
3. Otherwise it evaluates the probability that the decision forced at `max_items` agrees with the interim decision under both $\theta_c - \delta$ and $\theta_c + \delta$, and stops when both are at least `gamma_above` for an interim decision above the cut, or `gamma_below` for one below.
4. When it stops early, it emits the interim decision: above the cut if the log-likelihood ratio is at least the midpoint of the SPRT bounds, below otherwise. A statistic exactly at the midpoint is never curtailed: its agreement probability is below one half, and so below both thresholds.
5. The rule never administers more items than the SPRT with the same bounds and maximum length, and it stops at `max_items`.
6. Thresholds outside (0.5, 1], NaN included, and a missing `max_items` or one below 1 are rejected at construction time.
7. Like the SPRT, the rule reads the responses from the context; it reads the context's `theta` only to choose the representative items still to come.

## References

Finkelman, M. (2008). On using stochastic curtailment to shorten the SPRT in sequential mastery testing. *Journal of Educational and Behavioral Statistics*, 33(4), 442-463. <https://doi.org/10.3102/1076998607308573>. Not openly available; Huebner and Finkelman (2016) describe the method.

Finkelman, M. D. (2010). Variations on stochastic curtailment in sequential mastery testing. *Applied Psychological Measurement*, 34(1), 27-45. <https://doi.org/10.1177/0146621609336113>. Not openly available; Sie et al. (2015) describe some of its variations.

Huebner, A. R., & Finkelman, M. D. (2016). On computing the key probability in the stochastically curtailed sequential probability ratio test. *Applied Psychological Measurement*, 40(2), 142-156. <https://doi.org/10.1177/0146621615611633>. Open copy: [PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC5982174/) (full text without page numbers; cited here by section).

Sie, H., Finkelman, M. D., Bartroff, J., & Thompson, N. A. (2015). Stochastic curtailment in adaptive mastery testing: Improving the efficiency of confidence interval-based stopping rules. *Applied Psychological Measurement*, 39(4), 278-292. <https://doi.org/10.1177/0146621614561314>. Open copy: [PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC5978543/) (full text without page numbers; cited here by section).

## Implementation Guidance

:::{note}
This section is for contributors and agents implementing this technique.
It is removed when the spec is promoted to a technique page.
:::

**Proposed location:** `src/catsim/stopping/classification.py`, next to `SPRTStopper`, which it
extends.

**Mock implementation:**

```python
# src/catsim/stopping/classification.py (added to the module; the imports are those it does not have yet)

from scipy.special import ndtr

from .base import _remaining

if TYPE_CHECKING:
  from irtlib.typing import FloatArray

# Finkelman's (2008) thresholds lie in (0.5, 1]: at one half or below, a decision could be curtailed
# while the opposite one is as likely.
_MIN_GAMMA = 0.5


@dataclass(frozen=True, kw_only=True)
class StochasticCurtailmentStopper(SPRTStopper):
  r"""Stop the SPRT early once its decision at the maximum length is settled or likely enough.

  The interim decision is the one the truncated SPRT would force now: above the cut if the
  log-likelihood ratio is at least the midpoint of the bounds. The stopper stops when the SPRT
  does; when no responses to the items to come could change the decision forced after `max_items`
  items; or when the probability that the forced decision agrees with the interim one is at least
  the threshold of that decision under both ends of the indifference region. The items to come are
  the most informative remaining ones at the current estimate.

  Parameters
  ----------
  cut_score, indifference, alpha, beta
      As for :class:`SPRTStopper`.
  max_items : int
      Maximum test length :math:`J`, at which the decision is forced. Keyword-only and required.
  gamma_above : float, optional
      Agreement probability at which an interim decision above the cut is curtailed, in (0.5, 1].
      Default is 0.975.
  gamma_below : float, optional
      Agreement probability at which an interim decision below the cut is curtailed, in (0.5, 1].
      Default is 0.975.

  Raises
  ------
  ValueError
      If `max_items` is below 1 or a threshold is not in (0.5, 1], or as for :class:`SPRTStopper`.
  """

  max_items: int
  gamma_above: float = 0.975
  gamma_below: float = 0.975

  def __post_init__(self) -> None:
    """Validate the SPRT's parameters, the maximum length and the curtailment thresholds."""
    super().__post_init__()
    if self.max_items < 1:
      msg = f"max_items must be at least 1, got {self.max_items}"
      raise ValueError(msg)
    # written so that NaN fails the check too
    if not (_MIN_GAMMA < self.gamma_above <= 1 and _MIN_GAMMA < self.gamma_below <= 1):
      msg = f"gamma_above and gamma_below must be in (0.5, 1], got {self.gamma_above} and {self.gamma_below}"
      raise ValueError(msg)

  @property
  def midpoint(self) -> float:
    """Return the midpoint of the SPRT's bounds, which decides the interim and the forced classification."""
    return (self.upper + self.lower) / 2

  @override
  def classify(self, context: StepContext) -> Classification:
    """Return the interim decision, which is also the decision forced after `max_items` items.

    Parameters
    ----------
    context : StepContext
        The session to classify.

    Returns
    -------
    Classification
        ``ABOVE_CUT`` if the log-likelihood ratio is at least the midpoint of the bounds,
        ``BELOW_CUT`` otherwise.
    """
    above = self.log_likelihood_ratio(context) >= self.midpoint
    return Classification.ABOVE_CUT if above else Classification.BELOW_CUT

  def agreement_probability(self, context: StepContext) -> float:
    """Return the probability that the decision forced after `max_items` items agrees with the interim one.

    It is the normal approximation over the representative items to come, the smaller of its values
    at the two ends of the indifference region.

    Parameters
    ----------
    context : StepContext
        The session to check.

    Returns
    -------
    float
        The probability, 1 once no item is to come.
    """
    return self._agreement(self.log_likelihood_ratio(context), self._to_come(context))

  def _to_come(self, context: StepContext) -> FloatArray:
    """Return the representative items to come: the most informative remaining ones at the current estimate."""
    # Finkelman (2008) chose them so for selection by information at the current estimate: as many
    # as `max_items` minus the test length, or fewer if fewer items remain
    candidates = _remaining(context)
    to_come = max(self.max_items - len(context.administered_items), 0)
    item_bank = context.item_bank
    information = irt.information(context.theta, item_bank.get_items(candidates))
    return item_bank.get_items(candidates[numpy.argsort(-information, kind="stable")[:to_come]])

  def _increments(self, items: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return each item's increase of the statistic after a correct and after an incorrect response."""
    lower, upper = self.cut_score - self.indifference, self.cut_score + self.indifference
    # from the logits, so an item whose probability rounds to 0 or 1 at both points gives finite ratios
    log_p_upper, log_q_upper = irt.log_response_probabilities(upper, items)
    log_p_lower, log_q_lower = irt.log_response_probabilities(lower, items)
    return log_p_upper - log_p_lower, log_q_upper - log_q_lower

  def _agreement(self, statistic: float, items: FloatArray) -> float:
    """Return the agreement probability of the statistic over the items to come, the smaller at the two points."""
    if len(items) == 0:
      return 1.0
    above = statistic >= self.midpoint
    correct, incorrect = self._increments(items)
    probabilities = []
    # Equations 11 and 12 require the probability under both points; the one least favorable to the
    # interim decision is usually the smaller
    for theta in (self.cut_score - self.indifference, self.cut_score + self.indifference):
      probability = irt.icc(theta, items)
      means = probability * correct + (1 - probability) * incorrect
      variances = probability * correct**2 + (1 - probability) * incorrect**2 - means**2
      mean, sd = statistic + float(means.sum()), math.sqrt(max(float(variances.sum()), 0.0))
      if sd == 0:
        probabilities.append(1.0 if (mean >= self.midpoint) == above else 0.0)
        continue
      z = (self.midpoint - mean) / sd
      probabilities.append(float(ndtr(-z) if above else ndtr(z)))
    return min(probabilities)

  @override
  def stop(self, context: StepContext) -> bool:
    """Return whether the SPRT stops, or the decision forced at `max_items` is settled or likely enough.

    Parameters
    ----------
    context : StepContext
        The session to check.

    Returns
    -------
    bool
        True if the log-likelihood ratio has reached a bound, no item is to come, no responses to
        the items to come could change the forced decision, or the agreement probability is at
        least the interim decision's threshold; False otherwise.
    """
    if super().stop(context):
      return True
    items = self._to_come(context)
    # at max_items, or with no item left, the decision is forced
    if len(items) == 0:
      return True
    statistic = self.log_likelihood_ratio(context)
    above = statistic >= self.midpoint
    correct, incorrect = self._increments(items)
    # Curtailment: a correct response raises the statistic and an incorrect one lowers it, so the
    # decision is settled if the least favorable responses leave the forced decision unchanged.
    least_favorable = statistic + float(incorrect.sum() if above else correct.sum())
    if (least_favorable >= self.midpoint) == above:
      return True
    return self._agreement(statistic, items) >= (self.gamma_above if above else self.gamma_below)
```

**Implementation notes:**

- The sketch implements the definition: the SPRT's own stop, the curtailment over the
  representative items, the agreement probability under both ends of the indifference region, the
  interim and forced decisions by the midpoint of the bounds, and the two thresholds.
- It extends `SPRTStopper`: it stops whenever the SPRT does (Contract 1, hence Contract 5), and
  overrides `classify` with the midpoint decision. With `alpha == beta` the midpoint is 0 and the
  two classifications differ only for a statistic of exactly 0. `kw_only=True` lets the new
  required `max_items` follow the SPRT's fields that have defaults.
- No early stop needs a guard for a statistic exactly at the midpoint (Contract 4). At an end of
  the indifference region, an item's expected increment favors that end: at
  $\theta_c - \delta$ it is minus the item's Kullback-Leibler divergence, which is negative. So an
  interim decision above the cut taken at $\Lambda_k = C$ has an agreement probability below one
  half at $\theta_c - \delta$, below both thresholds; and the responses least favorable to it, all
  incorrect, lower the statistic below $C$, so the curtailment never settles it.
- With both thresholds 1, the normal approximation stops only when it rounds to 1, at $z$ beyond
  about 8.3, so the rule is the curtailed truncated SPRT up to that rounding.
- No per-session state: the probability and the classification are computed from the context.
  The stopper reads `theta` only to rank the items to come.
- `max_items` belongs to the stopper because the look-ahead needs it. The stopper stops at that
  length by itself, since no item is left to come, so a `MaxLengthStopper` is optional; if a rule
  has one, give it the same length:
  `StopRule(StochasticCurtailmentStopper(0.0, max_items=30), MaxLengthStopper(30), min_items=5)`.
- `_remaining` is the bank stoppers' helper (the minimum-information spec). This stopper is the
  second module to use it, so its PR puts it in `stopping/base.py`, moving it from
  `stopping/bank.py` if the minimum-information stopper is implemented already, and the bank
  stoppers import it from there.
- The log-likelihood ratios of the items to come use the log-probabilities that
  `irt.log_response_probabilities` computes from the logits. Taking `numpy.log1p(-p)` of the
  probabilities instead gives $-\infty$ for an item whose probability rounds to 1 at both boundary
  points, and the difference of two such values is NaN, which the comparison with the threshold
  would silently read as False.
- The look-ahead assumes the items to come are about as informative as the representative set,
  which holds for an information-based selector and less for an exposure-controlled one; Finkelman
  raises the thresholds for this imprecision, which the defaults follow.

**Testing notes:**

On a bank of two-parameter logistic items with $a = 1$ and $b = \theta_c = 0$, and $\delta = 0.2$,
each item adds $+0.2$ to the statistic when answered correctly and $-0.2$ when not. At
$\theta_c - \delta$ an item's increment has mean $0.2\,(2\sigma(-0.2) - 1) \approx -0.019934$ and
variance about $0.039603$; at $\theta_c + \delta$ the mean is $+0.019934$. With the default error
rates the midpoint is 0 and $A = \log 19 \approx 2.944$.

- Agreement probability, 10 items to come, interim decision above the cut: with $\Lambda_k = 1.0$
  it is $0.89837$ at $\theta_c - \delta$ and $0.97166$ at $\theta_c + \delta$, so `agreement_probability`
  returns $0.89837$ and the test continues. With $\Lambda_k = 1.6$ it is $0.98698$ and the test
  stops above the cut by the default threshold (Contract 3); with $\Lambda_k = 1.4$ it is
  $0.97180$, so the test continues with `gamma_above=0.975` and stops with `gamma_above=0.97`.
- Curtailment (Contract 2): with one item to come and $\Lambda_k = 0.2$, even an incorrect response
  leaves the statistic at the midpoint, so the test stops above the cut, though the agreement
  probability is only $0.81722$. With $\Lambda_k = 2.0$ and 10 items to come it stops the same way.
  With one item to come and $\Lambda_k = -0.2$ a correct response would move the decision above
  the cut, and the agreement probability is $0.81722$, so the test continues; with
  $\Lambda_k = -0.4$ it stops below the cut.
- Contract 4: a statistic of exactly 0 with items to come is not curtailed, whatever the thresholds.
- Contract 1: a statistic at a bound stops the test whatever the agreement probability.
- Contract 5: a seeded session with the curtailed stopper is a prefix of the session with the
  plain SPRT and the same seed, since `stop` draws no random numbers.
- Contract 6: thresholds of 0.5 or less, above 1 or NaN, `max_items` below 1 and a missing
  `max_items` are rejected at construction.
- At $k = J$ the stopper stops with the forced decision.
- Under the four-parameter logistic, `agreement_probability` is the smaller of the two points'
  values, computed independently from the formulas of the definition.

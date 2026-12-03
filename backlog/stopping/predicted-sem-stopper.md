---
title: Predicted-SEM Stopper
kind: technique
status: ready
priority: 3
effort: M
blocked_by: []
raised_by: []
---

**Module:** `catsim.stopping.bank.PredictedSEMStopper` (planned)
**Reference:** Choi, Grady, and Dodd (2011)
**Last validated:** 2026-12-02, against Choi, Grady & Dodd (2011, PubMed Central author manuscript).
**Implementation guidance:** written against the strategy contract of ADR-0007 (`StepContext` in, a single criterion for `StopRule`) on 2026-12-02. The sketch calls `expected_posterior_variance`, which irtlib does not have yet (Implementation notes).

# Predicted-SEM Stopper

## Motivation

Plain SE-threshold stopping can chase an unreachable target. If the remaining
item bank is too weak at the current ability estimate, a CAT may continue
administering items even though no available next item can push the standard
error below the desired threshold. It also stops as soon as the target is
reached, even when one or two more items would still improve precision
substantially (Choi et al., 2011, Introduction).

The predicted standard error reduction (PSER) rule of Choi, Grady, and Dodd
(2011) asks whether another item is worth administering. It predicts how much
the best remaining item would reduce the standard error, stops before the
target is reached when that reduction is negligible, and continues past the
target when it is still substantial (Method, "Stopping Criteria"; Discussion).

## Definition

Let $\mathbf{u}$ be the responses so far, $\mathcal{R}$ the remaining items and
$\tau$ the target standard error. The current standard error is the standard
deviation of the posterior of the responses,

$$
SE = \mathrm{Var}(\theta \mid \mathbf{u})^{1/2},
$$

the standard error of an EAP estimate. The standard error predicted after
administering remaining item $i$ is the square root of its predictive posterior
variance, the objective of minimum expected posterior variance (MEPV) item
selection (Choi et al., 2011, Method, "Stopping Criteria"):

$$
SE_i^{+}
=
\left[
  \sum_{r} p_i(r \mid \mathbf{u})\,
  \mathrm{Var}(\theta \mid \mathbf{u}, U_i = r)
\right]^{1/2},
$$

where $p_i(r \mid \mathbf{u}) = \int P(U_i = r \mid \theta)\, p(\theta \mid \mathbf{u})\, d\theta$
is the posterior predictive probability of response $r$ to item $i$, correct or
incorrect for catsim's dichotomous items. Let

$$
\Delta
=
\max_{i \in \mathcal{R}}
\left[ SE - SE_i^{+} \right]
$$

be the largest predicted reduction. With two thresholds $H^{+}$ and $H^{-}$:

- if $SE \le \tau$, the test stops unless $\Delta \ge H^{+}$;
- if $SE > \tau$, the test continues unless $\Delta < H^{-}$.

Choi et al. (2011, Method, "Stopping Criteria") call $H^{+}$ and $H^{-}$ the
hyper and hypo parameters. Once the standard error falls below the target, the
test continues if "any remaining item in the pool is expected to reduce the
standard error by 0.03 or more"; before then, it stops unless some item would
reduce it "by at least 0.01". Their test selected items by MEPV, whose next item
is the remaining item with the smallest predictive posterior variance, so its
predicted reduction is $\Delta$. They used $\tau = 0.3$, $H^{+} = 0.03$ and
$H^{-} = 0.01$, with tests of 3 to 15 items, EAP estimates under a standard
normal prior, and items of the graded response model with five response
categories (Method, "CAT Simulations" and "Construction of Item Pools"). They
set $H^{+}$ three times as large as $H^{-}$ because they considered stopping
after the target is met the smaller risk (Discussion).

Choi et al. describe the current standard error only as "the standard error
associated with the current theta estimate"; with their EAP estimates it is the
posterior standard deviation above. The planned stopper computes both standard
errors from its own posterior, on a grid and under a prior that default to those
of catsim's EAP estimator, so it works with any estimator: with EAP on the same
grid and prior, its current standard error is the one the estimator reports;
with another estimator the two can differ, and the stopper judges the
posterior's. Choi et al.'s target is met once the standard error "falls below"
it; the planned stopper also counts a standard error equal to the target as
met, as catsim's standard-error stopper does.

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``max_se``
     - required
     - Target standard error :math:`\tau`.
   * - ``hyper``
     - ``0.03``
     - Threshold :math:`H^{+}`: once the target is met, the test continues if some remaining item
       is predicted to reduce the standard error by at least this much.
   * - ``hypo``
     - ``0.01``
     - Threshold :math:`H^{-}`: before the target is met, the test stops if no remaining item is
       predicted to reduce the standard error by at least this much.
   * - ``grid``
     - ``QuadratureGrid.uniform()``
     - Quadrature grid on which the posteriors are computed, the EAP estimator's default.
   * - ``log_prior``
     - ``normal_log_prior(0, 1)``
     - Prior of the posteriors, the EAP estimator's default.
```

## Behavior and Comparison

The hypo threshold ends tests where the remaining items carry little information
at the examinee's ability: "Hypo cases occur where information is scarce", and
there the rule "shortened the CAT when information was scarce without unduly
compromising measurement precision" (Choi et al., 2011, Discussion). Hypo stops
were more frequent in item pools whose information did not match the ability
distribution, for which the authors suggest that the hypo threshold "may need to
be adjusted based on the pool size" (Results, "Results Conditional on Theta").
The hyper threshold lengthens tests that one more item would still improve.

## Behavioral Contracts

Any correct implementation must satisfy the following properties:

1. If the current standard error is at most the target and no remaining item is predicted to reduce it by at least `hyper`, the stopper stops the test.
2. If the current standard error is at most the target but some remaining item is predicted to reduce it by at least `hyper`, the stopper does not stop the test.
3. If the current standard error is above the target, the stopper stops the test if and only if no remaining item is predicted to reduce it by at least `hypo`.
4. Both standard errors come from the posterior of the context's items and responses, on the stopper's grid and prior: the context's `theta` and `se` are not read. With `EAPEstimator` on the same grid and prior, the current standard error equals the estimator's `se`.
5. The stopper needs access to the full item bank because it depends on the remaining items, not only the administered set.
6. With no administered items, the stopper does not terminate solely from the predicted-SEM criterion.
7. The stopper is a single criterion: the minimum test length and the length cap come from `StopRule`'s `min_items` and a `MaxLengthStopper` it is combined with. With no remaining item, no reduction is possible, and it stops.

## References

Choi, S. W., Grady, M. W., & Dodd, B. G. (2011). A new stopping rule for computerized adaptive testing. *Educational and Psychological Measurement*, 71(1), 37-53. <https://doi.org/10.1177/0013164410387338>. Open copy: [PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC3028267/) (author manuscript without the journal's page numbers; cited here by section).

## Implementation Guidance

:::{note}
This section is for contributors and agents implementing this technique.
It is removed when the spec is promoted to a technique page.
:::

**Proposed location:** `src/catsim/stopping/bank.py`, next to `MinInfoInBankStopper`; the module
imports the `_remaining` helper from `.base`.

**Mock implementation:**

```python
# src/catsim/stopping/bank.py (added to the module; the imports are those it does not have yet)

import math

from irtlib.quadrature import (
  GridPrior,
  LogPrior,
  QuadratureGrid,
  expected_posterior_variance,  # planned in irtlib, see the implementation notes
  normal_log_prior,
  posterior_variance,
)


class PredictedSEMStopper(BaseStopper):
  """Stop once no remaining item is predicted to reduce the posterior standard deviation enough.

  The predicted standard error reduction rule of Choi, Grady and Dodd (2011). The current standard
  error is the standard deviation of the posterior of the responses, and the one predicted after a
  remaining item is the square root of its expected posterior variance. Once the current standard
  error is at most `max_se`, the test stops unless an item would still reduce it by `hyper`; before
  that, it continues unless no item would reduce it by `hypo`.

  Parameters
  ----------
  max_se : float
      Target standard error. Must be positive.
  hyper : float, optional
      Reduction that keeps the test going once the target is met. Must not be negative. Default
      is 0.03.
  hypo : float, optional
      Reduction below which the test stops before the target is met. Must not be negative.
      Default is 0.01.
  grid : QuadratureGrid or None, optional
      Grid on which the posteriors are computed. Default is ``QuadratureGrid.uniform()``, as for
      :class:`~catsim.estimation.EAPEstimator`.
  log_prior : LogPrior or None, optional
      Vectorized log-density of the prior. Default is ``normal_log_prior()``, the standard normal,
      as for :class:`~catsim.estimation.EAPEstimator`.

  Raises
  ------
  ValueError
      If `max_se` is not positive, or `hyper` or `hypo` is negative (NaN included).
  """

  def __init__(
    self,
    max_se: float,
    hyper: float = 0.03,
    hypo: float = 0.01,
    grid: QuadratureGrid | None = None,
    log_prior: LogPrior | None = None,
  ) -> None:
    # written so that NaN fails the checks too
    if not max_se > 0:
      msg = f"max_se must be positive, got {max_se}"
      raise ValueError(msg)
    if not (hyper >= 0 and hypo >= 0):
      msg = f"hyper and hypo must not be negative, got {hyper} and {hypo}"
      raise ValueError(msg)
    self._max_se, self._hyper, self._hypo = float(max_se), float(hyper), float(hypo)
    # Kept as given for the repr, as EAPEstimator does: the default grid's repr would list every
    # node, and a prior function has no source form.
    self._grid_argument = grid
    self._log_prior_argument = log_prior
    self._grid_prior = GridPrior(
      grid if grid is not None else QuadratureGrid.uniform(),
      log_prior if log_prior is not None else normal_log_prior(),
    )

  @override
  def __repr__(self) -> str:
    """Return the stopper as a constructor call that names every argument, with None for a default."""
    return (
      f"{type(self).__name__}(max_se={self._max_se!r}, hyper={self._hyper!r}, hypo={self._hypo!r}, "
      f"grid={self._grid_argument!r}, log_prior={self._log_prior_argument!r})"
    )

  @override
  def stop(self, context: StepContext) -> bool:
    """Return whether the largest predicted reduction of the standard error is below its threshold.

    Parameters
    ----------
    context : StepContext
        The session to check. Its ``theta`` and ``se`` are not used.

    Returns
    -------
    bool
        True if the best remaining item is predicted to reduce the posterior standard deviation by
        less than `hyper` when it is at most `max_se`, or by less than `hypo` otherwise, or if no item
        remains; False otherwise, and always False before the first item.
    """
    if not context.administered_items:
      return False
    candidates = _remaining(context)
    # Contract 7: with no item left, nothing can reduce the error, whatever the thresholds.
    if candidates.size == 0:
      return True
    item_bank, nodes = context.item_bank, self._grid_prior.nodes
    administered = item_bank.get_items(context.administered_items)
    post = self._grid_prior.posterior(irt.log_likelihood(nodes, [context.responses], administered))
    current = math.sqrt(float(posterior_variance(post, nodes)[0]))
    expected = expected_posterior_variance(post[0], nodes, irt.icc(nodes, item_bank.get_items(candidates)))
    # the largest reduction comes from the smallest expected posterior variance, the item MEPV
    # selection would administer next
    reduction = current - math.sqrt(float(expected.min()))
    # a standard error equal to the target meets it, as in StandardErrorStopper
    return reduction < (self._hyper if current <= self._max_se else self._hypo)
```

**Implementation notes:**

- The expected posterior variance is MEPV's kernel, `_expected_posterior_variance` in the MEPV
  card's sketch. The stopping layer may not import the selection layer (`[tool.importlinter]` in
  `pyproject.toml`), and the kernel is IRT computation, which belongs in irtlib (ADR-0024): add it to
  `irtlib.quadrature` as `expected_posterior_variance`, next to `posterior_variance`, bump catsim's
  irtlib pin, and call it from both `MEPVSelector` and this stopper. Whichever of the two cards is
  implemented first makes the irtlib change.
- `max_se` is `StandardErrorStopper`'s name for the same target (ADR-0023, one name per concept).
  The rule replaces `StandardErrorStopper` rather than adding to it: both branches compare with the
  target. Combine it with a cap and a minimum length:
  `StopRule(PredictedSEMStopper(0.3), MaxLengthStopper(15), min_items=3)`, Choi et al.'s 3 to 15
  items.
- The stopper reads neither `theta` nor `se` (Contract 4). Paired with `MLEstimator`, its standard
  error is the posterior's under its prior, not the Fisher standard error the estimator reports;
  `uniform_log_prior` makes its posterior the normalized likelihood.
- Why not predict from Fisher information, $[I(\hat\theta \mid \mathcal{A}) + I_i(\hat\theta)]^{-1/2}$,
  which needs no grid: that ignores the prior, so early in a test and on weak banks its standard
  errors and reductions are larger than the posterior's, and Choi et al.'s thresholds, set on
  posterior standard deviations, act at other points. Measured on 2026-12-02 with an EAP estimator,
  maximum-information selection and 1,000 examinees from $N(0, 1)$:
  - a 300-item 2PL bank with $a \sim U(1, 2.5)$, target 0.3, 3 to 15 items: after 1 item the
    Fisher standard error averaged 1.090 against a posterior 0.759, and the predicted reduction
    0.428 against 0.142; from 8 items on the two mean standard errors differ by at most 0.003, and
    the decisions at each test length agreed for 96-100% of the examinees; mean lengths 10.10
    (Fisher) and 9.96 (posterior);
  - a 300-item 2PL bank with $a \sim U(0.5, 1.2)$, target 0.4, 3 to 30 items: mean lengths 19.5
    and 16.6, tests stopped before the target 19% and 99%, RMSE 0.393 and 0.421. Information is
    scarce on this bank, and the posterior rule's hypo stops are the behaviour Choi et al. describe.
- Each check costs one posterior and one table of the remaining items at the grid's nodes, about
  one MEPV selection: about 0.33 ms per check on the 300-item bank above, against 0.03 ms for a
  Fisher prediction. The table depends only on the bank and the grid, so it may be cached per bank,
  as MEPV caches its own (ADR-0008), if a measurement calls for it.
- A stopper is pure (`BaseStopper`): the same context gives the same answer.

**Testing notes:**

- Hand-worked, on a grid of two nodes at $\pm 1$ with equal weights and a flat prior
  (`uniform_log_prior(-2, 2)`), with two-parameter logistic items of $a = \ln 4$ and $b = 0$, whose
  probabilities of a correct response are $0.2$ at $-1$ and $0.8$ at $1$. After one correct
  response the posterior is $(0.2, 0.8)$, with standard deviation $0.8$. A remaining identical item
  is answered correctly with posterior predictive probability $0.68$, giving a posterior of
  $(1/17, 16/17)$ with variance $64/289$, and incorrectly with probability $0.32$, giving
  $(0.5, 0.5)$ with variance $1$. Its expected posterior variance is
  $0.68 \cdot 64/289 + 0.32 = 8/17$, so the predicted standard error is
  $\sqrt{8/17} \approx 0.68599$ and the reduction $\approx 0.11401$. With `max_se=0.5` (target not
  met), `hypo=0.12` stops and `hypo=0.11` continues (Contract 3); with `max_se=0.9` (target met),
  `hyper=0.12` stops and `hyper=0.11` continues (Contracts 1 and 2).
- An independent route: `EAPEstimator` with the same grid and prior gives the current standard
  error as `se`, and each branch's variance as `se**2` on the context with the hypothetical response
  appended (`dataclasses.replace`); weighted by the posterior predictive probabilities, they
  reproduce the reduction that decides.
- Contract 4: in sessions run with `EAPEstimator()`, the stopper's current standard error equals
  the session's reported `se`; the same items and responses with another `theta` and `se` give the
  same decision.
- Contract 6: no administered items never stop.
- Contract 7: with every item administered, it stops.
- Parameter validation, NaN included.

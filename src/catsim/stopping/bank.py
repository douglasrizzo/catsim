"""Stop a test once the candidate items have too little left to add."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

import numpy
from irtlib import irt
from irtlib.quadrature import (
  GridPrior,
  LogPrior,
  QuadratureGrid,
  expected_posterior_variance,
  normal_log_prior,
  posterior_variance,
)

from .base import BaseStopper, _remaining

if TYPE_CHECKING:
  from irtlib.typing import IntArray

  from ..context import StepContext


@dataclass(frozen=True)
class MinInfoInBankStopper(BaseStopper):
  """Stop once no candidate item gives at least a minimum information at the current estimate.

  The candidate items are those neither administered nor excluded, and their Fisher information is
  taken at ``context.theta``. When none is left, the stopper does not hold: the engine ends the
  session with ``StopReason.NO_ITEMS``, as with any stopper. It holds before the first item if the
  bank has no item informative enough at the starting estimate: a
  :class:`~catsim.stopping.StopRule` with `min_items` of at least 1 prevents that.

  Parameters
  ----------
  min_info : float
      Information threshold. The test stops once every candidate item gives less than this at the
      current estimate. Must be positive and finite.

  Raises
  ------
  ValueError
      If `min_info` is not positive and finite (zero, negative, infinite or NaN).

  Notes
  -----
  For full algorithmic details, see :doc:`/api/techniques/stopping/min-info-bank-stopper`.

  Examples
  --------
  Two items at difficulty 0, with discriminations 2 and 1, give 1 and 0.25 at an estimate of 0:

  >>> import numpy
  >>> from catsim import StepContext
  >>> from irtlib import ItemBank
  >>> from catsim.stopping import MinInfoInBankStopper
  >>> bank = ItemBank(numpy.array([[2.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]]))
  >>> stopper = MinInfoInBankStopper(0.5)
  >>> stopper.stop(StepContext(item_bank=bank, rng=numpy.random.default_rng(0)))
  False
  >>> stopper.stop(
  ...   StepContext(item_bank=bank, rng=numpy.random.default_rng(0), administered_items=(0,), responses=(True,))
  ... )
  True
  """

  min_info: float

  def __post_init__(self) -> None:
    """Validate the threshold."""
    # no information is below 0, a negative number or NaN, so the test would never stop; every information is below
    # infinity, so every test would stop at its start
    if not (math.isfinite(self.min_info) and self.min_info > 0):
      msg = f"min_info must be positive and finite, got {self.min_info}"
      raise ValueError(msg)

  @override
  def stop(self, context: StepContext) -> bool:
    """Return whether no candidate item gives at least `min_info` at the current estimate.

    Parameters
    ----------
    context : StepContext
        The session to check.

    Returns
    -------
    bool
        True if at least one item is neither administered nor excluded, and every such item gives
        less than `min_info` at ``context.theta``; False otherwise, also when no such item is left.
    """
    candidates = _remaining(context)
    # an exhausted bank is the engine's to report, as StopReason.NO_ITEMS (ADR-0010)
    if candidates.size == 0:
      return False
    return float(numpy.max(context.item_bank.information(context.theta)[candidates])) < self.min_info


@dataclass(frozen=True)
class PSERStopper(BaseStopper):
  r"""Stop once no candidate item is predicted to reduce the standard error by enough.

  The predicted standard error reduction rule (PSER). The standard error is the standard deviation
  of the posterior of the context's items and responses, on `grid` and under `log_prior`, and the
  one predicted after a candidate item, one neither administered nor excluded, is the square root
  of the item's expected posterior variance; the context's ``theta`` and ``se`` are not read. Until
  the standard error is below `max_se`, the test stops once no candidate item is predicted to reduce
  it by at least `hypo`; once it is below, the test stops unless one is predicted to reduce it by at
  least `hyper`. With no candidate item left, the stopper does not hold: the engine ends the
  session with ``StopReason.NO_ITEMS``. Before the first item the posterior is the prior, and the
  stopper holds if no item would reduce the prior's standard deviation enough: a
  :class:`~catsim.stopping.StopRule` with `min_items` of at least 1 prevents that.

  Parameters
  ----------
  max_se : float
      Target standard error, met once the standard error is below it. Must be positive.
  hyper : float, optional
      Predicted reduction that keeps the test going once the target is met. Must be finite and
      not negative. Default is 0.03.
  hypo : float, optional
      Predicted reduction that keeps the test going until the target is met. Must be finite and
      not negative. Default is 0.01.
  grid : QuadratureGrid or None, optional
      irtlib's :class:`~irtlib.quadrature.QuadratureGrid` on which the posteriors are computed.
      Default is ``QuadratureGrid.uniform()``, as for :class:`~catsim.estimation.EAPEstimator`.
  log_prior : LogPrior or None, optional
      Vectorized log-density of the prior. Default is ``normal_log_prior()``, the standard normal,
      as for :class:`~catsim.estimation.EAPEstimator`.

  Raises
  ------
  ValueError
      If `max_se` is not positive, if `hyper` or `hypo` is negative or not finite (NaN included),
      or if the prior is NaN or :math:`+\infty` at a node of the grid, or has no mass at any node.

  Notes
  -----
  For full algorithmic details, see :doc:`/api/techniques/stopping/pser-stopper`.

  Examples
  --------
  Three 2PL items with discrimination 2, at difficulties -1, 0 and 1. After a correct response to
  the middle one, the posterior standard deviation is 0.80, above the target, and the items at -1
  and 1 are predicted to reduce it by 0.05 and 0.12:

  >>> import numpy
  >>> from catsim import StepContext
  >>> from irtlib import ItemBank
  >>> from catsim.stopping import PSERStopper
  >>> bank = ItemBank(numpy.array([[2.0, -1.0, 0.0, 1.0], [2.0, 0.0, 0.0, 1.0], [2.0, 1.0, 0.0, 1.0]]))
  >>> context = StepContext(
  ...   item_bank=bank, rng=numpy.random.default_rng(0), administered_items=(1,), responses=(True,)
  ... )
  >>> PSERStopper(0.3).stop(context)
  False
  >>> PSERStopper(0.3, hypo=0.2).stop(context)
  True
  """

  max_se: float
  hyper: float = 0.03
  hypo: float = 0.01
  grid: QuadratureGrid | None = None
  log_prior: LogPrior | None = None
  _grid_prior: GridPrior = field(init=False, repr=False, compare=False)

  def __post_init__(self) -> None:
    """Validate the thresholds, and evaluate the prior on the grid once."""
    # written so that NaN fails the checks too
    if not self.max_se > 0:
      msg = f"max_se must be positive, got {self.max_se}"
      raise ValueError(msg)
    # an infinite hypo would end every test at its start, and an infinite hyper would make the rule
    # the standard-error stopper's
    if not all(math.isfinite(value) and value >= 0 for value in (self.hyper, self.hypo)):
      msg = f"hyper and hypo must be finite and not negative, got {self.hyper} and {self.hypo}"
      raise ValueError(msg)
    grid_prior = GridPrior(
      self.grid if self.grid is not None else QuadratureGrid.uniform(),
      self.log_prior if self.log_prior is not None else normal_log_prior(),
    )
    object.__setattr__(self, "_grid_prior", grid_prior)

  @override
  def stop(self, context: StepContext) -> bool:
    """Return whether no candidate item is predicted to reduce the standard error by enough.

    Parameters
    ----------
    context : StepContext
        The session to check. Its ``theta`` and ``se`` are not used.

    Returns
    -------
    bool
        True if at least one item is neither administered nor excluded, and none is predicted to
        reduce the posterior standard deviation by at least `hyper` when it is below `max_se`, or
        by at least `hypo` otherwise; False otherwise, also when no such item is left.
    """
    candidates = _remaining(context)
    # an exhausted bank is the engine's to report, as StopReason.NO_ITEMS (ADR-0010)
    if candidates.size == 0:
      return False
    item_bank, nodes = context.item_bank, self._grid_prior.nodes
    administered = item_bank.get_items(context.administered_items)
    # irtlib computes for a batch of examinees: this session is its one row, [0] below
    posterior = self._grid_prior.posterior(irt.log_likelihood(nodes, [context.responses], administered))
    current = math.sqrt(float(posterior_variance(posterior, nodes)[0]))
    expected = expected_posterior_variance(posterior, nodes, irt.icc(nodes, item_bank.get_items(candidates)))[0]
    # the smallest expected posterior variance gives the largest predicted reduction
    reduction = current - math.sqrt(float(expected.min()))
    return reduction < (self.hyper if current < self.max_se else self.hypo)

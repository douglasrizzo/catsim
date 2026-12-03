"""Stop a test once the remaining items have too little left to add."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import numpy

from .base import BaseStopper

if TYPE_CHECKING:
  from irtlib.typing import IntArray

  from ..context import StepContext


def _remaining(context: StepContext) -> IntArray:
  """Return the indices of the items neither administered nor excluded, in ascending order.

  ``catsim.selection.base.remaining`` does the same for selectors, but the stopping layer may not
  import the selection layer, and a stopper needs an empty result where a selector raises.

  Parameters
  ----------
  context : StepContext
      The session to check.

  Returns
  -------
  numpy.ndarray
      The remaining item indices, possibly none.
  """
  mask = numpy.ones(context.item_bank.n_items, dtype=bool)
  # numpy reads a tuple index as one index per axis, so the tuples go in as arrays
  mask[numpy.asarray(context.administered_items, dtype=numpy.intp)] = False
  mask[numpy.asarray(context.excluded_items, dtype=numpy.intp)] = False
  return numpy.flatnonzero(mask)


@dataclass(frozen=True)
class MinInfoInBankStopper(BaseStopper):
  """Stop once no remaining item gives at least a minimum information at the current estimate.

  The remaining items are those neither administered nor excluded, and their Fisher information is
  taken at ``context.theta``. When no item remains, the stopper holds, so a session whose items run
  out ends with ``StopReason.STOPPER``. It holds before the first item too if the bank has no item
  informative enough at the starting estimate: a :class:`~catsim.stopping.StopRule` with
  `min_items` of at least 1 prevents that.

  Parameters
  ----------
  min_info : float
      Information threshold. The test stops once every remaining item gives less than this at the
      current estimate. Must be positive.

  Raises
  ------
  ValueError
      If `min_info` is not positive (or is NaN).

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
    # written so that NaN, which no information is ever below, fails the check too
    if not self.min_info > 0:
      msg = f"min_info must be positive, got {self.min_info}"
      raise ValueError(msg)

  @override
  def stop(self, context: StepContext) -> bool:
    """Return whether no remaining item gives at least `min_info` at the current estimate.

    Parameters
    ----------
    context : StepContext
        The session to check.

    Returns
    -------
    bool
        True if every item neither administered nor excluded gives less than `min_info` at
        ``context.theta``, or no such item remains; False otherwise.
    """
    candidates = _remaining(context)
    if candidates.size == 0:
      return True
    return float(numpy.max(context.item_bank.information(context.theta)[candidates])) < self.min_info

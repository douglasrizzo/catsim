"""Base class for CAT stoppers, and the helper the stoppers that look at the item bank share."""

from abc import ABC, abstractmethod

import numpy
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


class BaseStopper(ABC):
  """Base class for CAT stopping criteria.

  A stopper checks one criterion, such as the test length or the precision of the ability
  estimate, against what a :class:`~catsim.StepContext` holds, and
  :class:`~catsim.stopping.StopRule` combines several of them.

  Stoppers are pure: the same context always gives the same answer. A stopper holds its
  configuration and caches derived from the item bank, never per-session state: one stopper serves
  every session of a run, which an application may interleave. The :doc:`/extending` guide writes
  one.
  """

  @abstractmethod
  def stop(self, context: StepContext) -> bool:
    """Return whether the session has met the stopping criterion.

    Parameters
    ----------
    context : StepContext
        The session to check, with ``theta`` its current estimate. Its generator is the one made
        from the ``rng`` given to :meth:`CatEngine.start <catsim.CatEngine.start>` or
        :meth:`CatEngine.answer <catsim.CatEngine.answer>`, whichever asks.

    Returns
    -------
    bool
        True if the test met its stopping criterion, False otherwise.
    """

"""Expected information selector implementations."""

import dataclasses
from typing import override

import numpy
from irtlib import irt
from irtlib.quadrature import LogPrior, QuadratureGrid
from irtlib.typing import FloatArray, IntArray

from ..context import StepContext
from ..estimation.base import BaseEstimator
from ..estimation.bayesian import MAPEstimator
from .base import _PosteriorSelector, below_cap, pick_best, remaining


class MEISelector(_PosteriorSelector):
  r"""Maximum Expected Information selector.

  For each candidate item, the selector re-estimates ability as if the candidate were answered correctly and as if it
  were answered incorrectly. It scores the candidate by the information of the administered test plus the candidate at
  each updated estimate, weighted by the probability the posterior of the responses so far predicts for each response,
  and selects the highest score.

  Parameters
  ----------
  estimator : BaseEstimator or None, optional
      Estimator used for the one-step-ahead ability updates. Default is a new
      :py:class:`catsim.estimation.MAPEstimator`. It may be the engine's own
      estimator: the look-ahead estimates are never recorded in the session.
  grid : QuadratureGrid or None, optional
      irtlib's :class:`~irtlib.quadrature.QuadratureGrid` over which the posterior that predicts the responses is
      computed. Default is ``QuadratureGrid.uniform()``, 121 nodes on [-6, 6].
  log_prior : LogPrior or None, optional
      Vectorized log-density of that posterior's prior, such as irtlib's :func:`~irtlib.quadrature.normal_log_prior`.
      Default is ``normal_log_prior()``, the standard normal, which is also the default estimator's prior. The
      estimator keeps its own prior.
  r_max : float, optional
      Maximum exposure rate for items. Items with exposure rates >= r_max are only selected when no
      other item remains. Default is 1 (no restriction).

  Raises
  ------
  ValueError
      If r_max is not in (0, 1], or if the prior is NaN or :math:`+\infty` at a node of the grid, or
      has no mass at any node.

  Notes
  -----
  For full algorithmic details, see :doc:`/api/techniques/selection/mei-selector`.
  """

  def __init__(
    self,
    estimator: BaseEstimator | None = None,
    grid: QuadratureGrid | None = None,
    log_prior: LogPrior | None = None,
    r_max: float = 1.0,
  ) -> None:
    super().__init__(grid, log_prior, r_max)
    self._estimator = estimator if estimator is not None else MAPEstimator()

  @override
  def __repr__(self) -> str:
    """Return the selector as a constructor call that names every argument, with None for a default grid or prior."""
    return (
      f"{type(self).__name__}(estimator={self._estimator!r}, grid={self._grid_argument!r}, "
      f"log_prior={self._log_prior_argument!r}, r_max={self._r_max!r})"
    )

  @property
  def estimator(self) -> BaseEstimator:
    """Return the estimator used for one-step-ahead scoring."""
    return self._estimator

  def _expected_information(self, context: StepContext, item: int, p_correct: float) -> float:
    """Return a candidate item's information at its one-step-ahead estimates, weighted by its predicted responses."""
    administered_items = (*context.administered_items, item)
    correct = dataclasses.replace(context, administered_items=administered_items, responses=(*context.responses, True))
    incorrect = dataclasses.replace(correct, responses=(*context.responses, False))
    theta_correct = self._estimator.estimate(correct).theta
    theta_incorrect = self._estimator.estimate(incorrect).theta
    info_correct = context.item_bank.total_information(theta_correct, administered_items)
    info_incorrect = context.item_bank.total_information(theta_incorrect, administered_items)
    return p_correct * info_correct + (1.0 - p_correct) * info_incorrect

  def _score(self, context: StepContext, candidates: IntArray) -> FloatArray:
    """Return each candidate's information at its look-ahead estimates, expected under the posterior's predictions."""
    probabilities = irt.icc(self._grid_prior.nodes, context.item_bank.get_items(candidates))
    # a sum over the node axis adds each column in the same order, so identical items tie exactly (ADR-0017)
    predicted = (self._posterior(context)[:, None] * probabilities).sum(axis=0)
    return numpy.array(
      [self._expected_information(context, int(item), float(p)) for item, p in zip(candidates, predicted, strict=True)],
      dtype=float,
    )

  @override
  def select(self, context: StepContext) -> int:
    """Return the available item with the largest expected information after its response.

    The one-step-ahead estimates are the estimator's, from the context's items and responses and one hypothetical
    response; an estimator that reads ``context.theta``, such as :py:class:`catsim.estimation.MLEstimator` on responses
    all correct or all incorrect, starts from it. The probabilities of the two responses come from the posterior of
    the context's items and responses.

    Parameters
    ----------
    context : StepContext
        The session to select for.

    Returns
    -------
    int
        Index of the selected item.
    """
    candidates = below_cap(remaining(context), context.exposure_rates, self._r_max)
    return pick_best(candidates, self._score(context, candidates), context.rng)

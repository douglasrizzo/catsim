"""Selectors that integrate over ability: weighted information, and the expected posterior variance."""

import math
from collections.abc import Callable
from typing import override

from irtlib import ItemBank, irt
from irtlib.irt import THETA_MAX_EXTENDED, THETA_MIN_EXTENDED
from irtlib.quadrature import (
  GridPrior,
  LogPrior,
  QuadratureGrid,
  expected_posterior_variance,
  normal_log_prior,
  uniform_log_prior,
)
from irtlib.typing import FloatArray, IntArray

from ..context import StepContext
from .base import BaseSelector, below_cap, check_r_max, pick_best, remaining

_MIN_NODES = 5


def _table_at_nodes(
  item_bank: ItemBank, nodes: FloatArray, function: Callable[[FloatArray, FloatArray], FloatArray]
) -> FloatArray:
  """Return ``function`` of every item of the bank at every node, one row per node, read-only."""
  table = function(nodes, item_bank.items)
  table.flags.writeable = False
  return table


class MLWISelector(BaseSelector):
  """Maximum Likelihood Weighted Information selector.

  Scores each candidate item by its information integrated over ability, weighted by the
  likelihood of the responses so far, and selects the highest score. The integral is approximated
  on a fixed grid of equally spaced nodes.

  Parameters
  ----------
  n_nodes : int, optional
      Number of grid nodes, including both bounds. Default is 41.
  bounds : tuple[float, float], optional
      First and last grid node. Default is ``(THETA_MIN_EXTENDED, THETA_MAX_EXTENDED)``.
  r_max : float, optional
      Maximum exposure rate for items. Items with exposure rates >= r_max are only selected when no
      other item remains. Default is 1 (no restriction).

  Raises
  ------
  ValueError
      If n_nodes is below 5, the bounds are not finite or not increasing, or r_max is not in (0, 1].

  Notes
  -----
  For full algorithmic details, see :doc:`/api/techniques/selection/mlwi-selector`.
  """

  def __init__(
    self,
    n_nodes: int = 41,
    bounds: tuple[float, float] = (THETA_MIN_EXTENDED, THETA_MAX_EXTENDED),
    r_max: float = 1.0,
  ) -> None:
    if n_nodes < _MIN_NODES:
      msg = f"n_nodes must be >= {_MIN_NODES}, got {n_nodes}"
      raise ValueError(msg)
    if not (math.isfinite(bounds[0]) and math.isfinite(bounds[1])):
      msg = f"bounds must be finite, got {bounds}"
      raise ValueError(msg)
    if not bounds[0] < bounds[1]:
      msg = f"bounds must be increasing, got {bounds}"
      raise ValueError(msg)

    super().__init__()
    self._n_nodes = n_nodes
    self._bounds = (float(bounds[0]), float(bounds[1]))
    self._grid_prior = GridPrior(QuadratureGrid.uniform(n_nodes, *self._bounds), uniform_log_prior(*self._bounds))
    self._r_max = check_r_max(r_max)

  @override
  def __repr__(self) -> str:
    """Return the selector as a constructor call that names every argument."""
    return f"{type(self).__name__}(n_nodes={self._n_nodes!r}, bounds={self._bounds!r}, r_max={self._r_max!r})"

  @property
  def n_nodes(self) -> int:
    """Return the number of grid nodes, including both bounds."""
    return self._n_nodes

  @property
  def bounds(self) -> tuple[float, float]:
    """Return the first and last grid node."""
    return self._bounds

  @property
  def r_max(self) -> float:
    """Return the maximum exposure rate accepted by the selector."""
    return self._r_max

  def _score(self, context: StepContext, candidates: IntArray) -> FloatArray:
    """Return each candidate's information averaged over the grid, weighted by the likelihood of the responses."""
    item_bank = context.item_bank
    # under a flat prior the posterior over the grid is the likelihood, normalized to sum to 1
    administered = item_bank.get_items(context.administered_items)
    nodes = self._grid_prior.nodes
    weights = self._grid_prior.posterior(irt.log_likelihood(nodes, [context.responses], administered))[0]
    information = irt.information(nodes, item_bank.get_items(candidates))
    # a sum over the node axis adds each column in the same order, so identical items tie exactly
    # (ADR-0017); a matrix product may round columns differently
    return (weights[:, None] * information).sum(axis=0)

  @override
  def select(self, context: StepContext) -> int:
    """Return the available item with the largest information integrated against the likelihood of the responses.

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


class MPWISelector(BaseSelector):
  r"""Maximum Posterior Weighted Information selector.

  Scores each candidate item by its information averaged over a quadrature grid, weighted by the
  posterior of the responses so far, and selects the highest score. The posterior is computed from
  the context's items and responses at each call; the context's ``theta`` is not used. For full
  algorithmic details, see :doc:`/api/techniques/selection/mpwi-selector`.

  Parameters
  ----------
  grid : QuadratureGrid or None, optional
      irtlib's :class:`~irtlib.quadrature.QuadratureGrid` over which the posterior is computed.
      Default is ``QuadratureGrid.uniform()``, 121 nodes on [-6, 6].
  log_prior : LogPrior or None, optional
      Vectorized log-density of the prior, such as irtlib's :func:`~irtlib.quadrature.normal_log_prior`.
      Default is ``normal_log_prior()``, the standard normal.
  r_max : float, optional
      Maximum exposure rate for items. Items with exposure rates >= r_max are only selected when no
      other item remains. Default is 1 (no restriction).

  Raises
  ------
  ValueError
      If r_max is not in (0, 1], or if the prior is NaN or :math:`+\infty` at a node of the grid, or
      has no mass at any node.

  Examples
  --------
  >>> from irtlib import ItemBank
  >>> from catsim import StepContext
  >>> import numpy
  >>> bank = ItemBank(numpy.array([[1.0, -2.0, 0.0, 1.0], [1.5, 0.0, 0.0, 1.0], [1.0, 2.0, 0.0, 1.0]]))
  >>> MPWISelector().select(StepContext(item_bank=bank, rng=numpy.random.default_rng(0)))
  1
  """

  def __init__(self, grid: QuadratureGrid | None = None, log_prior: LogPrior | None = None, r_max: float = 1.0) -> None:
    super().__init__()
    # Kept as given for the repr, where a default shows as None: the default grid's repr would list every node.
    self._grid_argument = grid
    self._log_prior_argument = log_prior
    self._grid_prior = GridPrior(
      grid if grid is not None else QuadratureGrid.uniform(),
      log_prior if log_prior is not None else normal_log_prior(),
    )
    self._r_max = check_r_max(r_max)
    self._information_cache: tuple[ItemBank, FloatArray] | None = None

  @override
  def __repr__(self) -> str:
    """Return the selector as a constructor call that names every argument, with None for a default."""
    return (
      f"{type(self).__name__}(grid={self._grid_argument!r}, log_prior={self._log_prior_argument!r}, "
      f"r_max={self._r_max!r})"
    )

  @property
  def grid(self) -> QuadratureGrid:
    """Return the quadrature grid over which the posterior is computed."""
    return self._grid_prior.grid

  @property
  def r_max(self) -> float:
    """Return the maximum exposure rate accepted by the selector."""
    return self._r_max

  def _information(self, item_bank: ItemBank) -> FloatArray:
    """Return every item's information at every node, one row per node, reused while the item bank stays the same."""
    # the bank and its table are one value, assigned at once, so a selector shared by threads on two banks never
    # pairs one bank's table with the other bank
    cache = self._information_cache
    if cache is None or cache[0] is not item_bank:
      cache = (item_bank, _table_at_nodes(item_bank, self._grid_prior.nodes, irt.information))
      self._information_cache = cache
    return cache[1]

  def _score(self, context: StepContext, candidates: IntArray) -> FloatArray:
    """Return each candidate's information averaged over the grid, weighted by the posterior of the responses."""
    item_bank = context.item_bank
    administered = item_bank.get_items(context.administered_items)
    nodes = self._grid_prior.nodes
    posterior = self._grid_prior.posterior(irt.log_likelihood(nodes, [context.responses], administered))[0]
    # a sum over the node axis adds each column in the same order, so identical items tie exactly
    # (ADR-0017); whether a matrix product does depends on the BLAS and on the table's memory layout
    return (posterior[:, None] * self._information(item_bank)[:, candidates]).sum(axis=0)

  @override
  def select(self, context: StepContext) -> int:
    """Return the available item with the largest information weighted by the posterior of the responses.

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


class MEPVSelector(BaseSelector):
  r"""Minimum Expected Posterior Variance selector.

  For each candidate item, the posterior of the responses so far is updated with a correct and with an incorrect
  response to the item, and the variances of the two updated posteriors are averaged, each weighted by the probability
  the posterior predicts for its response. The item with the smallest average is selected. The posterior is computed
  from the context's items and responses at each call; the context's ``theta`` is not used. For full algorithmic
  details, see :doc:`/api/techniques/selection/mepv-selector`.

  Parameters
  ----------
  grid : QuadratureGrid or None, optional
      irtlib's :class:`~irtlib.quadrature.QuadratureGrid` over which the posteriors are computed.
      Default is ``QuadratureGrid.uniform()``, 121 nodes on [-6, 6].
  log_prior : LogPrior or None, optional
      Vectorized log-density of the prior, such as irtlib's :func:`~irtlib.quadrature.normal_log_prior`.
      Default is ``normal_log_prior()``, the standard normal.
  r_max : float, optional
      Maximum exposure rate for items. Items with exposure rates >= r_max are only selected when no
      other item remains. Default is 1 (no restriction).

  Raises
  ------
  ValueError
      If r_max is not in (0, 1], or if the prior is NaN or :math:`+\infty` at a node of the grid, or
      has no mass at any node.

  Examples
  --------
  >>> from irtlib import ItemBank
  >>> from catsim import StepContext
  >>> import numpy
  >>> bank = ItemBank(numpy.array([[1.0, -2.0, 0.0, 1.0], [1.5, 0.0, 0.0, 1.0], [1.0, 2.0, 0.0, 1.0]]))
  >>> MEPVSelector().select(StepContext(item_bank=bank, rng=numpy.random.default_rng(0)))
  1
  """

  def __init__(self, grid: QuadratureGrid | None = None, log_prior: LogPrior | None = None, r_max: float = 1.0) -> None:
    super().__init__()
    # Kept as given for the repr, where a default shows as None: the default grid's repr would list every node.
    self._grid_argument = grid
    self._log_prior_argument = log_prior
    self._grid_prior = GridPrior(
      grid if grid is not None else QuadratureGrid.uniform(),
      log_prior if log_prior is not None else normal_log_prior(),
    )
    self._r_max = check_r_max(r_max)
    self._probability_cache: tuple[ItemBank, FloatArray] | None = None

  @override
  def __repr__(self) -> str:
    """Return the selector as a constructor call that names every argument, with None for a default."""
    return (
      f"{type(self).__name__}(grid={self._grid_argument!r}, log_prior={self._log_prior_argument!r}, "
      f"r_max={self._r_max!r})"
    )

  @property
  def grid(self) -> QuadratureGrid:
    """Return the quadrature grid over which the posteriors are computed."""
    return self._grid_prior.grid

  @property
  def r_max(self) -> float:
    """Return the maximum exposure rate accepted by the selector."""
    return self._r_max

  def _probabilities(self, item_bank: ItemBank) -> FloatArray:
    """Return every item's correct-response probability at every node, reused while the item bank stays the same."""
    # the bank and its table are one value, assigned at once, as in MPWISelector._information
    cache = self._probability_cache
    if cache is None or cache[0] is not item_bank:
      cache = (item_bank, _table_at_nodes(item_bank, self._grid_prior.nodes, irt.icc))
      self._probability_cache = cache
    return cache[1]

  def _score(self, context: StepContext, candidates: IntArray) -> FloatArray:
    """Return each candidate's posterior variance after its response, expected under the posterior's predictions."""
    item_bank = context.item_bank
    administered = item_bank.get_items(context.administered_items)
    nodes = self._grid_prior.nodes
    posterior = self._grid_prior.posterior(irt.log_likelihood(nodes, [context.responses], administered))
    return expected_posterior_variance(posterior, nodes, self._probabilities(item_bank)[:, candidates])[0]

  @override
  def select(self, context: StepContext) -> int:
    """Return the available item with the smallest expected posterior variance after its response.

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
    # pick_best takes the largest score, so the smallest variance is the largest negated one
    return pick_best(candidates, -self._score(context, candidates), context.rng)

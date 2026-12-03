"""Selectors that integrate over ability: weighted information, and the expected posterior variance."""

import math
from collections.abc import Callable
from typing import override

from irtlib import ItemBank, irt
from irtlib.irt import THETA_MAX_EXTENDED, THETA_MIN_EXTENDED
from irtlib.quadrature import GridPrior, LogPrior, QuadratureGrid, expected_posterior_variance, uniform_log_prior
from irtlib.typing import FloatArray, IntArray

from ..context import StepContext
from .base import BaseSelector, _PosteriorSelector, below_cap, check_r_max, pick_best, remaining

_MIN_NODES = 5


class _NodeTable:
  """A response quantity of every item of a bank at each node of a grid, kept for the last bank it was computed for.

  Parameters
  ----------
  nodes : numpy.ndarray
      The nodes of the grid.
  function : Callable
      The quantity, called with the nodes and the bank's item parameters, such as :func:`irtlib.irt.icc`.
  """

  def __init__(self, nodes: FloatArray, function: Callable[[FloatArray, FloatArray], FloatArray]) -> None:
    self._nodes = nodes
    self._function = function
    self._cache: tuple[ItemBank, FloatArray] | None = None

  def __call__(self, item_bank: ItemBank) -> FloatArray:
    """Return the quantity of every item of the bank at every node, one row per node, read-only."""
    # the bank and its table are one value, assigned at once, so a selector shared by threads on two banks never
    # pairs one bank's table with the other bank
    cache = self._cache
    if cache is None or cache[0] is not item_bank:
      table = self._function(self._nodes, item_bank.items)
      table.flags.writeable = False
      cache = (item_bank, table)
      self._cache = cache
    return cache[1]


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


class MPWISelector(_PosteriorSelector):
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
    super().__init__(grid, log_prior, r_max)
    self._information = _NodeTable(self._grid_prior.nodes, irt.information)

  def _score(self, context: StepContext, candidates: IntArray) -> FloatArray:
    """Return each candidate's information averaged over the grid, weighted by the posterior of the responses."""
    # a sum over the node axis adds each column in the same order, so identical items tie exactly
    # (ADR-0017); whether a matrix product does depends on the BLAS and on the table's memory layout
    return (self._posterior(context)[:, None] * self._information(context.item_bank)[:, candidates]).sum(axis=0)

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


class MEPVSelector(_PosteriorSelector):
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
    super().__init__(grid, log_prior, r_max)
    self._probabilities = _NodeTable(self._grid_prior.nodes, irt.icc)

  def _score(self, context: StepContext, candidates: IntArray) -> FloatArray:
    """Return each candidate's posterior variance after its response, expected under the posterior's predictions."""
    posterior = self._posterior(context)[None, :]
    probabilities = self._probabilities(context.item_bank)[:, candidates]
    return expected_posterior_variance(posterior, self._grid_prior.nodes, probabilities)[0]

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

"""Kullback-Leibler item selectors: over a window around the current estimate, and weighted by the posterior."""

import functools
from typing import override

import numpy
from irtlib import irt
from irtlib.quadrature import GridPrior, LogPrior, QuadratureGrid, normal_log_prior
from irtlib.typing import FloatArray, IntArray

from ..context import StepContext
from .base import BaseSelector, below_cap, check_r_max, pick_best, remaining

# The integrand's complex singularities lie about pi / a from the real axis, so the Gauss-Legendre
# error falls like exp(-2 pi n / (a h)) for n nodes, discrimination a and half-width h. Four nodes
# per unit of a * h, for the steepest item, keep every integral within a relative 1e-10 of
# adaptive quadrature up to a * h = 60 (a = 10 over theta_hat +- 6), for integrals above 1e-5; smaller
# ones are limited by rounding in the integrand instead. Past a * h = 60 the count stays at the cap and the
# error grows: about 3e-9 at a * h = 90 and 2e-7 at 120.
_NODES_PER_UNIT = 4.0
_MIN_NODES = 24
_MAX_NODES = 240


@functools.cache
def _gauss_legendre(n_nodes: int) -> tuple[FloatArray, FloatArray]:
  """Return the nodes on [-1, 1] and the weights of the n-node Gauss-Legendre rule, read-only."""
  nodes, weights = numpy.polynomial.legendre.leggauss(n_nodes)
  nodes.flags.writeable = weights.flags.writeable = False
  return nodes, weights


def _kl_divergences(theta: FloatArray, theta_hat: float, items: FloatArray) -> FloatArray:
  """Return each item's KL divergence K(theta || theta_hat), one row per ability in ``theta``."""
  log_p_hat, log_q_hat = irt.log_response_probabilities(theta_hat, items)
  log_p, log_q = irt.log_response_probabilities(theta, items)
  return numpy.exp(log_p_hat) * (log_p_hat - log_p) + numpy.exp(log_q_hat) * (log_q_hat - log_q)


class KLSelector(BaseSelector):
  r"""Select the item with the most Kullback-Leibler information around the current estimate.

  Each candidate item's KL divergence between the response distributions at the estimate and at nearby
  abilities is integrated over a window around the estimate, which narrows as items are
  administered, and the item with the largest integral is selected.

  Parameters
  ----------
  window : float, optional
      Chang and Ying's constant :math:`c`, the half-width of the integration window before it
      narrows as items are administered. Default is 3.
  r_max : float, optional
      Maximum exposure rate for items. Items with exposure rates >= r_max will not be selected
      unless no other items are available. Default is 1 (no restriction).

  Raises
  ------
  ValueError
      If window is not positive, or if r_max is not in (0, 1].

  Notes
  -----
  For full algorithmic details, see :doc:`/api/techniques/selection/kl-selector`.
  """

  def __init__(self, window: float = 3.0, r_max: float = 1.0) -> None:
    if window <= 0:
      msg = f"window must be positive, got {window}"
      raise ValueError(msg)
    super().__init__()
    self._window = float(window)
    self._r_max = check_r_max(r_max)

  @override
  def __repr__(self) -> str:
    """Return the selector as a constructor call that names every argument."""
    return f"{type(self).__name__}(window={self._window!r}, r_max={self._r_max!r})"

  @property
  def window(self) -> float:
    r"""Return Chang and Ying's constant :math:`c`, the window's half-width before it narrows."""
    return self._window

  @property
  def r_max(self) -> float:
    """Return the maximum exposure rate accepted by the selector."""
    return self._r_max

  @staticmethod
  def _kl_global(theta_hat: float, items: FloatArray, half_width: float) -> FloatArray:
    """Integrate each item's KL divergence over theta_hat +- half_width, with one rule sized for the steepest item."""
    steepness = float(numpy.max(items[:, 0])) * half_width
    n_nodes = int(numpy.clip(numpy.ceil(_NODES_PER_UNIT * steepness), _MIN_NODES, _MAX_NODES))
    nodes, weights = _gauss_legendre(n_nodes)
    divergence = _kl_divergences(theta_hat + half_width * nodes, theta_hat, items)
    # one rule for every item, and a sum over the node axis that adds each column in the same order,
    # so identical items tie exactly (ADR-0017); a matrix product may round columns differently
    return half_width * (weights[:, None] * divergence).sum(axis=0)

  @override
  def select(self, context: StepContext) -> int:
    """Return the available item with the largest KL divergence integrated over the window.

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
    half_width = self._window / numpy.sqrt(max(1, len(context.administered_items)))

    scores = self._kl_global(context.theta, context.item_bank.get_items(candidates), half_width)
    return pick_best(candidates, scores, context.rng)


class KLPSelector(BaseSelector):
  r"""Select the item with the most Kullback-Leibler information, weighted by the posterior.

  Each candidate item's KL divergence between the response distributions at the current estimate and
  at each node of a quadrature grid is averaged over the grid, weighted by the posterior of the
  responses so far, and the item with the largest average is selected. The posterior is computed
  from the context's items and responses at each call; the context's ``theta`` is the divergence's
  reference point. For full algorithmic details, see :doc:`/api/techniques/selection/klp-selector`.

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
  >>> KLPSelector().select(StepContext(item_bank=bank, rng=numpy.random.default_rng(0)))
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

  def _score(self, context: StepContext, candidates: IntArray) -> FloatArray:
    """Return each candidate's KL divergence from the current estimate, averaged over the grid under the posterior."""
    item_bank = context.item_bank
    nodes = self._grid_prior.nodes
    administered = item_bank.get_items(context.administered_items)
    posterior = self._grid_prior.posterior(irt.log_likelihood(nodes, [context.responses], administered))[0]
    divergences = _kl_divergences(nodes, context.theta, item_bank.get_items(candidates))
    # a sum over the node axis adds each column in the same order, so identical items tie exactly
    # (ADR-0017); a matrix product may round columns differently
    return (posterior[:, None] * divergences).sum(axis=0)

  @override
  def select(self, context: StepContext) -> int:
    """Return the available item with the largest KL divergence from the estimate, weighted by the posterior.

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

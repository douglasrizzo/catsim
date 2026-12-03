"""The Bayesian ability estimators: EAP and MAP, which irtlib's estimators compute for a session, and Owen's."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, override

import numpy
from irtlib import ability
from irtlib.irt import THETA_MAX_EXTENDED, THETA_MIN_EXTENDED
from irtlib.quadrature import GridPrior, LogPrior, QuadratureGrid, normal_log_prior

from ..checks import _integer
from ..context import Estimate
from .base import BaseEstimator, _session_estimate

if TYPE_CHECKING:
  from irtlib.typing import FloatArray

  from ..context import StepContext

__all__ = ["EAPEstimator", "MAPEstimator", "OwenEstimator"]

# The fewest nodes of the local grid of an update of OwenEstimator, as MLWISelector's grid.
_MIN_LOCAL_NODES = 5
# The smallest standard deviation of OwenEstimator's prior and of the approximation it carries to its next update. A
# grid a few such SDs wide still has width at the extremes of the ability scale, where floating-point spacing is ~1e-15.
_MIN_SD = 1e-5
# The most grids one update of OwenEstimator sums over; the last one gives the update when none passes its check.
_MAX_GRIDS = 30
# How many times wider than half_width standard deviations either side of the update's mean a grid of an update of
# OwenEstimator may be, so that its nodes resolve the update.
_MAX_WIDTH_RATIO = 1.5


def _first_grid(mean: float, sd: float, item: FloatArray, *, response: bool, half_width: float) -> tuple[float, float]:
  """Return the ends of the first grid of an update of OwenEstimator."""
  # The log-likelihood's slope lies between 0 and the discrimination, so the response moves the posterior by at most
  # a * sd**2 its way; and the likelihood levels off past the difficulty, so the posterior's mode lies within about one
  # sd past it. The grid reaches half_width standard deviations past the mean, and past the nearer of the two on the
  # response's side.
  a, b = float(item[0]), float(item[1])
  toward = b - mean if response else mean - b
  reach = min(a * sd * sd, max(toward, 0.0) + sd)
  low, high = mean - half_width * sd, mean + half_width * sd
  return (low, high + reach) if response else (low - reach, high)


class EAPEstimator(BaseEstimator):
  r"""Expected a Posteriori ability estimator.

  The mean of the ability's posterior over a quadrature grid, with the posterior standard deviation
  as its standard error; see :doc:`/api/techniques/estimation/eap-estimator`. The estimator copies
  the grid's nodes and evaluates the prior on them once, when it is built, so changing the grid's
  arrays afterwards does not change it. It keeps no posterior between calls: it computes a session's
  posterior when it is needed.

  Parameters
  ----------
  grid : QuadratureGrid or None, optional
      irtlib's :class:`~irtlib.quadrature.QuadratureGrid` over which the posterior is evaluated. Default is
      ``QuadratureGrid.uniform()``, 121 nodes on [-6, 6].
  log_prior : LogPrior or None, optional
      Vectorized log-density of the prior, such as irtlib's :func:`~irtlib.quadrature.normal_log_prior` or
      :func:`~irtlib.quadrature.uniform_log_prior`. Default is ``normal_log_prior()``, the standard normal.

  Raises
  ------
  ValueError
      If the prior is NaN or :math:`+\infty` at a node of the grid, or has no mass at any node: a
      prior whose support misses the grid.
  """

  def __init__(
    self,
    grid: QuadratureGrid | None = None,
    log_prior: LogPrior | None = None,
  ) -> None:
    # Kept as given for the repr, where a default shows as None: the default grid's repr would list every node.
    self._grid_argument = grid
    self._log_prior_argument = log_prior
    self._grid_prior = GridPrior(
      grid if grid is not None else QuadratureGrid.uniform(),
      log_prior if log_prior is not None else normal_log_prior(),
    )

  @override
  def __repr__(self) -> str:
    """Return the estimator as a constructor call that names every argument, with None for a default."""
    return f"{type(self).__name__}(grid={self._grid_argument!r}, log_prior={self._log_prior_argument!r})"

  @override
  def estimate(self, context: StepContext) -> Estimate:
    r"""Return the posterior mean and the posterior standard deviation.

    With no administered item they are the prior's mean and standard deviation on the grid. Each
    call evaluates the likelihood once per grid node, which is its evaluation count.

    Parameters
    ----------
    context : StepContext
        The session to estimate for. Its ``theta`` and ``se`` are not used.

    Returns
    -------
    Estimate
        The posterior mean of :math:`\theta`, the posterior standard deviation and the number of
        grid nodes.

    Raises
    ------
    ValueError
        If the posterior has no mass at any node: responses whose likelihood is 0 at every node.
    """
    items = context.item_bank.get_items(context.administered_items)
    estimates = ability.expected_a_posteriori([context.responses], items, grid_prior=self._grid_prior)
    return _session_estimate(estimates)

  @property
  def grid(self) -> QuadratureGrid:
    """Return the quadrature grid used by the estimator."""
    return self._grid_prior.grid


class MAPEstimator(BaseEstimator):
  """Maximum a Posteriori ability estimator.

  The mode of the ability's posterior within the search bounds; see
  :doc:`/api/techniques/estimation/map-estimator`. The search finds the global mode of a multimodal
  posterior and keeps the estimate inside the prior's support.

  Parameters
  ----------
  log_prior : LogPrior or None, optional
      Vectorized log-density of the prior. Default is ``normal_log_prior()``, the standard normal.
  tol : float, optional
      Absolute tolerance of the refinement step. Default is 1e-6.
  bounds : tuple[float, float], optional
      Search range for the mode. Default is ``(THETA_MIN_EXTENDED, THETA_MAX_EXTENDED)``.

  Raises
  ------
  ValueError
      If ``tol`` is not positive, or if ``bounds`` is not a finite interval with low < high.
  """

  def __init__(
    self,
    log_prior: LogPrior | None = None,
    tol: float = 1e-6,
    bounds: tuple[float, float] = (THETA_MIN_EXTENDED, THETA_MAX_EXTENDED),
  ) -> None:
    # Kept as given for the repr, which shows the default as None, as EAPEstimator's does.
    self._log_prior_argument = log_prior
    self._log_prior = log_prior if log_prior is not None else normal_log_prior()
    self._tol = self._check_tol(tol)
    self._bounds = self._check_bounds(bounds)

  @override
  def __repr__(self) -> str:
    """Return the estimator as a constructor call that names every argument, with None for a default prior."""
    return f"{type(self).__name__}(log_prior={self._log_prior_argument!r}, tol={self._tol!r}, bounds={self._bounds!r})"

  @override
  def estimate(self, context: StepContext) -> Estimate:
    r"""Return the posterior mode within the search bounds, the prior mode when no item has been administered.

    The standard error is the inverse square root of the test information plus the prior's negative
    curvature at the mode, which a central difference gives for any prior; inside a uniform prior's
    support it is the Fisher standard error. The evaluation count is the number of evaluations of
    the log-posterior or of its derivatives.

    Parameters
    ----------
    context : StepContext
        The session to estimate for. Its ``theta`` and ``se`` are not used: the search covers the
        whole bounds on every call.

    Returns
    -------
    Estimate
        The posterior mode of :math:`\theta` within the search bounds, its standard error and the
        number of evaluations of the log-posterior or of its derivatives.

    Raises
    ------
    ValueError
        If the log-posterior has no finite maximum within the search bounds.
    """
    items = context.item_bank.get_items(context.administered_items)
    estimates = ability.maximum_a_posteriori(
      [context.responses], items, log_prior=self._log_prior, bounds=self._bounds, tol=self._tol
    )
    return _session_estimate(estimates)


class OwenEstimator(BaseEstimator):
  r"""Owen's sequential Bayesian estimator: a normal approximation of the posterior, updated one response at a time.

  Each response, in administration order, turns the current normal approximation, at first the
  prior, into the normal with the mean and standard deviation of that approximation times the
  response's likelihood; see :doc:`/api/techniques/estimation/owen-estimator`. Each update is
  irtlib's EAP estimate on grids of ``n_nodes`` nodes: the first reaches ``half_width`` standard
  deviations of the approximation either side of its mean, and the next ones are recentred on the
  update until its mean, ``half_width`` of its standard deviations either side, fits in one. The
  estimator keeps nothing between calls: each call replays the context's responses from the prior.

  Parameters
  ----------
  prior_mean : float, optional
      Mean of the normal prior, in ``[THETA_MIN_EXTENDED, THETA_MAX_EXTENDED]``. Default is 0.
  prior_sd : float, optional
      Standard deviation of the normal prior, at least 1e-5. Default is 1.
  n_nodes : int, optional
      Number of nodes of each grid of an update, both ends included. Default is 21.
  half_width : float, optional
      How many standard deviations a grid reaches either side of the mean, at least 1. Default is 5.

  Raises
  ------
  TypeError
      If ``n_nodes`` is not an integer.
  ValueError
      If ``prior_mean`` is not on the ability scale, ``prior_sd`` is not finite and at least 1e-5,
      ``half_width`` is not finite and at least 1, or ``n_nodes`` is below 5.

  Examples
  --------
  The same two responses, given in the other order, give another estimate:

  >>> import numpy
  >>> from catsim import StepContext
  >>> from irtlib import ItemBank
  >>> bank = ItemBank(numpy.array([[1.0, 0.0, 0.0, 1.0], [1.5, 1.0, 0.0, 1.0]]))
  >>> def session(administered_items, responses):
  ...   return StepContext(bank, numpy.random.default_rng(0), administered_items, responses)
  >>> first = OwenEstimator().estimate(session((0, 1), (True, False)))
  >>> second = OwenEstimator().estimate(session((1, 0), (False, True)))
  >>> round(first.theta, 4), round(first.se, 4), first.evaluations
  (0.0943, 0.8046, 42)
  >>> round(second.theta, 4), round(second.se, 4)
  (0.0972, 0.8213)
  """

  def __init__(
    self, prior_mean: float = 0.0, prior_sd: float = 1.0, n_nodes: int = 21, half_width: float = 5.0
  ) -> None:
    if not THETA_MIN_EXTENDED <= prior_mean <= THETA_MAX_EXTENDED:
      msg = f"prior_mean must be in [{THETA_MIN_EXTENDED}, {THETA_MAX_EXTENDED}], got {prior_mean}"
      raise ValueError(msg)
    if not (math.isfinite(prior_sd) and prior_sd >= _MIN_SD):
      msg = f"prior_sd must be finite and at least {_MIN_SD}, got {prior_sd}"
      raise ValueError(msg)
    n_nodes = _integer("n_nodes", n_nodes)
    if n_nodes < _MIN_LOCAL_NODES:
      msg = f"n_nodes must be at least {_MIN_LOCAL_NODES}, got {n_nodes}"
      raise ValueError(msg)
    if not (math.isfinite(half_width) and half_width >= 1):
      msg = f"half_width must be finite and at least 1, got {half_width}"
      raise ValueError(msg)
    self._prior_mean = float(prior_mean)
    self._prior_sd = float(prior_sd)
    self._n_nodes = n_nodes
    self._half_width = float(half_width)

  @override
  def __repr__(self) -> str:
    """Return the estimator as a constructor call that names every argument."""
    return (
      f"{type(self).__name__}(prior_mean={self._prior_mean!r}, prior_sd={self._prior_sd!r}, "
      f"n_nodes={self._n_nodes!r}, half_width={self._half_width!r})"
    )

  @override
  def estimate(self, context: StepContext) -> Estimate:
    r"""Return the mean and the standard deviation of the normal approximation after the last response.

    The estimate is the mean, kept within ``[THETA_MIN_EXTENDED, THETA_MAX_EXTENDED]``; the updates
    carry the mean itself. With no administered item, the estimate and its standard error are the
    prior's mean and standard deviation. The evaluation count adds up the nodes of every grid of
    every update.

    Parameters
    ----------
    context : StepContext
        The session to estimate for. Its ``theta`` and ``se`` are not used.

    Returns
    -------
    Estimate
        The mean of the last approximation, its standard deviation as the standard error, and the
        number of nodes evaluated over all the updates.
    """
    mean, sd, evaluations = self._prior_mean, self._prior_sd, 0
    items = context.item_bank.get_items(context.administered_items)
    for item, response in zip(items, context.responses, strict=True):
      mean, sd, count = self._update(mean, sd, item, response=response)
      evaluations += count
    return Estimate(theta=min(max(mean, THETA_MIN_EXTENDED), THETA_MAX_EXTENDED), se=sd, evaluations=evaluations)

  def _update(self, mean: float, sd: float, item: FloatArray, *, response: bool) -> tuple[float, float, int]:
    """Return the mean and SD of N(mean, sd^2) times one response's likelihood, and the nodes evaluated."""
    half_width = self._half_width
    low, high = _first_grid(mean, sd, item, response=response, half_width=half_width)
    evaluations = 0
    for _ in range(_MAX_GRIDS):
      update = ability.expected_a_posteriori(
        [[response]],
        item[numpy.newaxis],
        grid=QuadratureGrid.uniform(self._n_nodes, low, high),
        log_prior=normal_log_prior(mean, sd),
      )
      evaluations += int(update.evaluations[0])
      new_mean, new_sd = float(update.theta[0]), float(update.standard_errors[0])
      width, reach = high - low, half_width * new_sd
      slack = width / (self._n_nodes - 1) / 2
      if low - slack <= new_mean - reach and new_mean + reach <= high + slack and width <= _MAX_WIDTH_RATIO * 2 * reach:
        break
      half = max(reach, width / 4)
      low, high = new_mean - half, new_mean + half
    return new_mean, max(new_sd, _MIN_SD), evaluations

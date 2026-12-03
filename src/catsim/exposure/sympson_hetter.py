"""Sympson and Hetter's exposure control, and the calibration of its acceptance probabilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import numpy

from ..checks import _check_real, _integer
from .base import BaseExposureControl

if TYPE_CHECKING:
  from collections.abc import Callable

  import numpy.typing as npt
  from irtlib.typing import FloatArray

  from ..context import StepContext


class SympsonHetterControl(BaseExposureControl):
  """Administer each item the selector proposes with that item's calibrated acceptance probability.

  This is the exposure control of Sympson and Hetter; see
  :doc:`/api/techniques/exposure/sympson-hetter`. The engine excludes a declined item from the
  session for the rest of its test and asks the selector again. Each item's acceptance probability
  comes from :func:`calibrate`, run with the selector, the test design and the population the
  control is used with. An item whose probability is 1 is accepted without a random draw.

  Parameters
  ----------
  k_values : array-like of float
      The acceptance probability of every item of the bank, in bank order, each in [0, 1].

  Raises
  ------
  TypeError
      If ``k_values`` are not real numbers.
  ValueError
      If ``k_values`` is not a non-empty one-dimensional sequence, or a value is not in [0, 1].

  Examples
  --------
  Item 0, the most informative at the start, has probability 0, so the engine gives item 1 instead:

  >>> import numpy
  >>> from irtlib import ItemBank
  >>> from catsim import CatEngine
  >>> from catsim.estimation import EAPEstimator
  >>> from catsim.initialization import FixedPointInitializer
  >>> from catsim.selection import MaxInfoSelector
  >>> from catsim.stopping import MaxLengthStopper
  >>> bank = ItemBank(numpy.array([[2.0, 0.0, 0.0, 1.0], [1.5, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]]))
  >>> engine = CatEngine(
  ...   bank, FixedPointInitializer(0.0), MaxInfoSelector(), EAPEstimator(), MaxLengthStopper(2),
  ...   exposure_control=SympsonHetterControl([0.0, 1.0, 1.0]),
  ... )
  >>> selection = engine.select(engine.start(rng=0), rng=0)
  >>> selection.item, selection.declined, selection.session.excluded_items
  (1, (0,), (0,))
  """

  def __init__(self, k_values: npt.ArrayLike) -> None:
    self._k_values = _probabilities(k_values, "k_values", "acceptance probabilities")

  @override
  def __repr__(self) -> str:
    """Return the control as a constructor call that names every argument."""
    return f"{type(self).__name__}(k_values={self._k_values.tolist()!r})"

  @property
  def k_values(self) -> FloatArray:
    """Return the acceptance probabilities, one per item, as a read-only array."""
    return self._k_values

  @override
  def accept(self, context: StepContext, item: int) -> bool:
    """Return whether the proposed item passes its acceptance draw.

    Parameters
    ----------
    context : StepContext
        The context the selector proposed the item from. Its ``rng`` makes the draw.
    item : int
        Index of the proposed item.

    Returns
    -------
    bool
        True with the item's acceptance probability; always True, with no draw, for a probability of 1.

    Raises
    ------
    ValueError
        If ``k_values`` does not hold one probability per item of ``context.item_bank``.
    """
    k_values = self._k_values
    if k_values.size != context.item_bank.n_items:
      msg = f"k_values holds {k_values.size} probabilities, but the item bank has {context.item_bank.n_items} items"
      raise ValueError(msg)
    k_value = float(k_values[item])
    return k_value >= 1.0 or bool(context.rng.random() < k_value)


def sympson_hetter_update(proposal_rates: npt.ArrayLike, r_max: float) -> FloatArray:
  """Return the acceptance probabilities that cap each item's exposure rate at ``r_max``, given its proposal rate.

  Parameters
  ----------
  proposal_rates : array-like of float
      Each item's proposal rate: the share of the simulated examinees to whom the selector proposed it.
  r_max : float
      The exposure cap, in (0, 1].

  Returns
  -------
  numpy.ndarray
      1 for every item proposed to at most ``r_max`` of the examinees, and ``r_max`` over its proposal rate for
      the others.

  Raises
  ------
  TypeError
      If the proposal rates or ``r_max`` are not real numbers.
  ValueError
      If ``r_max`` is not in (0, 1], or the proposal rates are not a non-empty one-dimensional sequence of values in
      [0, 1].
  """
  rates = _probabilities(proposal_rates, "proposal_rates", "proposal rates")
  r_max = _check_r_max(r_max)
  k_values = numpy.ones_like(rates)
  over = rates > r_max
  k_values[over] = r_max / rates[over]
  return k_values


def calibrate(
  proposal_rates: Callable[[FloatArray], npt.ArrayLike],
  n_items: int,
  r_max: float,
  *,
  iterations: int = 20,
  averaged: int = 1,
) -> FloatArray:
  """Return acceptance probabilities that keep every item's exposure rate near ``r_max`` in a simulated design.

  Every item starts at probability 1. Each iteration calls ``proposal_rates`` with the current probabilities and
  replaces them with :func:`sympson_hetter_update` of the rates it returns. The result is the mean of the
  probabilities that the last ``averaged`` iterations give, by default the last iteration's alone. See
  :doc:`/api/techniques/exposure/sympson-hetter`.

  Parameters
  ----------
  proposal_rates : callable
      Called with the current probabilities, one per item; simulates the test design with a
      :class:`SympsonHetterControl` of those probabilities and returns each item's proposal rate as an array, such as
      ``result.proposal_rates().value`` for the run's :class:`~catsim.SimulationResult` ``result``. Each call should
      draw new examinees from the population.
  n_items : int
      The number of items in the bank.
  r_max : float
      The exposure cap, in (0, 1].
  iterations : int, optional
      The number of calls to ``proposal_rates``. Default is 20.
  averaged : int, optional
      The number of final iterations whose probabilities are averaged, from 1, for the last iteration's alone, to
      ``iterations``. Default is 1.

  Returns
  -------
  numpy.ndarray
      The acceptance probability of every item, each in [0, 1].

  Raises
  ------
  TypeError
      If ``n_items``, ``iterations`` or ``averaged`` is not an integer, ``r_max`` is not a real number, or
      ``proposal_rates`` returns values that are not real numbers.
  ValueError
      If ``n_items`` or ``iterations`` is below 1, ``averaged`` is not between 1 and ``iterations``, ``r_max`` is not in
      (0, 1], or ``proposal_rates`` does not return one rate in [0, 1] per item.

  Examples
  --------
  One-item tests from a bank of five items of the same difficulty, by maximum information: each
  examinee is proposed the most discriminating item the control has not declined, so with
  ``r_max = 0.3`` the three most discriminating items are capped.

  >>> import numpy
  >>> from irtlib import ItemBank
  >>> from catsim import CatEngine, simulate
  >>> from catsim.estimation import EAPEstimator
  >>> from catsim.initialization import FixedPointInitializer
  >>> from catsim.selection import MaxInfoSelector
  >>> from catsim.stopping import MaxLengthStopper
  >>> bank = ItemBank(numpy.array([[a, 0.0, 0.0, 1.0] for a in (2.0, 1.8, 1.6, 1.4, 1.2)]))
  >>> rng = numpy.random.default_rng(0)
  >>> def proposal_rates(k_values):
  ...   engine = CatEngine(
  ...     bank, FixedPointInitializer(0.0), MaxInfoSelector(), EAPEstimator(), MaxLengthStopper(1),
  ...     exposure_control=SympsonHetterControl(k_values),
  ...   )
  ...   result = simulate(engine, true_thetas=rng.normal(size=1000), rng=rng)
  ...   return result.proposal_rates().value
  >>> calibrate(proposal_rates, bank.n_items, r_max=0.3, iterations=5).round(2)
  array([0.3 , 0.42, 0.75, 1.  , 1.  ])
  """
  n_items = _integer("n_items", n_items)
  iterations = _integer("iterations", iterations)
  averaged = _integer("averaged", averaged)
  r_max = _check_r_max(r_max)
  if n_items < 1:
    msg = f"n_items must be at least 1, got {n_items}"
    raise ValueError(msg)
  if iterations < 1:
    msg = f"iterations must be at least 1, got {iterations}"
    raise ValueError(msg)
  if not 1 <= averaged <= iterations:
    msg = f"averaged must be between 1 and iterations ({iterations}), got {averaged}"
    raise ValueError(msg)
  k_values = numpy.ones(n_items)
  total = numpy.zeros(n_items)
  for iteration in range(iterations):
    rates = _probabilities(proposal_rates(k_values), "proposal_rates", "proposal rates")
    if rates.size != n_items:
      msg = f"proposal_rates returned {rates.size} rates; there must be one per item of the bank ({n_items})"
      raise ValueError(msg)
    k_values = sympson_hetter_update(rates, r_max)
    if iteration >= iterations - averaged:
      total += k_values
  return total / averaged


def _check_r_max(r_max: float) -> float:
  """Return ``r_max`` as a float, after checking that it is a real number in (0, 1]."""
  _check_real("r_max", r_max, "the exposure cap must be a real number")
  if not 0 < r_max <= 1:
    msg = f"r_max must be in (0, 1], got {r_max}"
    raise ValueError(msg)
  return float(r_max)


def _probabilities(values: npt.ArrayLike, name: str, plural: str) -> FloatArray:
  """Return ``values`` as a read-only float array, checking that it is a non-empty sequence of numbers in [0, 1].

  Returns
  -------
  numpy.ndarray
      A read-only float64 copy of ``values``.

  Raises
  ------
  TypeError
      If the values are not real numbers.
  ValueError
      If the values are not a non-empty one-dimensional sequence, or one is outside [0, 1].
  """
  array = numpy.asarray(values)
  if array.dtype.kind not in "iuf":
    msg = f"{name} holds {array.dtype} values; {plural} must be real numbers"
    raise TypeError(msg)
  if array.ndim != 1 or array.size == 0:
    msg = f"{name} has shape {array.shape}; it must hold one value per item of the bank"
    raise ValueError(msg)
  array = array.astype(numpy.float64)
  outside = numpy.flatnonzero(~((array >= 0.0) & (array <= 1.0)))
  if outside.size:
    position = int(outside[0])
    msg = f"{name}[{position}] is {float(array[position])!r}; {plural} must be between 0 and 1"
    raise ValueError(msg)
  array.flags.writeable = False
  return array

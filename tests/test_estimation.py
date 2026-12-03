"""Tests for catsim.estimation module."""

import importlib
import inspect
import math
from collections.abc import Callable
from functools import partial
from itertools import product

import numpy as np
import pytest
from irtlib import ItemBank, ability, irt
from irtlib.quadrature import (
  LogPrior,
  QuadratureGrid,
  normal_log_prior,
  uniform_log_prior,
)
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq
from scipy.special import expit

from catsim import Estimate, StepContext
from catsim.estimation import (
  BaseEstimator,
  EAPEstimator,
  MAPEstimator,
  MLEstimator,
  OwenEstimator,
  WarmLikelihoodEstimator,
)
from tests.contexts import make_context


class TestMLEstimatorEstimate:
  """Tests for MLEstimator.estimate() method."""

  def test_estimate_is_the_maximum_of_the_likelihood_on_the_ability_scale(self) -> None:
    """A 4PL pattern is estimated at its likelihood's maximum, 0.6289, inside [-6, 6].

    The guessing parameters make this likelihood rise again below -6, towards a limit still below
    its maximum. SciPy's brent and golden methods read (-6, 6) as a starting bracket rather than
    as bounds, followed that slope and returned -56.8 and -25.3. The reference is the likelihood's
    maximum inside the scale, from `_likelihood_maximum`, written out in this module.
    """
    item_bank = ItemBank.generate(50, rng=42)
    administered_items = list(range(10))
    responses = [True, True, False, True, False, True, True, False, True, False]
    reference = _likelihood_maximum(responses, item_bank.get_items(administered_items))

    theta = MLEstimator().estimate(make_context(item_bank, administered_items, responses, theta=0.0)).theta

    assert reference == pytest.approx(0.6289, abs=1e-4)
    assert theta == pytest.approx(reference, abs=1e-4)

  def test_estimate_without_items_returns_the_context_theta(self) -> None:
    """With no item administered the estimate is the context's theta and standard error, not a search bound.

    The log-likelihood of no responses is flat, and searching it returned 5.9999995. Its information is 0, so an SE
    taken from it would be infinite instead of the 0.8 the context reports, and the search would count evaluations.
    """
    item_bank = ItemBank.generate(10, rng=42)

    estimate = MLEstimator().estimate(make_context(item_bank, [], [], theta=1.7, se=0.8))

    assert estimate == Estimate(theta=1.7, se=0.8, evaluations=0)

  @pytest.mark.parametrize(
    ("theta", "correct", "expected"),
    [
      pytest.param(0.0, True, 1.0, id="correct_halfway_to_the_hardest_item"),
      pytest.param(0.0, False, -1.5, id="incorrect_halfway_to_the_easiest_item"),
      pytest.param(4.0, True, 4.0, id="correct_above_the_hardest_item"),
      pytest.param(-4.0, False, -4.0, id="incorrect_below_the_easiest_item"),
    ],
  )
  def test_estimate_takes_dodds_step_on_a_constant_pattern(self, theta: float, correct: bool, expected: float) -> None:
    """While every response is the same, the estimate moves half the way to the bank's extreme item, never back.

    The bank's difficulties are -3, 0 and 2, and only the item at 0 is administered, so the step
    targets the bank's extremes, not the administered item. From 0 it reaches 2 / 2 = 1 or -3 / 2 = -1.5.
    Beyond the extreme, the step used to point back toward it: 4.0 fell to 3.0 after a correct
    answer and -4.0 rose to -3.5 after an incorrect one. The step evaluates no likelihood, and its
    standard error is the Fisher one of the administered item at the new estimate, 1 / sqrt(P Q).
    """
    item_bank = ItemBank(np.array([[1.0, -3.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 2.0, 0.0, 1.0]]))

    estimate = MLEstimator().estimate(make_context(item_bank, [1], [correct], theta=theta))

    assert estimate.theta == expected
    assert estimate.se == pytest.approx(1.0 / np.sqrt(expit(expected) * expit(-expected)), rel=1e-12)
    assert estimate.evaluations == 0

  @pytest.mark.parametrize(
    ("theta", "correct", "bounds", "expected"),
    [
      pytest.param(1.0, True, (-1.8, 1.2), 1.2, id="step_past_the_upper_bound"),
      pytest.param(-1.0, False, (-1.8, 1.2), -1.8, id="step_past_the_lower_bound"),
      pytest.param(8.0, True, (-6.0, 6.0), 6.0, id="correct_from_above_the_bounds"),
      pytest.param(-8.0, False, (-6.0, 6.0), -6.0, id="incorrect_from_below_the_bounds"),
    ],
  )
  def test_dodds_step_is_clipped_to_the_bounds(
    self, theta: float, correct: bool, bounds: tuple[float, float], expected: float
  ) -> None:
    """Dodd's step never leaves the estimator's bounds.

    On the bank with difficulties -3, 0 and 2, the step from 1.0 reaches 1.5 and the step from -1.0
    reaches -2.0, both outside [-1.8, 1.2]. From 8.0 or -8.0 the estimate does not move, and stays
    outside [-6, 6] unless it is clipped.
    """
    item_bank = ItemBank(np.array([[1.0, -3.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 2.0, 0.0, 1.0]]))

    estimate = MLEstimator(bounds=bounds).estimate(make_context(item_bank, [1], [correct], theta=theta))

    assert estimate.theta == expected

  def test_bounded_search_honors_tol(self) -> None:
    """A tol of 1e-10 takes more evaluations than one of 1e-2, and finds the maximum to within 1e-7.

    A bounded search that ignores tol stops at SciPy's default of 1e-5 and takes as many evaluations
    at both tolerances, which the counts catch; they differ by a few only, since the search scans a
    grid before it refines. The reference is
    `_likelihood_maximum`, written out in this module: this likelihood is flat at its maximum, near
    -5.18, so a search on its values cannot serve, and SciPy's bounded search with xatol=1e-12 stops
    7e-7 away from it.
    """
    item_bank = ItemBank.generate(30, rng=3)
    administered_items = list(range(10))
    responses = [True, False] * 5
    reference = _likelihood_maximum(responses, item_bank.get_items(administered_items))
    coarse, fine = MLEstimator(tol=1e-2), MLEstimator(tol=1e-10)

    estimates = [
      estimator.estimate(make_context(item_bank, administered_items, responses, theta=0.0))
      for estimator in (coarse, fine)
    ]

    coarse_evaluations, fine_evaluations = (estimate.evaluations for estimate in estimates)
    assert coarse_evaluations is not None
    assert fine_evaluations is not None
    assert estimates[1].theta == pytest.approx(reference, abs=1e-7)
    assert coarse_evaluations < fine_evaluations

  def test_standard_error_is_the_inverse_root_of_the_information_at_the_estimate(self) -> None:
    """Sixteen identical 1PL items at b = 0, half answered correctly, give theta = 0 and SE = 2 / sqrt(16) = 0.5.

    The likelihood P^8 Q^8 peaks where P = 1/2, at theta = 0, where each item's information is P Q = 1/4, so the
    test information is 4. An SE that was the variance 1/I (0.25), the information at the previous estimate (0.564
    at theta = 1), or anything but the Fisher one fails.
    """
    item_bank = ItemBank(np.tile([1.0, 0.0, 0.0, 1.0], (16, 1)))

    estimate = MLEstimator().estimate(make_context(item_bank, range(16), [True, False] * 8, theta=1.0))

    assert estimate.theta == pytest.approx(0.0, abs=1e-5)
    assert estimate.se == pytest.approx(0.5, rel=1e-9)

  def test_evaluations_are_the_likelihood_evaluations_of_the_search(self) -> None:
    """The evaluation count is that of irtlib's search on the session's responses within the estimator's bounds.

    A count that is a constant, one per estimate, that adds the information evaluated for the standard error, or that
    is irtlib's for other bounds, fails.
    """
    item_bank = ItemBank.generate(30, rng=3)
    administered_items = list(range(10))
    responses = [True, False] * 5
    reference = ability.maximum_likelihood(
      [responses], item_bank.get_items(administered_items), bounds=(-3.0, 3.0), tol=1e-6
    )

    estimate = MLEstimator(tol=1e-6, bounds=(-3.0, 3.0)).estimate(
      make_context(item_bank, administered_items, responses, theta=0.0)
    )

    assert estimate.evaluations == reference.evaluations[0]


ESTIMATORS = [
  pytest.param(MLEstimator, id="mle"),
  pytest.param(EAPEstimator, id="eap"),
  pytest.param(MAPEstimator, id="map"),
  pytest.param(WarmLikelihoodEstimator, id="wle"),
  pytest.param(OwenEstimator, id="owen"),
]


@pytest.mark.parametrize("make_estimator", ESTIMATORS)
def test_estimate_takes_a_minimal_context(make_estimator: Callable[[], BaseEstimator]) -> None:
  """Given only an item bank and a generator, every estimator returns an Estimate of 0.0 as a builtin float.

  With no response, MLE and WLE keep the context's theta, 0 by default, and EAP, MAP and Owen's estimator give the
  mean or the mode of their standard normal prior, 0 too. An estimator that still took the old arguments, or that needs
  a field the minimal context leaves at its default, fails here.
  """
  context = StepContext(item_bank=ItemBank.generate(5, rng=0), rng=np.random.default_rng(0))

  estimate = make_estimator().estimate(context)

  assert type(estimate) is Estimate
  assert type(estimate.theta) is float
  assert estimate.theta == pytest.approx(0.0, abs=1e-6)


ESTIMATOR_REPRS = {
  "MLEstimator": "MLEstimator(tol=0.001, bounds=(-4.0, 4.0))",
  "EAPEstimator": "EAPEstimator(grid=None, log_prior=None)",
  "MAPEstimator": "MAPEstimator(log_prior=None, tol=0.001, bounds=(-4.0, 4.0))",
  "WarmLikelihoodEstimator": "WarmLikelihoodEstimator(tol=0.001, bounds=(-4.0, 4.0))",
  "OwenEstimator": "OwenEstimator(prior_mean=0.5, prior_sd=2.0, n_nodes=31, half_width=6.0)",
}


@pytest.mark.parametrize("source", ESTIMATOR_REPRS.values(), ids=ESTIMATOR_REPRS.keys())
def test_repr_is_the_constructor_call(source: str) -> None:
  """An estimator's repr names every constructor argument with its value, so evaluating it rebuilds the estimator.

  Estimators printed a display name without their tolerance or bounds, and MEISelector's repr showed its estimator
  as an object address that does not evaluate.
  """
  namespace = vars(importlib.import_module("catsim.estimation"))

  assert repr(eval(source, namespace)) == source


def test_repr_shows_a_given_grid_and_prior_rather_than_none() -> None:
  """A repr that always printed None for the grid and prior would claim the defaults for an estimator with others."""
  grid = QuadratureGrid.uniform(n_nodes=3)
  prior = normal_log_prior(0.0, 2.0)

  assert repr(EAPEstimator(grid=grid, log_prior=prior)) == f"EAPEstimator(grid={grid!r}, log_prior={prior!r})"
  assert repr(MAPEstimator(log_prior=prior)) == f"MAPEstimator(log_prior={prior!r}, tol=1e-06, bounds=(-6.0, 6.0))"


@pytest.mark.parametrize(
  "source",
  [
    "EAPEstimator(grid=None, log_prior=normal_log_prior(mean=0.5, sd=2.0))",
    "MAPEstimator(log_prior=uniform_log_prior(low=-3.0, high=3.0), tol=0.001, bounds=(-4.0, 4.0))",
  ],
)
def test_repr_of_a_built_in_prior_is_its_factory_call(source: str) -> None:
  """A built-in prior's repr is the call that builds it, so an EAP or MAP repr that shows one evaluates back to it.

  The priors were closures, whose repr is an address such as ``<function normal_log_prior.<locals>._log_prior at ...>``.
  """
  namespace = vars(importlib.import_module("catsim.estimation")) | vars(importlib.import_module("irtlib.quadrature"))

  assert repr(eval(source, namespace)) == source


def test_prior_from_numpy_floats_has_a_repr_that_evaluates() -> None:
  """A prior that kept NumPy floats as given printed ``np.float64(0.5)``, which catsim.estimation cannot evaluate."""
  normal = normal_log_prior(np.float64(0.5), np.float64(2.0))
  uniform = uniform_log_prior(np.float64(-3.0), np.float64(3.0))

  assert (repr(normal), repr(uniform)) == (
    "normal_log_prior(mean=0.5, sd=2.0)",
    "uniform_log_prior(low=-3.0, high=3.0)",
  )


def test_repr_table_covers_every_exported_estimator() -> None:
  """An estimator left out of ESTIMATOR_REPRS could hide an argument from its repr without any test noticing."""
  exported = {
    name
    for name, cls in vars(importlib.import_module("catsim.estimation")).items()
    if isinstance(cls, type) and issubclass(cls, BaseEstimator) and not inspect.isabstract(cls)
  }

  assert exported == set(ESTIMATOR_REPRS)


@pytest.mark.parametrize("make_estimator", ESTIMATORS)
@pytest.mark.parametrize(
  ("administered_items", "responses"),
  [pytest.param([0], [True], id="one_item"), pytest.param([0, 3], [True, False], id="two_items")],
)
def test_estimators_accept_numpy_item_indices(
  make_estimator: Callable[[], BaseEstimator], administered_items: list[int], responses: list[bool]
) -> None:
  """A NumPy index array gives the same estimate as the equivalent list.

  Testing the indices for truth raises for an array of two or more, and reads the array [0] as
  empty, so WLE returned the context's theta for it without estimating anything.
  """
  item_bank = ItemBank.generate(10, rng=42)

  from_list = make_estimator().estimate(make_context(item_bank, administered_items, responses, theta=0.7))
  from_array = make_estimator().estimate(
    make_context(item_bank, np.array(administered_items), responses, theta=0.7)  # ty: ignore[invalid-argument-type]
  )

  assert from_array.theta == pytest.approx(from_list.theta, abs=1e-15)


@pytest.mark.parametrize("estimator_class", [MLEstimator, MAPEstimator, WarmLikelihoodEstimator])
@pytest.mark.parametrize("tol", [0.0, -1e-6, float("nan")])
def test_estimators_reject_a_tolerance_that_is_not_positive(
  estimator_class: type[MLEstimator | MAPEstimator | WarmLikelihoodEstimator], tol: float
) -> None:
  """A tol that is not positive fails at construction, not mid-session inside SciPy (WLE's brentq raised there)."""
  with pytest.raises(ValueError, match="tol must be positive"):
    estimator_class(tol=tol)


@pytest.mark.parametrize("estimator_class", [MLEstimator, MAPEstimator, WarmLikelihoodEstimator])
@pytest.mark.parametrize(
  "bounds",
  [
    pytest.param((3.0, -3.0), id="reversed"),
    pytest.param((1.0, 1.0), id="empty"),
    pytest.param((-np.inf, 6.0), id="infinite"),
    pytest.param((float("nan"), 6.0), id="nan"),
  ],
)
def test_estimators_reject_bounds_that_are_not_a_finite_interval(
  estimator_class: type[MLEstimator | MAPEstimator | WarmLikelihoodEstimator], bounds: tuple[float, float]
) -> None:
  """Bounds that are not a finite interval with low < high fail at construction, not inside SciPy."""
  with pytest.raises(ValueError, match="bounds must be finite with low < high"):
    estimator_class(bounds=bounds)


@pytest.mark.parametrize(
  "make_estimator",
  [
    pytest.param(partial(MLEstimator, bounds=(0.5, 2.0)), id="mle"),
    pytest.param(partial(MAPEstimator, bounds=(0.5, 2.0)), id="map"),
    pytest.param(partial(WarmLikelihoodEstimator, bounds=(0.5, 2.0)), id="wle"),
  ],
)
def test_estimators_search_only_inside_their_bounds(make_estimator: Callable[[], BaseEstimator]) -> None:
  """A pattern whose estimate is 0 on [-6, 6] is estimated at the lower bound of [0.5, 2].

  A correct answer to a 1PL item at b = 1 and an incorrect one to an item at b = -1 make the
  likelihood, the test information and the standard normal prior symmetric about 0 and decreasing
  beyond it, so the likelihood, the posterior and the weighted likelihood all peak at 0 and fall
  across [0.5, 2]. An estimator that ignored its bounds returned 0.
  """
  item_bank = ItemBank(np.array([[1.0, 1.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0]]))

  theta = make_estimator().estimate(make_context(item_bank, [0, 1], [True, False], theta=0.0)).theta

  assert theta == pytest.approx(0.5, abs=1e-5)


@pytest.mark.parametrize(
  ("make_estimator", "expected"),
  [
    pytest.param(partial(MLEstimator, bounds=(-1.0, 1.0)), 1.0, id="mle"),
    pytest.param(
      partial(EAPEstimator, grid=QuadratureGrid.uniform(n_nodes=3, low=-1.0, high=1.0)),
      np.exp(-0.5) * np.tanh(0.5) / (np.exp(-0.5) + 0.5),
      id="eap",
    ),
    pytest.param(partial(MAPEstimator, bounds=(-1.0, 1.0)), brentq(lambda t: t - expit(-t), 0.0, 1.0), id="map"),
    pytest.param(partial(WarmLikelihoodEstimator, bounds=(-1.0, 1.0)), 1.0, id="wle"),
  ],
)
@pytest.mark.parametrize("correct", [True, False], ids=["correct", "incorrect"])
def test_estimators_give_a_constant_pattern_a_finite_estimate_inside_their_bounds(
  make_estimator: Callable[[], BaseEstimator], expected: float, correct: bool
) -> None:
  """One answer to a 1PL item at b = 0 has no finite MLE; every estimator stays inside [-1, 1].

  The bank's difficulties are -4, 0 and 4, and the estimates for an incorrect answer mirror those
  for a correct one. Dodd's step from 0 reaches +-2, clipped to +-1. The WLE's root, b +- ln 3, is
  beyond the bounds, so the estimate is the bound. MAP with the standard normal prior solves
  theta = sigma(-theta). EAP weighs the nodes -1, 0 and 1 by e^(-1/2) sigma(-1), 1/2 and
  e^(-1/2) sigma(1) after a correct answer, a mean of e^(-1/2) tanh(1/2) / (e^(-1/2) + 1/2).
  An estimator that ignored its bounds returned +-2 (MLE) or +-1.10 (WLE), and the MLE without
  Dodd's step +-inf.
  """
  item_bank = ItemBank(np.array([[1.0, -4.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 4.0, 0.0, 1.0]]))

  theta = make_estimator().estimate(make_context(item_bank, [1], [correct], theta=0.0)).theta

  assert theta == pytest.approx(expected if correct else -expected, abs=1e-5)


class TestEAPEstimator:
  """Tests for the EAP estimator."""

  @pytest.mark.parametrize(
    ("log_prior", "message"),
    [
      pytest.param(uniform_log_prior(10.0, 11.0), "no mass at any node", id="support_off_the_grid"),
      pytest.param(lambda nodes: np.full_like(nodes, np.nan), "NaN or \\+inf", id="nan_prior"),
    ],
  )
  def test_constructor_rejects_a_prior_that_gives_no_posterior(self, log_prior: LogPrior, message: str) -> None:
    """An estimator that accepted a prior with no mass on its grid, or a NaN one, would fail only at a session's
    first estimate, or hand the engine an estimate no posterior supports."""
    with pytest.raises(ValueError, match=message):
      EAPEstimator(log_prior=log_prior)

  @pytest.mark.parametrize(
    ("log_prior", "expected"),
    [
      pytest.param(None, 0.0, id="default_standard_normal"),
      pytest.param(normal_log_prior(mean=1.2, sd=0.5), 1.2, id="shifted_normal"),
    ],
  )
  def test_estimate_returns_prior_mean_with_no_data(self, log_prior: LogPrior | None, expected: float) -> None:
    """With no responses the estimate is the prior mean, whatever the context's theta says.

    An estimator that fell back to the context's theta, or ignored a custom prior, would return 0.7 or 0.0.
    """
    estimator = EAPEstimator(log_prior=log_prior)

    theta = estimator.estimate(make_context(ItemBank.generate(10, rng=42), [], [], theta=0.7)).theta

    assert theta == pytest.approx(expected, abs=1e-12)

  def test_estimate_is_the_posterior_mean_over_the_given_grid_prior_and_items(self) -> None:
    """The estimate weighs the given grid's nodes by the given prior and the administered items only.

    On the 3-node grid {-1, 0, 1} with a flat prior, a correct answer to item 1 (a = 1, b = 0) gives
    the nodes masses proportional to sigma(-1), 1/2 and sigma(1), which sum to 3/2, so the posterior mean
    is (sigma(1) - sigma(-1)) / (3/2) = tanh(1/2) / 1.5 = 0.3081. Using item 0 instead gives 0.548, the
    default grid 2.759 and the default normal prior 0.253.
    """
    item_bank = ItemBank(np.array([[1.0, 3.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]]))
    estimator = EAPEstimator(grid=QuadratureGrid.uniform(n_nodes=3, low=-1.0, high=1.0), log_prior=uniform_log_prior())

    theta = estimator.estimate(make_context(item_bank, [1], [True], theta=0.0)).theta

    assert theta == pytest.approx(np.tanh(0.5) / 1.5, rel=1e-12)

  @pytest.mark.parametrize("sign", [1.0, -1.0], ids=["all_correct", "all_incorrect"])
  def test_estimate_is_pulled_toward_prior_on_extreme_short_pattern(self, sign: float) -> None:
    """A centered prior should shrink EAP more than a flat prior on an extreme pattern.

    All correct answers to hard items and all incorrect answers to easy items are the
    patterns where MLE diverges. This checks the core Bayesian behavior on sparse data,
    where prior shrinkage matters most and a purely likelihood-driven implementation
    would look too extreme.
    """
    item_bank = ItemBank(
      np.array(
        [
          [1.5, sign * 2.0, 0.0, 1.0],
          [1.2, sign * 2.5, 0.0, 1.0],
          [1.8, sign * 1.5, 0.0, 1.0],
        ],
        dtype=float,
      )
    )
    administered_items = [0, 1, 2]
    responses = [sign > 0] * 3

    normal_estimator = EAPEstimator(log_prior=normal_log_prior(mean=0.0, sd=1.0))
    normal_theta = normal_estimator.estimate(make_context(item_bank, administered_items, responses, theta=0.0)).theta

    flat_estimator = EAPEstimator(log_prior=uniform_log_prior())
    flat_theta = flat_estimator.estimate(make_context(item_bank, administered_items, responses, theta=0.0)).theta

    assert 0.0 < sign * normal_theta < 5.0
    assert abs(normal_theta) < abs(flat_theta)

  def test_standard_error_is_the_posterior_standard_deviation(self) -> None:
    """The SE is the standard deviation of the posterior over the estimator's grid, computed here by brute force.

    The posterior weighs each node of the given grid by the N(0.5, 1.2^2) prior and the 2PL/4PL likelihood. An SE that
    was the posterior variance, the Fisher SE at the posterior mean, or the spread of the prior or of another grid
    fails.
    """
    items = np.array([[1.4, -0.5, 0.0, 1.0], [0.9, 0.8, 0.15, 0.95], [1.8, 0.2, 0.0, 1.0]])
    responses = [True, False, True]
    grid = QuadratureGrid.uniform(n_nodes=41, low=-4.0, high=4.0)
    nodes = grid.nodes
    a, b, c, d = (items[:, [k]] for k in range(4))
    p = c + (d - c) / (1.0 + np.exp(-a * (nodes - b)))
    likelihood = np.prod(np.where(np.array(responses)[:, None], p, 1.0 - p), axis=0)
    mass = grid.weights * np.exp(-0.5 * ((nodes - 0.5) / 1.2) ** 2) * likelihood
    mass /= mass.sum()
    mean = mass @ nodes
    reference = np.sqrt(mass @ (nodes - mean) ** 2)
    estimator = EAPEstimator(grid=grid, log_prior=normal_log_prior(mean=0.5, sd=1.2))

    estimate = estimator.estimate(make_context(ItemBank(items), [0, 1, 2], responses, theta=0.0))

    assert estimate.theta == pytest.approx(mean, rel=1e-12)
    assert estimate.se == pytest.approx(reference, rel=1e-12)

  def test_evaluations_count_one_per_grid_node(self) -> None:
    """Each estimate evaluates the likelihood once per grid node, and its evaluation count says so.

    A count of anything but the grid's 31 nodes, such as one per administered item or the default grid's 121, fails.
    """
    item_bank = ItemBank.generate(10, rng=42)
    estimator = EAPEstimator(grid=QuadratureGrid.uniform(n_nodes=31))

    first = estimator.estimate(make_context(item_bank, [0], [True], theta=0.0))
    second = estimator.estimate(make_context(item_bank, [0, 1], [True, False], theta=0.0))

    assert (first.evaluations, second.evaluations) == (31, 31)


class TestMAPEstimator:
  """Tests for the Maximum a Posteriori estimator."""

  def test_estimate_with_no_responses_returns_prior_mode(self) -> None:
    """With no responses the estimate is the default prior's mode, 0, not the context's theta."""
    item_bank = ItemBank.generate(10, rng=42)
    estimator = MAPEstimator()

    theta = estimator.estimate(make_context(item_bank, [], [], theta=1.7)).theta

    assert theta == pytest.approx(0.0, abs=1e-6)

  def test_estimate_maximizes_the_log_posterior(self) -> None:
    """Every response pattern's estimate is the argmax of the log-likelihood plus the log-prior.

    The reference is a dense grid search written out independently of catsim, on 3PL and 4PL items
    with the prior N(0.5, 0.8^2). It covers the all-correct and all-incorrect patterns, where the MLE
    diverges, and fails if the prior is dropped, mis-scaled or added with the wrong sign.
    """
    items = np.array([[1.2, -1.5, 0.2, 1.0], [0.8, -0.5, 0.0, 1.0], [1.6, 0.5, 0.25, 0.95], [1.0, 1.5, 0.1, 1.0]])
    mean, sd = 0.5, 0.8
    fine = np.linspace(irt.THETA_MIN_EXTENDED, irt.THETA_MAX_EXTENDED, 240_001)
    a, b, c, d = (items[:, [k]] for k in range(4))
    p = c + (d - c) / (1.0 + np.exp(-a * (fine - b)))
    log_prior = -0.5 * ((fine - mean) / sd) ** 2
    estimator = MAPEstimator(log_prior=normal_log_prior(mean, sd))

    for pattern in product([False, True], repeat=len(items)):
      log_likelihood = np.sum(np.where(np.array(pattern)[:, None], np.log(p), np.log1p(-p)), axis=0)
      reference = fine[np.argmax(log_likelihood + log_prior)]

      theta = estimator.estimate(make_context(ItemBank(items), list(range(len(items))), list(pattern), theta=0.0)).theta

      assert theta == pytest.approx(reference, abs=1e-4), pattern

  def test_evaluations_add_the_refinement_to_the_search_points(self) -> None:
    """Each estimate counts the 201 search points plus every posterior evaluation of the refinement.

    The prior below records how many points each call evaluates it at: the search evaluates the posterior at 201
    points in one call, the refinement at one point per call, and the standard error's curvature, which is not a
    posterior evaluation, at three. A count that left out the refinement or added the curvature's points fails.
    """
    sizes: list[int] = []
    normal = normal_log_prior()

    def recording_prior(theta: np.ndarray) -> np.ndarray:
      sizes.append(theta.size)
      return normal(theta)

    item_bank = ItemBank.generate(20, rng=7)

    estimate = MAPEstimator(log_prior=recording_prior).estimate(
      make_context(item_bank, [0, 1, 2, 3], [True, False, True, True], theta=0.0)
    )

    assert sizes.count(201) == 1
    assert estimate.evaluations == 201 + sizes.count(1)

  @staticmethod
  def _hard_items() -> ItemBank:
    """Three items too hard for any ability inside a narrow prior."""
    return ItemBank(np.array([[1.2, 2.0, 0.0, 1.0], [1.4, 2.5, 0.0, 1.0], [1.1, 3.0, 0.0, 1.0]], dtype=float))

  @pytest.mark.parametrize(
    ("low", "high", "responses", "expected"),
    [
      pytest.param(-1.0, 1.0, [True, False, True], 1.0, id="mode_at_upper_edge"),
      pytest.param(-1.0, 1.0, [False, False, False], -1.0, id="mode_at_lower_edge"),
      pytest.param(-6.0, -5.0, [True, False, True], -5.0, id="support_away_from_the_data"),
    ],
  )
  def test_estimate_stays_inside_a_uniform_prior_narrower_than_the_bounds(
    self, low: float, high: float, responses: list[bool], expected: float
  ) -> None:
    """The estimate must lie in the prior's support, at the edge the likelihood points to.

    Outside the support the negative log-posterior is +inf, a flat region a bounded scalar
    search cannot cross, so searching the whole bounds at once returned 6.0 in every case.
    """
    estimator = MAPEstimator(log_prior=uniform_log_prior(low, high))

    theta = estimator.estimate(make_context(self._hard_items(), [0, 1, 2], responses, theta=0.0)).theta

    assert theta == pytest.approx(expected, abs=1e-5)

  def test_estimate_stays_inside_a_prior_narrower_than_a_grid_step(self) -> None:
    """Both neighbours of the only grid point in the support lie outside it.

    The refinement then searches where the objective is mostly +inf; the estimate must
    still lie inside the support rather than wherever that search stops.
    """
    estimator = MAPEstimator(log_prior=uniform_log_prior(-0.01, 0.01))

    theta = estimator.estimate(make_context(self._hard_items(), [0, 1, 2], [True, False, True], theta=0.0)).theta

    assert -0.01 <= theta <= 0.01

  def test_estimate_raises_when_the_prior_excludes_the_bounds(self) -> None:
    """A prior with no support inside the search bounds leaves no mode to find."""
    estimator = MAPEstimator(log_prior=uniform_log_prior(7.0, 8.0))

    with pytest.raises(ValueError, match="not finite at any"):
      estimator.estimate(make_context(self._hard_items(), [0], [True], theta=0.0))

  def test_estimate_locates_an_off_grid_prior_mode_within_tol(self) -> None:
    """With no responses the estimate is the prior mode to within tol, not to the grid's 0.06."""
    estimator = MAPEstimator(log_prior=normal_log_prior(mean=0.5, sd=1.0), tol=1e-8)

    theta = estimator.estimate(make_context(self._hard_items(), [], [], theta=0.0)).theta

    assert theta == pytest.approx(0.5, abs=1e-6)

  def test_estimate_refines_a_mode_between_two_tied_points(self) -> None:
    """A peak halfway between two grid points makes them tie, which is not a flat posterior.

    The prior mode 0.03 sits midway between the points 0.0 and 0.06, which tie exactly;
    the estimate must still be refined to the mode instead of returning one of them.
    """
    estimator = MAPEstimator(log_prior=normal_log_prior(mean=0.03, sd=1.0), tol=1e-8)

    theta = estimator.estimate(make_context(self._hard_items(), [], [], theta=0.0)).theta

    assert theta == pytest.approx(0.03, abs=1e-6)

  def test_estimate_raises_when_the_support_falls_between_grid_points(self) -> None:
    """A support narrower than the grid spacing that holds no grid point cannot be searched."""
    estimator = MAPEstimator(log_prior=uniform_log_prior(0.01, 0.05))

    with pytest.raises(ValueError, match="must contain at least one"):
      estimator.estimate(make_context(self._hard_items(), [0], [True], theta=0.0))

  def test_estimate_finds_the_global_mode_of_a_bimodal_prior(self) -> None:
    """The grid search picks the taller of two separated modes, wherever a local search would stop."""

    def log_prior(theta: np.ndarray) -> np.ndarray:
      low_mode = np.log(0.3) - 0.5 * ((theta + 2.0) / 0.3) ** 2
      high_mode = np.log(0.7) - 0.5 * ((theta - 2.0) / 0.3) ** 2
      return np.logaddexp(low_mode, high_mode)

    estimator = MAPEstimator(log_prior=log_prior)

    theta = estimator.estimate(make_context(self._hard_items(), [], [], theta=0.0)).theta

    assert theta == pytest.approx(2.0, abs=1e-5)

  def test_estimate_takes_the_middle_of_a_flat_posterior(self) -> None:
    """A uniform prior with no responses has no unique mode, so the middle of the bounds is returned.

    Neither the prior nor the data carry information, so the SE is infinite, and no refinement runs, so only the 201
    search points count. An SE of 0 or NaN, or a count that added a refinement, fails.
    """
    estimator = MAPEstimator(log_prior=uniform_log_prior())

    estimate = estimator.estimate(make_context(self._hard_items(), [], [], theta=0.0))

    assert estimate.theta == pytest.approx(0.0, abs=1e-12)
    assert (estimate.se, estimate.evaluations) == (math.inf, 201)

  def test_standard_error_adds_the_normal_priors_precision_to_the_information(self) -> None:
    """With an N(0, 0.8^2) prior and one 4PL item, the SE is 1 / sqrt(I + 1 / 0.8^2) at the estimate.

    I is the item's information, written out in this module. An SE that left out the prior (the Fisher SE, 1.80
    here), added its variance instead of its precision, or subtracted the precision, fails.
    """
    items = np.array([[1.5, 0.5, 0.2, 0.95]])
    estimator = MAPEstimator(log_prior=normal_log_prior(mean=0.0, sd=0.8))

    estimate = estimator.estimate(make_context(ItemBank(items), [0], [True], theta=0.0))

    assert estimate.se == pytest.approx(1.0 / math.sqrt(_information(estimate.theta, items) + 1.0 / 0.8**2), rel=1e-6)

  @pytest.mark.parametrize(
    ("low", "high", "responses", "edge"),
    [
      pytest.param(-6.0, 6.0, [True, False, False], None, id="inside_the_support"),
      pytest.param(-1.0, 1.0, [True, True, True], 1.0, id="at_the_edge_of_the_support"),
    ],
  )
  def test_standard_error_under_a_uniform_prior_is_the_fisher_one(
    self, low: float, high: float, responses: list[bool], edge: float | None
  ) -> None:
    """A uniform prior adds nothing to the information, so the SE is 1 / sqrt(I) at the estimate, I written out here.

    All correct answers to the three hard items put the mode at the upper edge of U(-1, 1), where the prior's
    curvature, a central difference, reaches outside the support and is not finite. Taking it as it is made the
    precision infinite and the SE infinite (or 0); a prior term added inside the support fails too.
    """
    items = self._hard_items()
    estimator = MAPEstimator(log_prior=uniform_log_prior(low, high))

    estimate = estimator.estimate(make_context(items, [0, 1, 2], responses, theta=0.0))

    if edge is not None:
      assert estimate.theta == pytest.approx(edge, abs=1e-5)
    assert estimate.se == pytest.approx(1.0 / math.sqrt(_information(estimate.theta, items.items)), rel=1e-12)


class TestWarmLikelihoodEstimator:
  """Tests for WarmLikelihoodEstimator."""

  def test_estimate_empty_response_returns_input_theta(self) -> None:
    """No administered items return the input estimate and standard error unchanged, after no evaluation.

    An estimator that scanned the empty score, or took the SE from the information of no items (infinite), fails.
    """
    item_bank = ItemBank.generate(10, rng=42)
    estimator = WarmLikelihoodEstimator()

    estimate = estimator.estimate(make_context(item_bank, [], [], theta=1.25, se=0.8))

    assert estimate == Estimate(theta=1.25, se=0.8, evaluations=0)

  @staticmethod
  def _two_candidate_bank() -> ItemBank:
    """Two 3PL/4PL items whose modified score yields two maxima candidates after two correct answers."""
    return ItemBank(np.array([[2.13, -2.78, 0.13, 0.95], [1.11, 2.02, 0.3, 0.9]]))

  def test_evaluations_count_the_scan_the_root_search_and_the_ranking(self) -> None:
    """The evaluation count includes every modified-score evaluation, including the ranking integrals.

    The reference counts SciPy's own evaluations on the score written out in this module: the 121-point scan, Brent's
    search in each scan interval where the score turns from + to -, less the two at the interval's ends that the scan
    already made, and, with several maxima candidates, the integral from the lower bound to each. A count that left out
    the Brent steps or the integrals, or counted the interval's ends twice, fails.
    """
    single_bank = ItemBank(np.array([[1.0, 0.0, 0.0, 1.0], [1.2, 0.5, 0.0, 1.0]]))
    cases = [(single_bank, [True, False], 1), (self._two_candidate_bank(), [True, True], 2)]

    for item_bank, responses, n_candidates in cases:
      score = partial(_warm_modified_score, responses=responses, items=item_bank.items)
      scan = np.linspace(irt.THETA_MIN_EXTENDED, irt.THETA_MAX_EXTENDED, 121)
      values = np.array([score(theta) for theta in scan])
      brackets = np.flatnonzero((values[:-1] > 0) & (values[1:] <= 0))
      searches = [brentq(score, scan[k], scan[k + 1], xtol=1e-6, full_output=True) for k in brackets.tolist()]
      expected = 121 + sum(result.function_calls - 2 for _, result in searches)
      if len(searches) > 1:
        expected += sum(
          quad(score, irt.THETA_MIN_EXTENDED, root, limit=200, full_output=1)[2]["neval"] for root, _ in searches
        )

      estimate = WarmLikelihoodEstimator(tol=1e-6).estimate(make_context(item_bank, [0, 1], responses))

      assert len(searches) == n_candidates
      assert estimate.evaluations == expected

  def test_standard_error_is_the_inverse_root_of_the_information_at_the_estimate(self) -> None:
    """The SE is 1 / sqrt(I) at the WLE, as catR computes it, with I written out in this module.

    The items guess and slip, so the WLE is not the MLE. An SE taken at the MLE or the previous estimate, the variance
    1 / I, or one with Magis' extra term (I'J - IJ') / (2 I^2) added to the information, fails.
    """
    items = np.array([[1.2, -1.0, 0.2, 1.0], [0.8, 0.0, 0.1, 0.95], [1.6, 0.7, 0.25, 1.0], [1.0, 1.5, 0.0, 0.9]])
    responses = [True, True, False, True]

    estimate = WarmLikelihoodEstimator().estimate(make_context(ItemBank(items), range(4), responses, theta=-1.0))

    assert estimate.se == pytest.approx(1.0 / math.sqrt(_information(estimate.theta, items)), rel=1e-12)

  def test_a_ranking_integral_that_does_not_converge_warns(self) -> None:
    """An estimate whose ranking of the candidate roots rests on an integral that did not converge, given silently.

    After a wrong answer to a steep item that guesses (a = 200, c = 0.2), the modified score spikes at b and the
    ranking integral runs out of its 200 subdivisions.
    """
    context = make_context(ItemBank(np.array([[200.0, 0.0, 0.2, 1.0]])), [0], [False])

    with pytest.warns(IntegrationWarning, match="subdivisions"):
      WarmLikelihoodEstimator().estimate(context)

  @pytest.mark.parametrize(
    ("b", "correct", "expected"),
    [
      pytest.param(10.0, True, irt.THETA_MAX_EXTENDED, id="correct_beyond_the_upper_bound"),
      pytest.param(-10.0, False, irt.THETA_MIN_EXTENDED, id="incorrect_beyond_the_lower_bound"),
    ],
  )
  def test_estimate_falls_back_to_the_bound_the_score_points_to(self, b: float, correct: bool, expected: float) -> None:
    """With no root in the search range the estimate is the bound the modified score points to.

    For one 2PL item the weighted likelihood P^1.5 Q^0.5 peaks where P = 3/4 after a correct
    answer (P = 1/4 after an incorrect one), at b +- ln 3 / a, beyond [-6, 6] for b = +-10.
    """
    estimator = WarmLikelihoodEstimator()

    theta = estimator.estimate(make_context(ItemBank(np.array([[1.0, b, 0.0, 1.0]])), [0], [correct], theta=0.0)).theta

    assert theta == expected

  def test_estimate_picks_the_candidate_with_the_largest_weighted_likelihood(self) -> None:
    """Among several maxima candidates the estimate is the global maximum of the weighted likelihood.

    The weighted log-likelihood is the integral of the modified score, so its maximum is found
    here by integrating the independent reference score on a fine grid.
    """
    items = self._two_candidate_bank().items
    responses = [True, True]
    scan = np.linspace(irt.THETA_MIN_EXTENDED, irt.THETA_MAX_EXTENDED, 121)
    scan_scores = np.array([_warm_modified_score(theta, responses, items) for theta in scan])
    sign_changes = int(np.sum((scan_scores[:-1] > 0) & (scan_scores[1:] <= 0)))
    assert sign_changes + int(scan_scores[0] <= 0) + int(scan_scores[-1] > 0) >= 2

    fine = np.linspace(irt.THETA_MIN_EXTENDED, irt.THETA_MAX_EXTENDED, 24_001)
    fine_scores = np.array([_warm_modified_score(theta, responses, items) for theta in fine])
    steps = (fine_scores[1:] + fine_scores[:-1]) / 2 * np.diff(fine)
    weighted_log_likelihood = np.concatenate([[0.0], np.cumsum(steps)])

    theta = (
      WarmLikelihoodEstimator().estimate(make_context(self._two_candidate_bank(), [0, 1], responses, theta=0.0)).theta
    )

    assert theta == pytest.approx(fine[int(np.argmax(weighted_log_likelihood))], abs=1e-3)

  def test_estimate_solves_warm_modified_score_equation(self) -> None:
    """Every estimate must be an interior root of Warm's modified score equation.

    The bank has guessing parameters, where the WLE is not the maximizer of L * sqrt(I), so this
    checks Warm's (1989) defining equation directly. It covers every 5-item response pattern,
    including those whose likelihood is maximized at the search bound: an earlier one-step
    correction (MLE + J / (2 I^2)) returned about 2670 for the pattern 00010 on this bank.
    """
    item_bank = ItemBank.generate(100, rng=0)
    administered_items = list(range(5))
    items = item_bank.get_items(administered_items)
    estimator = WarmLikelihoodEstimator()

    for pattern in product([False, True], repeat=len(administered_items)):
      responses = list(pattern)
      theta = estimator.estimate(make_context(item_bank, administered_items, responses, theta=0.0)).theta

      assert irt.THETA_MIN_EXTENDED < theta < irt.THETA_MAX_EXTENDED
      assert _warm_modified_score(theta, responses, items) == pytest.approx(0.0, abs=1e-4)

  def test_estimate_maximizes_jeffreys_weighted_likelihood_without_guessing(self) -> None:
    """Without guessing or slipping, J = I' and the WLE maximizes L(theta) * sqrt(I(theta)).

    The reference is a dense grid search of log L + 0.5 log I over every response pattern.
    """
    items = np.column_stack([np.linspace(0.8, 2.0, 5), np.linspace(-1.5, 1.5, 5), np.zeros(5), np.ones(5)])
    item_bank = ItemBank(items)
    grid = np.linspace(irt.THETA_MIN_EXTENDED, irt.THETA_MAX_EXTENDED, 12001)
    p = 1.0 / (1.0 + np.exp(-items[:, 0] * (grid[:, None] - items[:, 1])))
    log_info = np.log(np.sum(items[:, 0] ** 2 * p * (1.0 - p), axis=1))
    estimator = WarmLikelihoodEstimator()

    for pattern in product([False, True], repeat=len(items)):
      responses = np.array(pattern)
      log_lik = np.sum(np.where(responses, np.log(p), np.log1p(-p)), axis=1)
      reference = grid[np.argmax(log_lik + 0.5 * log_info)]

      theta = estimator.estimate(make_context(item_bank, list(range(len(items))), list(pattern), theta=0.0)).theta

      assert theta == pytest.approx(reference, abs=2e-3)

  def test_exact_bias_is_small_and_below_first_order_mle_bias(self) -> None:
    """WLE removes the first-order bias of the MLE on a short 2PL test (Warm, 1989).

    The expected bias is computed exactly by enumerating all 2^8 response patterns weighted by
    their probabilities, so the check is deterministic and needs no conditioning on mixed
    patterns (the MLE diverges on the all-correct and all-incorrect ones). The MLE reference is
    its first-order bias -J / (2 I^2) (Lord, 1983); wherever that is non-negligible, WLE's exact
    bias must be less than half its size.
    """
    items = np.column_stack([np.linspace(0.8, 2.0, 8), np.linspace(-2.0, 2.0, 8), np.zeros(8), np.ones(8)])
    item_bank = ItemBank(items)
    patterns = [list(pattern) for pattern in product([False, True], repeat=len(items))]
    estimator = WarmLikelihoodEstimator()
    estimates = np.array([
      estimator.estimate(make_context(item_bank, list(range(len(items))), pattern, theta=0.0)).theta
      for pattern in patterns
    ])

    for theta in (-2.0, -1.0, 0.0, 1.0, 2.0):
      p = 1.0 / (1.0 + np.exp(-items[:, 0] * (theta - items[:, 1])))
      probabilities = np.array([np.prod(np.where(pattern, p, 1.0 - p)) for pattern in patterns])
      wle_bias = float(probabilities @ (estimates - theta))

      dp = items[:, 0] * p * (1.0 - p)
      d2p = items[:, 0] * dp * (1.0 - 2.0 * p)
      info = np.sum(dp**2 / (p * (1.0 - p)))
      mle_bias = -np.sum(dp * d2p / (p * (1.0 - p))) / (2.0 * info**2)

      assert abs(wle_bias) < 0.1
      if abs(mle_bias) > 0.05:
        assert abs(wle_bias) < 0.5 * abs(mle_bias)


class TestOwenEstimator:
  """Tests for Owen's sequential Bayesian estimator.

  The tests that compare with SciPy's integrals to 1e-9 give each update a grid of 401 nodes over 10 SDs either side,
  whose sums match the integrals to rounding.
  """

  def test_estimate_without_items_is_the_prior(self) -> None:
    """With no response the estimate and SE are the prior's mean and SD, whatever the context says, after no update.

    An estimator that returned the context's theta and se (-1.0 and 0.5 here), or the standard normal's 0 and 1, fails.
    """
    estimator = OwenEstimator(prior_mean=0.4, prior_sd=1.3)

    estimate = estimator.estimate(make_context(ItemBank.generate(5, rng=0), [], [], theta=-1.0, se=0.5))

    assert estimate == Estimate(theta=0.4, se=1.3, evaluations=0)

  def test_each_response_updates_the_normal_approximation_of_the_responses_before_it(self) -> None:
    """After each response, the estimate and SE are the moments of the previous approximation times its likelihood.

    The reference chains SciPy integrals of the normal density times one 4PL response's likelihood, from the
    N(0.3, 1.2^2) prior, in administration order, which is not the items' index order. An estimator that computed the
    full posterior of all the responses (EAP), carried the variance where the SD belongs, updated the prior afresh at
    each response, or took the items in index order fails.
    """
    items = np.array([[1.4, -0.5, 0.0, 1.0], [0.9, 0.8, 0.15, 0.95], [1.8, 0.2, 0.0, 1.0]])
    administered_items, responses = [2, 0, 1], [True, False, True]
    reference = _owen_moments(0.3, 1.2, items[administered_items], responses)
    estimator = OwenEstimator(prior_mean=0.3, prior_sd=1.2, n_nodes=401, half_width=10.0)

    estimates = [
      estimator.estimate(make_context(ItemBank(items), administered_items[:n], responses[:n])) for n in range(1, 4)
    ]

    assert [(estimate.theta, estimate.se) for estimate in estimates] == [
      pytest.approx(moments, abs=1e-9) for moments in reference[1:]
    ]

  @pytest.mark.parametrize(
    ("prior", "item", "correct", "grid"),
    [
      # The response moves the mean at most past the difficulty and one SD: 0.6 + 1 is nearer than 0.5 + 2 * 1^2.
      pytest.param((0.5, 1.0), [2.0, 0.6, 0.0, 1.0], True, (-4.5, 6.6), id="correct_past_the_difficulty"),
      # The response moves the mean at most a * sd^2 down: 1 - 0.6 * 2^2 is nearer than 0 - 2.
      pytest.param((1.0, 2.0), [0.6, 0.0, 0.0, 1.0], False, (-11.4, 11.0), id="incorrect_by_the_slope"),
    ],
  )
  def test_an_update_sums_over_a_grid_reaching_past_the_mean_on_the_response_side(
    self, prior: tuple[float, float], item: list[float], correct: bool, grid: tuple[float, float]
  ) -> None:
    """An update's first grid reaches half_width SDs past the mean, and on the response's side past its reach.

    The response moves the mean by at most a * sd^2, and the posterior lies within about one SD past the difficulty,
    so the default grid's 21 nodes span the hand-worked ``grid``; the reference writes out the sums on them, each node
    weighed by the normal density and the response's likelihood. These updates fit that grid, so it is
    the only one (21 evaluations). A grid that stayed 5 SDs either side of the mean, that reached past the mean on the
    other side, or that halved the end nodes' weights fails.
    """
    (mean, sd), (a, b, c, d) = prior, item
    nodes = np.linspace(*grid, 21)
    p = c + (d - c) * expit(a * (nodes - b))
    mass = np.exp(-0.5 * ((nodes - mean) / sd) ** 2) * (p if correct else 1.0 - p)
    mass /= mass.sum()
    reference_mean = float(mass @ nodes)
    reference_sd = math.sqrt(mass @ (nodes - reference_mean) ** 2)

    estimate = OwenEstimator(prior_mean=mean, prior_sd=sd).estimate(
      make_context(ItemBank(np.array([item])), [0], [correct])
    )

    assert (estimate.theta, estimate.se) == pytest.approx((reference_mean, reference_sd), rel=1e-12)
    assert estimate.evaluations == 21

  @pytest.mark.parametrize(
    ("mean", "item", "correct"),
    [
      pytest.param(-1.0, [6.0, 40.0, 0.0, 1.0], True, id="a6_b40_correct"),
      pytest.param(1.0, [6.0, -40.0, 0.0, 1.0], False, id="a6_b-40_incorrect"),
      pytest.param(-3.0, [8.0, 40.0, 0.0, 1.0], True, id="a8_b40_correct"),
      pytest.param(3.0, [8.0, -40.0, 0.0, 1.0], False, id="a8_b-40_incorrect"),
      pytest.param(0.0, [4.0, 10.0, 0.0, 1.0], True, id="a4_b10_correct"),
      pytest.param(0.0, [4.0, -10.0, 0.0, 1.0], False, id="a4_b-10_incorrect"),
      pytest.param(0.0, [4.0, 3.0, 0.0, 1.0], True, id="a4_b3_correct"),
      pytest.param(0.0, [4.0, -3.0, 0.0, 1.0], False, id="a4_b-3_incorrect"),
    ],
  )
  def test_an_answer_against_the_odds_on_a_steep_far_item_moves_the_whole_posterior(
    self, mean: float, item: list[float], correct: bool
  ) -> None:
    """A response to a steep item far from the mean gives the moments of SciPy's integrals, to 1e-3.

    Far below the difficulty a correct response's likelihood is proportional to exp(a * theta), so the update of
    N(mean, 1) is N(mean + a, 1): the posterior lies a SDs from the mean, past the 5 SDs of a grid around it, and
    an incorrect response mirrors it. A grid that stays around the approximation's mean puts the update at its edge
    (4.65 instead of 6 for a = 6 from N(0, 1)) with too small a spread, and fails.
    """
    reference = _normal_times_response_moments(mean, 1.0, np.array(item), correct)

    estimate = OwenEstimator(prior_mean=mean).estimate(make_context(ItemBank(np.array([item])), [0], [correct]))

    assert (estimate.theta, estimate.se) == pytest.approx(reference, abs=1e-3)

  def test_estimate_depends_on_the_order_of_the_responses(self) -> None:
    """The same two responses in the two orders give opposite estimates, where EAP gives 0 for both.

    A correct answer to an item at b = 1.5 and an incorrect one to an item at b = -1.5, both of a = 2.5, mirror each
    other about 0, as does the N(0, 1) prior: the full posterior is symmetric, so EAP's estimate is 0, and either
    order is the mirror image of the other, so the two estimates are opposite. The approximation after the first
    response is not the posterior, so they are not 0: the chain of SciPy integrals gives 0.1704. An estimator that
    sorted the items or computed the full posterior gives one estimate for both orders.
    """
    items = np.array([[2.5, 1.5, 0.0, 1.0], [2.5, -1.5, 0.0, 1.0]])
    item_bank = ItemBank(items)
    eap = EAPEstimator(log_prior=normal_log_prior())
    reference = _owen_moments(0.0, 1.0, items, [True, False])[-1][0]
    contexts = [make_context(item_bank, [0, 1], [True, False]), make_context(item_bank, [1, 0], [False, True])]

    forward, backward = (OwenEstimator().estimate(context).theta for context in contexts)
    eap_estimates = [eap.estimate(context).theta for context in contexts]

    assert reference == pytest.approx(0.1704, abs=1e-4)
    assert forward == pytest.approx(reference, abs=1e-3)
    assert backward == pytest.approx(-forward, abs=1e-12)
    assert eap_estimates == pytest.approx([0.0, 0.0], abs=1e-12)

  def test_estimate_reads_only_the_items_and_responses(self) -> None:
    """The context's theta and se, and the sessions estimated before, leave the estimate unchanged.

    The context's estimate is the previous one only when this estimator made it for this session. An estimator that
    updated it with the newest response, rather than replaying the responses from the prior, or that kept the moments
    of the last session it estimated, fails.
    """
    item_bank = ItemBank.generate(10, rng=3)
    session = make_context(item_bank, [4, 1, 7], [True, False, True])
    seeded = make_context(item_bank, [4, 1, 7], [True, False, True], theta=2.5, se=0.3)
    other = make_context(item_bank, [2, 9], [False, False])
    alone = OwenEstimator().estimate(session)
    estimator = OwenEstimator()

    interleaved = [estimator.estimate(context) for context in (session, other, session, seeded)]

    assert interleaved[0] == interleaved[2] == interleaved[3] == alone

  def test_estimate_is_kept_on_the_ability_scale_while_the_updates_carry_the_mean(self) -> None:
    """A mean past 6 is reported as 6, and the next response updates the mean itself, not the 6 reported.

    From the N(5.5, 1) prior, a correct answer to an item at b = 9 moves the mean to 7.32 (SciPy's integrals), and an
    incorrect answer to an item at b = 4.5 then moves it to 5.33; starting that update from 6 would give 4.63. An
    estimator that reported 7.32, or that carried the reported 6 to the next update, fails.
    """
    items = np.array([[2.0, 9.0, 0.0, 1.0], [3.0, 4.5, 0.0, 1.0]])
    reference = _owen_moments(5.5, 1.0, items, [True, False])
    estimator = OwenEstimator(prior_mean=5.5, n_nodes=401, half_width=10.0)

    first = estimator.estimate(make_context(ItemBank(items), [0], [True]))
    second = estimator.estimate(make_context(ItemBank(items), [0, 1], [True, False]))

    assert reference[1][0] == pytest.approx(7.32, abs=0.01)
    assert (first.theta, first.se) == (irt.THETA_MAX_EXTENDED, pytest.approx(reference[1][1], abs=1e-9))
    assert (second.theta, second.se) == pytest.approx(reference[2], abs=1e-9)

  def test_a_step_like_item_gives_the_spread_of_the_truncated_posterior(self) -> None:
    """A correct answer to an item of a = 1000 at b = 4.75 gives SciPy's moments, about 4.95 and 0.19, to 0.04.

    The posterior is nearly N(0, 1) cut below 4.75, whose mean, phi(4.75) / (1 - Phi(4.75)), is 4.945 and SD 0.189.
    On 21 nodes 0.5 apart on [-5, 5] its mass falls on the node at 5 alone, whose mean of 5 and SD of 0 an update that
    kept that grid reports; 0.04 is the accuracy that 21 nodes give a step.
    """
    item = np.array([1000.0, 4.75, 0.0, 1.0])
    reference = _normal_times_response_moments(0.0, 1.0, item, correct=True)

    estimate = OwenEstimator().estimate(make_context(ItemBank(item[np.newaxis]), [0], [True]))

    assert reference == pytest.approx((4.95, 0.19), abs=0.01)
    assert (estimate.theta, estimate.se) == pytest.approx(reference, abs=0.04)

  def test_evaluations_count_every_node_of_every_grid_of_every_update(self) -> None:
    """Two updates of two grids of 31 nodes each are 124 evaluations.

    A correct answer to an item of a = 6 at b = 40 moves N(0, 1) to N(6, 1): the first grid, from -5 to 5 + 6, is
    16 wide, more than 1.5 times the 10 SDs the update needs, so a second grid, 6 +- 5, gives the update. The same
    item again moves N(6, 1) to N(12, 1) the same way. A count of the last grid or the last update only, or of one
    grid per update, fails.
    """
    item_bank = ItemBank(np.array([[6.0, 40.0, 0.0, 1.0], [6.0, 40.0, 0.0, 1.0]]))

    estimate = OwenEstimator(n_nodes=31).estimate(make_context(item_bank, [0, 1], [True, True]))

    assert estimate.evaluations == 124

  def test_estimate_stays_close_to_eap_on_a_short_test(self) -> None:
    """On every pattern of a 5-item test, the estimate is within 0.1 standard errors of EAP's under the same prior.

    The reference is EAP's posterior mean on a grid 0.01 apart, for five 3PL items of guessing 0.2. The largest
    difference, 0.029, is 0.033 of EAP's standard error; it comes from the normal approximation, which is not the
    posterior once a second response is in. A grid too coarse to keep the approximation's spread (5 nodes over 5 SDs
    either side are 0.96 standard errors away), or an update that dropped the responses before it, fails the first
    assertion; an estimator that computed the full posterior fails the second.
    """
    item_bank = ItemBank(
      np.array([
        [1.0, -1.0, 0.2, 1.0],
        [1.4, -0.3, 0.2, 1.0],
        [0.8, 0.2, 0.2, 1.0],
        [1.8, 0.8, 0.2, 1.0],
        [1.2, 1.5, 0.2, 1.0],
      ])
    )
    eap = EAPEstimator(grid=QuadratureGrid.uniform(n_nodes=1201), log_prior=normal_log_prior())
    contexts = [make_context(item_bank, range(5), pattern) for pattern in product([False, True], repeat=5)]

    differences = [
      (abs(OwenEstimator().estimate(context).theta - reference.theta), reference.se)
      for context in contexts
      for reference in [eap.estimate(context)]
    ]

    assert all(difference < 0.1 * se for difference, se in differences)
    assert max(difference for difference, _ in differences) > 1e-3

  @pytest.mark.parametrize(
    ("settings", "error", "message"),
    [
      pytest.param({"prior_mean": math.nan}, ValueError, r"prior_mean must be in \[-6.0, 6.0\]", id="nan_mean"),
      pytest.param({"prior_mean": math.inf}, ValueError, "prior_mean must be in", id="infinite_mean"),
      pytest.param({"prior_mean": 1e17}, ValueError, "prior_mean must be in", id="huge_mean"),
      pytest.param({"prior_mean": -6.5}, ValueError, "prior_mean must be in", id="mean_off_the_scale"),
      pytest.param({"prior_sd": 0.0}, ValueError, "prior_sd must be finite and at least 1e-05", id="zero_sd"),
      pytest.param({"prior_sd": -1.0}, ValueError, "prior_sd must be finite and at least", id="negative_sd"),
      pytest.param({"prior_sd": 1e-20}, ValueError, "prior_sd must be finite and at least", id="tiny_sd"),
      pytest.param({"prior_sd": 9e-6}, ValueError, "prior_sd must be finite and at least", id="sd_below_the_floor"),
      pytest.param({"prior_sd": math.inf}, ValueError, "prior_sd must be finite and at least", id="infinite_sd"),
      pytest.param({"n_nodes": 4}, ValueError, "n_nodes must be at least 5", id="four_nodes"),
      pytest.param({"n_nodes": 21.0}, TypeError, "n_nodes is 21.0", id="float_nodes"),
      pytest.param({"half_width": 0.0}, ValueError, "half_width must be finite and at least 1", id="zero_width"),
      pytest.param({"half_width": 0.5}, ValueError, "half_width must be finite and at least 1", id="narrow_width"),
      pytest.param({"half_width": math.nan}, ValueError, "half_width must be finite and at least 1", id="nan_width"),
    ],
  )
  def test_constructor_rejects_settings_that_give_no_usable_grid(
    self, settings: dict[str, float], error: type[Exception], message: str
  ) -> None:
    """Settings that leave an update no usable prior or grid fail at construction, not at a session's first estimate.

    A NaN, infinite or off-scale prior mean (1e17 leaves a grid of no width at that magnitude), an SD so small that the
    grid has no width (1e-20) or below the 1e-5 the estimator reports as its least SE, or a grid narrower than one SD
    either side, would give NaN estimates or an error from irtlib mid-session.
    """
    with pytest.raises(error, match=message):
      OwenEstimator(**settings)  # ty: ignore[invalid-argument-type]


def _owen_moments(mean: float, sd: float, items: np.ndarray, responses: list[bool]) -> list[tuple[float, float]]:
  """The mean and SD of Owen's normal approximation before any response and after each, in order."""
  moments = [(mean, sd)]
  for item, correct in zip(items, responses, strict=True):
    moments.append(_normal_times_response_moments(*moments[-1], item, correct))
  return moments


def _normal_times_response_moments(mean: float, sd: float, item: np.ndarray, correct: bool) -> tuple[float, float]:
  """The mean and SD of the N(mean, sd^2) density times one 4PL response's likelihood, by SciPy's quad.

  The integrals run over 12 SDs either side of the mean, and a * sd^2 further on the response's side, the most the
  response can move the mean; they are split at the item's difficulty and at the mean moved that far.
  """
  a, b, c, d = item

  shift = a * sd * sd
  low = mean - 12.0 * sd - (0.0 if correct else shift)
  high = mean + 12.0 * sd + (shift if correct else 0.0)
  points = [x for x in (b, mean + shift if correct else mean - shift) if low < x < high]

  def density(theta: float) -> float:
    x = a * (theta - b)
    likelihood = c + (d - c) * expit(x) if correct else 1.0 - d + (d - c) * expit(-x)
    return math.exp(-0.5 * ((theta - mean) / sd) ** 2) * likelihood

  def integral(function: Callable[[float], float]) -> float:
    return quad(function, low, high, points=points, epsabs=1e-13, epsrel=1e-10, limit=200)[0]

  mass = integral(density)
  posterior_mean = integral(lambda theta: theta * density(theta)) / mass
  variance = integral(lambda theta: (theta - posterior_mean) ** 2 * density(theta)) / mass
  return posterior_mean, math.sqrt(variance)


def _information(theta: float, items: np.ndarray) -> float:
  """Test information of 4PL items, the sum of P'^2 / (P Q), written out independently of catsim."""
  a, b, c, d = items.T
  logistic = 1.0 / (1.0 + np.exp(-a * (theta - b)))
  p = c + (d - c) * logistic
  dp = a * (d - c) * logistic * (1.0 - logistic)
  return float(np.sum(dp**2 / (p * (1.0 - p))))


def _score(theta: float, responses: list[bool], items: np.ndarray) -> float:
  """Derivative of the 4PL log-likelihood, the sum of (u - P) P' / (P Q), written out independently of catsim."""
  a, b, c, d = items.T
  logistic = 1.0 / (1.0 + np.exp(-a * (theta - b)))
  p = c + (d - c) * logistic
  dp = a * (d - c) * logistic * (1.0 - logistic)
  return float(np.sum((np.asarray(responses, dtype=float) - p) * dp / (p * (1.0 - p))))


def _likelihood_maximum(responses: list[bool], items: np.ndarray) -> float:
  """Maximum of the 4PL likelihood inside (-6, 6): the root of the score around the best point of a grid 1e-3 apart.

  The bracket starts one grid step on each side of that point and doubles until the score is positive at its lower
  end and negative at its upper end.
  """
  grid = np.linspace(irt.THETA_MIN_EXTENDED, irt.THETA_MAX_EXTENDED, 12001)
  a, b, c, d = (items[:, [k]] for k in range(4))
  p = c + (d - c) / (1.0 + np.exp(-a * (grid - b)))
  peak = int(np.argmax(np.sum(np.where(np.array(responses)[:, None], np.log(p), np.log1p(-p)), axis=0)))
  if not 0 < peak < grid.size - 1:
    msg = f"the likelihood is largest at the end of the scale, {grid[peak]}, where the score has no root"
    raise ValueError(msg)
  width = 1
  while True:
    low, high = grid[max(peak - width, 0)], grid[min(peak + width, grid.size - 1)]
    if _score(low, responses, items) > 0 > _score(high, responses, items):
      return brentq(_score, low, high, args=(responses, items), xtol=1e-14)
    if width >= grid.size:
      msg = f"the score changes sign nowhere around the grid's best point, {grid[peak]}"
      raise ValueError(msg)
    width *= 2


def _warm_modified_score(theta: float, responses: list[bool], items: np.ndarray) -> float:
  """Warm's (1989) modified score, written out independently of the estimator under test."""
  a, b, c, d = items.T
  logistic = 1.0 / (1.0 + np.exp(-a * (theta - b)))
  p = c + (d - c) * logistic
  dp = a * (d - c) * logistic * (1.0 - logistic)
  d2p = a * dp * (1.0 - 2.0 * logistic)
  pq = p * (1.0 - p)
  info = np.sum(dp**2 / pq)
  j = np.sum(dp * d2p / pq)
  return _score(theta, responses, items) + float(j / (2.0 * info))

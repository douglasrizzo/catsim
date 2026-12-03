"""Tests for MLWISelector, MPWISelector and MEPVSelector."""

from collections.abc import Callable

import numpy as np
import pytest
from irtlib import ItemBank, irt
from irtlib.quadrature import QuadratureGrid, normal_log_prior, uniform_log_prior
from scipy.integrate import quad
from scipy.stats import norm

from catsim.estimation import MLEstimator
from catsim.selection import MaxInfoSelector, MEPVSelector, MLWISelector, MPWISelector
from tests.contexts import make_context


class TestMLWISelector:
  """Tests for MLWISelector."""

  # two administered 2PL items near 0, then an easy, a middle, a hard and a flat candidate
  HAND_BUILT = np.array([
    [1.0, 0.0, 0.0, 1.0],
    [1.0, 0.5, 0.0, 1.0],
    [1.6, -2.0, 0.0, 1.0],
    [1.3, 0.3, 0.0, 1.0],
    [1.6, 2.0, 0.0, 1.0],
    [0.5, 0.0, 0.0, 1.0],
  ])

  @pytest.mark.parametrize(
    ("responses", "expected"),
    [([True, True], 4), ([False, False], 2), ([True, False], 3)],
  )
  def test_select_matches_brute_force_weighted_information(self, responses: list[bool], expected: int) -> None:
    """The pick has the largest sum of likelihood times information over the 41 nodes, and it moves with the responses.

    The reference multiplies the response probabilities node by node. Ignoring the likelihood ties the easy and the
    hard item on their total information, and reading the responses reversed swaps them.
    """
    nodes = np.linspace(-6.0, 6.0, 41)
    likelihood = np.ones_like(nodes)
    for item, correct in zip(self.HAND_BUILT[:2], responses, strict=True):
      p = irt.icc(nodes, item)
      likelihood *= p if correct else 1.0 - p
    brute_force = [float(np.sum(likelihood * irt.information(nodes, item))) for item in self.HAND_BUILT[2:]]

    selected = MLWISelector().select(make_context(ItemBank(self.HAND_BUILT), [0, 1], responses))

    assert selected == 2 + int(np.argmax(brute_force)) == expected

  def test_select_falls_back_when_exposure_cap_blocks_all_candidates(self) -> None:
    """With every remaining item over r_max, the cap is ignored and the best remaining item is still chosen."""
    selector = MLWISelector(r_max=0.5)

    selected = selector.select(
      make_context(ItemBank(self.HAND_BUILT), [0, 1], [True, False], exposure_rates=np.ones(len(self.HAND_BUILT)))
    )

    # the pick of test_select_matches_brute_force_weighted_information for these responses
    assert selected == 3

  def test_select_with_no_data_prefers_the_most_discriminating_item(self) -> None:
    """With flat weights a 2PL item's integrated information is its discrimination a, whatever its difficulty."""
    item_bank = ItemBank(
      np.array(
        [[0.8, 2.0, 0.0, 1.0], [1.9, -2.5, 0.0, 1.0], [1.2, 0.0, 0.0, 1.0], [1.5, 1.0, 0.0, 1.0]],
        dtype=float,
      )
    )

    selected = MLWISelector().select(make_context(item_bank, [], [], theta=0.0))

    assert selected == 1

  def test_select_after_responses_to_extreme_items(self) -> None:
    """Items far from every node leave the likelihood flat inside the grid, so the most discriminating item is chosen.

    A wrong answer to an item at b = -6 and a right one to an item at b = 6, both with a = 200, have a log-likelihood
    of -2400 at every inner node. Computing log(1 - P) after P rounds to 1 would make it -inf at every node, and the
    selection would raise.
    """
    item_bank = ItemBank(
      np.array([
        [200.0, -6.0, 0.0, 1.0],
        [200.0, 6.0, 0.0, 1.0],
        [0.8, 2.0, 0.0, 1.0],
        [1.9, -2.5, 0.0, 1.0],
        [1.2, 0.0, 0.0, 1.0],
      ])
    )

    assert MLWISelector().select(make_context(item_bank, [0, 1], [False, True])) == 3

  @pytest.mark.parametrize("bounds", [(-np.inf, 6.0), (-6.0, np.inf), (np.nan, 6.0)])
  def test_init_rejects_non_finite_bounds(self, bounds: tuple[float, float]) -> None:
    """A non-finite bound would spread NaN nodes over the grid and fail only at the first selection."""
    with pytest.raises(ValueError, match=r"^bounds must be finite, got \("):
      MLWISelector(bounds=bounds)

  def test_init_rejects_non_increasing_bounds(self) -> None:
    """Reversed bounds would flip the sign of every score and select the least informative item."""
    with pytest.raises(ValueError, match="bounds must be increasing"):
      MLWISelector(bounds=(4.0, -4.0))
    with pytest.raises(ValueError, match="bounds must be increasing"):
      MLWISelector(bounds=(1.0, 1.0))

  def test_select_converges_to_max_info_on_long_test(self) -> None:
    """On a long test, MLWI should agree with MaxInfo near the MLE.

    As the likelihood sharpens, MLWI should concentrate on the MLE neighborhood,
    so disagreement here would signal broken weighting or integration.
    """
    item_bank = ItemBank.generate(30, rng=1)
    theta_true = 0.7
    rng = np.random.default_rng(5)
    administered_items = list(range(20))
    responses = [bool(rng.random() < irt.icc(theta_true, item_bank.items[idx])) for idx in administered_items]
    mle_theta = MLEstimator().estimate(make_context(item_bank, administered_items, responses, theta=theta_true)).theta

    mlwi = MLWISelector(n_nodes=81)
    max_info = MaxInfoSelector()

    mlwi_choice = mlwi.select(make_context(item_bank, administered_items, responses, theta=mle_theta))
    max_info_choice = max_info.select(make_context(item_bank, administered_items, theta=mle_theta))

    assert mlwi_choice == max_info_choice


def _probability(theta: float, item: np.ndarray) -> float:
  """Return the 4PL probability of a correct response."""
  a, b, c, d = item
  return c + (d - c) / (1 + np.exp(-a * (theta - b)))


def _information(theta: float, item: np.ndarray) -> float:
  """Return the 4PL item information, a^2 (P - c)^2 (d - P)^2 / ((d - c)^2 P (1 - P))."""
  a, _, c, d = item
  p = _probability(theta, item)
  return a**2 * (p - c) ** 2 * (d - p) ** 2 / ((d - c) ** 2 * p * (1 - p))


def _unnormalized_posterior(administered: np.ndarray, responses: list[bool]) -> Callable[[float], float]:
  """Return the standard normal prior times the likelihood of ``responses`` to ``administered``, item by item."""

  def density(theta: float) -> float:
    value = norm.pdf(theta)
    for item, correct in zip(administered, responses, strict=True):
      p = _probability(theta, item)
      value *= p if correct else 1 - p
    return value

  return density


def _integral(integrand: Callable[[float], float]) -> float:
  """Return the integral of ``integrand`` over [-6, 6], by scipy's quad.

  A relative tolerance of 1e-10 keeps 1,000 times the tests' margin of 1e-7 and stays clear of quad's roundoff
  detection, which a tolerance of 1e-12 trips on some platforms' maths libraries.
  """
  return quad(integrand, -6.0, 6.0, epsabs=0.0, epsrel=1e-10, limit=200)[0]


def _mpwi_reference(items: np.ndarray, administered: np.ndarray, responses: list[bool]) -> np.ndarray:
  """Return each item's information averaged under the posterior on [-6, 6], by scipy's quad.

  The posterior is the standard normal prior times the likelihood of ``responses`` to ``administered``, divided by its
  own integral.
  """
  posterior = _unnormalized_posterior(administered, responses)
  mass = _integral(posterior)
  return np.array([
    _integral(lambda theta, item=item: _information(theta, item) * posterior(theta)) / mass for item in items
  ])


def _mepv_reference(items: np.ndarray, administered: np.ndarray, responses: list[bool]) -> np.ndarray:
  """Return each item's posterior variance after its response, expected under the posterior, on [-6, 6] by quad.

  For each response to the item, the posterior times the response's probability integrates to the response's
  predicted probability times the posterior's mass; its squared deviations from its own mean integrate to that times
  the variance after the response. The two integrals, over the posterior's mass, sum to the expected variance.
  """
  posterior = _unnormalized_posterior(administered, responses)
  mass = _integral(posterior)
  expected = []
  for item in items:
    total = 0.0
    for correct in (True, False):

      def joint(theta: float, item: np.ndarray = item, correct: bool = correct) -> float:
        p = _probability(theta, item)
        return posterior(theta) * (p if correct else 1 - p)

      mean = _integral(lambda theta, joint=joint: theta * joint(theta)) / _integral(joint)
      total += _integral(lambda theta, joint=joint, mean=mean: (theta - mean) ** 2 * joint(theta)) / mass
    expected.append(total)
  return np.array(expected)


# 1PL to 4PL items, so that every branch of the response function is integrated
_MIXED_ITEMS = np.array([
  [1.2, -0.5, 0.0, 1.0],
  [0.8, 0.3, 0.2, 1.0],
  [1.6, 1.0, 0.1, 0.95],
  [1.0, 0.0, 0.0, 1.0],
  [2.0, -1.0, 0.0, 1.0],
  [0.7, 1.5, 0.25, 1.0],
  [1.4, 0.5, 0.15, 0.9],
])

# Responses to the first items of _MIXED_ITEMS, and an estimate far from where their posterior lies
_POSTERIOR_CONTEXTS = [
  pytest.param([], 0.0, id="no_responses"),
  pytest.param([True, True, False], 2.5, id="mixed"),
  pytest.param([False, False, False], 1.0, id="all_incorrect"),
]


class TestMPWISelector:
  """Tests for MPWISelector."""

  @pytest.mark.parametrize(("responses", "theta"), _POSTERIOR_CONTEXTS)
  def test_scores_match_adaptive_quadrature(self, responses: list[bool], theta: float) -> None:
    """Each candidate's score is its information averaged under the posterior, to 1e-7 of quad's.

    Before any response the weight is the standard normal prior. Weighting by the likelihood alone, as MLWI does,
    reading the responses in reverse order or each as its opposite, or using the context's estimate, which the contexts
    set far from where the posterior lies, misses every context that it changes.
    """
    administered = list(range(len(responses)))
    candidates = np.arange(len(responses), len(_MIXED_ITEMS))
    context = make_context(ItemBank(_MIXED_ITEMS), administered, responses, theta=theta)
    reference = _mpwi_reference(_MIXED_ITEMS[candidates], _MIXED_ITEMS[administered], responses)

    scores = MPWISelector()._score(context, candidates)  # noqa: SLF001 - select shows only the largest

    np.testing.assert_allclose(scores, reference, rtol=1e-7)

  def test_select_on_another_bank_uses_that_bank(self) -> None:
    """A selector that kept the information of the first bank it selected for would pick that bank's best item again.

    The two banks hold the same items in reverse order, so their best items differ.
    """
    items = np.array([[2.0, 0.0, 0.0, 1.0], [0.5, 0.5, 0.0, 1.0], [0.8, 1.5, 0.1, 1.0]])
    reference = _mpwi_reference(items, np.empty((0, 4)), [])
    best = int(np.argmax(reference))
    selector = MPWISelector()

    picks = [selector.select(make_context(ItemBank(bank))) for bank in (items, items[::-1])]

    assert picks == [best, len(items) - 1 - best]

  def test_select_skips_items_at_the_exposure_cap(self) -> None:
    """The best item is passed over while its exposure rate is at r_max, and chosen again once every item is.

    A selector that ignored the cap would pick the best item in the second case; one with no fallback would raise in
    the third.
    """
    items = np.array([[1.0, -2.0, 0.0, 1.0], [1.5, 0.0, 0.0, 1.0], [1.0, 1.5, 0.0, 1.0]])
    item_bank = ItemBank(items)
    selector = MPWISelector(r_max=0.5)
    best, second, _ = np.argsort(-_mpwi_reference(items, np.empty((0, 4)), [])).tolist()
    capped = np.zeros(3)
    capped[best] = 0.5

    picks = [selector.select(make_context(item_bank, exposure_rates=rates)) for rates in (None, capped)]
    picks.append(selector.select(make_context(item_bank, exposure_rates=np.full(3, 0.5))))

    assert picks == [best, second, best]

  def test_repr_names_the_grid_and_the_prior(self) -> None:
    """A repr that showed the defaults resolved, or dropped an argument, would not rebuild the selector."""
    grid, prior = QuadratureGrid.uniform(31, -4.0, 4.0), normal_log_prior(0.5, 2.0)

    assert repr(MPWISelector(grid=grid, log_prior=prior, r_max=0.3)) == (
      f"MPWISelector(grid={grid!r}, log_prior={prior!r}, r_max=0.3)"
    )


class TestMEPVSelector:
  """Tests for MEPVSelector."""

  @pytest.mark.parametrize(("responses", "theta"), _POSTERIOR_CONTEXTS)
  def test_scores_match_adaptive_quadrature(self, responses: list[bool], theta: float) -> None:
    """Each candidate's score is its posterior variance after its response, expected under the posterior, to 1e-7.

    Before any response the posterior is the standard normal prior. Reading the responses in reverse order or each as
    its opposite, or weighting the two responses by their probabilities at the context's estimate, as catR does, misses
    every context that it changes.
    """
    administered = list(range(len(responses)))
    candidates = np.arange(len(responses), len(_MIXED_ITEMS))
    context = make_context(ItemBank(_MIXED_ITEMS), administered, responses, theta=theta)
    reference = _mepv_reference(_MIXED_ITEMS[candidates], _MIXED_ITEMS[administered], responses)

    scores = MEPVSelector()._score(context, candidates)  # noqa: SLF001 - select shows only the smallest

    np.testing.assert_allclose(scores, reference, rtol=1e-7)

  # On two nodes at -1 and 1, equally weighted under a flat prior, an item of difficulty 0 and discrimination
  # ln(p / (1 - p)) answers correctly with probability 1 - p at -1 and p at 1; these items have p = 0.8, 0.6 and 0.7
  HAND_WORKED = np.array([
    [np.log(4.0), 0.0, 0.0, 1.0],
    [np.log(1.5), 0.0, 0.0, 1.0],
    [np.log(7.0 / 3.0), 0.0, 0.0, 1.0],
  ])

  @pytest.mark.parametrize(
    ("administered", "responses", "expected", "best"),
    [
      # the posterior is (1/2, 1/2); both responses leave a variance of 1 - (2p - 1)^2 = 4p(1 - p)
      pytest.param([], [], [0.64, 0.96, 0.84], 0, id="no_responses"),
      # after a correct response to item 0 the posterior is (0.2, 0.8). For item 1, a correct response is predicted
      # with 0.56 and leaves (1/7, 6/7), of variance 24/49, an incorrect one with 0.44 and leaves (3/11, 8/11), of
      # variance 96/121: 48/77. For item 2, 0.62 and (3/31, 28/31), of variance 336/961, and 0.38 and (7/19, 12/19),
      # of variance 336/361: 336/589
      pytest.param([0], [True], [48 / 77, 336 / 589], 2, id="one_correct"),
    ],
  )
  def test_selects_the_smallest_hand_worked_expected_variance(
    self, administered: list[int], responses: list[bool], expected: list[float], best: int
  ) -> None:
    """The scores are the hand-worked expected variances, whatever the estimate, and the pick is the smallest.

    A selector taking the largest would pick item 1; one weighting the responses by their probabilities at the
    context's estimate, as catR does, would score each estimate differently; one ignoring the responses would score
    the second context as the first.
    """
    selector = MEPVSelector(
      grid=QuadratureGrid(nodes=np.array([-1.0, 1.0]), weights=np.array([1.0, 1.0])), log_prior=uniform_log_prior(-2, 2)
    )
    candidates = np.setdiff1d(np.arange(3), administered)
    item_bank = ItemBank(self.HAND_WORKED)

    for theta in (-3.0, 0.0, 2.5):
      context = make_context(item_bank, administered, responses, theta=theta)
      scores = selector._score(context, candidates)  # noqa: SLF001 - select shows only the smallest

      np.testing.assert_allclose(scores, expected, rtol=1e-12)
      assert selector.select(context) == best

  def test_select_on_another_bank_uses_that_bank(self) -> None:
    """A selector that kept the response probabilities of the first bank it selected for would pick its item again.

    The two banks hold the same items in reverse order, so their best items differ.
    """
    items = np.array([[2.0, 0.0, 0.0, 1.0], [0.5, 0.5, 0.0, 1.0], [0.8, 1.5, 0.1, 1.0]])
    best = int(np.argmin(_mepv_reference(items, np.empty((0, 4)), [])))
    selector = MEPVSelector()

    picks = [selector.select(make_context(ItemBank(bank))) for bank in (items, items[::-1])]

    assert picks == [best, len(items) - 1 - best]

  def test_select_skips_items_at_the_exposure_cap(self) -> None:
    """The best item is passed over while its exposure rate is at r_max, and chosen again once every item is.

    A selector that ignored the cap would pick the best item in the second case; one with no fallback would raise in
    the third.
    """
    items = np.array([[1.0, -2.0, 0.0, 1.0], [1.5, 0.0, 0.0, 1.0], [1.0, 1.5, 0.0, 1.0]])
    item_bank = ItemBank(items)
    selector = MEPVSelector(r_max=0.5)
    best, second, _ = np.argsort(_mepv_reference(items, np.empty((0, 4)), [])).tolist()
    capped = np.zeros(3)
    capped[best] = 0.5

    picks = [selector.select(make_context(item_bank, exposure_rates=rates)) for rates in (None, capped)]
    picks.append(selector.select(make_context(item_bank, exposure_rates=np.full(3, 0.5))))

    assert picks == [best, second, best]

  def test_repr_names_the_grid_and_the_prior(self) -> None:
    """A repr that showed the defaults resolved, or dropped an argument, would not rebuild the selector."""
    grid, prior = QuadratureGrid.uniform(31, -4.0, 4.0), normal_log_prior(0.5, 2.0)

    assert repr(MEPVSelector(grid=grid, log_prior=prior, r_max=0.3)) == (
      f"MEPVSelector(grid={grid!r}, log_prior={prior!r}, r_max=0.3)"
    )

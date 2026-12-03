"""Tests for MLWISelector and MPWISelector."""

from collections.abc import Callable

import numpy as np
import pytest
from irtlib import ItemBank, irt
from irtlib.quadrature import QuadratureGrid, normal_log_prior
from scipy.integrate import quad
from scipy.stats import norm

from catsim.estimation import MLEstimator
from catsim.selection import MaxInfoSelector, MLWISelector, MPWISelector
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


def _mpwi_reference(items: np.ndarray, administered: np.ndarray, responses: list[bool]) -> np.ndarray:
  """Return each item's information averaged under the posterior on [-6, 6], by scipy's quad.

  The posterior is the standard normal prior times the likelihood of ``responses`` to ``administered``, multiplied
  out item by item, and divided by its own integral.
  """

  def unnormalized_posterior(theta: float) -> float:
    density = norm.pdf(theta)
    for item, correct in zip(administered, responses, strict=True):
      p = _probability(theta, item)
      density *= p if correct else 1 - p
    return density

  def integral(integrand: Callable[[float], float]) -> float:
    return quad(integrand, -6.0, 6.0, epsabs=0.0, epsrel=1e-12, limit=200)[0]

  mass = integral(unnormalized_posterior)
  return np.array([
    integral(lambda theta, item=item: _information(theta, item) * unnormalized_posterior(theta)) / mass
    for item in items
  ])


class TestMPWISelector:
  """Tests for MPWISelector."""

  # 1PL to 4PL items, so that every branch of the information is integrated
  ITEMS = np.array([
    [1.2, -0.5, 0.0, 1.0],
    [0.8, 0.3, 0.2, 1.0],
    [1.6, 1.0, 0.1, 0.95],
    [1.0, 0.0, 0.0, 1.0],
    [2.0, -1.0, 0.0, 1.0],
    [0.7, 1.5, 0.25, 1.0],
    [1.4, 0.5, 0.15, 0.9],
  ])

  @pytest.mark.parametrize(
    ("responses", "theta"),
    [
      pytest.param([], 0.0, id="no_responses"),
      pytest.param([True, False, True], 2.5, id="mixed"),
      pytest.param([False, False, False], 1.0, id="all_incorrect"),
    ],
  )
  def test_scores_match_adaptive_quadrature(self, responses: list[bool], theta: float) -> None:
    """Each candidate's score is its information averaged under the posterior, to 1e-7 of quad's.

    Before any response the weight is the standard normal prior. Weighting by the likelihood alone, as MLWI does,
    reading the responses reversed, or using the context's estimate, which the contexts set far from where the
    posterior lies, misses every context that it changes.
    """
    administered = list(range(len(responses)))
    candidates = np.arange(len(responses), len(self.ITEMS))
    context = make_context(ItemBank(self.ITEMS), administered, responses, theta=theta)
    reference = _mpwi_reference(self.ITEMS[candidates], self.ITEMS[administered], responses)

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

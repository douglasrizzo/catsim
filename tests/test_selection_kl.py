"""Tests for KLSelector and KLPSelector."""

from collections.abc import Callable

import numpy as np
import pytest
from irtlib import ItemBank
from irtlib.quadrature import LogPrior, QuadratureGrid, normal_log_prior
from scipy.integrate import quad
from scipy.stats import norm

from catsim.selection import KLPSelector, KLSelector
from tests.contexts import make_context


def _response_probabilities(theta: float, item: np.ndarray) -> tuple[float, float]:
  """Return an item's P and Q at theta, each written as a sum of positive terms, so they stay accurate at any logit."""
  a, b, c, d = item
  return c + (d - c) / (1 + np.exp(-a * (theta - b))), (1 - d) + (d - c) / (1 + np.exp(a * (theta - b)))


def _divergence(theta: float, theta_hat: float, item: np.ndarray) -> float:
  """Return the KL divergence of an item's response at theta from its response at theta_hat."""
  p_hat, q_hat = _response_probabilities(theta_hat, item)
  p, q = _response_probabilities(theta, item)
  return p_hat * np.log(p_hat / p) + q_hat * np.log(q_hat / q)


def _kl_reference(items: np.ndarray, theta_hat: float, half_width: float) -> list[float]:
  """Return each item's Bernoulli divergence from theta_hat integrated over theta_hat +- half_width by scipy's quad.

  quad splits the window at the difficulty, where a steep item's divergence turns.
  """
  lower, upper = theta_hat - half_width, theta_hat + half_width
  return [
    quad(
      _divergence,
      lower,
      upper,
      args=(theta_hat, item),
      epsabs=0.0,
      epsrel=1e-12,
      limit=200,
      points=[item[1]] if lower < item[1] < upper else None,
    )[0]
    for item in items
  ]


class TestKLSelector:
  """Tests for KLSelector."""

  @pytest.mark.parametrize(
    ("kwargs", "match"),
    [
      pytest.param({"window": 0.0}, "window must be positive", id="zero_window"),
      pytest.param({"window": -1.0}, "window must be positive", id="negative_window"),
    ],
  )
  def test_init_rejects_invalid_arguments(self, kwargs: dict[str, float], match: str) -> None:
    """A window of zero width would make every item's KL integral 0 and the pick a random tie."""
    with pytest.raises(ValueError, match=match):
      KLSelector(**kwargs)

  @pytest.mark.parametrize(
    "items",
    [
      *(
        pytest.param(ItemBank.generate(30, model=model, rng=7).items, id=model)
        for model in ("1PL", "2PL", "3PL", "4PL")
      ),
      pytest.param(
        np.array([[1.0, 0.0, 0.0, 1.0], [1.5, 0.3, 0.2, 1.0], [1.2, -0.5, 0.0, 0.9], [1.8, 0.4, 0.15, 0.85]]),
        id="every_branch",
      ),
    ],
  )
  @pytest.mark.parametrize(("theta_hat", "half_width"), [(-1.2, 3.0), (0.4, 3.0 / np.sqrt(5)), (2.0, 0.5), (0.0, 6.0)])
  def test_kl_integrals_match_adaptive_quadrature(self, items: np.ndarray, theta_hat: float, half_width: float) -> None:
    """Each item's integral matches scipy's adaptive quadrature of the Bernoulli divergence to 1e-9.

    Nodes not scaled to the window, a missing half-width factor or the two abilities swapped in the divergence miss
    every item; a fixed 24-node rule misses the generated items over theta_hat +- 6.
    """
    reference = _kl_reference(items, theta_hat, half_width)

    integrals = KLSelector._kl_global(theta_hat, items, half_width)  # noqa: SLF001 - select shows only the largest
    np.testing.assert_allclose(integrals, reference, rtol=1e-9)

  @pytest.mark.parametrize(
    "items",
    [
      pytest.param(np.array([[4.0, 0.3, 0.0, 1.0], [6.0, -0.6, 0.0, 1.0], [10.0, 0.8, 0.0, 1.0]]), id="2pl"),
      pytest.param(np.array([[4.0, -0.2, 0.25, 0.9], [6.0, 0.4, 0.3, 0.85], [10.0, -0.5, 0.2, 0.95]]), id="4pl"),
    ],
  )
  @pytest.mark.parametrize(("theta_hat", "half_width"), [(0.0, 1.5), (0.3, 3.0), (-0.2, 6.0)])
  def test_kl_integrals_of_steep_items_match_adaptive_quadrature(
    self, items: np.ndarray, theta_hat: float, half_width: float
  ) -> None:
    """Items with a = 4 to 10 get integrals within 1e-10 of adaptive quadrature, over narrow and wide windows.

    A rule whose node count ignores the discrimination misses them: 24 nodes are off by up to 2e-3, enough to change
    which of two steep items is selected.
    """
    reference = _kl_reference(items, theta_hat, half_width)

    integrals = KLSelector._kl_global(theta_hat, items, half_width)  # noqa: SLF001 - select shows only the largest
    np.testing.assert_allclose(integrals, reference, rtol=1e-10)

  def test_select_ranks_steep_items_by_their_integrals(self) -> None:
    """Of two steep items whose KL integrals over 0 +- 3 differ by 4e-6 of their size, the larger one is selected.

    A fixed 24-node rule errs by more than that margin on them and selects the other item.
    """
    # the second discrimination is tuned so that the two integrals differ by a relative 4e-6
    items = np.array([[6.0, -0.6, 0.0, 1.0], [5.011988691929875, 0.3, 0.0, 1.0]])
    reference = _kl_reference(items, 0.0, 3.0)

    assert reference[0] > reference[1]
    assert KLSelector().select(make_context(ItemBank(items))) == 0

  @pytest.mark.parametrize("n_administered", [0, 1, 4, 9])
  def test_select_maximizes_kl_over_a_window_shrinking_with_the_test(self, n_administered: int) -> None:
    """The pick has the largest KL integral over theta_hat +- c / sqrt(max(1, n)) among the remaining items.

    The reference integrates the Bernoulli divergence, written out in the test, with the trapezoid rule.
    It fails if the window ignores the number of administered items, shrinks it by n instead of sqrt(n),
    or integrates over the wrong interval.
    """
    rng = np.random.default_rng(n_administered)
    for _ in range(10):
      item_bank = ItemBank.generate(25, model="3PL", rng=int(rng.integers(1_000_000)))
      administered = [int(idx) for idx in rng.choice(25, n_administered, replace=False)]
      theta_hat = float(rng.uniform(-1.5, 1.5))
      half_width = 2.0 / np.sqrt(max(1, n_administered))
      grid = np.linspace(theta_hat - half_width, theta_hat + half_width, 4001)
      a, b, c, d = (item_bank.items[:, [k]] for k in range(4))
      p = c + (d - c) / (1.0 + np.exp(-a * (grid - b)))
      p_hat = c + (d - c) / (1.0 + np.exp(-a * (theta_hat - b)))
      divergence = p_hat * np.log(p_hat / p) + (1.0 - p_hat) * np.log((1.0 - p_hat) / (1.0 - p))
      reference = np.trapezoid(divergence, grid, axis=1)
      reference[administered] = -np.inf

      picked = KLSelector(window=2.0).select(
        make_context(item_bank, administered, theta=theta_hat, rng=np.random.default_rng(0))
      )

      assert reference[picked] == pytest.approx(reference.max(), rel=1e-6)

  @pytest.mark.parametrize(("administered", "expected"), [([2], 1), ([2, 3, 4, 5], 0)])
  def test_window_shrinks_with_the_square_root_of_the_test_length(self, administered: list[int], expected: int) -> None:
    """With window c = 2 the window is theta_hat +- 2 after one item and +- 1 after four.

    At theta_hat = 0, item 0 (a = 1, b = 0) and item 1 (a = 4, b = 1.5) trade places as the window narrows:
    their KL integrals are 0.610 and 0.869 over +- 2, 0.225 and 0.146 over +- 1.41, and 0.081 and 0.028
    over +- 1. A window of c / sqrt(n + 1) would already prefer item 0 after one item.
    """
    filler = [1.0, 3.0, 0.0, 1.0]
    item_bank = ItemBank(np.array([[1.0, 0.0, 0.0, 1.0], [4.0, 1.5, 0.0, 1.0], filler, filler, filler, filler]))

    assert (
      KLSelector(window=2.0).select(make_context(item_bank, administered, theta=0.0, rng=np.random.default_rng(0)))
      == expected
    )

  def test_select_skips_items_at_the_exposure_cap(self) -> None:
    """The item with the most KL information is passed over while its exposure rate is at r_max."""
    item_bank = ItemBank(np.array([[1.0, -2.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 1.5, 0.0, 1.0]]))
    selector = KLSelector(window=0.5, r_max=0.5)

    uncapped = selector.select(make_context(item_bank, [], theta=0.0, rng=np.random.default_rng(0)))
    capped = selector.select(
      make_context(item_bank, [], theta=0.0, rng=np.random.default_rng(0), exposure_rates=np.array([0.0, 0.5, 0.0]))
    )

    assert (uncapped, capped) == (1, 2)


def _klp_reference(
  items: np.ndarray, administered: np.ndarray, responses: list[bool], theta_hat: float, prior_sd: float = 1.0
) -> np.ndarray:
  """Return each item's divergence from theta_hat averaged under the posterior on [-6, 6], by scipy's quad.

  The posterior is a normal prior of mean 0 and sd ``prior_sd`` times the likelihood of ``responses`` to
  ``administered``, multiplied out item by item, and divided by its own integral.
  """

  def unnormalized_posterior(theta: float) -> float:
    density = norm.pdf(theta, scale=prior_sd)
    for item, correct in zip(administered, responses, strict=True):
      density *= _response_probabilities(theta, item)[0 if correct else 1]
    return density

  def integral(integrand: Callable[[float], float]) -> float:
    # 1e-10 keeps 1,000 times the 1e-7 margin and stays clear of quad's roundoff detection on every platform
    return quad(integrand, -6.0, 6.0, epsabs=0.0, epsrel=1e-10, limit=200)[0]

  mass = integral(unnormalized_posterior)
  return np.array([
    integral(lambda theta, item=item: _divergence(theta, theta_hat, item) * unnormalized_posterior(theta)) / mass
    for item in items
  ])


class TestKLPSelector:
  """Tests for KLPSelector."""

  # 1PL to 4PL items, so that every response function branch is integrated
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
    ("responses", "theta_hat"),
    [
      pytest.param([], 0.0, id="no_responses"),
      pytest.param([True, True, False], 0.3, id="mixed"),
      pytest.param([False, False, False], -1.2, id="all_incorrect"),
    ],
  )
  def test_scores_match_adaptive_quadrature(self, responses: list[bool], theta_hat: float) -> None:
    """Each candidate's score is its divergence from the estimate averaged under the posterior, to 1e-7 of quad's.

    Weighting by the likelihood without the prior, reading the responses in reverse order or each as its opposite,
    taking the divergence the other way round or taking the posterior mean, not the context's estimate, as the
    reference point misses every context that it changes.
    """
    administered = list(range(len(responses)))
    candidates = np.arange(len(responses), len(self.ITEMS))
    context = make_context(ItemBank(self.ITEMS), administered, responses, theta=theta_hat)
    reference = _klp_reference(self.ITEMS[candidates], self.ITEMS[administered], responses, theta_hat)

    scores = KLPSelector()._score(context, candidates)  # noqa: SLF001 - select shows only the largest

    np.testing.assert_allclose(scores, reference, rtol=1e-7)

  @pytest.mark.parametrize(
    ("log_prior", "prior_sd", "first"),
    [
      pytest.param(normal_log_prior(0.0, 2.0), 2.0, 1, id="wide_prior"),
      pytest.param(None, 1.0, 0, id="default_prior"),
    ],
  )
  def test_select_is_global_before_any_response_and_local_after_many(
    self, log_prior: LogPrior | None, prior_sd: float, first: int
  ) -> None:
    """Before any response the pick has the larger divergence averaged under the prior; after many responses that
    narrow the posterior, it is the most informative item at the estimate.

    The two items are Chang and Ying's (1996) Figure 3 items, at an estimate of 0, where Item 1 has the larger Fisher
    information and Item 2 the larger KL area over a wide interval. Under a prior of sd 2 the first pick is Item 2;
    under the default standard normal prior the average already favours Item 1. A selector that scored information
    at the estimate would pick Item 1 under the wide prior; one that ignored the responses would keep picking Item 2.
    """
    figure_3 = np.array([[2.0, -0.1, 0.1, 1.0], [1.5, 0.0, 0.0, 1.0]])
    # twenty items at the estimate, answered alternately, leave the posterior's sd near 0.45 under the wide prior
    item_bank = ItemBank(np.vstack([figure_3, np.tile([1.0, 0.0, 0.0, 1.0], (20, 1))]))
    administered = list(range(2, 22))
    responses = [position % 2 == 0 for position in range(20)]
    selector = KLPSelector(log_prior=log_prior)
    reference = _klp_reference(figure_3, np.empty((0, 4)), [], 0.0, prior_sd=prior_sd)

    early = selector.select(make_context(item_bank, theta=0.0, excluded_items=administered))
    late = selector.select(make_context(item_bank, administered, responses, theta=0.0))

    assert int(np.argmax(reference)) == first
    assert (early, late) == (first, 0)

  def test_select_skips_items_at_the_exposure_cap(self) -> None:
    """The best item is passed over while its exposure rate is at r_max, and chosen again once every item is.

    A selector that ignored the cap would pick the best item in the second case; one with no fallback would raise in
    the third.
    """
    items = np.array([[1.0, -2.0, 0.0, 1.0], [1.5, 0.0, 0.0, 1.0], [1.0, 1.5, 0.0, 1.0]])
    item_bank = ItemBank(items)
    selector = KLPSelector(r_max=0.5)
    best, second, _ = np.argsort(-_klp_reference(items, np.empty((0, 4)), [], 0.0)).tolist()
    capped = np.zeros(3)
    capped[best] = 0.5

    picks = [selector.select(make_context(item_bank, theta=0.0, exposure_rates=rates)) for rates in (None, capped)]
    picks.append(selector.select(make_context(item_bank, theta=0.0, exposure_rates=np.full(3, 0.5))))

    assert picks == [best, second, best]

  def test_repr_names_the_grid_and_the_prior(self) -> None:
    """A repr that showed the defaults resolved, or dropped an argument, would not rebuild the selector."""
    grid, prior = QuadratureGrid.uniform(31, -4.0, 4.0), normal_log_prior(0.5, 2.0)

    assert repr(KLPSelector(grid=grid, log_prior=prior, r_max=0.3)) == (
      f"KLPSelector(grid={grid!r}, log_prior={prior!r}, r_max=0.3)"
    )

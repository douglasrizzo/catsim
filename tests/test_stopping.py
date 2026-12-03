"""Tests for catsim.stopping module."""

from __future__ import annotations

import math

import numpy as np
import pytest
from irtlib import ItemBank, irt
from irtlib.quadrature import QuadratureGrid, uniform_log_prior

from catsim import CatEngine, StepContext, simulate, stopping
from catsim.estimation import EAPEstimator
from catsim.initialization import FixedPointInitializer
from catsim.selection import LinearSelector
from catsim.stopping import (
  BaseStopper,
  Classification,
  ConfidenceIntervalStopper,
  GLRStopper,
  MaxLengthStopper,
  MinInfoInBankStopper,
  PSERStopper,
  SPRTStopper,
  StandardErrorStopper,
  StochasticCurtailmentStopper,
  StopRule,
)
from tests.banks import two_pl_bank
from tests.contexts import make_context


def identical_1pl_bank(n_items: int, difficulty: float) -> ItemBank:
  """Return `n_items` copies of a 1PL item; at theta = `difficulty`, n of them give a standard error of 2/sqrt(n)."""
  return ItemBank(np.tile([1.0, difficulty, 0.0, 1.0], (n_items, 1)))


def identical_1pl_se(n_items: int) -> float:
  """Return the standard error of `n_items` identical 1PL items at theta = b, 2/sqrt(n), infinite for none."""
  return 2.0 / math.sqrt(n_items) if n_items else math.inf


class TestMaxLengthStopper:
  """Tests for MaxLengthStopper."""

  @pytest.mark.parametrize("value", [0, -5])
  def test_rejects_max_items_below_one(self, value: int) -> None:
    """A maximum below one item, which would end every test before it starts, is accepted instead of raising."""
    with pytest.raises(ValueError, match="max_items must be at least 1"):
      MaxLengthStopper(value)


class TestStandardErrorStopper:
  """Tests for StandardErrorStopper."""

  @pytest.mark.parametrize("value", [0.0, -0.3, float("nan")])
  def test_rejects_a_target_that_is_not_positive(self, value: float) -> None:
    """A target of zero or less, or NaN, which no standard error ever reaches, is accepted instead of raising."""
    with pytest.raises(ValueError, match="max_se must be positive"):
      StandardErrorStopper(value)

  def test_first_stops_when_the_standard_error_reaches_the_target(self) -> None:
    """A stopper that compares strictly (first stopping at 17) fails.

    At theta = b, n identical 1PL items give a standard error of 2/sqrt(n), which is 0.5 exactly at n = 16.
    """
    theta = 0.3
    item_bank = identical_1pl_bank(20, difficulty=theta)
    stopper = StandardErrorStopper(0.5)

    stops = [
      stopper.stop(make_context(item_bank, list(range(n)), theta=theta, se=identical_1pl_se(n))) for n in range(21)
    ]

    assert stops == [n >= 16 for n in range(21)]

  def test_judges_the_standard_error_the_context_reports(self) -> None:
    """The stopper judges the context's se, the estimator's own, not the Fisher SE of the administered items.

    Sixteen identical 1PL items at theta = b have a Fisher SE of exactly 0.5, the target. A stopper that computed it
    from the items stops at both reported errors, 0.6 and 0.4.
    """
    item_bank = identical_1pl_bank(16, difficulty=0.0)
    stopper = StandardErrorStopper(0.5)

    stops = [stopper.stop(make_context(item_bank, range(16), theta=0.0, se=se)) for se in (0.6, 0.4)]

    assert stops == [False, True]


class TestConfidenceIntervalStopper:
  """Tests for ConfidenceIntervalStopper."""

  @pytest.mark.parametrize("confidence", [1.5, 0.0, 1.0])
  def test_rejects_a_confidence_outside_zero_and_one(self, confidence: float) -> None:
    """A confidence level of 0, 1 or more, which gives no usable interval, is accepted instead of raising."""
    with pytest.raises(ValueError, match="between 0 and 1"):
      ConfidenceIntervalStopper([-2.0, 0.0, 2.0], confidence=confidence)

  @pytest.mark.parametrize("bounds", [[2.0, 0.0, -2.0], [-1.0, 0.0, 0.0, 1.0]], ids=["unsorted", "repeated"])
  def test_rejects_bounds_that_are_not_strictly_increasing(self, bounds: list[float]) -> None:
    """Unsorted or repeated bounds, which do not describe consecutive bands, are accepted instead of raising."""
    with pytest.raises(ValueError, match="strictly increasing"):
      ConfidenceIntervalStopper(bounds)

  def test_rejects_empty_bounds(self) -> None:
    """An empty list of bounds, which leaves a single band and so stops every test at once, is accepted."""
    with pytest.raises(ValueError, match="at least one"):
      ConfidenceIntervalStopper([])

  @pytest.mark.parametrize("theta", [-4.0, -2.0, 0.0, 2.0, 4.0])
  def test_first_stops_when_the_interval_fits_in_a_band(self, theta: float) -> None:
    """A stopper that misreads a band, outer or inner, or stops while a bound still splits the interval, fails.

    At theta = b, n identical 1PL items give a standard error of 2/sqrt(n), so the 95% interval is
    theta +/- 1.96 * 2/sqrt(n). The bounds [-3, -1, 1, 3] make five bands, and each estimate lies in a
    different one, 1 from its nearest bound, so the interval first fits in its band when
    3.92/sqrt(n) <= 1, at n = 16 (at n = 15 the half-width is 1.012).
    """
    item_bank = identical_1pl_bank(20, difficulty=theta)
    stopper = ConfidenceIntervalStopper([-3.0, -1.0, 1.0, 3.0])

    stops = [
      stopper.stop(make_context(item_bank, list(range(n)), theta=theta, se=identical_1pl_se(n))) for n in range(21)
    ]

    assert stops == [n >= 16 for n in range(21)]

  @pytest.mark.parametrize("theta", [-3.0, -1.0, 1.0, 3.0])
  def test_never_stops_while_the_estimate_sits_on_a_bound(self, theta: float) -> None:
    """A stopper that skips a bound, merging the two bands around it, classifies an estimate that sits on it.

    The interval around an estimate always contains the estimate, so with the estimate on a bound it never
    fits in one band, however many items are administered.
    """
    item_bank = identical_1pl_bank(20, difficulty=theta)
    stopper = ConfidenceIntervalStopper([-3.0, -1.0, 1.0, 3.0])

    stops = [
      stopper.stop(make_context(item_bank, list(range(n)), theta=theta, se=identical_1pl_se(n))) for n in range(21)
    ]

    assert not any(stops)

  def test_builds_the_interval_from_the_standard_error_the_context_reports(self) -> None:
    """The interval is theta +/- 1.96 se with the context's se, not the Fisher SE of the administered items.

    Sixteen identical 1PL items at theta = b = 0 have a Fisher SE of 0.5, a half-width of 0.98 that fits between the
    bounds -1 and 1. The reported errors 0.6 and 0.4 give half-widths of 1.18, which does not fit, and 0.78, which
    does; a stopper that computed the interval from the items stops at both.
    """
    item_bank = identical_1pl_bank(16, difficulty=0.0)
    stopper = ConfidenceIntervalStopper([-1.0, 1.0])

    stops = [stopper.stop(make_context(item_bank, range(16), theta=0.0, se=se)) for se in (0.6, 0.4)]

    assert stops == [False, True]

  def test_does_not_stop_on_an_infinite_error_at_a_confidence_near_zero(self) -> None:
    """There z is 0 and 0 * inf is NaN; no bound lies inside a NaN interval, so sessions ended before any item."""
    stopper = ConfidenceIntervalStopper([0.0], confidence=1e-17)
    unanswered = StepContext(item_bank=identical_1pl_bank(3, difficulty=0.0), rng=np.random.default_rng(0))

    assert stopper.stop(unanswered) is False


class TestMinInfoInBankStopper:
  """Tests for MinInfoInBankStopper."""

  # 2PL items at difficulty 0.3, the estimate of the tests below, where item i gives a_i^2 / 4: 1, 0.25 and 0.0625,
  # each exact in floating point.
  BANK = two_pl_bank([2.0, 1.0, 0.5], [0.3, 0.3, 0.3])
  THETA = 0.3

  @pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf")])
  def test_rejects_a_threshold_that_is_not_positive_and_finite(self, value: float) -> None:
    """A threshold that no information is ever below, or an infinite one, is accepted instead of raising.

    No information is below zero, a negative number or NaN, so the test would never stop; every information is below
    infinity, so every test would stop before its first item.
    """
    with pytest.raises(ValueError, match="min_info must be positive and finite"):
      MinInfoInBankStopper(value)

  @pytest.mark.parametrize(
    ("administered", "min_info", "expected"),
    [
      pytest.param([], 0.3, False, id="most_informative_item_remains"),
      pytest.param([0], 0.3, True, id="most_informative_item_administered"),
      pytest.param([0], 0.25, False, id="an_item_gives_exactly_min_info"),
      pytest.param([0, 1], 0.25, True, id="two_items_administered"),
    ],
  )
  def test_stops_once_no_remaining_item_gives_at_least_min_info(
    self, administered: list[int], min_info: float, expected: bool
  ) -> None:
    """A stopper that judges the whole bank, stops at an item giving exactly the threshold, or skips an item fails.

    The remaining items give 1, 0.25 and 0.0625 at the estimate. With a threshold of 0.3, the test goes on while the
    item giving 1 remains and stops once it is administered. An item giving exactly the threshold keeps the test going:
    Dodd et al. (1989, p. 136) stop when no item has "at least" the threshold.
    """
    stopper = MinInfoInBankStopper(min_info)

    assert stopper.stop(make_context(self.BANK, administered, theta=self.THETA)) is expected

  def test_excluded_items_do_not_keep_the_test_going(self) -> None:
    """A stopper that counts an excluded item, which the session can no longer be given, as remaining never stops.

    The item giving 1 is excluded and the one giving 0.25 administered, so only 0.0625 remains, below 0.3.
    """
    context = make_context(self.BANK, [1], theta=self.THETA, excluded_items=[0])

    assert MinInfoInBankStopper(0.3).stop(context) is True

  @pytest.mark.parametrize(
    ("administered", "excluded"),
    [pytest.param([2, 0, 1], [], id="all_administered"), pytest.param([2], [0, 1], id="the_rest_excluded")],
  )
  def test_does_not_stop_when_no_item_remains(self, administered: list[int], excluded: list[int]) -> None:
    """A stopper that holds when no item is left ends the session as STOPPER, where the engine reports NO_ITEMS.

    ADR-0010 leaves an exhausted bank to the engine. The maximum over no items also raises in NumPy. The threshold is
    above every item's information, so a stopper that held on the empty set as on "no item gives min_info" would
    return True here.
    """
    context = make_context(self.BANK, administered, theta=self.THETA, excluded_items=excluded)

    assert MinInfoInBankStopper(10.0).stop(context) is False

  def test_judges_the_information_at_the_current_estimate(self) -> None:
    """A stopper that judged the items at another ability, such as their difficulty or 0, gives one answer for both.

    One remaining item, with a = 1 and b = 0, gives 1/4 at theta = 0 and e^2 / (1 + e^2)^2 = 0.105 at theta = 2, on
    either side of 0.2.
    """
    bank = two_pl_bank([1.0], [0.0])
    stopper = MinInfoInBankStopper(0.2)

    assert [stopper.stop(make_context(bank, theta=theta)) for theta in (0.0, 2.0)] == [False, True]


class TestSPRTStopper:
  """Tests for SPRTStopper.

  On items of discrimination a at the cut score, a correct response adds log[sigma(a delta) / sigma(-a delta)] = a delta
  to the log-likelihood ratio and an incorrect one subtracts it, so the ratio is a delta times the number of correct
  responses minus the number of incorrect ones.
  """

  @pytest.mark.parametrize("cut_score", [math.nan, math.inf, -math.inf])
  def test_rejects_a_cut_score_that_is_not_finite(self, cut_score: float) -> None:
    """An infinite or NaN cut score, whose log-likelihood ratio is NaN and so never stops a test, is accepted."""
    with pytest.raises(ValueError, match="cut_score must be finite"):
      SPRTStopper(cut_score)

  @pytest.mark.parametrize("indifference", [0.0, -0.2, math.nan, math.inf])
  def test_rejects_an_indifference_that_is_not_positive_and_finite(self, indifference: float) -> None:
    """A region of no width, whose two points coincide and never part the responses, or a NaN or infinite one, is
    accepted instead of raising."""
    with pytest.raises(ValueError, match="indifference must be positive and finite"):
      SPRTStopper(0.0, indifference=indifference)

  @pytest.mark.parametrize(
    ("alpha", "beta"),
    [(0.0, 0.05), (0.05, 0.0), (-0.1, 0.05), (math.nan, 0.05), (0.05, math.nan), (0.5, 0.5), (0.7, 0.4)],
  )
  def test_rejects_error_rates_that_are_not_positive_with_a_sum_below_one(self, alpha: float, beta: float) -> None:
    """A zero rate gives an infinite bound, and a sum of 1 or more puts both bounds on one side of 0, where a ratio of
    0, before any response, already stops the test; either is accepted instead of raising."""
    with pytest.raises(ValueError, match="alpha and beta must be positive with a sum below 1"):
      SPRTStopper(0.0, alpha=alpha, beta=beta)

  def test_bounds_are_walds_decision_points(self) -> None:
    """Bounds built with alpha and beta in each other's place, or from another formula, fail.

    Reckase (1981, p. 6) set alpha = .02 and beta = .10, which gave the decision points A = 45 and B = .102 for the
    likelihood ratio, before its logarithm.
    """
    stopper = SPRTStopper(0.0, alpha=0.02, beta=0.1)

    assert (math.exp(stopper.upper), round(math.exp(stopper.lower), 3)) == (pytest.approx(45.0), 0.102)

  @pytest.mark.parametrize(
    ("alpha", "beta", "correct", "first_stop", "expected"),
    [
      (0.05, 0.05, True, 15, Classification.ABOVE_CUT),
      (0.05, 0.05, False, 15, Classification.BELOW_CUT),
      (0.02, 0.1, True, 20, Classification.ABOVE_CUT),
      (0.02, 0.1, False, 12, Classification.BELOW_CUT),
    ],
  )
  def test_first_stops_when_the_ratio_reaches_a_bound(
    self, alpha: float, beta: float, correct: bool, first_stop: int, expected: Classification
  ) -> None:
    """A stopper that misplaces a bound, uses the wrong one for a side, or takes its two points around 0 instead of
    the cut score fails.

    Each response moves the ratio by 0.2. At alpha = beta = .05 the bounds are +-log 19 = +-2.944, reached at the 15th
    response (14 give 2.8). At alpha = .02 and beta = .10 they are log 45 = 3.807, reached at the 20th correct
    response (19 give 3.8), and log(.1 / .98) = -2.282, reached at the 12th incorrect one (11 give -2.2).
    """
    item_bank = identical_1pl_bank(20, difficulty=0.5)
    stopper = SPRTStopper(0.5, alpha=alpha, beta=beta)

    contexts = [make_context(item_bank, range(n), [correct] * n) for n in range(21)]

    assert [stopper.stop(context) for context in contexts] == [n >= first_stop for n in range(21)]
    assert stopper.classify(contexts[first_stop]) is expected

  def test_counts_correct_responses_net_of_incorrect_ones(self) -> None:
    """A stopper that counts only the correct responses, or sums the ratio's terms without their sign, fails.

    Two incorrect responses and then correct ones give a ratio of 0.2 (n - 4) after n responses, which first reaches
    log 19 = 2.944 at n = 19.
    """
    item_bank = identical_1pl_bank(20, difficulty=0.0)
    stopper = SPRTStopper(0.0)
    responses = [False, False] + [True] * 18

    stops = [stopper.stop(make_context(item_bank, range(n), responses[:n])) for n in range(21)]

    assert stops == [n >= 19 for n in range(21)]

  @pytest.mark.parametrize(
    ("correct", "theta", "expected"),
    [(11, -1.0, Classification.ABOVE_CUT), (9, 1.0, Classification.BELOW_CUT)],
  )
  def test_classifies_a_test_the_cap_ended_by_the_sign_of_the_ratio(
    self, correct: int, theta: float, expected: Classification
  ) -> None:
    """A stopper that cannot classify a test it did not end, or classifies it by the estimate, fails.

    Of 20 responses, 11 correct give a ratio of 0.4 and 9 correct give -0.4, inside the bounds +-2.944, so the length
    cap ends the test. The estimate lies on the other side of the cut score.
    """
    item_bank = identical_1pl_bank(20, difficulty=0.0)
    sprt, cap = SPRTStopper(0.0), MaxLengthStopper(20)
    rule = StopRule(sprt, cap)
    responses = [True] * correct + [False] * (20 - correct)

    context = make_context(item_bank, range(20), responses, theta=theta, se=0.4)

    assert (rule.satisfied(context), sprt.classify(context)) == ((cap,), expected)

  @pytest.mark.parametrize(("administered", "responses"), [((), ()), ((0, 1), (True, False))])
  def test_classifies_a_ratio_of_exactly_zero_below_the_cut(
    self, administered: tuple[int, ...], responses: tuple[bool, ...]
  ) -> None:
    """A stopper that puts a tie, a log-likelihood ratio of exactly 0, above the cut fails.

    Before any response the ratio is 0. On two items of discrimination 1 at the cut score, a correct response moves it
    by log sigma(0.2) - log sigma(-0.2) and an incorrect one by log sigma(-0.2) - log sigma(0.2), so one of each gives
    exactly 0. Bartroff et al. (2008, Equations 6 and 7) classify that tie below the cut when alpha equals beta.
    """
    item_bank = identical_1pl_bank(2, difficulty=0.0)
    stopper = SPRTStopper(0.0)
    context = make_context(item_bank, administered, responses, theta=0.5)

    assert (stopper.log_likelihood_ratio(context), stopper.classify(context)) == (0.0, Classification.BELOW_CUT)

  def test_reads_neither_the_estimate_nor_its_standard_error(self) -> None:
    """A stopper that takes the estimate as a point of its ratio, or stops on a small standard error, fails.

    Fourteen correct responses give a ratio of 2.8, short of log 19 = 2.944, whatever the estimate and its error.
    """
    item_bank = identical_1pl_bank(20, difficulty=0.0)
    stopper = SPRTStopper(0.0)

    contexts = [
      make_context(item_bank, range(14), theta=theta, se=se) for theta in (-3.0, 0.0, 3.0) for se in (math.inf, 0.05)
    ]
    outcomes = [
      (stopper.log_likelihood_ratio(context), stopper.stop(context), stopper.classify(context)) for context in contexts
    ]

    assert outcomes == [(pytest.approx(2.8), False, Classification.ABOVE_CUT)] * 6

  def test_classifies_interleaved_sessions_as_each_alone(self) -> None:
    """A stopper that keeps the last session's ratio or classification gives the second session the first one's.

    Fifteen correct responses give a ratio of 3.0 and fifteen incorrect ones -3.0, beyond the bounds +-2.944.
    """
    item_bank = identical_1pl_bank(20, difficulty=0.0)
    stopper = SPRTStopper(0.0)
    above = make_context(item_bank, range(15), [True] * 15)
    below = make_context(item_bank, range(15), [False] * 15)

    classifications = [stopper.classify(context) for context in (above, below, above, below)]

    assert classifications == [Classification.ABOVE_CUT, Classification.BELOW_CUT] * 2

  @pytest.mark.integration
  def test_misclassifies_at_the_ends_of_the_region_at_the_random_walks_rates(self) -> None:
    """A run whose classifications swap alpha and beta, or invert the sides, misclassifies at other rates.

    On items of discrimination 4 at the cut score, each response moves the ratio by 0.8. With alpha = .02 and
    beta = .10 the bounds 3.807 and -2.282 are reached 5 steps up or 3 steps down, a gambler's ruin with
    q / p = exp(+-0.8). An examinee at the lower end is classified above with probability
    (1 - e^2.4) / (1 - e^6.4) = .01668, at most alpha; one at the upper end below with probability
    1 - (1 - e^-2.4) / (1 - e^-6.4) = .08920, at most beta. Swapped rates give .0892 and .0167. The cap of 61 items
    leaves fewer than 1 in 10,000 examinees undecided. The tolerance is four Monte Carlo standard errors.
    """
    n_items, n_examinees = 61, 1000
    sprt = SPRTStopper(0.0, alpha=0.02, beta=0.1)
    engine = CatEngine(
      two_pl_bank([4.0] * n_items, [0.0] * n_items),
      FixedPointInitializer(0.0),
      LinearSelector(list(range(n_items))),
      EAPEstimator(),
      StopRule(sprt, MaxLengthStopper(n_items)),
    )

    result = simulate(engine, true_thetas=[-0.2] * n_examinees + [0.2] * n_examinees, rng=7)
    above = [sprt.classify(engine.context(session)) is Classification.ABOVE_CUT for session in result.sessions]
    rates = (np.mean(above[:n_examinees]), 1 - np.mean(above[n_examinees:]))

    expected = ((1 - math.exp(2.4)) / (1 - math.exp(6.4)), 1 - (1 - math.exp(-2.4)) / (1 - math.exp(-6.4)))
    tolerances = [4 * math.sqrt(rate * (1 - rate) / n_examinees) for rate in expected]
    assert rates == (pytest.approx(expected[0], abs=tolerances[0]), pytest.approx(expected[1], abs=tolerances[1]))


class TestGLRStopper:
  """Tests for GLRStopper.

  On n items of discrimination 1 and difficulty 0, k of them answered correctly, the log-likelihood at theta is
  k log sigma(theta) + (n - k) log sigma(-theta), and the maximum-likelihood estimate is logit(k / n).
  """

  @pytest.mark.parametrize("cut_score", [math.nan, math.inf])
  def test_rejects_a_cut_score_that_is_not_finite(self, cut_score: float) -> None:
    """An infinite or NaN cut score, whose statistics are NaN and so never stop a test, is accepted."""
    with pytest.raises(ValueError, match="cut_score must be finite"):
      GLRStopper(cut_score)

  @pytest.mark.parametrize("indifference", [0.0, -0.2, math.nan, math.inf])
  def test_rejects_an_indifference_that_is_not_positive_and_finite(self, indifference: float) -> None:
    """A region of no width, a negative one, or a NaN or infinite one is accepted instead of raising."""
    with pytest.raises(ValueError, match="indifference must be positive and finite"):
      GLRStopper(0.0, indifference=indifference)

  @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, math.nan])
  def test_rejects_an_error_rate_outside_zero_and_one(self, alpha: float) -> None:
    """An error rate of 0, whose threshold is infinite, of 1 or more, whose threshold is 0 or less and stops every
    test at once, or NaN is accepted instead of raising."""
    with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\)"):
      GLRStopper(0.0, alpha=alpha)

  @pytest.mark.parametrize("threshold", [0.0, -1.0, math.nan, math.inf])
  def test_rejects_a_threshold_that_is_not_positive_and_finite(self, threshold: float) -> None:
    """A threshold of 0 or less, which a statistic of 0 reaches before any response, an infinite one, which no
    statistic reaches, or NaN is accepted."""
    with pytest.raises(ValueError, match="threshold must be positive and finite"):
      GLRStopper(0.0, threshold=threshold)

  def test_threshold_overrides_the_one_from_alpha(self) -> None:
    """A stopper that ignores `threshold`, or derives its default otherwise than as log(1 / alpha), fails."""
    thresholds = [GLRStopper(0.0).stopping_threshold, GLRStopper(0.0, alpha=0.01, threshold=3.7).stopping_threshold]

    assert thresholds == [pytest.approx(math.log(20)), 3.7]

  def test_stops_above_the_cut_on_the_estimates_statistic(self) -> None:
    """A statistic compared with the wrong point, or computed at a fixed point instead of the estimate, fails.

    Fifteen of twenty correct responses put the estimate at log 3 = 1.099, where the log-likelihood is
    15 log .75 + 5 log .25 = -11.247; at -0.2 it is -14.963, so the statistic for classifying above is 3.716, past
    log 20 = 2.996. The estimate is above 0.2, so the statistic for classifying below is not defined.
    """
    item_bank = identical_1pl_bank(20, difficulty=0.0)
    stopper = GLRStopper(0.0)
    context = make_context(item_bank, range(20), [True] * 15 + [False] * 5, theta=math.log(3))

    outcome = (stopper.statistics(context), stopper.stop(context), stopper.classify(context))

    assert outcome == ((pytest.approx(3.716074, abs=1e-6), -math.inf), True, Classification.ABOVE_CUT)

  @pytest.mark.parametrize(("correct", "expected"), [(210, Classification.ABOVE_CUT), (190, Classification.BELOW_CUT)])
  def test_stops_inside_the_indifference_region(self, correct: int, expected: Classification) -> None:
    """A stopper that leaves a statistic undefined, or sets it to 0, while the estimate lies inside the region fails.

    With 210 of 400 correct the estimate is logit(.525) = 0.100, inside (-0.2, 0.2); the statistic for classifying
    above is 4.497 and the one for classifying below 0.497, so the test stops above the cut. With 190 of 400 the
    estimate is -0.100 and the statistics swap.
    """
    item_bank = identical_1pl_bank(400, difficulty=0.0)
    stopper = GLRStopper(0.0)
    theta = math.log(correct / (400 - correct))
    context = make_context(item_bank, range(400), [True] * correct + [False] * (400 - correct), theta=theta)

    above, below = stopper.statistics(context)

    assert sorted([above, below]) == [pytest.approx(0.496884, abs=1e-6), pytest.approx(4.496884, abs=1e-6)]
    assert (stopper.stop(context), stopper.classify(context)) == (True, expected)

  def test_classifies_above_the_cut_when_both_statistics_reach_the_threshold(self) -> None:
    """A stopper that prefers the decision below the cut, or the larger statistic, when both qualify fails.

    With 190 of 400 correct the statistic for classifying above is 0.497 and the one for classifying below 4.497;
    a threshold of 0.4 is reached by both, and Bartroff et al. (2008, Section 2.1) then classify above the cut.
    """
    item_bank = identical_1pl_bank(400, difficulty=0.0)
    stopper = GLRStopper(0.0, threshold=0.4)
    context = make_context(item_bank, range(400), [True] * 190 + [False] * 210, theta=math.log(190 / 210))

    assert (stopper.stop(context), stopper.classify(context)) == (True, Classification.ABOVE_CUT)

  @pytest.mark.parametrize(
    ("correct", "theta", "expected"),
    [
      (9, 0.1, Classification.ABOVE_CUT),
      (11, -0.1, Classification.BELOW_CUT),
      (10, 0.0, Classification.BELOW_CUT),
    ],
  )
  def test_classifies_a_test_the_cap_ended_by_the_side_of_the_estimate(
    self, correct: int, theta: float, expected: Classification
  ) -> None:
    """A stopper that cannot classify a test it did not end, classifies it by the larger statistic or by the
    responses, or classifies an estimate exactly at the cut score above it, fails.

    Of 20 responses, 9 correct with the estimate at 0.1 give statistics of -0.225 and 0.175, short of 2.996, so the
    cap ends the test; the estimate lies above the cut, though the responses and the larger statistic lean below.
    An estimate exactly at the cut score classifies below it, as the documented tie rule says.
    """
    item_bank = identical_1pl_bank(20, difficulty=0.0)
    glr, cap = GLRStopper(0.0), MaxLengthStopper(20)
    rule = StopRule(glr, cap)
    responses = [True] * correct + [False] * (20 - correct)

    context = make_context(item_bank, range(20), responses, theta=theta)

    assert (rule.satisfied(context), glr.classify(context)) == ((cap,), expected)

  def test_reads_the_estimate(self) -> None:
    """A stopper that computes its statistics at a fixed point, such as the cut score, or re-estimates ability itself
    fails.

    The same fifteen of twenty correct responses with the estimate at 0.5 instead of the maximum-likelihood log 3: the
    log-likelihood there is 15 log sigma(.5) + 5 log sigma(-.5) = -11.982, so the statistic for classifying above is
    2.981, just short of log 20 = 2.996, where the maximum-likelihood estimate's 3.716 would stop the test. The
    estimate is above 0.2, so the statistic for classifying below is not defined.
    """
    item_bank = identical_1pl_bank(20, difficulty=0.0)
    stopper = GLRStopper(0.0)
    context = make_context(item_bank, range(20), [True] * 15 + [False] * 5, theta=0.5, se=0.5)

    assert (stopper.statistics(context), stopper.stop(context)) == (
      (pytest.approx(2.981238, abs=1e-6), -math.inf),
      False,
    )

  def test_classifies_interleaved_sessions_as_each_alone(self) -> None:
    """A stopper that keeps the last session's statistics or classification gives the second session the first one's.

    Fifteen of twenty correct at the estimate log 3 stop above the cut; five of twenty at -log 3 stop below.
    """
    item_bank = identical_1pl_bank(20, difficulty=0.0)
    stopper = GLRStopper(0.0)
    above = make_context(item_bank, range(20), [True] * 15 + [False] * 5, theta=math.log(3))
    below = make_context(item_bank, range(20), [True] * 5 + [False] * 15, theta=-math.log(3))

    classifications = [stopper.classify(context) for context in (above, below, above, below)]

    assert classifications == [Classification.ABOVE_CUT, Classification.BELOW_CUT] * 2


class TestStochasticCurtailmentStopper:
  """Tests for StochasticCurtailmentStopper.

  On items of discrimination 1 and difficulty 0, with the cut score 0 and the default half-width 0.2, a correct
  response adds log sigma(0.2) - log sigma(-0.2) = 0.2 to the log-likelihood ratio and an incorrect one takes 0.2 away.
  At theta = -0.2 an item to come adds 0.2 (2 sigma(-0.2) - 1) = -0.019934 on average, with variance 0.039603; at
  theta = 0.2 the mean is +0.019934. With the default error rates the midpoint of the bounds is 0 and the upper bound
  log 19 = 2.944. Expected agreement probabilities are 1 - Phi((0 - m) / s) from these, by hand.
  """

  @staticmethod
  def session(correct: int, incorrect: int, n_items: int = 40, theta: float = 0.0) -> StepContext:
    """Return a session of `correct` then `incorrect` responses on a bank of `n_items` items at the cut score."""
    item_bank = identical_1pl_bank(n_items, difficulty=0.0)
    responses = [True] * correct + [False] * incorrect
    return make_context(item_bank, range(len(responses)), responses, theta=theta)

  @pytest.mark.parametrize("max_items", [0, -1])
  def test_rejects_a_max_items_below_one(self, max_items: int) -> None:
    """A maximum length of 0 or less, at which the decision would be forced before any response, is accepted."""
    with pytest.raises(ValueError, match="max_items must be at least 1"):
      StochasticCurtailmentStopper(0.0, max_items=max_items)

  @pytest.mark.parametrize(
    ("gamma_above", "gamma_below"), [(0.5, 0.975), (0.975, 0.4), (1.01, 0.975), (0.975, math.nan), (math.nan, 0.9)]
  )
  def test_rejects_thresholds_outside_half_and_one(self, gamma_above: float, gamma_below: float) -> None:
    """A threshold of one half or less, which curtails a decision the opposite one is as likely as, one above 1,
    which no probability reaches, or NaN is accepted."""
    with pytest.raises(ValueError, match=r"must be in \(0.5, 1\]"):
      StochasticCurtailmentStopper(0.0, max_items=20, gamma_above=gamma_above, gamma_below=gamma_below)

  @pytest.mark.parametrize(
    ("alpha", "beta", "expected"), [(0.1, 0.1, 0.0), (0.02, 0.1, (math.log(45) + math.log(0.1 / 0.98)) / 2)]
  )
  def test_midpoint_is_the_mean_of_the_bounds(self, alpha: float, beta: float, expected: float) -> None:
    """A midpoint other than (log A + log B) / 2 (Finkelman, 2008, p. 446), or one that rounds away from 0 when the
    error rates are equal, fails.

    Reckase's (1981, p. 6) rates of .02 and .10 give the bounds 45 and .102, so the midpoint is 0.7621. With equal
    rates it is exactly 0, which the mean of the two rounded bounds misses at .10 by 2.2e-16.
    """
    stopper = StochasticCurtailmentStopper(0.0, alpha=alpha, beta=beta, max_items=20)

    assert stopper.midpoint == pytest.approx(expected, abs=0.0, rel=1e-12)

  @pytest.mark.parametrize(
    ("correct", "incorrect", "gamma_above", "agreement", "stops"),
    [
      (6, 1, 0.975, 0.898366, False),
      (8, 0, 0.975, 0.986984, True),
      (7, 0, 0.975, 0.971799, False),
      (7, 0, 0.97, 0.971799, True),
    ],
  )
  def test_stops_once_the_agreement_probability_reaches_the_threshold(
    self, correct: int, incorrect: int, gamma_above: float, agreement: float, stops: bool
  ) -> None:
    """A probability taken at one end of the region only, or at the more favorable end, a wrong mean or variance, or
    a stop compared with the wrong threshold fails.

    Ten items to come. Ratios of 1.0, 1.6 and 1.4 give means of 0.80066, 1.40066 and 1.20066 and a standard deviation
    of 0.62931 at -0.2, so the agreement probabilities there are 0.89837, 0.98698 and 0.97180; at 0.2 they are
    larger (0.97166 for 1.0). None is curtailed, since ten incorrect responses would bring each below 0.
    """
    stopper = StochasticCurtailmentStopper(0.0, max_items=correct + incorrect + 10, gamma_above=gamma_above)
    context = self.session(correct, incorrect)

    outcome = (stopper.agreement_probability(context), stopper.stop(context), stopper.classify(context))

    assert outcome == (pytest.approx(agreement, abs=1e-6), stops, Classification.ABOVE_CUT)

  @pytest.mark.parametrize(("gamma_above", "gamma_below", "stops"), [(0.95, 0.85, True), (0.85, 0.95, False)])
  def test_compares_a_decision_below_the_cut_with_gamma_below(
    self, gamma_above: float, gamma_below: float, stops: bool
  ) -> None:
    """A stopper that compares a decision below the cut with `gamma_above`, or takes its probability at the end of
    the region favorable to it, fails.

    One correct and six incorrect responses put the ratio at -1.0 with ten items to come. At 0.2 the mean is
    -1.0 + 0.19934 = -0.80066 and the standard deviation 0.62931, so the probability of staying below 0 is 0.89837,
    between the two thresholds; ten correct responses would bring the ratio to 1.0, so nothing is settled.
    """
    stopper = StochasticCurtailmentStopper(0.0, max_items=17, gamma_above=gamma_above, gamma_below=gamma_below)
    context = self.session(1, 6)

    outcome = (stopper.agreement_probability(context), stopper.stop(context), stopper.classify(context))

    assert outcome == (pytest.approx(0.898366, abs=1e-6), stops, Classification.BELOW_CUT)

  @pytest.mark.parametrize(
    ("correct", "incorrect", "max_items", "stops", "expected"),
    [
      (1, 0, 2, True, Classification.ABOVE_CUT),
      (10, 0, 20, True, Classification.ABOVE_CUT),
      (0, 1, 2, False, Classification.BELOW_CUT),
      (0, 2, 3, True, Classification.BELOW_CUT),
    ],
  )
  def test_stops_once_no_responses_to_come_could_change_the_forced_decision(
    self, correct: int, incorrect: int, max_items: int, stops: bool, expected: Classification
  ) -> None:
    """A curtailment that ignores the responses least favorable to the interim decision, or puts a forced statistic
    exactly at the midpoint below the cut, fails.

    At 0.2 with one item to come, an incorrect response leaves the ratio at the midpoint, a decision above the cut,
    so the test stops though the agreement probability is only 0.81722; so it does at 2.0 with ten to come. At -0.2
    a correct response would move the decision above the cut, and 0.81722 is short of .975; at -0.4 it cannot.
    """
    stopper = StochasticCurtailmentStopper(0.0, max_items=max_items)
    context = self.session(correct, incorrect)

    assert (stopper.stop(context), stopper.classify(context)) == (stops, expected)

  def test_never_curtails_a_ratio_at_the_midpoint(self) -> None:
    """A stopper that curtails a ratio exactly at the midpoint, which Finkelman's (2008, p. 448) Equations 11 and 12
    exclude, fails.

    One correct and one incorrect response put the ratio at exactly 0. The three items to come have difficulty 50
    and guessing .25: their probabilities round to .25 at both ends of the region, so no response to them moves the
    ratio, the agreement probability is 1, and only the exclusion keeps the test going.
    """
    item_bank = ItemBank(np.array([[1.0, 0.0, 0.0, 1.0]] * 2 + [[1.0, 50.0, 0.25, 1.0]] * 3))
    stopper = StochasticCurtailmentStopper(0.0, max_items=5, gamma_above=0.51, gamma_below=0.51)
    context = make_context(item_bank, [0, 1], [True, False])

    assert (stopper.log_likelihood_ratio(context), stopper.agreement_probability(context), stopper.stop(context)) == (
      0.0,
      1.0,
      False,
    )

  def test_stops_at_a_bound_whatever_the_agreement_probability(self) -> None:
    """A stopper that does not stop when the SPRT does fails.

    Fifteen correct responses put the ratio at 3.0, past log 19 = 2.944; with 40 items to come the agreement
    probability is only 0.95995 at -0.2, short of .975, and 40 incorrect responses would bring the ratio below 0.
    """
    stopper = StochasticCurtailmentStopper(0.0, max_items=55)
    context = self.session(15, 0, n_items=60)

    outcome = (stopper.agreement_probability(context), stopper.stop(context))

    assert outcome == (pytest.approx(0.959947, abs=1e-6), True)

  @pytest.mark.parametrize(
    ("alpha", "beta", "correct", "expected"),
    [(0.05, 0.05, 1, Classification.ABOVE_CUT), (0.02, 0.1, 2, Classification.BELOW_CUT)],
  )
  def test_forces_the_decision_at_max_items_by_the_midpoint(
    self, alpha: float, beta: float, correct: int, expected: Classification
  ) -> None:
    """A stopper that goes on past `max_items`, classifies by the sign of the ratio as the SPRT stopper does, or puts
    a ratio exactly at the midpoint below the cut fails.

    Finkelman (2008, p. 446, Equation 10) classifies above the cut at the maximum length if and only if the ratio is
    at least the midpoint. One correct and one incorrect response give exactly 0, the midpoint for equal rates: above.
    Two correct give 0.4, below the midpoint of 0.7621 for the rates .02 and .10, though positive.
    """
    stopper = StochasticCurtailmentStopper(0.0, alpha=alpha, beta=beta, max_items=2)
    context = self.session(correct, 2 - correct)

    assert (stopper.stop(context), stopper.classify(context)) == (True, expected)

  @pytest.mark.parametrize(
    ("n_items", "excluded", "stops"),
    [(4, (), False), (6, (4, 5), False), (5, (), True)],
    ids=["out", "excluded", "one"],
  )
  def test_looks_ahead_only_over_the_items_left(self, n_items: int, excluded: tuple[int, ...], stops: bool) -> None:
    """A stopper that stops a session whose bank ran out before `max_items`, which the engine ends itself
    (ADR-0010), or that looks ahead over more items than the bank has left, fails.

    Three correct and one incorrect response put the ratio at 0.4, with `max_items` 10. With no item left, or only
    excluded ones, the stopper does not hold. With one item left, an incorrect response would leave 0.2, still above
    the cut, so the decision is settled.
    """
    stopper = StochasticCurtailmentStopper(0.0, max_items=10)
    item_bank = identical_1pl_bank(n_items, difficulty=0.0)
    context = make_context(item_bank, range(4), [True, True, True, False], excluded_items=excluded)

    assert stopper.stop(context) is stops

  @pytest.mark.parametrize(("theta", "agreement", "stops"), [(0.0, 0.8695729965, False), (3.0, 0.9999999879, True)])
  def test_chooses_the_items_to_come_by_their_information_at_the_estimate(
    self, theta: float, agreement: float, stops: bool
  ) -> None:
    """A stopper that takes the items to come in bank order, or the least informative ones, or classifies by the
    estimate fails.

    Five correct and two incorrect responses put the ratio at 0.6 with five items to come. The bank holds five more
    items of discrimination 1 at difficulty 0 and five of discrimination 2 at difficulty 3. At an estimate of 0 the
    first five are the more informative (0.25 against 0.0099): their agreement probability is 0.86957, and five
    incorrect responses would bring the ratio below 0. At 3 the second five are (1 against 0.045): an incorrect
    response to one moves the ratio by only -0.00203, so the decision is settled, with an agreement of 0.99999999.
    """
    params = [[1.0, 0.0, 0.0, 1.0]] * 12 + [[2.0, 3.0, 0.0, 1.0]] * 5
    stopper = StochasticCurtailmentStopper(0.0, max_items=12)
    context = make_context(ItemBank(np.array(params)), range(7), [True] * 5 + [False] * 2, theta=theta)

    outcome = (stopper.agreement_probability(context), stopper.stop(context), stopper.classify(context))

    assert outcome == (pytest.approx(agreement, abs=1e-9), stops, Classification.ABOVE_CUT)

  def test_classifies_interleaved_sessions_as_each_alone(self) -> None:
    """A stopper that keeps the last session's classification gives the second session the first one's."""
    stopper = StochasticCurtailmentStopper(0.0, max_items=20)
    above, below = self.session(3, 1), self.session(1, 3)

    classifications = [stopper.classify(context) for context in (above, below, above, below)]

    assert classifications == [Classification.ABOVE_CUT, Classification.BELOW_CUT] * 2


def _pser_reference(
  item_bank: ItemBank, administered: list[int], responses: list[bool], candidates: list[int]
) -> tuple[float, float]:
  """Return the posterior standard deviation and the largest predicted reduction, by Bayes' rule on EAP's default grid.

  The posterior is the standard normal density times the probability of each response, node by node, normalized; each
  candidate's two updated posteriors are normalized the same way and weighted by their predicted probabilities.
  """
  nodes = np.linspace(-6.0, 6.0, 121)
  post = np.exp(-(nodes**2) / 2)
  for item, correct in zip(administered, responses, strict=True):
    p = irt.icc(nodes, item_bank.get_items([item]))[:, 0]
    post *= p if correct else 1.0 - p
  post /= post.sum()

  def variance(masses: np.ndarray) -> float:
    mean = np.sum(masses * nodes)
    return float(np.sum(masses * (nodes - mean) ** 2))

  current = math.sqrt(variance(post))
  expected = []
  for item in candidates:
    p = irt.icc(nodes, item_bank.get_items([item]))[:, 0]
    right, wrong = post * p, post * (1.0 - p)
    expected.append(right.sum() * variance(right / right.sum()) + wrong.sum() * variance(wrong / wrong.sum()))
  return current, current - math.sqrt(min(expected))


class TestPSERStopper:
  """Tests for PSERStopper."""

  # Two nodes at -1 and 1 under a flat prior. An item with a = ln 4 and b = 0 is answered correctly with probability
  # 0.2 at -1 and 0.8 at 1.
  GRID = QuadratureGrid.uniform(2, -1.0, 1.0)
  PRIOR = uniform_log_prior(-2.0, 2.0)
  BANK = two_pl_bank([math.log(4.0)] * 2, [0.0, 0.0])

  @pytest.mark.parametrize(
    ("max_se", "hyper", "hypo", "message"),
    [
      pytest.param(0.0, 0.03, 0.01, "max_se must be positive", id="max_se_zero"),
      pytest.param(-0.3, 0.03, 0.01, "max_se must be positive", id="max_se_negative"),
      pytest.param(math.nan, 0.03, 0.01, "max_se must be positive", id="max_se_nan"),
      pytest.param(0.3, -0.01, 0.01, "hyper and hypo must be finite", id="hyper_negative"),
      pytest.param(0.3, math.nan, 0.01, "hyper and hypo must be finite", id="hyper_nan"),
      pytest.param(0.3, math.inf, 0.01, "hyper and hypo must be finite", id="hyper_infinite"),
      pytest.param(0.3, 0.03, -0.01, "hyper and hypo must be finite", id="hypo_negative"),
      pytest.param(0.3, 0.03, math.nan, "hyper and hypo must be finite", id="hypo_nan"),
      pytest.param(0.3, 0.03, math.inf, "hyper and hypo must be finite", id="hypo_infinite"),
    ],
  )
  def test_rejects_invalid_thresholds(self, max_se: float, hyper: float, hypo: float, message: str) -> None:
    """A stopper that accepts a target that is not positive, or a negative, NaN or infinite threshold, fails.

    No standard error is below zero, a negative target or NaN, and no reduction is below a negative threshold or NaN,
    so those values never let the test stop on their branch. An infinite hypo ends every test at its start, and an
    infinite hyper makes the rule the standard-error stopper.
    """
    with pytest.raises(ValueError, match=message):
      PSERStopper(max_se, hyper=hyper, hypo=hypo)

  @pytest.mark.parametrize(
    ("max_se", "hyper", "hypo", "expected"),
    [
      pytest.param(0.5, 0.0, 0.12, True, id="target_not_met_reduction_below_hypo"),
      pytest.param(0.5, 1.0, 0.11, False, id="target_not_met_reduction_above_hypo"),
      pytest.param(0.9, 0.12, 1.0, True, id="target_met_reduction_below_hyper"),
      pytest.param(0.9, 0.11, 0.0, False, id="target_met_reduction_above_hyper"),
    ],
  )
  def test_compares_the_predicted_reduction_with_the_threshold_of_its_branch(
    self, max_se: float, hyper: float, hypo: float, expected: bool
  ) -> None:
    """A stopper that predicts the standard error wrongly, or compares with the other branch's threshold, fails.

    After one correct response the posterior is (0.2, 0.8), with standard deviation 0.8. The other item is answered
    correctly with predicted probability 0.68, giving a posterior of (1/17, 16/17) with variance 64/289, and
    incorrectly with probability 0.32, giving (0.5, 0.5) with variance 1. The expected posterior variance is
    0.68 * 64/289 + 0.32 = 8/17, so the predicted reduction is 0.8 - sqrt(8/17) = 0.11401. The threshold of the
    branch not taken is set to flip the decision.
    """
    stopper = PSERStopper(max_se, hyper=hyper, hypo=hypo, grid=self.GRID, log_prior=self.PRIOR)

    assert stopper.stop(make_context(self.BANK, [0], [True])) is expected

  @pytest.mark.parametrize(
    ("max_se", "hyper", "hypo"),
    [
      pytest.param(2.0, 1.0 - math.sqrt(0.75), 1.0, id="reduction_equals_hyper"),
      pytest.param(0.5, 1.0, 1.0 - math.sqrt(0.75), id="reduction_equals_hypo"),
      pytest.param(1.0, 1.0, 0.0, id="standard_error_equals_the_target"),
    ],
  )
  def test_goes_on_at_each_threshold(self, max_se: float, hyper: float, hypo: float) -> None:
    """A stopper that stops at a reduction equal to a threshold, or meets the target at an equal standard error, fails.

    Choi et al. (2011) go on when an item reduces the standard error "by 0.03 or more" or "by at least 0.01", and meet
    the target when the standard error "falls below" it. Before any response the posterior is (0.5, 0.5), with
    standard deviation 1. The one item, a step from 0.25 to 0.75 between the nodes, splits it into (0.25, 0.75) or
    (0.75, 0.25), each with variance 0.75, so the predicted reduction is 1 - sqrt(0.75); every value is exact in
    floating point.
    """
    bank = ItemBank(np.array([[50.0, 0.0, 0.25, 0.75]]))
    stopper = PSERStopper(max_se, hyper=hyper, hypo=hypo, grid=self.GRID, log_prior=self.PRIOR)

    assert stopper.stop(make_context(bank)) is False

  @pytest.mark.parametrize(("hypo", "expected"), [(0.2, True), (0.1, False)])
  def test_judges_the_prior_before_the_first_item(self, hypo: float, expected: bool) -> None:
    """A stopper that never holds before the first item, or that skips the prior, decides otherwise here.

    Choi et al. (2011) state the rule with no exception for the first item, whose posterior is the prior: (0.5, 0.5),
    standard deviation 1, above a target of 0.5. The one item, a step from 0.25 to 0.75 between the nodes, is
    predicted to reduce it by 1 - sqrt(0.75) = 0.134, below a hypo of 0.2 and above one of 0.1.
    """
    bank = ItemBank(np.array([[50.0, 0.0, 0.25, 0.75]]))
    stopper = PSERStopper(0.5, hyper=0.0, hypo=hypo, grid=self.GRID, log_prior=self.PRIOR)

    assert stopper.stop(make_context(bank)) is expected

  def test_a_rounded_reduction_does_not_stop_the_test_at_thresholds_of_zero(self) -> None:
    """A stopper that lets rounding make the predicted reduction negative stops a test that thresholds of 0 never stop.

    By the law of total variance the expected posterior variance is at most the current one, so the reduction is never
    negative. The only candidate here has a discrimination of 1e-8 and predicts almost no reduction, which rounds to
    -1.1e-16 after these two responses.
    """
    bank = ItemBank(
      np.array([
        [1.5, -0.46, 0.0, 1.0],
        [1.5, -0.2, 0.0, 1.0],
        [1.5, 0.5, 0.0, 1.0],
        [1.5, -0.5, 0.0, 1.0],
        [1e-8, 5.0, 0.0, 1.0],
      ])
    )
    context = make_context(bank, [0, 1], [True, False], excluded_items=[2, 3])

    assert PSERStopper(1e-9, hyper=0.0, hypo=0.0).stop(context) is False

  @pytest.mark.parametrize(
    ("administered", "responses", "excluded"),
    [
      pytest.param([], [], [], id="no_response"),
      pytest.param([3, 7], [True, False], [], id="two_responses"),
      pytest.param([3, 7, 1, 12, 5], [True, True, False, True, False], [9, 0], id="five_responses_and_exclusions"),
    ],
  )
  @pytest.mark.parametrize("branch", ["target_met", "target_not_met"])
  @pytest.mark.parametrize("offset", [-1e-9, 1e-9])
  def test_matches_a_brute_force_reference(
    self, administered: list[int], responses: list[bool], excluded: list[int], branch: str, offset: float
  ) -> None:
    """A stopper whose posterior, predicted standard errors or set of candidate items differ from Bayes' rule fails.

    The reference updates the standard normal prior on EAP's default grid by hand. The threshold of the branch taken
    lies 1e-9 above or below the reference's largest reduction, and the other threshold flips the decision.
    """
    item_bank = ItemBank.generate(15, "3PL", rng=7)
    candidates = [item for item in range(15) if item not in administered and item not in excluded]
    current, reduction = _pser_reference(item_bank, administered, responses, candidates)
    threshold = reduction + offset
    if branch == "target_met":
      stopper = PSERStopper(current + 0.01, hyper=threshold, hypo=0.0)
    else:
      stopper = PSERStopper(current - 0.01, hyper=0.0, hypo=threshold)

    context = make_context(item_bank, administered, responses, excluded_items=excluded)

    assert stopper.stop(context) is (offset > 0)

  def test_judges_the_posterior_not_the_context_estimate(self) -> None:
    """A stopper that reads the context's theta or se gives different decisions for the same items and responses.

    The posterior's standard deviation, 0.8, meets a target of 0.9 whatever the context says, so the reduction of
    0.114 is compared with hyper, 0.12, and the test stops; a stopper reading an se of 2 would compare it with hypo,
    0.0, and go on.
    """
    stopper = PSERStopper(0.9, hyper=0.12, hypo=0.0, grid=self.GRID, log_prior=self.PRIOR)
    contexts = [
      make_context(self.BANK, [0], [True], theta=theta, se=se)
      for theta, se in [(0.0, math.inf), (-3.0, 2.0), (3.0, 0.1)]
    ]

    assert [stopper.stop(context) for context in contexts] == [True, True, True]

  def test_standard_error_is_the_eap_estimate(self) -> None:
    """A stopper whose standard error differs from EAPEstimator's on the same grid and prior meets the target elsewhere.

    The decision flips exactly at EAP's standard error: equal to the target, the target is not met and the reduction is
    compared with hypo, 0, so the test goes on; one floating-point step above it, the target is met and the reduction
    is compared with hyper, 1, so the test stops.
    """
    item_bank = ItemBank.generate(20, rng=3)
    context = make_context(item_bank, [4, 11, 2], [True, False, True])
    se = EAPEstimator().estimate(context).se

    decisions = [PSERStopper(max_se, hyper=1.0, hypo=0.0).stop(context) for max_se in (se, math.nextafter(se, 2.0))]

    assert decisions == [False, True]

  def test_excluded_items_are_not_candidates(self) -> None:
    """A stopper that counts an excluded item, which the session can no longer be given, keeps the test going.

    After a correct response to the item at 0, the item that would reduce the standard error most is excluded, and the
    one left, far from the posterior, reduces it by less than hypo.
    """
    bank = two_pl_bank([2.0, 2.0, 2.0], [0.0, 0.5, 5.0])
    current, reduction_with_all = _pser_reference(bank, [0], [True], [1, 2])
    _, reduction_left = _pser_reference(bank, [0], [True], [2])
    hypo = (reduction_with_all + reduction_left) / 2
    stopper = PSERStopper(current / 2, hyper=0.0, hypo=hypo)

    decisions = [stopper.stop(make_context(bank, [0], [True], excluded_items=excluded)) for excluded in ([], [1])]

    assert decisions == [False, True]

  @pytest.mark.parametrize(
    ("administered", "excluded"),
    [pytest.param([0, 1], [], id="all_administered"), pytest.param([0], [1], id="the_rest_excluded")],
  )
  def test_does_not_stop_when_no_item_remains(self, administered: list[int], excluded: list[int]) -> None:
    """A stopper that holds when no item is left ends the session as STOPPER, where the engine reports NO_ITEMS.

    ADR-0010 leaves an exhausted bank to the engine. The thresholds are above any reduction, so a stopper that judged
    the empty set as "no item reduces the standard error enough" would return True here.
    """
    stopper = PSERStopper(0.9, hyper=10.0, hypo=10.0, grid=self.GRID, log_prior=self.PRIOR)
    context = make_context(self.BANK, administered, excluded_items=excluded)

    assert stopper.stop(context) is False


class TestStopRule:
  """Tests for StopRule."""

  def test_rejects_a_rule_without_stoppers(self) -> None:
    """A rule with no stoppers, which can never stop a test, is accepted instead of raising."""
    with pytest.raises(ValueError, match="at least one stopper"):
      StopRule()

  def test_rejects_negative_min_items(self) -> None:
    """A negative minimum length is accepted instead of raising."""
    with pytest.raises(ValueError, match="min_items must not be negative"):
      StopRule(MaxLengthStopper(10), min_items=-1)

  def test_rejects_min_items_above_a_length_cap(self) -> None:
    """A minimum length above the cap, which makes every session run past the cap, is accepted instead of raising.

    MinErrorStopper(0.01, min_items=30, max_items=20) raised; its StopRule translation must too.
    """
    with pytest.raises(ValueError, match=r"min_items \(30\) must not exceed the MaxLengthStopper cap \(20\)"):
      StopRule(StandardErrorStopper(0.01), MaxLengthStopper(20), min_items=30)

  def test_accepts_min_items_equal_to_the_length_cap(self) -> None:
    """A fixed-length test written as min_items equal to the cap is rejected as if the floor overrode the cap."""
    rule = StopRule(StandardErrorStopper(0.01), MaxLengthStopper(20), min_items=20)
    bank = identical_1pl_bank(30, 0.0)

    assert [rule.stop(make_context(bank, list(range(n)), theta=0.0)) for n in (19, 20)] == [False, True]

  def test_rejects_a_child_that_is_not_a_stopper(self) -> None:
    """A number passed where a stopper belongs, as in StopRule(StandardErrorStopper(0.3), 40), is accepted.

    The rule would then fail on its first stop check, in the middle of a run, instead of when it is built.
    """
    with pytest.raises(TypeError, match="got int"):
      StopRule(StandardErrorStopper(0.3), 40)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
  "stopper",
  [
    MaxLengthStopper(1),
    StandardErrorStopper(0.5),
    ConfidenceIntervalStopper([0.0]),
    MinInfoInBankStopper(0.2),
    PSERStopper(0.3),
    SPRTStopper(0.0),
    GLRStopper(0.0),
    StochasticCurtailmentStopper(0.0, max_items=3),
    StopRule(StandardErrorStopper(0.5), MaxLengthStopper(1)),
  ],
  ids=repr,
)
def test_stop_takes_a_minimal_context(stopper: BaseStopper) -> None:
  """Given only an item bank and a generator, every stopper returns False, as a builtin bool.

  With no item administered, no length cap of at least one item is reached, the standard error and the confidence
  interval are infinite, every item of the bank gives 1/4 at the default estimate, above 0.2, the likelihood-ratio
  statistics are 0, below their bounds, and every item is predicted to reduce the prior's standard deviation of 1 by
  0.089, above PSER's 0.01. A stopper that still took the old arguments, or that needs a field the minimal context
  leaves at its default, fails here.
  """
  context = StepContext(item_bank=identical_1pl_bank(5, difficulty=0.0), rng=np.random.default_rng(0))

  assert stopper.stop(context) is False


def test_importing_every_public_stopper_collects_no_test_class(pytester: pytest.Pytester) -> None:
  """A public stopper named like a test class, as TestLengthStopper was, makes pytest warn wherever it is imported."""
  pytester.makepyfile(test_user_module=f"from catsim.stopping import {', '.join(stopping.__all__)}\n")

  result = pytester.runpytest("--collect-only", "-q")

  result.stdout.no_fnmatch_line("*PytestCollectionWarning*")
  assert result.ret == pytest.ExitCode.NO_TESTS_COLLECTED

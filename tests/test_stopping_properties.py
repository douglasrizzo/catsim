"""Property-based tests for stopping rules."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st
from irtlib import ItemBank

from catsim.stopping import (
  BaseStopper,
  Classification,
  ConfidenceIntervalStopper,
  GLRStopper,
  MaxLengthStopper,
  SPRTStopper,
  StopRule,
)
from tests.contexts import make_context
from tests.hypothesis_strategies import item_params_matrix

STOP_SETTINGS = settings(max_examples=40)


@given(
  max_items=st.integers(min_value=1, max_value=20),
  bank_size=st.integers(min_value=8, max_value=40),
  administered_count=st.integers(min_value=0, max_value=35),
)
@example(max_items=20, bank_size=30, administered_count=19)
@example(max_items=20, bank_size=30, administered_count=20)
# the whole bank is administered before the cap: the engine, not the stopper, ends that session
@example(max_items=20, bank_size=10, administered_count=10)
@STOP_SETTINGS
def test_length_stopper_stops_once_max_items_are_administered(
  max_items: int,
  bank_size: int,
  administered_count: int,
) -> None:
  """A length stopper that stops one item early or late, or because the bank ran out, fails."""
  assume(administered_count <= bank_size)
  bank = ItemBank.generate(bank_size, rng=123)
  stopper = MaxLengthStopper(max_items)
  administered = list(range(administered_count))

  stopped = stopper.stop(make_context(bank, administered, theta=0.0))

  assert stopped is (administered_count >= max_items)


@dataclass(frozen=True)
class FixedStopper(BaseStopper):
  """Stopper whose criterion holds, or not, whatever the session; `label` tells equal stubs apart."""

  holds: bool
  label: int

  @override
  def stop(self, context) -> bool:
    return self.holds


RULE_BANK = ItemBank.generate(12, rng=0)


@given(
  holds=st.lists(st.booleans(), min_size=1, max_size=5),
  min_items=st.integers(min_value=0, max_value=10),
  administered_count=st.integers(min_value=0, max_value=12),
)
@STOP_SETTINGS
def test_stop_rule_stops_once_min_items_are_administered_and_any_stopper_holds(
  holds: list[bool],
  min_items: int,
  administered_count: int,
) -> None:
  """A rule that stops before min_items, ignores a stopper that holds, or stops when none holds fails."""
  rule = StopRule(*(FixedStopper(held, label) for label, held in enumerate(holds)), min_items=min_items)

  stopped = rule.stop(make_context(RULE_BANK, list(range(administered_count)), theta=0.0))

  assert stopped is (administered_count >= min_items and any(holds))


@given(
  holds=st.lists(st.booleans(), min_size=1, max_size=5),
  min_items=st.integers(min_value=0, max_value=10),
  administered_count=st.integers(min_value=0, max_value=12),
)
@STOP_SETTINGS
def test_stop_rule_satisfied_returns_exactly_the_stoppers_that_hold(
  holds: list[bool],
  min_items: int,
  administered_count: int,
) -> None:
  """satisfied() that drops a stopper that holds, adds one that does not, reorders them or applies min_items fails."""
  stoppers = [FixedStopper(held, label) for label, held in enumerate(holds)]
  rule = StopRule(*stoppers, min_items=min_items)

  satisfied = rule.satisfied(make_context(RULE_BANK, list(range(administered_count)), theta=0.0))

  assert satisfied == tuple(stopper for stopper in stoppers if stopper.holds)


CI_SETTINGS = settings(max_examples=25)


@given(
  params=st.integers(min_value=4, max_value=12).flatmap(
    lambda n: st.integers(min_value=0, max_value=999_999).map(lambda seed: ItemBank.generate(n, rng=seed))
  ),
  theta=st.floats(-3.0, 3.0, allow_nan=False, allow_infinity=False),
  confidence=st.floats(0.5, 0.99, allow_nan=False, allow_infinity=False),
  bounds=st.lists(
    st.floats(-4.0, 4.0, allow_nan=False, allow_infinity=False),
    min_size=1,
    max_size=5,
  ).map(sorted),
)
@CI_SETTINGS
def test_confidence_interval_stopper_never_stops_with_zero_items(
  params: ItemBank,
  theta: float,
  confidence: float,
  bounds: list[float],
) -> None:
  """A stopper that classifies an examinee before any item, with an infinite interval, fails."""
  bank = params
  assume(len(set(bounds)) == len(bounds))
  stopper = ConfidenceIntervalStopper(interval_bounds=bounds, confidence=confidence)
  assert stopper.stop(make_context(bank, [], theta=theta)) is False


def response_probabilities(theta: float, row: np.ndarray) -> tuple[float, float]:
  """Return a 4PL item's probabilities of a correct and of an incorrect response at theta, from its formula."""
  a, b, c, d = (float(value) for value in row)
  return c + (d - c) / (1 + math.exp(-a * (theta - b))), (1 - d) + (d - c) / (1 + math.exp(a * (theta - b)))


@given(
  params=item_params_matrix(min_items=1, max_items=12),
  cut_score=st.floats(-2.0, 2.0, allow_nan=False, allow_infinity=False),
  indifference=st.floats(0.05, 1.0, allow_nan=False, allow_infinity=False),
  data=st.data(),
)
@STOP_SETTINGS
def test_sprt_ratio_sums_each_responses_log_probability_ratio(
  params: np.ndarray,
  cut_score: float,
  indifference: float,
  data: st.DataObject,
) -> None:
  """A ratio that takes its two points in the wrong order, reads the items by position instead of by index, or leaves
  out a 4PL item's guessing or upper asymptote fails; so does a stop or a classification that disagrees with it.

  Reckase (1981, pp. 2-3, Equations 1-3) multiplies each response's probability at either point, so the log of the
  ratio sums log[P_i(theta_c + delta) / P_i(theta_c - delta)] over the correct responses and the same ratio of the
  Q_i over the incorrect ones, here from the 4PL formula. The items are administered in a drawn order.
  """
  n_items = params.shape[0]
  order = data.draw(st.permutations(range(n_items)))
  administered = order[: data.draw(st.integers(0, n_items))]
  responses = data.draw(st.lists(st.booleans(), min_size=len(administered), max_size=len(administered)))
  stopper = SPRTStopper(cut_score, indifference=indifference)
  reference = 0.0
  for item, correct in zip(administered, responses, strict=True):
    at_lower = response_probabilities(cut_score - indifference, params[item])
    at_upper = response_probabilities(cut_score + indifference, params[item])
    side = 0 if correct else 1
    reference += math.log(at_upper[side] / at_lower[side])

  context = make_context(ItemBank(params), administered, responses)

  assert stopper.log_likelihood_ratio(context) == pytest.approx(reference, rel=1e-9, abs=1e-12)
  # a ratio within rounding of a bound or of 0 may fall either way
  if min(abs(reference - stopper.upper), abs(reference - stopper.lower)) > 1e-9:
    assert stopper.stop(context) is (reference >= stopper.upper or reference <= stopper.lower)
  if abs(reference) > 1e-9:
    assert stopper.classify(context) is (Classification.ABOVE_CUT if reference > 0 else Classification.BELOW_CUT)


def log_likelihood(theta: float, params: np.ndarray, administered: list[int], responses: list[bool]) -> float:
  """Return the log-likelihood of the responses at theta, from the 4PL formula."""
  return sum(
    math.log(response_probabilities(theta, params[item])[0 if correct else 1])
    for item, correct in zip(administered, responses, strict=True)
  )


@given(
  params=item_params_matrix(min_items=1, max_items=12),
  cut_score=st.floats(-2.0, 2.0, allow_nan=False, allow_infinity=False),
  indifference=st.floats(0.05, 1.0, allow_nan=False, allow_infinity=False),
  data=st.data(),
)
@STOP_SETTINGS
def test_glr_statistics_compare_the_estimate_with_the_far_end_of_the_region(
  params: np.ndarray,
  cut_score: float,
  indifference: float,
  data: st.DataObject,
) -> None:
  """Statistics compared with the near end of the region instead of the far one, defined outside their side of it,
  or computed from the items by position fail; so does a decision that disagrees with them.

  Bartroff et al. (2008, Section 2.1, Equations 8 and 9) compare the log-likelihood at the estimate with that at the
  lower end, while the estimate is above it, for classifying above the cut, and with that at the upper end, while
  the estimate is below it, for classifying below; here from the 4PL formula, with the items in a drawn order.
  """
  n_items = params.shape[0]
  administered = data.draw(st.permutations(range(n_items)))[: data.draw(st.integers(0, n_items))]
  responses = data.draw(st.lists(st.booleans(), min_size=len(administered), max_size=len(administered)))
  theta = data.draw(st.floats(-3.0, 3.0, allow_nan=False, allow_infinity=False))
  threshold = data.draw(st.floats(0.01, 1.0, allow_nan=False, allow_infinity=False))
  lower, upper = cut_score - indifference, cut_score + indifference
  at_theta = log_likelihood(theta, params, administered, responses)
  above = at_theta - log_likelihood(lower, params, administered, responses) if theta > lower else -math.inf
  below = at_theta - log_likelihood(upper, params, administered, responses) if theta < upper else -math.inf
  stopper = GLRStopper(cut_score, indifference=indifference, threshold=threshold)

  context = make_context(ItemBank(params), administered, responses, theta=theta)

  assert stopper.statistics(context) == (
    pytest.approx(above, rel=1e-9, abs=1e-12),
    pytest.approx(below, rel=1e-9, abs=1e-12),
  )
  # a statistic within rounding of the threshold may fall either way
  if min(abs(above - threshold), abs(below - threshold)) > 1e-9:
    assert stopper.stop(context) is (above >= threshold or below >= threshold)
    if above >= threshold or below >= threshold:
      expected = Classification.ABOVE_CUT if above >= threshold else Classification.BELOW_CUT
      assert stopper.classify(context) is expected

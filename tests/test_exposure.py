"""Tests for catsim.exposure: Sympson and Hetter's control, its update and its calibration."""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import count

import numpy as np
import pytest
from irtlib.typing import FloatArray

from catsim import CatEngine, simulate
from catsim.estimation import MLEstimator
from catsim.exposure import SympsonHetterControl, calibrate, sympson_hetter_update
from catsim.initialization import FixedPointInitializer
from catsim.selection import BaseSelector, MaxInfoSelector, RandomSelector
from catsim.stopping import MaxLengthStopper
from tests.banks import two_pl_bank
from tests.contexts import make_context

# Four 2PL items at b = 0: at theta = 0 an item's information is a^2 / 4, so maximum information proposes them in the
# order of their discriminations, items 2, 0, 3, 1.
BANK = two_pl_bank([1.5, 0.8, 2.0, 1.2], [0.0, 0.0, 0.0, 0.0])


def engine(k_values: list[float] | None, max_items: int = 2, selector: BaseSelector | None = None) -> CatEngine:
  """Return an engine that starts at 0 and gives ``max_items`` items, by maximum information unless told otherwise."""
  return CatEngine(
    BANK,
    FixedPointInitializer(0.0),
    selector or MaxInfoSelector(),
    MLEstimator(),
    MaxLengthStopper(max_items),
    exposure_control=None if k_values is None else SympsonHetterControl(k_values),
  )


class TestSympsonHetterControl:
  """Tests for SympsonHetterControl."""

  def test_accept_compares_one_draw_of_the_context_generator_with_the_item_probability(self) -> None:
    """The item is accepted when a uniform draw from the context's generator is below its probability.

    Barrada et al. (2008, p. 495) draw one U(0, 1) number and administer the item if it is lower than its probability.
    For each of 200 seeds the reference draws from its own generator of that seed. A control that compared the draw
    the other way, read another item's probability, or drew from a generator of its own fails.
    """
    control = SympsonHetterControl([1.0, 0.3, 0.7, 0.0])

    decisions = [control.accept(make_context(BANK, rng=np.random.default_rng(seed)), 2) for seed in range(200)]

    assert decisions == [np.random.default_rng(seed).random() < 0.7 for seed in range(200)]
    assert 0 < sum(decisions) < 200

  def test_an_item_of_probability_one_is_accepted_without_a_draw(self) -> None:
    """An item whose probability is 1 is accepted and leaves the generator as it was.

    A control that drew for it would change the seeded runs of a table of ones, which must equal the runs without a
    control.
    """
    rng = np.random.default_rng(4)

    accepted = SympsonHetterControl([1.0, 0.3, 0.7, 0.0]).accept(make_context(BANK, rng=rng), 0)

    assert accepted is True
    assert rng.random() == np.random.default_rng(4).random()

  def test_an_item_of_probability_zero_is_never_accepted(self) -> None:
    """An item whose probability is 0 is declined on all 500 seeds.

    A control that compared the draw the other way, or read a probability of 0 as no table, accepts it.
    """
    control = SympsonHetterControl([1.0, 0.3, 0.7, 0.0])

    decisions = {control.accept(make_context(BANK, rng=np.random.default_rng(seed)), 3) for seed in range(500)}

    assert decisions == {False}

  def test_a_table_of_another_length_than_the_bank_raises(self) -> None:
    """A table calibrated for another bank raises when it is asked about a proposal, naming both sizes.

    Without the check, a longer table silently gave the bank's items the probabilities of other items, and a shorter
    one raised an IndexError for the items past its end.
    """
    control = SympsonHetterControl([1.0, 0.5, 0.25])

    with pytest.raises(ValueError, match="k_values holds 3 probabilities, but the item bank has 4 items"):
      control.accept(make_context(BANK), 0)

  @pytest.mark.parametrize(
    ("k_values", "error", "message"),
    [
      pytest.param([], ValueError, r"k_values has shape \(0,\)", id="empty"),
      pytest.param([[1.0, 0.5]], ValueError, r"k_values has shape \(1, 2\)", id="two_dimensional"),
      pytest.param(0.5, ValueError, r"k_values has shape \(\)", id="scalar"),
      pytest.param([1.0, 1.5], ValueError, r"k_values\[1\] is 1.5; acceptance probabilities", id="above_one"),
      pytest.param([-0.1, 1.0], ValueError, r"k_values\[0\] is -0.1; acceptance probabilities", id="negative"),
      pytest.param([1.0, math.nan], ValueError, r"k_values\[1\] is nan", id="nan"),
      pytest.param([True, False], TypeError, "k_values holds bool values", id="booleans"),
      pytest.param(["1", "0.5"], TypeError, "k_values holds <U3 values", id="strings"),
    ],
  )
  def test_rejects_a_table_that_is_not_probabilities(
    self, k_values: object, error: type[Exception], message: str
  ) -> None:
    """A table that is not a sequence of probabilities fails at construction, naming the value.

    Booleans would read as 0 and 1, a NaN would decline every proposal of its item, and a value above 1 would accept
    every one: each a table no calibration gives.
    """
    with pytest.raises(error, match=message):
      SympsonHetterControl(k_values)  # ty: ignore[invalid-argument-type]

  def test_the_table_is_a_read_only_copy(self) -> None:
    """Changing the array given to the constructor, or the one the property returns, cannot change the control.

    A control that kept the caller's array would change the engines that share it when the caller updates its table.
    """
    table = np.array([1.0, 0.5, 0.25, 1.0])
    control = SympsonHetterControl(table)

    table[1] = 0.0

    assert control.k_values.tolist() == [1.0, 0.5, 0.25, 1.0]
    with pytest.raises(ValueError, match="read-only"):
      control.k_values[0] = 0.0

  def test_repr_is_the_constructor_call(self) -> None:
    """The repr names the table, so evaluating it rebuilds the control."""
    source = "SympsonHetterControl(k_values=[1.0, 0.5, 0.25, 0.0])"

    assert repr(eval(source, {"SympsonHetterControl": SympsonHetterControl})) == source


class TestSympsonHetterControlInTheEngine:
  """Tests for SympsonHetterControl as the engine's exposure control."""

  def test_a_table_of_ones_gives_the_run_without_a_control(self) -> None:
    """With every probability 1, a seeded run is the run without a control, item for item.

    The random selector draws from the session's generator, so a control that drew a number for each proposal would
    shift its later choices.
    """
    thetas = [-1.0, 0.0, 0.5, 2.0, 1.0, -0.5]
    without = simulate(engine(None, max_items=3, selector=RandomSelector()), true_thetas=thetas, rng=7)

    with_ones = simulate(engine([1.0] * 4, max_items=3, selector=RandomSelector()), true_thetas=thetas, rng=7)

    assert with_ones.sessions == without.sessions
    assert with_ones.proposal_counts.tolist() == without.proposal_counts.tolist()

  def test_a_declined_item_is_replaced_by_the_selectors_next_choice(self) -> None:
    """With item 2, the most informative at the start, at probability 0, every examinee gets item 0 first instead.

    Every session proposes item 2 first and it is declined, so its proposal rate is 1 and its exposure rate 0; the
    selector's next choice, item 0, is administered first, and item 2 stays excluded for the rest of the test.
    """
    result = simulate(engine([1.0, 1.0, 0.0, 1.0], max_items=3), true_thetas=[-1.0, 0.0, 1.0], rng=3)

    assert [session.administered_items[0] for session in result.sessions] == [0, 0, 0]
    assert [session.excluded_items for session in result.sessions] == [(2,), (2,), (2,)]
    assert (result.proposal_rates().value[2], result.exposure_rates().value[2]) == (1.0, 0.0)

  def test_an_item_proposed_to_every_examinee_is_given_with_its_acceptance_probability(self) -> None:
    """An item proposed to every examinee is given to about the share its probability says.

    Barrada et al. (2008, p. 495, Equation 4): P(A) = P(A | S) P(S). Item 2 is proposed first to all 4,000 examinees, so
    its exposure rate estimates its probability, 0.3, with a standard error of 0.0072. A control that accepted with
    the complement, 0.7, or declined every proposal, fails.
    """
    result = simulate(engine([1.0, 1.0, 0.3, 1.0], max_items=1), true_thetas=np.zeros(4000), rng=11)

    assert result.proposal_rates().value[2] == 1.0
    assert result.exposure_rates().value[2] == pytest.approx(0.3, abs=4 * math.sqrt(0.3 * 0.7 / 4000))


class TestSympsonHetterUpdate:
  """Tests for sympson_hetter_update, Barrada et al.'s (2008, p. 495) Equation 5."""

  def test_caps_each_proposal_rate_above_r_max(self) -> None:
    """Rates at or below r_max get 1, and the others r_max over their rate.

    With r_max = 0.2: 0.1 and 0.2 give 1, 0.4 gives 0.5 and 0.8 gives 0.25, worked by hand; an item never proposed
    gets 1 rather than a division by zero. An update that divided every rate, or capped at r_max times the rate,
    fails.
    """
    assert sympson_hetter_update([0.0, 0.1, 0.2, 0.4, 0.8], 0.2).tolist() == [1.0, 1.0, 1.0, 0.5, 0.25]

  @pytest.mark.parametrize("r_max", [0.0, -0.2, 1.5, math.nan])
  def test_rejects_an_r_max_outside_the_unit_interval(self, r_max: float) -> None:
    """A target of 0 would decline every proposed item, and one above 1 caps nothing."""
    with pytest.raises(ValueError, match=r"r_max must be in \(0, 1\]"):
      sympson_hetter_update([0.1, 0.5], r_max)

  @pytest.mark.parametrize("r_max", [True, np.array([0.2, 0.3]), "0.2"])
  def test_rejects_an_r_max_that_is_not_a_number(self, r_max: object) -> None:
    """A flag, an array or a string passed as the cap is named in a TypeError, not compared as a number.

    True would pass the interval check as 1 and cap nothing; an array raises NumPy's ambiguous truth-value error.
    """
    with pytest.raises(TypeError, match="the exposure cap must be a real number"):
      sympson_hetter_update([0.1, 0.5], r_max)  # ty: ignore[invalid-argument-type]

  def test_rejects_rates_outside_the_unit_interval(self) -> None:
    """Proposal counts passed in place of rates are rejected, naming the first count."""
    with pytest.raises(ValueError, match=r"proposal_rates\[1\] is 12.0; proposal rates must be between 0 and 1"):
      sympson_hetter_update([0.0, 12, 3], 0.2)


class TestCalibrate:
  """Tests for calibrate, the iterations of Sympson and Hetter's adjustment simulations."""

  def test_starts_at_one_and_gives_each_call_the_previous_update(self) -> None:
    """The first simulation runs with every probability 1, and each later one with the update of the rates before it.

    Stocking and Lewis (1995, pp. 21-22) start every item at 1. With r_max = 0.2 and the rates (0.1, 0.4, 0.8) and
    then (0.5, 0.2, 0.25), the hand-worked updates are (1, 0.5, 0.25) and (0.4, 1, 0.8). A calibration that started at
    r_max, or ran every simulation with the first table, fails.
    """
    rates = [[0.1, 0.4, 0.8], [0.5, 0.2, 0.25], [0.1, 0.1, 0.1]]
    received: list[list[float]] = []

    def proposal_rates(k_values: FloatArray) -> list[float]:
      received.append(k_values.tolist())
      return rates[len(received) - 1]

    calibrate(proposal_rates, 3, 0.2, iterations=3, averaged=1)

    assert received == [[1.0, 1.0, 1.0], [1.0, 0.5, 0.25], [0.4, 1.0, 0.8]]

  def test_returns_the_mean_of_the_last_averaged_updates(self) -> None:
    """The result is the mean of the tables that the last ``averaged`` updates give.

    With r_max = 0.2, the three calls' rates give the updates (1, 0.5, 0.25), (0.4, 1, 0.8) and (1, 1, 1), worked by
    hand: the last two average to (0.7, 1, 0.9), and the last alone is (1, 1, 1). A calibration that averaged the
    tables it simulated, the first update included, or returned the last update whatever ``averaged`` says, fails.
    """
    rates = [[0.1, 0.4, 0.8], [0.5, 0.2, 0.25], [0.1, 0.1, 0.1]]

    def proposal_rates(k_values: FloatArray) -> list[float]:
      del k_values
      return rates[next(calls)]

    calls = iter(range(3))
    two = calibrate(proposal_rates, 3, 0.2, iterations=3, averaged=2)
    calls = iter(range(3))
    one = calibrate(proposal_rates, 3, 0.2, iterations=3, averaged=1)

    assert two.tolist() == pytest.approx([0.7, 1.0, 0.9])
    assert one.tolist() == [1.0, 1.0, 1.0]

  def test_returns_the_last_update_by_default(self) -> None:
    """With the default settings the result is the last of the 20 updates, as Barrada et al. (2008, p. 500) keep it.

    The calls' rates alternate between (0.4, 0.1) and (0.1, 0.8), whose updates are (0.5, 1) and (1, 0.25), worked by
    hand: the 20th call gives (1, 0.25). Averaging the last 10 updates would give (0.75, 0.625). Five iterations, with
    the default averaging, give the fifth update, (0.5, 1), and must not raise for averaging more than they run.
    """

    def alternating() -> Callable[[FloatArray], list[float]]:
      calls = count(1)
      return lambda _: [0.4, 0.1] if next(calls) % 2 else [0.1, 0.8]

    assert calibrate(alternating(), 2, 0.2).tolist() == [1.0, 0.25]
    assert calibrate(alternating(), 2, 0.2, iterations=5).tolist() == [0.5, 1.0]

  def test_reaches_the_table_that_gives_every_item_r_max(self) -> None:
    """On one-item tests that all start at the same estimate, the calibration reaches the hand-worked fixed point.

    Every examinee is proposed the items in the order of their discriminations until one is accepted, so an item is
    proposed when the items before it were declined. With r_max = 0.3: item 0 is always proposed and gets 0.3; item 1
    is proposed to 0.7 and gets 0.3 / 0.7 = 3/7; item 2 to 0.7 (1 - 3/7) = 0.4 and gets 0.75; item 3 to 0.1 and item 4
    to none, so both keep 1. Each call draws 4,000 new examinees; over 20 seeds the result was at most 0.019 from
    the fixed point. A control that accepted with the complement, or an update from the exposure rates, fails.
    """
    bank = two_pl_bank([2.0, 1.8, 1.6, 1.4, 1.2], [0.0] * 5)
    rng = np.random.default_rng(5)

    def proposal_rates(k_values: FloatArray) -> FloatArray:
      engine = CatEngine(
        bank,
        FixedPointInitializer(0.0),
        MaxInfoSelector(),
        MLEstimator(),
        MaxLengthStopper(1),
        exposure_control=SympsonHetterControl(k_values),
      )
      return simulate(engine, true_thetas=np.zeros(4000), rng=rng).proposal_rates().value

    k_values = calibrate(proposal_rates, 5, 0.3, iterations=8, averaged=4)

    assert k_values.tolist() == pytest.approx([0.3, 3 / 7, 0.75, 1.0, 1.0], abs=0.03)

  @pytest.mark.parametrize(
    ("returned", "message"),
    [
      pytest.param(
        [0.1, 0.2], r"proposal_rates returned 2 rates; there must be one per item of the bank \(3\)", id="short"
      ),
      pytest.param([0.1, 2.0, 0.3], r"proposal_rates\[1\] is 2.0; proposal rates must be between 0 and 1", id="count"),
    ],
  )
  def test_rejects_rates_that_are_not_one_per_item(self, returned: list[float], message: str) -> None:
    """A callable that returns proposal counts, or the rates of another bank, fails at its first call."""
    with pytest.raises(ValueError, match=message):
      calibrate(lambda _: returned, 3, 0.2)

  @pytest.mark.parametrize(
    ("settings", "error", "message"),
    [
      pytest.param({"n_items": 0}, ValueError, "n_items must be at least 1", id="no_items"),
      pytest.param({"n_items": 3.0}, TypeError, "n_items is 3.0", id="float_items"),
      pytest.param({"r_max": 0.0}, ValueError, r"r_max must be in \(0, 1\]", id="zero_r_max"),
      pytest.param({"iterations": 0}, ValueError, "iterations must be at least 1", id="no_iterations"),
      pytest.param(
        {"averaged": 0}, ValueError, r"averaged must be between 1 and iterations \(20\)", id="none_averaged"
      ),
      pytest.param({"averaged": 21}, ValueError, r"averaged must be between 1 and iterations \(20\)", id="too_many"),
      pytest.param({"averaged": 2.5}, TypeError, "averaged is 2.5", id="float_averaged"),
    ],
  )
  def test_rejects_settings_before_simulating(
    self, settings: dict[str, float], error: type[Exception], message: str
  ) -> None:
    """Settings that give no calibration fail before the first simulation, which can take minutes."""
    calls: list[FloatArray] = []
    arguments = {"n_items": 3, "r_max": 0.2} | settings

    with pytest.raises(error, match=message):
      calibrate(calls.append, **arguments)  # ty: ignore[invalid-argument-type]

    assert calls == []

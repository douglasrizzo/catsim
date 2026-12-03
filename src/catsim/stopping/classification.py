"""Stop a classification test once the responses place the examinee on one side of a cut score."""

from __future__ import annotations

import math
from dataclasses import KW_ONLY, dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, override

import numpy
from irtlib import irt
from scipy.special import ndtr

from .base import BaseStopper, _remaining

if TYPE_CHECKING:
  from irtlib.typing import FloatArray

  from ..context import StepContext


class Classification(StrEnum):
  """The side of a cut score on which a classification stopper places the examinee.

  As a ``StrEnum``, each member equals its string value, ``"below_cut"`` or ``"above_cut"``.

  Attributes
  ----------
  BELOW_CUT : str
      Below the cut score, such as a non-master or a fail.
  ABOVE_CUT : str
      Above the cut score, such as a master or a pass.
  """

  BELOW_CUT = "below_cut"
  ABOVE_CUT = "above_cut"


# Finkelman's (2008) thresholds lie in (0.5, 1]: at one half or below, a decision could be curtailed
# while the opposite one is as likely.
_MIN_GAMMA = 0.5


def _check_region(cut_score: float, indifference: float) -> None:
  """Raise a ValueError unless the cut score is finite and the indifference half-width positive and finite."""
  # written so that NaN fails the checks too; an infinite point would make every statistic NaN
  if not math.isfinite(cut_score):
    msg = f"cut_score must be finite, got {cut_score}"
    raise ValueError(msg)
  if not 0 < indifference < math.inf:
    msg = f"indifference must be positive and finite, got {indifference}"
    raise ValueError(msg)


def _log_likelihoods(context: StepContext, points: tuple[float, ...]) -> FloatArray:
  """Return the log-likelihood of the context's responses at each point, 0 before any response."""
  items = context.item_bank.get_items(context.administered_items)
  return irt.log_likelihood(numpy.array(points), [context.responses], items)[0]


@dataclass(frozen=True)
class SPRTStopper(BaseStopper):
  r"""Stop once the sequential probability ratio test places the examinee on one side of a cut score.

  The test compares the likelihood of the responses at the two ends of an indifference region around
  the cut score, and stops once their ratio reaches one of Wald's bounds, which the two error rates
  set. It reads only the administered items and the responses, so any estimator suits it.
  :meth:`classify` gives the side of the cut, also for a test that a length cap ended first. An
  examinee near the cut score may never be classified, so pair it with a
  :class:`~catsim.stopping.MaxLengthStopper` in a :class:`~catsim.stopping.StopRule`.

  Parameters
  ----------
  cut_score : float
      Cut score :math:`\theta_c`, the ability that separates the two classifications. Must be finite.
  indifference : float, optional
      Half-width :math:`\delta` of the indifference region around the cut score. Must be positive and
      finite. Default is 0.2.
  alpha : float, optional
      Nominal probability of classifying above the cut an examinee at :math:`\theta_c - \delta`.
      Default is 0.05.
  beta : float, optional
      Nominal probability of classifying below the cut an examinee at :math:`\theta_c + \delta`.
      Default is 0.05.

  Raises
  ------
  ValueError
      If `cut_score` is not finite, `indifference` is not positive and finite, or `alpha` and `beta`
      are not positive with a sum below 1.

  Notes
  -----
  For full algorithmic details, see :doc:`/api/techniques/stopping/sprt-stopper`.

  Examples
  --------
  Fifteen correct responses to items of discrimination 1 at the cut score reach the upper bound:

  >>> import numpy
  >>> from catsim import StepContext
  >>> from irtlib import ItemBank
  >>> from catsim.stopping import SPRTStopper
  >>> stopper = SPRTStopper(cut_score=0.0)
  >>> bank = ItemBank(numpy.tile([1.0, 0.0, 0.0, 1.0], (20, 1)))
  >>> context = StepContext(
  ...   item_bank=bank, rng=numpy.random.default_rng(0), administered_items=tuple(range(15)), responses=(True,) * 15
  ... )
  >>> round(stopper.log_likelihood_ratio(context), 3), round(stopper.upper, 3)
  (3.0, 2.944)
  >>> stopper.stop(context), stopper.classify(context)
  (True, <Classification.ABOVE_CUT: 'above_cut'>)
  """

  cut_score: float
  indifference: float = 0.2
  alpha: float = 0.05
  beta: float = 0.05

  def __post_init__(self) -> None:
    """Validate the cut score, the indifference region and the error rates."""
    _check_region(self.cut_score, self.indifference)
    # a sum below 1 puts the lower bound below 0 and the upper one above it; NaN fails too
    if not (self.alpha > 0 and self.beta > 0 and self.alpha + self.beta < 1):
      msg = f"alpha and beta must be positive with a sum below 1, got {self.alpha} and {self.beta}"
      raise ValueError(msg)

  @property
  def upper(self) -> float:
    """Return Wald's upper bound of the log-likelihood ratio, at which the test classifies above the cut."""
    return math.log((1 - self.beta) / self.alpha)

  @property
  def lower(self) -> float:
    """Return Wald's lower bound of the log-likelihood ratio, at which the test classifies below the cut."""
    return math.log(self.beta / (1 - self.alpha))

  def log_likelihood_ratio(self, context: StepContext) -> float:
    r"""Return the log-likelihood ratio of the responses at the upper and the lower end of the indifference region.

    Parameters
    ----------
    context : StepContext
        The session, of which only the administered items and the responses are read.

    Returns
    -------
    float
        The log-likelihood of the responses at :math:`\theta_c + \delta` minus that at
        :math:`\theta_c - \delta`: positive when the responses favor the upper end, 0 before any
        response.
    """
    at_lower, at_upper = _log_likelihoods(
      context, (self.cut_score - self.indifference, self.cut_score + self.indifference)
    )
    return float(at_upper - at_lower)

  @override
  def stop(self, context: StepContext) -> bool:
    """Return whether the log-likelihood ratio has reached either bound.

    Parameters
    ----------
    context : StepContext
        The session to check.

    Returns
    -------
    bool
        True if the log-likelihood ratio is at least :attr:`upper` or at most :attr:`lower`, False
        otherwise.
    """
    statistic = self.log_likelihood_ratio(context)
    return statistic >= self.upper or statistic <= self.lower

  def classify(self, context: StepContext) -> Classification:
    """Return the side of the cut score that the responses favor.

    Once the log-likelihood ratio reaches a bound, it is the side that bound decides. For a test
    that ends with neither bound reached, as at a length cap, it is the side the ratio leans to.
    The bounds lie on either side of 0, so both come down to the sign of the ratio.

    Parameters
    ----------
    context : StepContext
        The session to classify, such as a finished session's ``engine.context(session)``.

    Returns
    -------
    Classification
        ``ABOVE_CUT`` if the log-likelihood ratio is positive, ``BELOW_CUT`` otherwise.
    """
    return Classification.ABOVE_CUT if self.log_likelihood_ratio(context) > 0 else Classification.BELOW_CUT


@dataclass(frozen=True)
class GLRStopper(BaseStopper):
  r"""Stop once a generalized likelihood ratio at the current estimate places the examinee on one side of a cut score.

  Two statistics compare the likelihood of the responses at the estimate ``theta`` with that at each
  end of an indifference region around the cut score, and the test stops once either reaches the
  threshold. The method takes ``theta`` to be the maximum-likelihood estimate, so pair the stopper
  with an ML estimator. :meth:`classify` gives the side of the cut, also for a test that a length cap
  ended.

  Parameters
  ----------
  cut_score : float
      Cut score :math:`\theta_c`, the ability that separates the two classifications. Must be finite.
  indifference : float, optional
      Half-width :math:`\delta` of the indifference region around the cut score. Must be positive and
      finite. Default is 0.2.
  alpha : float, optional
      Sets the default threshold, :math:`\log(1/\alpha)`, and nothing else: with one threshold for both
      decisions, it sets neither error rate. Must be in (0, 1). Default is 0.05.
  threshold : float or None, optional
      Threshold of both statistics, in place of the one from `alpha`. Must be positive and finite.
      Default is None.

  Raises
  ------
  ValueError
      If `cut_score` is not finite, `indifference` is not positive and finite, `alpha` is not in
      (0, 1), or `threshold` is not positive and finite.

  Notes
  -----
  For full algorithmic details, see :doc:`/api/techniques/stopping/glr-stopper`.

  Examples
  --------
  Fifteen of twenty items of discrimination 1 at the cut score answered correctly put the
  maximum-likelihood estimate at log 3:

  >>> import math
  >>> import numpy
  >>> from catsim import StepContext
  >>> from irtlib import ItemBank
  >>> from catsim.stopping import GLRStopper
  >>> stopper = GLRStopper(cut_score=0.0)
  >>> bank = ItemBank(numpy.tile([1.0, 0.0, 0.0, 1.0], (20, 1)))
  >>> context = StepContext(
  ...   item_bank=bank,
  ...   rng=numpy.random.default_rng(0),
  ...   administered_items=tuple(range(20)),
  ...   responses=(True,) * 15 + (False,) * 5,
  ...   theta=math.log(3),
  ... )
  >>> [round(statistic, 3) for statistic in stopper.statistics(context)], round(stopper.stopping_threshold, 3)
  ([3.716, -inf], 2.996)
  >>> stopper.stop(context), stopper.classify(context)
  (True, <Classification.ABOVE_CUT: 'above_cut'>)
  """

  cut_score: float
  indifference: float = 0.2
  alpha: float = 0.05
  threshold: float | None = None

  def __post_init__(self) -> None:
    """Validate the cut score, the indifference region, the error rate and the threshold."""
    _check_region(self.cut_score, self.indifference)
    # written so that NaN fails the checks too
    if not 0 < self.alpha < 1:
      msg = f"alpha must be in (0, 1), got {self.alpha}"
      raise ValueError(msg)
    # an infinite threshold would make a stopper that never holds
    if self.threshold is not None and not 0 < self.threshold < math.inf:
      msg = f"threshold must be positive and finite, got {self.threshold}"
      raise ValueError(msg)

  @property
  def stopping_threshold(self) -> float:
    """Return the threshold both statistics are compared with: `threshold`, or the one from `alpha`."""
    return self.threshold if self.threshold is not None else math.log(1 / self.alpha)

  def statistics(self, context: StepContext) -> tuple[float, float]:
    r"""Return the statistics for classifying above and below the cut, ``-inf`` where one is not defined.

    Inside the indifference region both are defined, and either can reach the threshold.

    Parameters
    ----------
    context : StepContext
        The session, of which the administered items, the responses and the estimate ``theta`` are
        read; a context built by hand must set ``theta``.

    Returns
    -------
    tuple[float, float]
        The log-likelihood of the responses at ``theta`` minus that at :math:`\theta_c - \delta`,
        if ``theta`` is above that point, and minus that at :math:`\theta_c + \delta`, if
        ``theta`` is below that one.
    """
    theta, lower, upper = context.theta, self.cut_score - self.indifference, self.cut_score + self.indifference
    at_theta, at_lower, at_upper = _log_likelihoods(context, (theta, lower, upper))
    above = float(at_theta - at_lower) if theta > lower else -math.inf
    below = float(at_theta - at_upper) if theta < upper else -math.inf
    return above, below

  def _decision(self, context: StepContext) -> Classification | None:
    """Return the side whose statistic reaches the threshold, above the cut if both do, or None."""
    above, below = self.statistics(context)
    if above >= self.stopping_threshold:
      return Classification.ABOVE_CUT
    if below >= self.stopping_threshold:
      return Classification.BELOW_CUT
    return None

  @override
  def stop(self, context: StepContext) -> bool:
    """Return whether either statistic has reached the threshold.

    Parameters
    ----------
    context : StepContext
        The session to check.

    Returns
    -------
    bool
        True if a statistic is at least :attr:`stopping_threshold`, False otherwise.
    """
    return self._decision(context) is not None

  def classify(self, context: StepContext) -> Classification:
    """Return the side of the cut score on which the session is classified.

    Once a statistic reaches the threshold, it is that statistic's side, above the cut if both do.
    For a test that ends with neither, as at a length cap, it is the side of the cut on which the
    estimate ``theta`` lies.

    Parameters
    ----------
    context : StepContext
        The session to classify, such as a finished session's ``engine.context(session)``.

    Returns
    -------
    Classification
        The side that a statistic at the threshold decides; otherwise ``ABOVE_CUT`` if ``theta`` is
        above the cut score, ``BELOW_CUT`` if not.
    """
    decision = self._decision(context)
    if decision is not None:
      return decision
    return Classification.ABOVE_CUT if context.theta > self.cut_score else Classification.BELOW_CUT


@dataclass(frozen=True)
class StochasticCurtailmentStopper(BaseStopper):
  r"""Stop the truncated SPRT early once its decision at the maximum length is settled or likely enough.

  The stopper holds where the SPRT with the same settings does, at `max_items` items, and before
  that once the decision the midpoint of the SPRT's bounds forces there is likely enough to agree
  with the interim one. The items to come are the most informative remaining ones at the estimate
  ``theta``.

  Parameters
  ----------
  cut_score, indifference, alpha, beta
      As for :class:`SPRTStopper`.
  max_items : int
      Maximum test length, at which the decision is forced. Keyword-only and required; must be at
      least 1.
  gamma_above : float, optional
      Agreement probability at which an interim decision above the cut stops the test, in (0.5, 1].
      Default is 0.975.
  gamma_below : float, optional
      Agreement probability at which an interim decision below the cut stops the test, in (0.5, 1].
      Default is 0.975.

  Raises
  ------
  ValueError
      If `max_items` is below 1, a threshold is not in (0.5, 1], or as for :class:`SPRTStopper`.

  Notes
  -----
  For full algorithmic details, see :doc:`/api/techniques/stopping/stochastic-curtailment-stopper`.

  Examples
  --------
  On items of discrimination 1 at the cut score, each correct response adds 0.2 to the
  log-likelihood ratio and each incorrect one takes 0.2 away. Six correct responses and one
  incorrect one put it at 1.0, short of the SPRT's bound, with ten items to come:

  >>> import numpy
  >>> from catsim import StepContext
  >>> from irtlib import ItemBank
  >>> from catsim.stopping import StochasticCurtailmentStopper
  >>> stopper = StochasticCurtailmentStopper(cut_score=0.0, max_items=17)
  >>> bank = ItemBank(numpy.tile([1.0, 0.0, 0.0, 1.0], (30, 1)))
  >>> context = StepContext(
  ...   item_bank=bank,
  ...   rng=numpy.random.default_rng(0),
  ...   administered_items=tuple(range(7)),
  ...   responses=(True,) * 6 + (False,),
  ... )
  >>> round(stopper.agreement_probability(context), 4), stopper.stop(context), stopper.classify(context)
  (0.8984, False, <Classification.ABOVE_CUT: 'above_cut'>)
  """

  cut_score: float
  indifference: float = 0.2
  alpha: float = 0.05
  beta: float = 0.05
  _: KW_ONLY
  max_items: int
  gamma_above: float = 0.975
  gamma_below: float = 0.975
  # the SPRT with the same settings, derived from them: it checks them and decides at its bounds
  _sprt: SPRTStopper = field(init=False, repr=False, compare=False)

  def __post_init__(self) -> None:
    """Validate the SPRT's parameters, the maximum length and the thresholds."""
    object.__setattr__(self, "_sprt", SPRTStopper(self.cut_score, self.indifference, self.alpha, self.beta))
    if self.max_items < 1:
      msg = f"max_items must be at least 1, got {self.max_items}"
      raise ValueError(msg)
    # written so that NaN fails the check too
    if not (_MIN_GAMMA < self.gamma_above <= 1 and _MIN_GAMMA < self.gamma_below <= 1):
      msg = f"gamma_above and gamma_below must be in (0.5, 1], got {self.gamma_above} and {self.gamma_below}"
      raise ValueError(msg)

  @property
  def midpoint(self) -> float:
    """Return the midpoint of the SPRT's bounds, which decides the interim and the forced classification."""
    # the log of a ratio of products rather than the mean of the two bounds, so that it is exactly 0
    # when alpha equals beta
    return 0.5 * math.log((1 - self.beta) * self.beta / (self.alpha * (1 - self.alpha)))

  def log_likelihood_ratio(self, context: StepContext) -> float:
    r"""Return the SPRT's log-likelihood ratio of the responses, as :meth:`SPRTStopper.log_likelihood_ratio` does.

    Parameters
    ----------
    context : StepContext
        The session, of which only the administered items and the responses are read.

    Returns
    -------
    float
        The log-likelihood of the responses at :math:`\theta_c + \delta` minus that at
        :math:`\theta_c - \delta`, 0 before any response.
    """
    return self._sprt.log_likelihood_ratio(context)

  def classify(self, context: StepContext) -> Classification:
    """Return the interim decision, which after `max_items` items is the forced one.

    Parameters
    ----------
    context : StepContext
        The session to classify, such as a finished session's ``engine.context(session)``.

    Returns
    -------
    Classification
        ``ABOVE_CUT`` if the log-likelihood ratio is at least :attr:`midpoint`, ``BELOW_CUT``
        otherwise.
    """
    above = self.log_likelihood_ratio(context) >= self.midpoint
    return Classification.ABOVE_CUT if above else Classification.BELOW_CUT

  def agreement_probability(self, context: StepContext) -> float:
    """Return the probability that the decision forced at `max_items` items agrees with the interim one.

    It is the normal approximation over the items to come, the smaller of its values at the two ends
    of the indifference region.

    Parameters
    ----------
    context : StepContext
        The session to check, with ``theta`` the estimate at which the items to come are chosen.

    Returns
    -------
    float
        The probability, 1 when no item is to come.
    """
    items = self._to_come(context)
    return self._agreement(self.log_likelihood_ratio(context), items, self._increments(items))

  def _to_come(self, context: StepContext) -> FloatArray:
    """Return the items to come: the most informative remaining ones at the estimate, up to `max_items`."""
    # Finkelman (2008) chose them so for selection by information at the current estimate
    candidates = _remaining(context)
    to_come = max(self.max_items - len(context.administered_items), 0)
    item_bank = context.item_bank
    information = irt.information(context.theta, item_bank.get_items(candidates))
    return item_bank.get_items(candidates[numpy.argsort(-information, kind="stable")[:to_come]])

  def _increments(self, items: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return each item's change of the statistic after a correct and after an incorrect response."""
    lower, upper = self.cut_score - self.indifference, self.cut_score + self.indifference
    # from the logits, so an item whose probability rounds to 0 or 1 at both points gives finite ratios
    log_p_upper, log_q_upper = irt.log_response_probabilities(upper, items)
    log_p_lower, log_q_lower = irt.log_response_probabilities(lower, items)
    return log_p_upper - log_p_lower, log_q_upper - log_q_lower

  def _agreement(self, statistic: float, items: FloatArray, increments: tuple[FloatArray, FloatArray]) -> float:
    """Return the agreement probability of the statistic over the items to come, the smaller at the two points."""
    if len(items) == 0:
      return 1.0
    above = statistic >= self.midpoint
    correct, incorrect = increments
    probabilities = []
    for theta in (self.cut_score - self.indifference, self.cut_score + self.indifference):
      probability = irt.icc(theta, items)
      means = probability * correct + (1 - probability) * incorrect
      variances = probability * correct**2 + (1 - probability) * incorrect**2 - means**2
      mean, sd = statistic + float(means.sum()), math.sqrt(max(float(variances.sum()), 0.0))
      if sd == 0:
        probabilities.append(1.0 if (mean >= self.midpoint) == above else 0.0)
        continue
      z = (self.midpoint - mean) / sd
      probabilities.append(float(ndtr(-z) if above else ndtr(z)))
    return min(probabilities)

  @override
  def stop(self, context: StepContext) -> bool:
    """Return whether the SPRT stops, the test is at `max_items`, or the forced decision is settled or likely enough.

    An empty bank does not by itself stop the test before `max_items` items: the engine ends such a
    session.

    Parameters
    ----------
    context : StepContext
        The session to check.

    Returns
    -------
    bool
        True if the SPRT with the same settings stops, `max_items` items have been administered, or,
        with the ratio off the midpoint and items left in the bank, no responses to the items to come
        could change the forced decision or the agreement probability is at least the interim
        decision's threshold; False otherwise.
    """
    if self._sprt.stop(context) or len(context.administered_items) >= self.max_items:
      return True
    statistic = self.log_likelihood_ratio(context)
    items = self._to_come(context)
    # Finkelman's Equations 11 and 12 never curtail a statistic at the midpoint
    if len(items) == 0 or statistic == self.midpoint:
      return False
    above = statistic > self.midpoint
    increments = self._increments(items)
    correct, incorrect = increments
    # a correct response raises the statistic and an incorrect one lowers it, so the forced decision
    # is settled if the responses least favorable to the interim decision leave it unchanged
    least_favorable = statistic + float(incorrect.sum() if above else correct.sum())
    if (least_favorable >= self.midpoint) == above:
      return True
    return self._agreement(statistic, items, increments) >= (self.gamma_above if above else self.gamma_below)

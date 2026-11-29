"""Plots of CAT sessions, item exposure and simulation results, drawn with matplotlib.

The module needs matplotlib, which the plot extra installs: ``pip install 'catsim[plot]'``. Each
function takes its data first, as plain catsim objects, and its options as keyword-only arguments,
draws on the ``ax`` it is given or on the axes of a new figure, and returns the axes it drew on
(ADR-0022). The plots of items and item sets, such as their characteristic and information curves,
and of one examinee's likelihood are irtlib's, in :py:mod:`irtlib.plot`, which the extra also
installs.

Plots label items by their names in the item bank (ADR-0004), drawn as given: a dollar sign in a
name does not start mathtext. An x axis with one tick per item names each item while it has at most
30, the most names that stay apart at matplotlib's default figure width; a longer one ticks whole
numbers, as each function's description says.

Plots follow the matplotlib style, set with ``plt.style.use`` or ``plt.style.context``: its fonts,
colours, title size and grid. matplotlib fixes most of an axes' look when the axes are made, so
make ``ax`` under the style the plot should take.

A plot that takes a ``label`` draws one run in the next colour of the axes: drawing several on the
same axes, each with its ``label``, and calling ``ax.legend()`` compares them. A plot that compares
estimates with true abilities raises ValueError for a result without them, before any figure is
created.
"""

from collections.abc import Sequence

import numpy

try:
  import matplotlib.pyplot as plt
  from matplotlib.axes import Axes
  from matplotlib.colors import to_rgba
  from matplotlib.ticker import MaxNLocator
except ImportError as error:
  _missing = "catsim.plot needs matplotlib; install it with: pip install 'catsim[plot]'"
  raise ImportError(_missing) from error

from irtlib import ItemBank
from irtlib.typing import FloatArray, IntArray

from . import metrics
from .checks import _check_in_bank
from .session import Session
from .simulation import SimulationResult

# The most items an x axis names, one tick each: at matplotlib's default figure width, more names overlap.
_MAX_NAMED_TICKS = 30


def _prepare_axes(ax: Axes | None, title: str | None) -> Axes:
  """Return ``ax``, or the axes of a new figure, with ``title`` set when one is given."""
  if ax is None:
    _, ax = plt.subplots()
  if title is not None:
    ax.set_title(title)
  return ax


def _cycle_color(index: int) -> tuple[float, float, float, float]:
  """Return the ``index``-th colour of the current style's cycle, as RGBA."""
  # matplotlib looks a reference such as "C1" up when the figure is drawn, so a figure drawn after its style ended would
  # take another style's colour.
  return to_rgba(f"C{index}")


def _label_items(ax: Axes, positions: IntArray, names: Sequence[str]) -> None:
  """Tick the x axis at ``positions`` with the ``names`` of the items there, or at whole numbers if there are too many.

  Names are drawn as given, vertically so that long ones fit. With more than ``_MAX_NAMED_TICKS`` names, matplotlib
  picks the ticks among the whole numbers, which also holds in a view zoomed in to a few positions.
  """
  if len(names) <= _MAX_NAMED_TICKS:
    ax.set_xticks(positions, names, rotation=90, parse_math=False)
  else:
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


# The item parameter each value of item_exposure's ``par`` reads: its column in the item matrix and the axis label.
_ITEM_PARAMETERS = {
  "a": (0, "Item discrimination"),
  "b": (1, "Item difficulty"),
  "c": (2, "Item guessing parameter"),
  "d": (3, "Item upper asymptote"),
}


def item_exposure(  # noqa: PLR0913 - the rates and their bank, two views (par, hist), and every plot's ax, title, label
  exposure_rates: FloatArray,
  item_bank: ItemBank,
  *,
  par: str | None = None,
  hist: bool = False,
  ax: Axes | None = None,
  title: str | None = None,
  label: str | None = None,
) -> Axes:
  """Plot the items' exposure rates: from the most to the least exposed, against an item parameter, or as a histogram.

  By default the items are sorted from the most to the least exposed, which shows how evenly a run
  uses its bank and where an exposure cap holds the rates; the x axis names each item, or counts them
  in a bank of more than 30 items. With ``par``, each item is a point at its value of that
  parameter, which shows which items a selector favours. With ``hist=True``, the plot counts the
  items in each range of exposure rates.

  .. plot::
      :caption: The exposure rates of a simulation, sorted and against the item difficulty.

      import matplotlib.pyplot as plt
      import numpy
      from catsim import CatEngine, simulate
      from irtlib import ItemBank
      from catsim import plot
      from catsim.estimation import EAPEstimator
      from catsim.initialization import FixedPointInitializer
      from catsim.selection import MaxInfoSelector
      from catsim.stopping import MaxLengthStopper, StandardErrorStopper, StopRule

      engine = CatEngine(
          ItemBank.generate(100, rng=0),
          FixedPointInitializer(0.0),
          MaxInfoSelector(),
          EAPEstimator(),
          StopRule(StandardErrorStopper(0.4), MaxLengthStopper(20)),
      )
      result = simulate(engine, true_thetas=numpy.random.default_rng(1).normal(0, 1, 200), rng=0)
      fig, axes = plt.subplots(2, 1, figsize=(7, 10))
      rates = result.exposure_rates().value
      plot.item_exposure(rates, result.item_bank, ax=axes[0])
      plot.item_exposure(rates, result.item_bank, par="b", ax=axes[1])
      plt.tight_layout()
      plt.show()

  Parameters
  ----------
  exposure_rates : numpy.ndarray
      The exposure rate of each item, in item bank order, such as the value of a
      :class:`~catsim.SimulationResult`'s :meth:`~catsim.SimulationResult.exposure_rates`.
  item_bank : ItemBank
      The item bank the rates belong to, which holds the items' names and parameters.
  par : str or None, optional
      The item parameter to plot the rates against: ``"a"``, ``"b"``, ``"c"`` or ``"d"``. Default is
      None, which sorts the items from the most to the least exposed.
  hist : bool, optional
      Whether to draw a histogram of the rates. Default is False.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.
  label : str or None, optional
      The rates' label, for a legend. Default is None, which sets none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the plot is on.

  Raises
  ------
  ValueError
      If ``exposure_rates`` is not one rate per item of ``item_bank``, ``par`` is not one of
      ``"a"``, ``"b"``, ``"c"`` and ``"d"``, or ``par`` is given with ``hist=True``; always before
      any figure is created.
  """
  exposure_rates = numpy.asarray(exposure_rates, dtype=float)
  _check_exposure_inputs(exposure_rates, item_bank, par, hist=hist)
  ax = _prepare_axes(ax, title)

  if hist:
    ax.hist(exposure_rates, max(len(exposure_rates) // 10, 3), label=label)
    ax.set_xlabel("Exposure rate")
    ax.set_ylabel("Items")
    return ax

  if par is None:
    order = numpy.argsort(-exposure_rates, kind="stable")
    ranks = numpy.arange(1, item_bank.n_items + 1)
    ax.plot(ranks, exposure_rates[order], drawstyle="steps-mid", label=label)
    _label_items(ax, ranks, [item_bank.names[item] for item in order])
    ax.set_xlabel("Items, from the most to the least exposed")
  else:
    column, xlabel = _ITEM_PARAMETERS[par]
    ax.plot(item_bank.items[:, column], exposure_rates, "o", label=label)
    ax.set_xlabel(xlabel)
  ax.set_ylabel("Exposure rate")
  return ax


def _check_exposure_inputs(exposure_rates: FloatArray, item_bank: ItemBank, par: str | None, *, hist: bool) -> None:
  """Raise ValueError for inputs of :func:`item_exposure` that cannot give a true plot."""
  if exposure_rates.shape != (item_bank.n_items,):
    msg = (
      f"exposure_rates has shape {exposure_rates.shape}; there must be one exposure rate per item of the bank "
      f"({item_bank.n_items})"
    )
    raise ValueError(msg)
  if par is None:
    return
  if par not in _ITEM_PARAMETERS:
    msg = f"Unsupported parameter {par!r} for 'par'. Supported parameters are: {', '.join(_ITEM_PARAMETERS)}."
    raise ValueError(msg)
  if hist:
    msg = f"A histogram of exposure rates has no parameter axis: pass par={par!r} or hist=True, not both."
    raise ValueError(msg)


def session_progress(
  session: Session,
  item_bank: ItemBank,
  *,
  true_theta: float | None = None,
  ax: Axes | None = None,
  title: str | None = None,
) -> Axes:
  r"""Plot how a session's ability estimate and its standard error change as items are administered.

  The x axis counts the items administered. While the session has at most 30 items, its ticks name
  the item given at each step instead, and the initial estimate, at 0, has none, so a session with
  no items has no ticks. The y axis shows the ability estimate after each response, with a band of
  one standard error on each side: the error each estimate was recorded with, the one
  precision-based stoppers judge. An infinite standard error, such as the initial estimate's, leaves
  the band out. The difficulty of each administered item and, when it is given, the true ability
  share the axis.

  .. plot::
      :caption: One simulated session: the ability estimate after each item, with its standard error.

      import matplotlib.pyplot as plt
      import numpy
      from catsim import CatEngine, simulate
      from irtlib import ItemBank
      from catsim import plot
      from catsim.estimation import MLEstimator
      from catsim.initialization import UniformInitializer
      from catsim.selection import MaxInfoSelector
      from catsim.stopping import MaxLengthStopper, StandardErrorStopper, StopRule

      engine = CatEngine(
          ItemBank.generate(100, rng=0),
          UniformInitializer(),
          MaxInfoSelector(),
          MLEstimator(),
          StopRule(StandardErrorStopper(0.4), MaxLengthStopper(20)),
      )
      true_thetas = numpy.random.default_rng(1).normal(0, 1, 10)
      result = simulate(engine, true_thetas=true_thetas, rng=0)
      fig, ax = plt.subplots(figsize=(8, 5))
      plot.session_progress(result.sessions[0], result.item_bank, true_theta=result.true_thetas[0], ax=ax)
      plt.show()

  Parameters
  ----------
  session : Session
      The session to plot, such as an entry of ``SimulationResult.sessions``.
  item_bank : ItemBank
      The item bank the session's items come from.
  true_theta : float or None, optional
      The examinee's true ability, drawn as a horizontal line, such as an entry of
      ``SimulationResult.true_thetas``. Default is None, which draws none.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the plot is on.

  Raises
  ------
  ValueError
      If an administered item is not an item of ``item_bank``, before any figure is created.
  """
  # The session checked its indices when it was built, but it does not know the bank.
  _check_in_bank("administered_items", session.administered_items, item_bank.n_items)
  administered = numpy.asarray(session.administered_items, dtype=int)
  difficulties = item_bank.difficulty[administered]
  thetas = numpy.array(session.theta_history)
  ses = numpy.array([estimate.se for estimate in session.estimates])
  xs = numpy.arange(len(thetas))
  finite = numpy.isfinite(ses)
  ax = _prepare_axes(ax, title)

  estimate_color, difficulty_color = _cycle_color(0), _cycle_color(1)
  ax.plot(xs, thetas, marker=".", color=estimate_color, label=r"Ability estimate $\hat{\theta}$")
  ax.fill_between(
    xs[finite],
    (thetas - ses)[finite],
    (thetas + ses)[finite],
    color=estimate_color,
    alpha=0.2,
    label=r"$\hat{\theta} \pm SE$",
  )
  ax.plot(xs[1:], difficulties, "o", color=difficulty_color, label="Item difficulty")
  if true_theta is not None:
    ax.axhline(true_theta, color="black", linestyle="--", label=r"True ability $\theta$")

  ax.set_xlabel("Items administered")
  _label_items(ax, xs[1:], [item_bank.names[item] for item in session.administered_items])
  ax.set_ylabel(r"$\theta$")
  ax.legend(loc="best")
  return ax


# The metrics of a simulation run that metric_by_ability can plot, each with its axis label. metric_by_length plots the
# first four.
_METRICS = {
  "bias": r"Bias of $\hat{\theta}$",
  "mse": r"MSE of $\hat{\theta}$",
  "rmse": r"RMSE of $\hat{\theta}$",
  "se": r"Mean standard error of $\hat{\theta}$",
  "test_length": "Mean test length",
  "overlap_rate": "Test overlap rate",
}
_METRICS_BY_LENGTH = ("bias", "mse", "rmse", "se")


def _check_metric(metric: str, supported: Sequence[str]) -> None:
  """Raise ValueError unless ``metric`` is one of ``supported``."""
  if metric not in supported:
    msg = f"Unsupported metric {metric!r}. Supported metrics are: {', '.join(supported)}."
    raise ValueError(msg)


def metric_by_ability(
  result: SimulationResult,
  metric: str = "rmse",
  *,
  levels: bool = False,
  ax: Axes | None = None,
  title: str | None = None,
  label: str | None = None,
) -> Axes:
  r"""Plot a run's metric in each decile of the true ability, or at each distinct true ability, with its error bars.

  Each point is a group's metric at its mean true ability, from the result's
  :meth:`~catsim.SimulationResult.deciles`, or with ``levels=True`` from its
  :meth:`~catsim.SimulationResult.ability_levels`, which suits designs of a few fixed abilities. The
  bars span one Monte Carlo standard error on each side, and the bias gets a line at 0.

  .. plot::
      :caption: The RMSE in each decile of the true ability, for two selectors.

      import matplotlib.pyplot as plt
      import numpy
      from catsim import CatEngine, simulate
      from irtlib import ItemBank
      from catsim import plot
      from catsim.estimation import EAPEstimator
      from catsim.initialization import FixedPointInitializer
      from catsim.selection import MaxInfoSelector, RandomesqueSelector
      from catsim.stopping import MaxLengthStopper, StandardErrorStopper, StopRule

      item_bank = ItemBank.generate(100, rng=0)
      true_thetas = numpy.random.default_rng(1).normal(0, 1, 300)
      stopper = StopRule(StandardErrorStopper(0.4), MaxLengthStopper(20))
      fig, ax = plt.subplots()
      for name, selector in [("Maximum information", MaxInfoSelector()), ("Randomesque", RandomesqueSelector(5))]:
          engine = CatEngine(item_bank, FixedPointInitializer(0.0), selector, EAPEstimator(), stopper)
          result = simulate(engine, true_thetas=true_thetas, rng=2)
          plot.metric_by_ability(result, "rmse", ax=ax, label=name)
      ax.legend()
      plt.show()

  Parameters
  ----------
  result : SimulationResult
      The run, with its examinees' true abilities.
  metric : str, optional
      The metric: ``"bias"``, ``"mse"``, ``"rmse"``, ``"se"`` (the mean standard error),
      ``"test_length"`` or ``"overlap_rate"``. Default is ``"rmse"``.
  levels : bool, optional
      Whether to group the sessions by distinct true ability rather than by decile. Default is False.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.
  label : str or None, optional
      The run's label, for a legend. Default is None, which sets none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the plot is on.

  Raises
  ------
  ValueError
      If ``metric`` is not one of the metrics above, or the result has no true abilities, before any
      figure is created.
  """
  _check_metric(metric, tuple(_METRICS))
  table = result.ability_levels() if levels else result.deciles()
  ax = _prepare_axes(ax, title)
  ax.errorbar(table["true_theta"], table[metric], yerr=table[f"{metric}_mc_se"], marker="o", capsize=2, label=label)
  if metric == "bias":
    ax.axhline(0, color="black", linewidth=0.8)
  ax.set_xlabel(r"True ability $\theta$")
  ax.set_ylabel(_METRICS[metric])
  return ax


def metric_by_length(
  result: SimulationResult,
  metric: str = "rmse",
  *,
  ax: Axes | None = None,
  title: str | None = None,
  label: str | None = None,
) -> Axes:
  r"""Plot a run's metric after each number of items administered, with a band of one Monte Carlo standard error.

  Every session counts after every number of items: one that stopped earlier counts at its final
  estimate, so a variable-length run is not judged on its longest tests alone. The metric is the
  bias, MSE or RMSE of the estimates, which need the true abilities, or their mean standard error.

  .. plot::
      :caption: The RMSE and the mean standard error after each item.

      import matplotlib.pyplot as plt
      import numpy
      from catsim import CatEngine, simulate
      from irtlib import ItemBank
      from catsim import plot
      from catsim.estimation import EAPEstimator
      from catsim.initialization import FixedPointInitializer
      from catsim.selection import MaxInfoSelector
      from catsim.stopping import MaxLengthStopper, StandardErrorStopper, StopRule

      engine = CatEngine(
          ItemBank.generate(100, rng=0),
          FixedPointInitializer(0.0),
          MaxInfoSelector(),
          EAPEstimator(),
          StopRule(StandardErrorStopper(0.4), MaxLengthStopper(20)),
      )
      result = simulate(engine, true_thetas=numpy.random.default_rng(1).normal(0, 1, 300), rng=2)
      ax = plot.metric_by_length(result, "rmse", label="RMSE")
      plot.metric_by_length(result, "se", ax=ax, label="Mean standard error")
      ax.set_ylabel(r"Error of $\hat{\theta}$")
      ax.legend()
      plt.show()

  Parameters
  ----------
  result : SimulationResult
      The run.
  metric : str, optional
      The metric: ``"bias"``, ``"mse"``, ``"rmse"`` or ``"se"`` (the mean standard error). Default
      is ``"rmse"``.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.
  label : str or None, optional
      The run's label, for a legend. Default is None, which sets none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the plot is on.

  Raises
  ------
  ValueError
      If ``metric`` is not one of the metrics above, or is the bias, MSE or RMSE of a result without
      true abilities, before any figure is created.
  """
  _check_metric(metric, _METRICS_BY_LENGTH)
  thetas, ses = _estimates_by_length(result)
  if metric == "se":
    values = [metrics.mean(column) for column in ses.T]
  else:
    true_thetas = result.true_thetas
    if true_thetas is None:
      msg = f"the {metric} needs the examinees' true abilities, and this result has none"
      raise ValueError(msg)
    function = {"bias": metrics.bias, "mse": metrics.mse, "rmse": metrics.rmse}[metric]
    values = [function(true_thetas, column) for column in thetas.T]
  lengths = numpy.arange(1, thetas.shape[1] + 1)
  value = numpy.array([metric_.value for metric_ in values], dtype=float)
  mc_se = numpy.array([metric_.mc_se for metric_ in values], dtype=float)
  ax = _prepare_axes(ax, title)
  (line,) = ax.plot(lengths, value, label=label)
  ax.fill_between(lengths, value - mc_se, value + mc_se, color=line.get_color(), alpha=0.2, linewidth=0)
  ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
  ax.set_xlabel("Items administered")
  ax.set_ylabel(_METRICS[metric])
  return ax


def _estimates_by_length(result: SimulationResult) -> tuple[FloatArray, FloatArray]:
  """Return each session's estimate and standard error after 1, 2, ... items: a row per session, a column per length."""
  # The columns run to the longest test, and a session that stopped keeps its final estimate in the later ones.
  lengths = [len(session.administered_items) for session in result.sessions]
  steps = numpy.arange(1, max(lengths) + 1)
  thetas = numpy.empty((len(lengths), steps.size))
  ses = numpy.empty((len(lengths), steps.size))
  for row, (session, length) in enumerate(zip(result.sessions, lengths, strict=True)):
    estimates = [session.estimates[step] for step in numpy.minimum(steps, length)]
    thetas[row] = [estimate.theta for estimate in estimates]
    ses[row] = [estimate.se for estimate in estimates]
  return thetas, ses


def recovery(result: SimulationResult, *, ax: Axes | None = None, title: str | None = None) -> Axes:
  r"""Plot each examinee's final ability estimate against their true ability, with the run's RMSE and bias.

  The dashed line marks estimates equal to the true ability, so points above it are overestimates. A
  box in the upper left corner gives the RMSE and the bias, each with its Monte Carlo standard error.

  .. plot::
      :caption: The final estimates of 300 simulated examinees against their true abilities.

      import matplotlib.pyplot as plt
      import numpy
      from catsim import CatEngine, simulate
      from irtlib import ItemBank
      from catsim import plot
      from catsim.estimation import EAPEstimator
      from catsim.initialization import FixedPointInitializer
      from catsim.selection import MaxInfoSelector
      from catsim.stopping import MaxLengthStopper, StandardErrorStopper, StopRule

      engine = CatEngine(
          ItemBank.generate(100, rng=0),
          FixedPointInitializer(0.0),
          MaxInfoSelector(),
          EAPEstimator(),
          StopRule(StandardErrorStopper(0.4), MaxLengthStopper(20)),
      )
      result = simulate(engine, true_thetas=numpy.random.default_rng(1).normal(0, 1, 300), rng=2)
      plot.recovery(result)
      plt.show()

  Parameters
  ----------
  result : SimulationResult
      The run, with its examinees' true abilities.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the plot is on.

  Raises
  ------
  ValueError
      If the result has no true abilities, before any figure is created.
  """
  rmse, bias = result.rmse(), result.bias()
  table = result.examinees()
  ax = _prepare_axes(ax, title)
  ax.plot(table["true_theta"], table["theta"], "o", markersize=3, alpha=0.5)
  ax.axline((0, 0), slope=1, color="black", linestyle="--", linewidth=0.8)
  ax.set_xlabel(r"True ability $\theta$")
  ax.set_ylabel(r"Final estimate $\hat{\theta}$")
  ax.annotate(
    f"RMSE = {rmse.value:.3f} ± {rmse.mc_se:.3f}\nbias = {bias.value:.3f} ± {bias.mc_se:.3f}",
    bbox={"facecolor": "white", "alpha": 1},
    xy=(0.02, 0.97),
    xycoords="axes fraction",
    ha="left",
    va="top",
  )
  return ax


def length_distribution(
  result: SimulationResult, *, ax: Axes | None = None, title: str | None = None, label: str | None = None
) -> Axes:
  """Plot how many of a run's sessions administered each number of items.

  Each test length has its own bin, drawn as an outline, so several runs drawn on the same axes stay
  readable over each other. In a variable-length run, the bin at the length cap counts the tests
  that reached the cap.

  .. plot::
      :caption: The test lengths of a variable-length run capped at 30 items.

      import matplotlib.pyplot as plt
      import numpy
      from catsim import CatEngine, simulate
      from irtlib import ItemBank
      from catsim import plot
      from catsim.estimation import EAPEstimator
      from catsim.initialization import FixedPointInitializer
      from catsim.selection import MaxInfoSelector
      from catsim.stopping import MaxLengthStopper, StandardErrorStopper, StopRule

      engine = CatEngine(
          ItemBank.generate(100, rng=0),
          FixedPointInitializer(0.0),
          MaxInfoSelector(),
          EAPEstimator(),
          StopRule(StandardErrorStopper(0.5), MaxLengthStopper(30)),
      )
      result = simulate(engine, true_thetas=numpy.random.default_rng(1).normal(0, 1, 300), rng=2)
      plot.length_distribution(result)
      plt.show()

  Parameters
  ----------
  result : SimulationResult
      The run.
  ax : matplotlib.axes.Axes or None, optional
      The axes to draw on. Default is None, which draws on the axes of a new figure.
  title : str or None, optional
      The plot title. Default is None, which sets none.
  label : str or None, optional
      The run's label, for a legend. Default is None, which sets none.

  Returns
  -------
  matplotlib.axes.Axes
      The axes the plot is on.
  """
  lengths = result.examinees()["test_length"]
  edges = numpy.arange(lengths.min(), lengths.max() + 2) - 0.5
  ax = _prepare_axes(ax, title)
  ax.hist(lengths, edges, histtype="step", linewidth=plt.rcParams["lines.linewidth"], label=label)
  # One whole number in view is enough: the default of two makes a run of one length fall back to fractional ticks.
  ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
  ax.set_xlabel("Test length (items)")
  ax.set_ylabel("Sessions")
  return ax

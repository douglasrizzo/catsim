# Running Simulations

A simulation study gives a computerized adaptive test to simulated examinees and compares the final
ability estimates with the examinees' true abilities. This guide builds a test, runs it on a
generated population and on recorded responses, reads the result, compares strategies over
replications and plots them. The {doc}`introduction` explains the CAT loop, and
{doc}`terms-and-notation` lists the terms used here.

## Build the Test

A test is an item bank and four strategies: an *initializer* gives the first ability estimate, a
*selector* chooses each item, an *estimator* updates the estimate after each response and a
*stopper* ends the test. A {py:class}`~catsim.CatEngine` holds them.

```{eval-rst}
.. plot::
    :context: reset
    :nofigs:
    :include-source: true

    >>> import numpy
    >>> from catsim import CatEngine, simulate
    >>> from catsim.estimation import EAPEstimator
    >>> from catsim.initialization import FixedPointInitializer
    >>> from catsim.selection import MaxInfoSelector
    >>> from catsim.stopping import MaxLengthStopper, StandardErrorStopper, StopRule
    >>> from irtlib import ItemBank
    >>> item_bank = ItemBank.generate(300, "3PL", rng=1)
    >>> stopper = StopRule(StandardErrorStopper(0.35), MaxLengthStopper(30))
    >>> engine = CatEngine(item_bank, FixedPointInitializer(0.0), MaxInfoSelector(), EAPEstimator(), stopper)

```

`ItemBank.generate` draws 300 items of the three-parameter
logistic model, and its seed gives the same bank every time. A calibrated bank comes from a CSV
file, `ItemBank.from_csv("items.csv")`, with the columns `a`, `b`, `c` and `d` and an optional
`name` column, or from an array of parameters, `ItemBank(items, names=...)`. Every item has a name,
generated as `item_000` to `item_299` when none is given, and `item_bank.to_csv("items.csv")` saves
a bank, names included, to repeat or share a study. The bank is irtlib's
{py:class}`~irtlib.ItemBank`, whose reference gives the file format.

Each strategy is a choice of method. The technique pages define each method and say when to choose
it: {doc}`initializers </api/techniques/initialization/index>`,
{doc}`selectors </api/techniques/selection/index>`,
{doc}`estimators </api/techniques/estimation/index>`,
{doc}`stoppers </api/techniques/stopping/index>` and
{doc}`exposure controls </api/techniques/exposure/index>`.

The stopper above ends a test once the standard error of the ability estimate is at most 0.35, or
after 30 items, whichever comes first ({ref}`combining-stopping-rules`). Keep a length cap in every
variable-length test: a precision target that the bank cannot reach for some examinees would
otherwise give them every item in the bank.

## Run It on a Population

```{eval-rst}
.. plot::
    :context:
    :nofigs:
    :include-source: true

    >>> true_thetas = numpy.random.default_rng(2).normal(0, 1, 500)
    >>> result = simulate(engine, true_thetas=true_thetas, rng=3)

```

{py:func}`~catsim.simulate` gives one test to each true ability, in the order of `true_thetas`, which
is part of the design under exposure feedback ({ref}`examinee-order`). It never draws the abilities itself: draw
them with a generator of your own, as above, so that the same population can be passed to every
engine you compare. Each examinee answers an item correctly with the probability that the item's
characteristic curve gives at their true ability, $P_i(\theta)$ ({py:func}`irtlib.irt.icc`), and on
the same seed answers it the same way whichever engine gives it, and whenever.

`rng` seeds every random draw of the run, so the same seed and the same true abilities give the
same result; {doc}`reproducibility` explains how a study is seeded. `progress` takes a function that
`simulate` calls after each test with the number of tests finished and the total, such as
`lambda finished, total: bar.update(1)` for a progress bar `bar`.

## Read the Result

`simulate` returns a {py:class}`~catsim.SimulationResult`, which holds the sessions, in the order of
`true_thetas`, and computes the run's metrics:

```pycon
>>> for name in ("bias", "rmse", "test_length", "se"):
...     value, mc_se = getattr(result, name)()
...     print(f"{name}: {value:.3f} ± {mc_se:.3f}")
bias: 0.025 ± 0.016
rmse: 0.350 ± 0.016
test_length: 11.478 ± 0.135
se: 0.339 ± 0.000
>>> examinees = result.examinees()
>>> at_cap = examinees["test_length"] == 30
>>> print(f"tests at the 30-item cap: {at_cap.sum()}, {(examinees['se'][at_cap] > 0.35).sum()} of them above the target")
tests at the 30-item cap: 3, 2 of them above the target
>>> rates = result.exposure_rates().value
>>> print(f"highest exposure rate: {rates.max():.2f}, share of the bank never given: {numpy.mean(rates == 0):.2f}")
highest exposure rate: 1.00, share of the bank never given: 0.67
>>> print(f"overlap rate: {result.overlap_rate()}")
overlap rate: None

```

Each metric is a {py:class}`~catsim.metrics.Metric`, the value and its *Monte Carlo standard error*:
how much the value would vary over reruns with other seeds. A difference between two designs that is
small next to their errors cannot be told from noise. Under exposure feedback
({ref}`examinee-order`) the errors are approximations, and replications give the exact spread. {py:mod}`catsim.metrics` gives the
formulas.

| Method | What it measures |
|---|---|
| `bias()`, `mse()`, `rmse()` | how far the final estimates are from the true abilities |
| `test_length()`, `se()` | the mean number of items given, and the mean standard error of the final estimates |
| `exposure_rates()`, `proposal_rates()` | for each item, the share of examinees given it, and the share for whom the selector proposed it; they differ only when the engine has an exposure control |
| `overlap_rate()` | the expected share of items two examinees have in common, or `None` |

In this run the bias is close to 0 and the RMSE close to the 0.35 target. Tests take 11.5 items on
average, and 3 of the 500 end at the 30-item cap, two with a standard error still above 0.35: the
bank has too few informative items at those examinees' abilities. The highest exposure rate is 1,
because every test starts at the same estimate and so with the same item. The overlap rate is
`None`: its formula assumes that every examinee takes the same number of items, so it exists only
for fixed-length tests, such as those of a `MaxLengthStopper` alone.

## Read the Tables

The result also gives four tables, each a dict of NumPy columns of equal length, which
`pandas.DataFrame(result.steps())` and the CSV writers take as they are. `examinees()`, used above,
has one row per examinee; `steps()` one row per examinee and item given, with the item's index and
name, the response and the estimate after it; `deciles()` the metrics by decile of the true
ability; and `ability_levels()` the same metrics at each distinct true ability, for a design that
gives many examinees each of a few abilities, which deciles would group unevenly:

```pycon
>>> list(result.steps())
['session', 'position', 'item', 'name', 'response', 'theta', 'se', 'evaluations', 'true_theta']
>>> deciles = result.deciles()
>>> for decile in (0, 4, 9):
...     print(
...         f"decile {decile}: mean ability {deciles['true_theta'][decile]:+.2f}, "
...         f"bias {deciles['bias'][decile]:+.2f}, RMSE {deciles['rmse'][decile]:.2f}, "
...         f"length {deciles['test_length'][decile]:.1f}"
...     )
decile 0: mean ability -1.77, bias +0.36, RMSE 0.58, length 12.0
decile 4: mean ability -0.21, bias +0.05, RMSE 0.28, length 10.5
decile 9: mean ability +1.76, bias -0.21, RMSE 0.43, length 15.5

```

The examinees at both ends of the scale get longer tests and less accurate estimates: the bank has
fewer items for them. Their biases point toward the middle, because the EAP estimator's prior pulls
estimates toward the population mean. Each column of `deciles()` comes with its Monte Carlo error,
`rmse_mc_se` for `rmse`, and {py:class}`~catsim.SimulationResult` says how the deciles are cut.

## Run It on Recorded Responses

A post-hoc study gives the adaptive test to examinees whose answers were recorded on a linear test.
`responses` takes them as a matrix with one row per examinee and one column per item of the bank,
in the bank's order: 1 or `True` for a correct answer, 0 or `False` for an incorrect one, and NaN
where an answer is missing. Here a matrix drawn from the model stands in for real data from two test
forms, each examinee having answered one:

```pycon
>>> draws = numpy.random.default_rng(4).random((500, item_bank.n_items))
>>> responses = numpy.where(draws < item_bank.icc(true_thetas), 1.0, 0.0)
>>> responses[:250, 1::2] = numpy.nan
>>> responses[250:, ::2] = numpy.nan
>>> recorded = simulate(engine, responses=responses, rng=3)
>>> print(f"mean test length {recorded.test_length().value:.1f}")
mean test length 12.8
>>> try:
...     recorded.rmse()
... except ValueError as error:
...     print(error)
rmse needs the examinees' true abilities, and this result has none; pass true_thetas to simulate with the responses when they are known

```

An examinee is given only the items they answered, and one who runs out of them ends with
`StopReason.NO_ITEMS`. With half the bank
to choose from, the tests take 12.8 items on average, against 11.5, to reach the same precision.
Recorded examinees have no known abilities, so the metrics that compare estimates with true
abilities raise, and so does `deciles()`. Passing `true_thetas` with `responses` gives them, as for a
matrix a study draws itself; that is also how to simulate examinees who answer by another model than
the bank's, such as one who guesses. Columns match items by position: align a data frame with the
bank by name first, as `frame[list(item_bank.names)]`.

## Compare Strategies over Replications

The metrics of one run depend on its random draws. To compare strategies, run each over several
replications, on the same item bank and the same population, with the same seeds for every
strategy, and compare them replication by replication:

```pycon
>>> from catsim.selection import RandomesqueSelector
>>> selectors = {
...     "max info": MaxInfoSelector(),
...     "max info, r_max=0.2": MaxInfoSelector(r_max=0.2),
...     "randomesque": RandomesqueSelector(bin_size=5),
... }
>>> seeds = range(10)
>>> rmse = {}
>>> for name, selector in selectors.items():
...     engine = CatEngine(item_bank, FixedPointInitializer(0.0), selector, EAPEstimator(), stopper)
...     results = [simulate(engine, true_thetas=true_thetas, rng=seed) for seed in seeds]
...     rmse[name] = numpy.array([result.rmse().value for result in results])
...     length = numpy.mean([result.test_length().value for result in results])
...     exposure = numpy.mean([result.exposure_rates().value.max() for result in results])
...     print(f"{name}: RMSE {rmse[name].mean():.3f}, length {length:.1f}, top exposure {exposure:.2f}")
max info: RMSE 0.342, length 11.5, top exposure 1.00
max info, r_max=0.2: RMSE 0.345, length 12.3, top exposure 0.20
randomesque: RMSE 0.349, length 11.9, top exposure 0.51
>>> pairs = [("max info, r_max=0.2", "randomesque"), ("max info", "randomesque"), ("max info", "max info, r_max=0.2")]
>>> for first, second in pairs:
...     difference = rmse[first] - rmse[second]
...     standard_error = numpy.std(difference, ddof=1) / numpy.sqrt(len(difference))
...     print(f"{first} minus {second}: RMSE {difference.mean():+.3f} ± {standard_error:.3f}")
max info, r_max=0.2 minus randomesque: RMSE -0.004 ± 0.005
max info minus randomesque: RMSE -0.007 ± 0.006
max info minus max info, r_max=0.2: RMSE -0.003 ± 0.005

```

The output shows the trade-off between precision and exposure. The cap `r_max=0.2` keeps every
item's rate at or below 0.2, at the cost of about one more item per test. Randomesque selection,
which draws each item from the five most informative, lowers the highest rate to about 0.5, at the
cost of less than half an item. The RMSEs, though, differ by less than two standard errors of their
differences: ranking the selectors by RMSE would take more replications or more examinees.

Those standard errors, 0.005 to 0.006, are smaller than the Monte Carlo error of one run's RMSE,
0.016 above. On the same seed, every selector meets the same examinees with the same answers to
every item (*common random numbers*, {doc}`reproducibility`), so much of the noise cancels in their
difference. The selection page compares the
{doc}`exposure-control methods </api/techniques/selection/index>`.

(examinee-order)=

## Choose the Order of the Examinees

A selector's exposure cap, such as `MaxInfoSelector(r_max=0.2)`, and an exposure control that reads
the exposure rates see the exposure of the examinees tested before the current one, so they act from
the second examinee on. Under this *exposure feedback*, the order of `true_thetas` is part of the
design: it is the order in which the examinees arrive. In a sorted population, the run tests all the lowest abilities first. The rates they see count only
examinees like them, so the cap passes over the items that suit them sooner than it would in a mixed
population, and the results at each ability depend on its place in the order. A shuffled order
models examinees who arrive at random. A design that gives many examinees each of a few abilities
comes sorted from `numpy.repeat`, so shuffle it:

```pycon
>>> rng = numpy.random.default_rng(5)
>>> design = rng.permutation(numpy.repeat(numpy.linspace(-3, 3, 13), 100))

```

The result keeps the shuffled order, and `ability_levels()` groups the sessions by true ability
whatever their order. For recorded responses, permute the rows the same way: draw
`order = rng.permutation(len(responses))` and pass `responses[order]`, with `true_thetas[order]`
when the true abilities are known.

## Run on Several Processes

`simulate(..., parts=4, workers=4)` splits the examinees, in order, into four parts and runs them on
four processes. The result never depends on `workers`. Without exposure feedback it does not depend on
`parts` either, while under it each part counts exposure for its own examinees, so `parts` changes
the result. The parts are contiguous, so with a sorted population each part holds a narrow band of
abilities; in a shuffled order each part is a sample of the whole population. A script that uses
workers needs an `if __name__ == "__main__":` guard, and custom strategies must be defined in a
module; {doc}`reproducibility` shows both.

## Plot the Results

The plots need matplotlib, which the plot extra installs: `pip install 'catsim[plot]'`. Called
without `ax`, each plot draws a figure of its own; each returns its axes, and a script shows the
figures with `matplotlib.pyplot.show()`.

```{eval-rst}
.. plot::
    :context: close-figs
    :include-source: true

    >>> from catsim import plot
    >>> ax = plot.session_progress(result.sessions[0], item_bank, true_theta=true_thetas[0])
    >>> ax = plot.item_exposure(result.exposure_rates().value, item_bank, par="b")

```

The first figure follows one examinee: the ability estimate after each item, with a band of one
standard error on each side, the difficulty of each item given and the true ability. The band
narrows as items are given, and the test ends when the standard error reaches the target. The
second figure draws each item's exposure rate at its difficulty. In this run, the items given most
are among the most discriminating, with difficulties near the middle of the population, and two
thirds of the bank are never given.

For a study, {py:func}`~catsim.plot.metric_by_ability` draws a column of `deciles()` with its Monte
Carlo error bars, and {py:func}`~catsim.plot.recovery` the final estimates against the true
abilities. Runs drawn on the same axes, each with its `label`, compare. {py:mod}`catsim.plot` lists
the other plots of a run, and irtlib's {py:mod}`irtlib.plot` those of the item bank, such as its
information.

The figures in this documentation use its own style, {download}`figures.mplstyle <_static/figures.mplstyle>`:
STIX text and math, ticks inside a closed box and matplotlib's Petroff 10 colours. catsim's plots
take whichever matplotlib style is in effect, so `plt.style.use("figures.mplstyle")`, with the path
to the saved file, draws yours the same way. `plt.style.context("figures.mplstyle")` applies it to
the figures made inside a `with` block, and `plt.style.use("default")` returns to matplotlib's own
style.

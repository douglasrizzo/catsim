# Introduction

{py:mod}`catsim` is a Python package for computerized adaptive testing (CAT). It computes the
steps of an adaptive test, from the choice of each item to the decision to stop, and simulates
tests on examinees whose abilities are known, to compare testing methods. An application that
gives adaptive tests can use those computations as its core. This page introduces CAT and the item
response theory behind it, and ends with a map of catsim's parts. {doc}`terms-and-notation` lists
the terms and symbols these pages use.

## What a Test Measures

A test measures an examinee's *ability*: a characteristic that cannot be observed directly, such as
knowledge of a subject or a personality trait. Educational and psychological tests are common
examples. What can be observed are the examinee's answers to the test's items, and the ability is
inferred from them as a number on a continuous scale.

## The Problem with Linear Tests

Traditional *linear tests* use a paper-and-pencil approach where all examinees answer the same items in the same order. This creates several problems:

- High-ability examinees waste time on easy questions
- Low-ability examinees become frustrated with overly difficult questions
- Test length cannot be optimized for individual examinees

A computerized adaptive test avoids them by choosing each examinee's items during the test. It rests
on item response theory, the subject of the next section.

## Item Response Theory Models

{py:mod}`catsim` uses item response theory {cite:p}`Lord68,Rasch66`, which measures abilities and
compares examinees on a common ability scale, and so justifies adaptive testing. Its one- to
four-parameter logistic models are unidimensional: a test measures a single ability, through
*items*, each scored correct or incorrect. irtlib's {external+irtlib:doc}`introduction <introduction>`
presents the models; this section gives what an adaptive test needs from them.

An examinee's ability is written $\theta$, on a scale usually set so that the population follows
the standard normal distribution. It cannot be observed, so it is estimated from the responses: the
*ability estimate* $\hat{\theta}$, which tends to get closer to the true $\theta$ as the test gets
longer. By default, {py:mod}`catsim`'s estimators keep their estimates within $[-6, 6]$, wider than
any plausible examinee or item bank ({doc}`/adr/0018-ability-scale-and-extreme-patterns`).

Item $i$ has up to four parameters: its *discrimination* $a_i$, how sharply it separates examinees
of lower and higher ability; its *difficulty* $b_i$, on the same scale as $\theta$; its *guessing
parameter* $c_i$, the probability that an examinee of very low ability answers correctly; and its
*upper asymptote* $d_i$, the probability that one of very high ability does. The probability that
an examinee of ability $\theta$ answers item $i$ correctly is the item's *characteristic curve*
{cite:p}`Ayala2009,Magis13`

$$
P_i(\theta) = c_i + \frac{d_i - c_i}{1 + e^{-a_i(\theta - b_i)}},
$$

and the *information* the item gives at ability $\theta$, how much a response to it sharpens an
estimate near $\theta$, is {cite:p}`Ayala2009,Magis13`

$$
I_i(\theta) = \frac{a_i^2 [P_i(\theta) - c_i]^2 [d_i - P_i(\theta)]^2}{(d_i - c_i)^2 P_i(\theta) Q_i(\theta)},
$$

where $Q_i(\theta) = 1 - P_i(\theta)$. The following figure draws both curves for one item: the
item is most informative near its difficulty, so an adaptive test gives each examinee the items
whose difficulties lie near the estimate.

```{eval-rst}
.. plot::
    :filename-prefix: introduction-item-curves
    :caption: An item's characteristic curve, above, and its information curve, below. The dot represents the point at which the item is most informative.

    import matplotlib.pyplot as plt
    from irtlib import ItemBank
    from irtlib.plot import item_curve

    item_bank = ItemBank.generate(1, rng=0)
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
    item_curve(item_bank, 0, ax=top)
    item_curve(item_bank, 0, kind="iic", parameters=False, ax=bottom)
    top.label_outer()
    plt.show()
```

The information of the administered items adds up to the *test information* $I(\theta)$, and the
uncertainty of an ability estimate, its *standard error* $SE(\hat{\theta})$, shrinks as the test
information grows: for a maximum likelihood estimate it is $1/\sqrt{I(\hat{\theta})}$
{cite:p}`Ayala2009`. These quantities come from irtlib, in its {py:mod}`irtlib.irt` module, which
irtlib's {external+irtlib:doc}`Item Response Functions <methods/models/item-response-functions>`
page defines.

An item bank, irtlib's {py:class}`~irtlib.ItemBank`, holds the calibrated items: one row
$[a, b, c, d]$ per item, the *item matrix*, and a name for each item.
{py:meth}`ItemBank.generate <irtlib.ItemBank.generate>` draws a bank at random under any of the four
models, and {py:meth}`ItemBank.from_csv <irtlib.ItemBank.from_csv>` reads a calibrated one.

## Computerized Adaptive Tests

Computerized adaptive testing emerged in the 1970s as *tailored testing* {cite:p}`Lord77`. A linear
test estimates an examinee's ability once, at the end. A computerized adaptive test (CAT) updates the
estimate after each response. Knowing more about the ability at each step lets the test
choose more informative items *during* the test, so the standard error of the estimate falls
faster. The figure compares the two on one simulated population: as items accumulate, the adaptive
test's estimates come closer to the true abilities than the linear test's.

```{eval-rst}
.. plot::
    :filename-prefix: introduction-adaptive-and-linear
    :caption: The RMSE of 300 simulated examinees' estimates after each item, from one 200-item bank. The adaptive test chooses each examinee's items by maximum information; the linear test gives everyone the 30 items most informative at the population's mean.

    import matplotlib.pyplot as plt
    import numpy
    from catsim import CatEngine, simulate
    from catsim.estimation import EAPEstimator
    from catsim.initialization import FixedPointInitializer
    from catsim.plot import metric_by_length
    from catsim.selection import LinearSelector, MaxInfoSelector
    from catsim.stopping import MaxLengthStopper
    from irtlib import ItemBank

    item_bank = ItemBank.generate(200, rng=0)
    true_thetas = numpy.random.default_rng(1).normal(0, 1, 300)
    linear_items = numpy.argsort(-item_bank.information(0.0))[:30].tolist()
    fig, ax = plt.subplots()
    for label, selector in [("Adaptive", MaxInfoSelector()), ("Linear", LinearSelector(linear_items))]:
        engine = CatEngine(item_bank, FixedPointInitializer(0.0), selector, EAPEstimator(), MaxLengthStopper(30))
        metric_by_length(simulate(engine, true_thetas=true_thetas, rng=3), "rmse", ax=ax, label=label)
    ax.legend()
    plt.show()
```

### The CAT Lifecycle

A computerized adaptive test follows a well-defined lifecycle:

```{mermaid}
flowchart TD
    start([Start]) --> init[Initial ability estimate]
    init --> select[Item selection and administration]
    select --> answer[Response]
    answer --> estimate[Ability estimation]
    estimate --> stop{Stopping criterion<br>reached?}
    stop -- No --> select
    stop -- Yes --> finish([End])
```

1. The examinee's initial ability estimate is set;
2. an item is selected at the current ability estimate and administered;
3. the ability is estimated again from the responses to all items so far;
4. **if** a stopping criterion is met, the test ends; **else** it goes back to step 2.

The literature proposes many methods for each of these four phases. In {py:mod}`catsim`, each
phase is a strategy with a module of its own, an *initializer*, a *selector*, an *estimator* and a
*stopper*, so a test can combine any method for each phase. The sections below introduce each
phase.

#### Initialization

The initializer runs once per examinee and sets the initial ability estimate $\hat\theta_0$. It may
give every examinee the same value ({py:class}`catsim.initialization.FixedPointInitializer`), or draw
one from a uniform or a normal distribution ({py:class}`catsim.initialization.UniformInitializer`,
{py:class}`catsim.initialization.NormalInitializer`). The literature also starts at other points,
such as the ability at which the item bank is most informative.

In {py:mod}`catsim`, initializers are in the {py:mod}`catsim.initialization` module.

#### Item Selection

At the current estimate $\hat{\theta}$, the selector chooses an item from the item bank and the
examinee answers it. The best-known method gives the item that is most informative at
$\hat{\theta}$ ({py:class}`catsim.selection.MaxInfoSelector`). It tends to give the same few items
to many examinees and to leave the rest of the bank unused, so other selection methods were
proposed.

How often an item is given is measured by its *exposure rate*, the share of examinees given it:

$$
r_i = \frac{q_i}{N},
$$

where $q_i$ is the number of examinees given item $i$ and $N$ the number of examinees. An item given
to many examinees becomes known to future ones. Exposure-control methods keep the rates below a cap
$r_{\max}$ or choose among the best items at random
({doc}`selection techniques </api/techniques/selection/index>`). A simulation reports the rates with
{py:meth}`~catsim.SimulationResult.exposure_rates`.

In {py:mod}`catsim`, selectors are in the {py:mod}`catsim.selection` module.

#### Ability Estimation

After each response, the estimator updates the ability estimate $\hat{\theta}$ from the responses
so far, each correct or incorrect, and the parameters of the items answered. In {py:mod}`catsim`,
the responses are a sequence with one entry for each administered item, in the order they were
given: `True` or 1 for a correct response, `False` or 0 for an incorrect one.

```pycon
>>> responses = [True, True, False, True, False]

```

Estimators fall into two groups. Maximum likelihood estimators return the ability at which the
responses are most likely, the maximum of the *log-likelihood* ({py:func}`irtlib.irt.log_likelihood`).
Bayesian estimators combine the likelihood with a prior distribution of the abilities in the
population. Each estimator also gives the standard error of its estimate, by its own formula
({doc}`estimation techniques </api/techniques/estimation/index>`).

In {py:mod}`catsim`, estimators are in the {py:mod}`catsim.estimation` module.

#### Stopping Criterion

Since a CAT selects its items during the test, a stopping criterion decides when the test ends and
no further items are given. A stopper may end the test at a fixed number of items
({py:class}`catsim.stopping.MaxLengthStopper`), once the standard error of the estimate falls to a
threshold ({py:class}`catsim.stopping.StandardErrorStopper`), once a confidence interval for the
ability estimate falls within one ability band ({py:class}`catsim.stopping.ConfidenceIntervalStopper`),
once no remaining item is informative enough at the estimate
({py:class}`catsim.stopping.MinInfoInBankStopper`), once no remaining item is predicted to reduce the
standard error by enough, a margin that depends on whether the standard error has reached its target
({py:class}`catsim.stopping.PSERStopper`), or once the responses place the examinee on one side of a
cut score ({py:class}`catsim.stopping.SPRTStopper`, {py:class}`catsim.stopping.GLRStopper`,
{py:class}`catsim.stopping.StochasticCurtailmentStopper`).
A {py:class}`catsim.stopping.StopRule` combines several stoppers, ending the test as soon as any one
holds, after an optional minimum number of items.

In {py:mod}`catsim`, stoppers are in the {py:mod}`catsim.stopping` module.

## catsim's Parts

```{mermaid}
flowchart LR
    bank[(ItemBank)] --> engine[CatEngine]
    strategies["Strategies:<br>initializer, selector,<br>estimator, stopper"] --> engine
    app([Your application]) -- "start, select, answer:<br>one session, step by step" --> engine
    simulate[simulate] -- "one session per<br>examinee" --> engine
    simulate -- returns --> result[SimulationResult]
```

- **The item bank.** An {py:class}`~irtlib.ItemBank`, from irtlib, holds the calibrated items,
  their parameters and their names, and never changes.
- **The engine and the session.** A {py:class}`~catsim.CatEngine` holds an item bank and the
  strategies of a test. Its three steps follow the lifecycle above: `start` sets the initial
  estimate, `select` chooses the next item and `answer` records a response, updates the estimate
  and asks the stopper whether the test ends. `start` returns a {py:class}`~catsim.Session`, the
  record of one examinee's test so far, and `select` and `answer` take one and return the next.
  catsim keeps nothing between steps:
  an application that gives tests keeps its sessions and calls the steps as its examinees answer
  ({doc}`embedding-catsim`).
- **The strategies.** One for each phase, and an optional exposure control that may decline the
  item the selector proposes. The technique pages describe the built-in ones
  ({doc}`/api/techniques/index`), and a method author can write others ({doc}`extending`).
- **Simulations and their results.** {py:func}`~catsim.simulate` runs one session for each simulated
  examinee, given by a true ability or by recorded responses, and returns a
  {py:class}`~catsim.SimulationResult`, whose tables and metrics compare the final estimates with
  the true abilities ({doc}`running-simulations`). {doc}`reproducibility` shows how to seed a study
  so that it repeats.

{doc}`/adr/0006-steps-from-explicit-inputs` records why each step takes everything it needs as an
input.

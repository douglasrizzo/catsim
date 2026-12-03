# Sympson-Hetter Exposure Control

:Class: {py:class}`catsim.exposure.SympsonHetterControl`
:Sources: {cite:t}`Sympson1985`; {cite:t}`Stocking1995`; {cite:t}`Barrada2008`; {cite:t}`Georgiadou2007`

## Motivation

Sympson and Hetter's method {cite:p}`Sympson1985` is the most commonly used way of keeping every
item's exposure rate below a maximum {cite:p}`Barrada2008{p. 495}`. It acts after the selector: the
selector proposes an item, and the control decides, with a probability calibrated for that item,
whether the item is administered. The same mechanism therefore works with any selector.

The probabilities belong to one selector, test design and population of examinees: they are
calibrated before live testing by simulating that design with examinees from a typical ability
distribution, and again when the conditions change {cite:p}`Stocking1995{p. 8}`;
{cite:p}`Georgiadou2007{pp. 11, 27}`. They cap exposure in that population only: an item given to
no more than 20% of all examinees can still be given to every examinee of high ability, which led
Stocking and Lewis to condition the control on ability {cite:p}`Stocking1995{pp. 4–5}`.

## Definition

Each item $i$ has an acceptance probability $K_i$: the probability that it is administered when
the selector proposes it {cite:p}`Stocking1995{p. 8}`. A test proceeds as follows
{cite:p}`Georgiadou2007{p. 12}`; {cite:p}`Barrada2008{p. 495}`:

1. The selector proposes an item.
2. A uniform random number is drawn; the item is administered if the number is below $K_i$.
3. Otherwise the item is not administered, is excluded for the rest of the examinee's test, and the
   selector proposes another item.

A declined item is lost to that examinee, so an $n$-item test is guaranteed only if at least $n$
items have $K_i = 1$ {cite:p}`Stocking1995{pp. 21–22}`. In catsim a session whose remaining items
are all declined ends with `StopReason.NO_ITEMS`
({doc}`ADR-0011 </adr/0011-exclusions-and-exposure-control>`).

An item is administered only if it is proposed and then accepted, so its exposure rate is
$r_i = K_i s_i$, where $s_i$ is its proposal rate, the share of examinees to whom the selector
proposed it {cite:p}`Barrada2008{p. 495, Equation 4}`. The $K_i$ are calibrated so that no
exposure rate exceeds a target $r_{\max}$. Starting from $K_i = 1$ for every item, as Sympson and
Hetter recommended {cite:p}`Stocking1995{pp. 21–22}`, each iteration simulates the test with the
current values and sets {cite:p}`Barrada2008{p. 495, Equation 5}`; {cite:p}`Stocking1995{p. 8}`

$$
K_i^{(k+1)}
=
\begin{cases}
1 & \text{if } s_i^{(k)} \le r_{\max},\\
r_{\max} / s_i^{(k)} & \text{if } s_i^{(k)} > r_{\max},
\end{cases}
$$

where $s_i^{(k)}$ is the proposal rate of item $i$ in iteration $k$. Stocking and Lewis
{cite:p}`Stocking1995{p. 8}` iterate until the $K_i$ have stabilized and the largest exposure rate
is about $r_{\max}$; Barrada et al. {cite:p}`Barrada2008{p. 495}` until the largest exposure rate
has stabilized or a fixed number of iterations has run, 20 in their studies (p. 500).

### Computation

{py:func}`~catsim.exposure.calibrate` runs the iterations from $K_i = 1$ through a function the
user writes, which simulates the test design with the given values and returns the proposal rates.
It runs 20 iterations by default, as Barrada et al. did, and returns the mean of the tables that the
last 10 give. Each call of the function should draw new examinees, at least the 1,000 that Sympson
and Hetter recommend {cite:p}`Stocking1995{p. 14}`. Here a table for 20-item tests is calibrated
and then checked on 10,000 new examinees, in about a minute:

```python
import numpy
from irtlib import ItemBank

from catsim import CatEngine, simulate
from catsim.estimation import EAPEstimator
from catsim.exposure import SympsonHetterControl, calibrate
from catsim.initialization import FixedPointInitializer
from catsim.selection import MaxInfoSelector
from catsim.stopping import MaxLengthStopper

bank = ItemBank.generate(300, rng=1)
rng = numpy.random.default_rng(2)


def engine(k_values):
    return CatEngine(
        bank, FixedPointInitializer(0.0), MaxInfoSelector(), EAPEstimator(), MaxLengthStopper(20),
        exposure_control=SympsonHetterControl(k_values),
    )


def proposal_rates(k_values):
    examinees = rng.normal(0.0, 1.0, 1000)
    return simulate(engine(k_values), true_thetas=examinees, rng=rng).proposal_rates().value


k_values = calibrate(proposal_rates, bank.n_items, r_max=0.2)
result = simulate(engine(k_values), true_thetas=rng.normal(0.0, 1.0, 10_000), rng=rng)
print(int((k_values < 1).sum()), round(float(result.exposure_rates().value.max()), 3))
```

```text
71 0.212
```

Of the 300 items, 71 have $K_i < 1$, and no exposure rate exceeds 0.212.

These defaults depart from the sources, which keep the last table. In a study of this design, six
calibrations with 1,000 new examinees per iteration, each table checked on the same 10,000 new
examinees, the $K_i$ never stabilized, since each iteration's proposal rates carry the sampling
error of its examinees: some value moved by at least 0.056 at each of iterations 11 to 20. So
`calibrate` has no stopping rule. The last table's largest exposure rate was 0.213 to 0.221; the
mean of the last 10 tables gave 0.209 to 0.213, at the same RMSE. Even 70 or so capped items at
exactly 0.2 would show a largest rate of about 0.21 on 10,000 examinees, the upward bias of a
maximum of estimated rates {cite:p}`Stocking1995{pp. 18–20, Table 1}`. Reusing the same examinees
at every iteration lets the values settle on that sample: the table after 20 iterations gave 0.218
on new examinees with 1,000 examinees per iteration, and 0.210 with 5,000.

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Default
     - Description
   * - ``k_values``
     - (required)
     - The acceptance probability of every item of the bank, in bank order, each in [0, 1], as
       ``calibrate`` returns them.
   * - ``r_max`` (``calibrate``)
     - (required)
     - The target maximum exposure rate, in (0, 1]; 0.2 and 0.25 in the studies of
       :cite:t:`Stocking1995` and :cite:t:`Barrada2008`.
   * - ``iterations`` (``calibrate``)
     - ``20``
     - The number of simulations of the test design. :cite:t:`Barrada2008{p. 500}` used 20;
       :cite:t:`Stocking1995{p. 21}` found five enough for this method.
   * - ``averaged`` (``calibrate``)
     - ``10``
     - The number of final iterations whose tables are averaged; 1 keeps the last table, as the
       sources do.
```

## Behavior and Comparison

The figures below come from the design of the example, with a table calibrated as there, each
comparison run on the same 10,000 new examinees.

**Exposure and precision.** Without the control, 33 items were given to more than 22% of the
examinees, the most exposed to all of them; with the table, the largest rate was 0.211. The price
was 15 declined proposals per test and an RMSE of 0.291 against 0.275. The selector's own exposure
cap, `MaxInfoSelector(r_max=0.2)` ({ref}`selection-exposure-cap`), which needs no calibration, gave
the same RMSE with no rate above 0.200, on the same examinees tested one after another.

**A published comparison.** For the design of Barrada et al.'s first study, 25-item tests from a
bank of 500 3PL items by maximum information, with maximum-likelihood estimates and
$r_{\max} = 0.25$ {cite:p}`Barrada2008{pp. 499–500}`, a table calibrated with `calibrate`'s
defaults and 1,000 new examinees per iteration put a share of the items in each interval of
exposure rates within 0.02 of their Table 1 {cite:p}`Barrada2008{p. 503, Table 1}`: 4% had rates
in $(0.25, 0.30]$, against their 5%. They report that the method did not hold every rate below $r_{\max}$ (p. 501); most such
items sit at the cap, where sampling error alone puts about half of the observed rates above it.
Here one item exceeded 0.26 on 10,000 examinees.

**Another population or selector.** A table belongs to the item bank and test design it was
calibrated with {cite:p}`Stocking1995{p. 11}`, and to its population and selector. The table above
let one item reach 0.336 with examinees from $\mathcal{N}(0.5, 1)$ and 0.266 from
$\mathcal{N}(0, 1.5^2)$; with {py:class}`~catsim.selection.UrrySelector` in place of maximum
information, 0.634. Calibrate a new table when the bank, the design or the population changes
{cite:p}`Georgiadou2007{p. 27}`.

**Running out of items.** Each declined item is lost for the rest of the test. With a selector that
proposes the best remaining item, as above, no test ran out; the list of a
{doc}`linear selector </api/techniques/selection/linear-selector>` can.

**Live testing.** The control draws once for each proposal, from the generator of the `select`
call. A second `select` for the same session, as when a page is reloaded, draws again and may give
another item: keep the item shown until it is answered ({doc}`/embedding-catsim`).

## Guarantees

1. An item whose acceptance probability is 1 is administered whenever it is proposed, and a table of
   ones gives the same tests as no control, seed for seed.
2. An item whose acceptance probability is 0 is never administered, and an item declined once is
   not given to that examinee for the rest of the test.
3. `calibrate` returns 1 for every item that no averaged iteration proposed to more than
   $r_{\max}$ of its examinees, and a value in $[r_{\max}, 1]$ for the others.
4. A table of another length than the bank raises an error when the control is asked about a
   proposal.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.exposure.SympsonHetterControl
   :members:
   :show-inheritance:

.. autofunction:: catsim.exposure.calibrate

.. autofunction:: catsim.exposure.sympson_hetter_update
```

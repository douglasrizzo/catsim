# Stopping Criteria

```{py:module} catsim.stopping
```

Stopping criteria determine when an adaptive test should terminate. The engine
asks its stopper about the session before the first item and after each
response, and the stopper says whether the test ends there. Each stopper checks
one criterion, and a {class}`~catsim.stopping.StopRule` combines several.

## Implemented

```{toctree}
:maxdepth: 1

max-length-stopper
standard-error-stopper
confidence-interval-stopper
min-info-bank-stopper
sprt-stopper
glr-stopper
stochastic-curtailment-stopper
pser-stopper
```

(combining-stopping-rules)=

## Combining stoppers

A variable-length test usually needs more than one criterion: a precision or
classification target that ends the test once it is met, a cap on the test length
for the examinees who never meet it, and often a minimum length, so that no test
ends after a handful of responses. {class}`~catsim.stopping.StopRule` holds such a
combination. With $n$ administered items, a minimum length $n_{\min}$ and stoppers
$S_1, \dots, S_K$, it stops when

$$
n \ge n_{\min} \quad\text{and}\quad S_k \text{ holds for some } k.
$$

```python
from catsim.stopping import MaxLengthStopper, StandardErrorStopper, StopRule

# a standard error of at most 0.3 or 40 items, whichever comes first, and never fewer than 5 items
rule = StopRule(StandardErrorStopper(0.3), MaxLengthStopper(40), min_items=5)
```

`min_items` holds back every stopper in the rule, the length cap included. A rule
is itself a stopper, so it goes wherever a stopper does, another rule included.

:::{dropdown} Comparison with catR

catR caps its stopping criteria the same way: its `maxItems` meta-argument "imposes a
maximal test length and forces the test to stop if this length is reached, even
though the stopping rule is not yet satisfied" {cite:p}`Magis12{p. 18}`. catR
also stops as soon as any rule of its `stop` list holds, as a rule of the
matching stoppers does; the parity tests
({doc}`ADR-0020 </adr/0020-catr-as-the-reference>`) find catR's decisions for a
length and a precision rule together and for two classification thresholds, and
the page of each stopper with a catR counterpart says which catR rule it is.
:::

Stoppers are pure, so a rule can be asked again after a run.
{meth}`~catsim.stopping.StopRule.satisfied` returns the stoppers that hold for a
session's final items, estimate and standard error, which tells, for example,
whether a session met its precision target or ran to the cap.

No stopper checks whether the item bank is exhausted: when the selector has no
item left to give, the engine ends the session itself.

```{eval-rst}
.. autoclass:: catsim.stopping.StopRule
   :members:
   :show-inheritance:
```

(classifying-examinees)=

## Classifying examinees

A classification stopper, the
{doc}`SPRT </api/techniques/stopping/sprt-stopper>`, the
{doc}`GLR </api/techniques/stopping/glr-stopper>` or the
{doc}`stochastic curtailment stopper </api/techniques/stopping/stochastic-curtailment-stopper>`,
ends the test once the responses place the examinee on one side of a cut score.
Its `classify` method
returns that side as a {class}`~catsim.stopping.Classification`. Asked with a
finished session's context, which carries the session's items, responses and final
estimate, it classifies the session whichever stopper ended it, the length cap
included; {meth}`~catsim.stopping.StopRule.satisfied` with the same context tells
which stoppers hold.

```python
from irtlib import ItemBank

from catsim import CatEngine, simulate
from catsim.estimation import MLEstimator
from catsim.initialization import FixedPointInitializer
from catsim.selection import MaxInfoSelector
from catsim.stopping import MaxLengthStopper, SPRTStopper, StopRule

sprt = SPRTStopper(cut_score=0.0, indifference=0.3)
rule = StopRule(sprt, MaxLengthStopper(30), min_items=5)
engine = CatEngine(ItemBank.generate(300, rng=0), FixedPointInitializer(0.0), MaxInfoSelector(), MLEstimator(), rule)

result = simulate(engine, true_thetas=[-1.5, -0.2, 0.2, 1.5], rng=0)
for session in result.sessions:
    context = engine.context(session)
    print(len(session.administered_items), sprt.classify(context), rule.satisfied(context))
```

Here the SPRT ends the tests of the examinees at -1.5 and 0.2, and that of the
examinee at -0.2 on the 30th item, where the cap holds too; the examinee at 1.5
runs to the cap of 30 items, and `classify` places that examinee on the side the
responses favor.

```{eval-rst}
.. autoclass:: catsim.stopping.Classification
   :members:
```

## Class Hierarchy

```{autoclasstree} catsim.stopping
:full:
:strict:
:namespace: catsim
```

## References

```{bibliography}
:filter: docname in docnames
```

## Base Class

```{eval-rst}
.. autoclass:: catsim.stopping.BaseStopper
   :members:
```

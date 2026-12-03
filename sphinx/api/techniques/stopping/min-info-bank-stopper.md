# Minimum Information in Bank Stopper

:Class: {py:class}`catsim.stopping.MinInfoInBankStopper`
:Sources: {cite:t}`Dodd1989`; {cite:t}`Choi2011`

## Motivation

The minimum-information stopper ends a test once no item left in the bank would tell much more
about the examinee. Where the
{doc}`standard-error stopper </api/techniques/stopping/standard-error-stopper>` asks whether the
ability estimate is already precise enough, this stopper asks whether any item the test may still
give is worth administering, judged by its information at the current estimate.

When a bank's information is peaked, the two criteria may part ways for examinees at the extremes
of the ability scale, for whom the bank has few informative items: the standard-error criterion may
administer items that suit them poorly in an attempt to reach its target, and the
minimum-information criterion is likely to give them much shorter tests
{cite:p}`Dodd1989{p. 135}`. Used alone, the minimum-information criterion keeps administering items
to examinees for whom informative items are abundant, and to prevent this it may be combined with
the standard-error criterion {cite:p}`Choi2011{Introduction}`: the test then ends once the standard
error reaches its target or once no remaining item is informative enough, whichever comes first
{cite:p}`Choi2011{Method, "Stopping Criteria"}`. It typically measures less precisely than the
standard-error criterion, because it ends the tests where information is scarce
{cite:p}`Choi2011{Introduction}`. The stopper suits thin banks, and banks that cover the ability
scale unevenly, as a safety net beside a precision target.

## Definition

Let $C$ be the candidate items, those neither administered nor excluded, such as the items an
exposure control declined, and $I_i(\hat{\theta})$ the Fisher information of item $i$ at the
current ability estimate, which {py:func}`irtlib.irt.information` computes. With a threshold
$\epsilon$, the stopper ends the test when no candidate item gives at least $\epsilon$:

$$
\max_{i \in C} I_i(\hat{\theta}) < \epsilon .
$$

{cite:t}`Dodd1989{p. 136}` stopped the test "when no item remained in the pool (not yet
administered) that had an item information value of at least .50 for the current θ estimate", so
an item whose information equals the threshold keeps the test going. {cite:t}`Choi2011{Method,
"Stopping Criteria"}` stopped it "when no item remaining in the pool can provide a predetermined
minimum level of information". When no candidate item is left, the stopper does not hold: the
engine ends the session because the bank ran out, as under any stopper
({doc}`ADR-0010 </adr/0010-how-a-session-ends>`).

Both studies used items with five response categories under the graded response model
{cite:p}`Dodd1989{p. 133}`, {cite:p}`Choi2011{Method, "Construction of Item Pools"}`; catsim
applies the criterion to the dichotomous items of its logistic models.

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``min_info``
     - required
     - Information threshold :math:`\epsilon`. Must be positive and finite.
       :cite:t:`Dodd1989{p. 136}` and :cite:t:`Choi2011{Method, "CAT Simulations"}` used 0.5 for
       five-category items. A 2PL item with discrimination 1 gives at most 0.25: choose the
       threshold on the scale of the bank's own items.
```

## Behavior and Comparison

In the simulations of {cite:t}`Dodd1989{pp. 138-140}`, with a cap of 20 items, maximum likelihood
estimation failed to converge far more often under the minimum-information criterion than under the
standard-error criterion (Table 4). For examinees with very high or very low abilities, the
estimates moved toward the extremes of the bank after relatively few items, few items there met
the .50 threshold, and the majority of those examinees received only five or six items, so their
tests ended before their estimates were stable. The tests were nonetheless longer on average than
under a standard error of 0.25: 17.4 against 15.5 items with 30 items in the bank, and 19.8 against
14.4 with 60 (Table 5). The standard-error criterion gave fewer items, fewer failures to converge
and estimates that correlated more highly with the true abilities {cite:p}`Dodd1989{p. 142}`.

Combined with a standard error of 0.3, between 3 and 15 items, the criterion never gives a longer
test than the standard-error criterion alone, since it can only end a test before the target is
reached, and the root mean squared error of its estimates was higher in every bank
{cite:p}`Choi2011{Results, Tables 1 and 3}`. In banks whose information lay above most examinees'
abilities, it gave examinees at or below an ability of -1.5 substantially fewer items, with a
measurement precision the authors call "unacceptably poor", and they judged the threshold of 0.5
too high for those banks {cite:p}`Choi2011{Results, "Results Conditional on Theta"}`. Their
combination is a {class}`~catsim.stopping.StopRule` (see {ref}`combining-stopping-rules`):

```python
from catsim.stopping import MaxLengthStopper, MinInfoInBankStopper, StandardErrorStopper, StopRule

# a standard error of 0.3, no candidate item giving 0.5, or 15 items, whichever comes first,
# and never fewer than 3 items
rule = StopRule(StandardErrorStopper(0.3), MinInfoInBankStopper(0.5), MaxLengthStopper(15), min_items=3)
```

The engine asks the stopper before the first item too, so a bank with no item informative enough at
the starting estimate ends the test with no item administered; a `min_items` of at least 1 prevents
it, and both studies administered at least one item. Excluded items are not candidates, so a
recorded examinee's unanswered items cannot keep a test going, and the items an exposure control
declined stop counting from the next response on. When the items a session can be given run out,
the stopper does not hold, and the engine ends the session with `StopReason.NO_ITEMS`.

:::{dropdown} Comparison with catR

The stopper is catR's `minInfo` rule (`checkStopRule`, catR 3.17), which takes the information at
the provisional estimate of every item not yet administered and stops when the largest is at most
the threshold. The parity tests ({doc}`ADR-0020 </adr/0020-catr-as-the-reference>`) find catR's
decisions with the most informative remaining item $10^{-9}$ above and below the threshold, with
the most informative item already administered, with one item left, and with a length rule; and
catR's test lengths in whole tests on recorded responses, with maximum-information selection and
each estimator, which the rule ends before the length cap for some examinees. They keep three
departures. When the largest information equals the threshold, catR stops and catsim goes on, as
Dodd et al.'s "at least" reads. When no item is left, catR's rule takes the largest of no
information and stops, where catsim's stopper does not hold and the engine ends the session.
catR's `randomCAT` passes the rule every item not yet administered, those its `nAvailable`
argument makes unavailable included, where catsim leaves out the excluded items. catR also checks
its rules only after the first response; a `min_items` of 1 does the same in catsim.
:::

## Guarantees

1. The stopper stops the test exactly when at least one item is neither administered nor excluded and every such item gives less than `min_info` at the current estimate; an item that gives exactly `min_info` keeps the test going.
2. It never ends a session because no item is left: the engine does, with `StopReason.NO_ITEMS`.
3. Its decision depends on the current estimate and on which items are candidates, not on the standard error.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.stopping.MinInfoInBankStopper
   :members:
   :show-inheritance:
```

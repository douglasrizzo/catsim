# Predicted Standard Error Reduction Stopper

:Class: {py:class}`catsim.stopping.PSERStopper`
:Sources: {cite:t}`Choi2011`

## Motivation

The {doc}`standard-error stopper </api/techniques/stopping/standard-error-stopper>` can be
inefficient in two ways. It keeps giving items to examinees whose target standard error the bank
cannot reach. It also stops as soon as the target is met, even when one or two more items would
still improve precision a lot {cite:p}`Choi2011{Introduction}`. The predicted standard error
reduction stopping rule (PSER) of {cite:t}`Choi2011` keeps the standard-error target and asks
whether another item is worth giving. It predicts how much the best item left would reduce the
standard error. Before the target is met, it stops the test when that reduction is negligible.
Once the target is met, it continues the test while the reduction is still substantial.

The authors designed the rule for short tests "where reduction of testing burden is of great
importance" {cite:p}`Choi2011{Discussion}`, such as medical and psychiatric assessments, which
target a narrower range of abilities than most achievement tests
{cite:p}`Choi2011{Introduction}`.

## Definition

Let $C$ be the candidate items, those neither administered nor excluded, and $\tau$ the target
standard error. The standard error $SE$ is the standard deviation of the posterior of the responses
$\mathbf{u}$. The standard error predicted after candidate item $i$ is the square root of the
item's predictive posterior variance, the objective of minimum expected posterior variance (MEPV)
item selection {cite:p}`Choi2011{Method, "Stopping Criteria"}`:

$$
SE_i^{+}
=
\left[
  \sum_{r} p_i(r \mid \mathbf{u})\,
  \mathrm{Var}(\theta \mid \mathbf{u}, U_i = r)
\right]^{1/2},
$$

where $p_i(r \mid \mathbf{u})$ is the posterior predictive probability of response $r$ to item
$i$, correct or incorrect for catsim's items, and $\mathrm{Var}(\theta \mid \mathbf{u}, U_i = r)$
is the variance of the posterior after that response. The largest predicted reduction is

$$
\Delta = \max_{i \in C} \left( SE - SE_i^{+} \right).
$$

With two thresholds, $H^{+}$ (hyper) and $H^{-}$ (hypo), the test stops when

$$
\Delta < H^{+} \ \text{if}\ SE < \tau,
\qquad
\Delta < H^{-} \ \text{if}\ SE \ge \tau .
$$

{cite:t}`Choi2011{Method, "Stopping Criteria"}` state it with $H^{+} = 0.03$ and $H^{-} = 0.01$:
"When the standard error associated with the current theta estimate falls below the target
stopping threshold, the minimum SE stopping rule calls a stop cue. Then the PSER assesses if any
remaining item in the pool is expected to reduce the standard error by 0.03 or more. An
affirmative answer overrides the stop cue and continues the CAT." Before the target is met, it
"assesses if any remaining item in the pool is expected to reduce the standard error by at least
0.01. A negative answer will override the continue cue and the CAT will be stopped." So a standard
error equal to the target does not meet it, and a reduction equal to a threshold keeps the test
going. Their tests were also bounded in length: every test had between 3 and 15 items
{cite:p}`Choi2011{Method, "CAT Simulations"}`. In catsim those bounds are a
{class}`~catsim.stopping.StopRule`'s `min_items` and a {class}`~catsim.stopping.MaxLengthStopper`
(see {ref}`combining-stopping-rules`):

```python
from catsim.stopping import MaxLengthStopper, PSERStopper, StopRule

# Choi et al.'s rule: a target of 0.3, hyper 0.03 and hypo 0.01, and 3 to 15 items
rule = StopRule(PSERStopper(0.3), MaxLengthStopper(15), min_items=3)
```

### Computation

The stopper computes both standard errors from its own posterior. The posterior is evaluated on a
grid, under a prior, and both default to those of the
{doc}`EAP estimator </api/techniques/estimation/eap-estimator>`: 121 nodes from −6 to 6 and the
standard normal prior. {py:func}`irtlib.quadrature.expected_posterior_variance` computes each
candidate's predictive posterior variance. {cite:t}`Choi2011{Method, "CAT Simulations"}`
estimated ability by EAP under a standard normal prior, so their standard error is this posterior
standard deviation. With the EAP estimator on the same grid and prior, the stopper's standard error
is exactly the one the session reports. With another estimator, such as maximum likelihood, the
stopper still judges the posterior's standard deviation, which differs from the standard error the
estimator reports.

catsim departs from the study in three ways:

- **Excluded items.** The study used no exposure control. catsim leaves out the excluded items,
  such as the items an exposure control declined or the items a recorded examinee did not answer.
- **Selection.** The study selected items by MEPV, so the item given next was the one with the
  largest predicted reduction. With another selector, the stopper still judges the best candidate
  item, which may not be the one the selector gives next.
- **Items.** The study's items had five response categories under the graded response model
  {cite:p}`Choi2011{Method, "Construction of Item Pools"}`. catsim's items are dichotomous.

Before the first item the posterior is the prior, and the rule applies to it. Choi et al. gave
every test at least 3 items, and a `min_items` of at least 1 keeps catsim from stopping before the
first item.
When no candidate item is left, the stopper does not hold. The engine then ends the session with
`StopReason.NO_ITEMS` ({doc}`ADR-0010 </adr/0010-how-a-session-ends>`).

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``max_se``
     - required
     - Target standard error :math:`\tau`, met once the standard error is below it. Must be
       positive. :cite:t:`Choi2011{Method, "CAT Simulations"}` used 0.3.
   * - ``hyper``
     - ``0.03``
     - Threshold :math:`H^{+}`: once the target is met, a predicted reduction at least this large
       keeps the test going. Must be finite and not negative.
   * - ``hypo``
     - ``0.01``
     - Threshold :math:`H^{-}`: until the target is met, a predicted reduction at least this large
       keeps the test going. Must be finite and not negative.
   * - ``grid``
     - ``None``
     - Quadrature grid of the posteriors; ``None`` is the EAP estimator's default grid.
   * - ``log_prior``
     - ``None``
     - Log-density of the prior; ``None`` is the standard normal, the EAP estimator's default.
```

{cite:t}`Choi2011{Discussion}` set $H^{+}$ three times as large as $H^{-}$ because they considered
stopping after the target is met a smaller risk than stopping before it. They note that their
results depend on the thresholds chosen. In banks that do not match the population, the hypo
threshold "may need to be adjusted based on the pool size"
{cite:p}`Choi2011{Results, "Results Conditional on Theta"}`.

## Behavior and Comparison

{cite:t}`Choi2011` compared the rule with the standard-error rule and with a minimum-information
rule. They simulated four banks of 30 or 90 items, whose information matched the population or lay
about 1.5 above it {cite:p}`Choi2011{Method, "Construction of Item Pools"}`. The tests used MEPV
selection, EAP estimates, a target of 0.3 and 3 to 15 items.
Here a "hyper case" is a test the rule continued past the target, and a "hypo case" a test it
stopped before the target:

- **Prevalence.** Hyper cases were 28.4% to 45.8% of the tests, most in the 90-item matched bank.
  Hypo cases were 1.2% to 18.4%, most in the 30-item mismatched bank
  {cite:p}`Choi2011{Results, "Number of Items Administered"}`.
- **Test length.** Hyper cases received about one item more than under the standard-error rule,
  and hypo cases two to five fewer. Overall, the rule gave 0.635 items fewer in the 30-item
  mismatched bank and 0.436 more in the 90-item matched bank
  {cite:p}`Choi2011{Results, "Number of Items Administered"}`.
- **Precision.** Its root mean squared error was the lowest of the three rules in every bank but
  the 30-item mismatched one, where it equaled the standard-error rule's
  {cite:p}`Choi2011{Results, "RMSE"}`.
- **By ability.** Hyper cases were most frequent at the center of the bank's information, and hypo
  cases where it floors. In the mismatched banks, at abilities of −1.5 and below, the
  standard-error rule gave almost every examinee the full 15 items; the PSER gave about six fewer
  in the 30-item bank and about two fewer in the 90-item bank
  {cite:p}`Choi2011{Results, "Results Conditional on Theta"}`.

The authors conclude that the rule "shortened the CAT when information was scarce without unduly
compromising measurement precision; and it attained higher precision when information was abundant
without unduly lengthening the CAT" {cite:p}`Choi2011{Discussion}`. Some individual hypo cases
had substantially larger errors than under the standard-error rule
{cite:p}`Choi2011{Results, "Results Conditional on Theta"}`, and the authors keep a minimum test
length as the safeguard against stopping too early {cite:p}`Choi2011{Discussion}`.

The stopper replaces the standard-error stopper rather than joining it: both of its branches already
compare the standard error with the target. A {class}`~catsim.stopping.StopRule` that also holds a
{class}`~catsim.stopping.StandardErrorStopper` ends the tests that the hyper threshold would
continue. The {doc}`minimum-information stopper </api/techniques/stopping/min-info-bank-stopper>`
also ends tests where the bank has little left to give, judged by item information instead of a
predicted standard error. In a rule with a standard-error stopper, as Choi et al. compared it, it
cannot keep a test going once the target is met.

## Guarantees

1. Below `max_se`, the stopper stops the test exactly when no candidate item is predicted to reduce the standard error by at least `hyper`. At or above `max_se`, it stops exactly when none is predicted to reduce it by at least `hypo`.
2. A standard error equal to `max_se` does not meet the target, and a predicted reduction equal to a threshold keeps the test going.
3. With the EAP estimator on the same grid and prior, the standard error it compares with `max_se` is the one the session reports. With any estimator, the session's estimate and reported standard error do not change its decision.
4. It never ends a session because no item is left: the engine does, with `StopReason.NO_ITEMS`.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.stopping.PSERStopper
   :members:
   :show-inheritance:
```

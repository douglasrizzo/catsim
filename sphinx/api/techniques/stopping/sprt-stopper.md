# Sequential Probability Ratio Test Stopper

:Class: {py:class}`catsim.stopping.SPRTStopper`
:Sources: {cite:t}`Wald1947`; {cite:t}`Reckase1983`; {cite:t}`Reckase1981`; {cite:t}`Bartroff2008`

## Motivation

Most catsim stoppers end a test on its length or on the precision of the ability
estimate. When the result of a test is a decision, such as pass or fail, or
master or non-master, the
{doc}`confidence-interval stopper </api/techniques/stopping/confidence-interval-stopper>`
decides from the estimate and its standard error.

The sequential probability ratio test (SPRT) decides from the likelihood of the
responses instead. {cite:t}`Wald1947` designed it for quality control
{cite:p}`Reckase1981{p. 1}`, and {cite:t}`Reckase1981{pp. 1-4}` paired it with
adaptive testing: after each item, the test stops as soon as the responses favor
one side of a cut score strongly enough. An examinee far from the cut score needs
little precision to be classified, so the test can be short for those examinees
and long only for the ones near the cut {cite:p}`Reckase1981{p. 1}`.

For independent, identically distributed observations, the SPRT is optimal only
when the true ability is exactly one of its two hypothesized points. In an
adaptive test the responses are not identically distributed, and the test is
truncated at a maximum length, so that optimality theory does not apply
{cite:p}`Bartroff2008{Sections 1 and 2.1}`.

## Definition

The test needs a *cut score* $\theta_c$, the ability that separates the two
classifications, and an *indifference region* of half-width $\delta$ around it,
within which either classification is acceptable
{cite:p}`Reckase1981{p. 3}`. The limits of the region are the two hypotheses:

$$
H_0: \theta = \theta_c - \delta,
\qquad
H_1: \theta = \theta_c + \delta.
$$

After $n$ responses $\mathbf{u}$, the statistic is the log-likelihood ratio of the
responses at the two points, with the likelihood of
{py:func}`irtlib.irt.log_likelihood`:

$$
\Lambda_n
=
\log \frac{L(\mathbf{u} \mid \theta_c + \delta)}{L(\mathbf{u} \mid \theta_c - \delta)}.
$$

Wald's decision bounds are

$$
A = \log\frac{1-\beta}{\alpha},
\qquad
B = \log\frac{\beta}{1-\alpha},
$$

where $\alpha$ is the probability of classifying above the cut an examinee at
$\theta_c - \delta$, and $\beta$ the probability of classifying below the cut an
examinee at $\theta_c + \delta$. The ratio, its bounds and the meaning of $\alpha$
and $\beta$ are those of {cite:t}`Reckase1981{p. 3, Equations 3-5}`, on the log
scale. {cite:t}`Bartroff2008{Equation 5}` write the bounds with $\alpha$ and
$\beta$ in each other's place; the two forms agree when $\alpha = \beta$. After
each response the test

$$
\text{classifies above the cut if } \Lambda_n \ge A,
\qquad
\text{classifies below the cut if } \Lambda_n \le B,
$$

and administers another item otherwise. A statistic exactly at a bound stops the
test, as in {cite:t}`Bartroff2008{Equations 3 and 4}`. The error rates must be
positive with $\alpha + \beta < 1$, which puts $A$ above 0 and $B$ below it, so the
test does not stop before the first response, where $\Lambda_0 = 0$.

A test with a maximum length can end with neither bound reached.
{cite:t}`Reckase1981{p. 4}` then classified the examinee above the cut if the
likelihood ratio was above 1, that is, if $\Lambda_n > 0$, and below it if the
ratio was below 1, and the stopper does the same. Later studies of the truncated
SPRT classify by the midpoint $(A + B)/2$ of the bounds instead
{cite:p}`Bartroff2008{Equations 6 and 7}`. The two rules agree when
$\alpha = \beta$, where the midpoint is 0; the stopper puts a statistic of exactly
0 below the cut, as Bartroff et al.'s midpoint rule then does.

{cite:t}`Reckase1981{p. 5}` assigned four grades by running one SPRT at each of
three cut scores, and {cite:t}`Weissman2007` proposed selecting the items of
adaptive multiple-category classification tests by mutual information, and
simulated a four-category test. The stopper takes a single cut score.

## Parameters

```{eval-rst}
.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``cut_score``
     - required
     - Cut score :math:`\theta_c`, finite.
   * - ``indifference``
     - ``0.2``
     - Half-width :math:`\delta` of the indifference region, positive and finite.
       The default is the .2 of :cite:t:`Finkelman2008{p. 457}`, who took it from
       one of the simulations of :cite:t:`Eggen1999`. Other choices are the .45 of
       :cite:t:`Reckase1981{p. 5}`, one standard error on either side of each cut
       score on his ability scale, and the .25 of
       :cite:t:`Bartroff2008{Section 3.1}`.
   * - ``alpha``
     - ``0.05``
     - Nominal probability :math:`\alpha` of classifying above the cut an examinee
       at :math:`\theta_c - \delta`. :cite:t:`Reckase1981{p. 6}` set
       :math:`\alpha = .02` and :math:`\beta = .10`, since classifying an examinee
       above the cut wrongly was the more serious error.
   * - ``beta``
     - ``0.05``
     - Nominal probability :math:`\beta` of classifying below the cut an examinee
       at :math:`\theta_c + \delta`. ``alpha`` and ``beta`` must be positive, with a
       sum below 1.
```

## Behavior and Comparison

Narrower indifference regions and lower error rates ask for more evidence, and so
for longer tests: "The higher the error rates and the wider the indifference
region, the fewer the items that need to be administered"
{cite:p}`Reckase1981{p. 3}`. An examinee near the cut score may never be
classified, so the stopper is usually combined with a length cap, and often a
minimum length, in a {class}`~catsim.stopping.StopRule`, such as
`StopRule(SPRTStopper(cut_score=0.0), MaxLengthStopper(20), min_items=5)`. The
stopper's `classify` method then gives each session's classification, whichever
stopper ended it ({ref}`classifying-examinees`).

The cap decides more often than it may seem. {cite:t}`Reckase1981{p. 8}` capped
his tests at 20 items, and his one-parameter logistic tests "seldom" classified
within 20 items, while his three-parameter ones did "about half the time". With an
indifference region of half-width .25 and a cap of 50 items,
{cite:t}`Bartroff2008{Section 3.1, Table 1}` found that the cap ended nearly every
test of an examinee at $\theta_c + \delta$ when $\alpha = \beta \le .01$, with
average lengths of 49.7 to 50 items. Because the bounds are those of the test
without a cap, a capped test misclassifies more often than $\alpha$ and $\beta$
say: in the same study, with $\alpha = \beta$ anywhere from .001 to .1, about
16% of the examinees at $\theta_c + \delta$ were classified below the cut.

The decision reads only the items and the responses, so it is the same whatever
the estimator; the estimate steers only the selection of the items.
{cite:t}`Reckase1981{p. 4}` selected each item by its information at the current
maximum-likelihood estimate.

The SPRT differs from the confidence-interval stopper, which stops once the
confidence interval $\hat{\theta} \pm z\,SE(\hat{\theta})$ no longer contains the
cut score {cite:p}`Magis12{p. 11}`. The SPRT compares the likelihood at two points
around the cut instead of using the estimate and its standard error; its $\alpha$
and $\beta$ are the error rates of the classification at those two points, rather
than the significance level of an interval; and it needs an indifference region,
which the interval does not.

## Guarantees

1. The stopper holds once $\Lambda_n$ reaches $A$ or $B$, and only then.
2. Reaching $A$ classifies the examinee above the cut score, and reaching $B$
   below it.
3. The stopper never holds before the first response.
4. A test that another stopper, or the end of the item bank, ended first is
   classified above the cut score if $\Lambda_n > 0$, and below it otherwise.
5. The same items and responses give the same decision and classification,
   whatever the estimator, the estimate or its standard error.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.stopping.SPRTStopper
   :members:
   :show-inheritance:
```

# Generalized Likelihood Ratio Stopper

:Class: {py:class}`catsim.stopping.GLRStopper`
:Sources: {cite:t}`Bartroff2008`

## Motivation

The {doc}`SPRT stopper </api/techniques/stopping/sprt-stopper>` weighs the
responses at two fixed points, the ends of an indifference region around a cut
score, and is optimal only for an examinee exactly at one of them
{cite:p}`Bartroff2008{Section 2.1}`. Its statistic does not use what the
responses say about where the examinee's ability lies beyond those two points.

The generalized likelihood ratio (GLR) rule replaces one of the two points with
the current ability estimate, so the statistic "self-tunes" to the information
about the examinee's ability accumulating in the estimate
{cite:p}`Bartroff2008{Section 2.1}`. In their simulations with a maximum of 50
items, the GLR test classified about as many examinees below the cut as a
truncated SPRT whose final threshold was adjusted to the nominal error rate, at
every ability up to the upper end of the indifference region, and was about half
as long for examinees at or above that end
{cite:p}`Bartroff2008{Section 3.1, Table 2}`.

## Definition

{cite:t}`Bartroff2008{Section 2.1}` test the hypothesis of mastery,
$\theta \ge \theta_+$, against non-mastery, $\theta \le \theta_-$, where
$(\theta_-, \theta_+)$ is the indifference region around the cut score; catsim
takes $\theta_\pm = \theta_c \pm \delta$. Let $\hat{\theta}_n$ be the
maximum-likelihood estimate after $n$ items and $\ell_n(\theta)$ the
log-likelihood of the responses ({py:func}`irtlib.irt.log_likelihood`). The two
GLR statistics are

$$
\Lambda_n^{+} = \ell_n(\hat{\theta}_n) - \ell_n(\theta_c - \delta),
\quad \text{defined when } \hat{\theta}_n > \theta_c - \delta,
$$

$$
\Lambda_n^{-} = \ell_n(\hat{\theta}_n) - \ell_n(\theta_c + \delta),
\quad \text{defined when } \hat{\theta}_n < \theta_c + \delta.
$$

$\Lambda_n^{+}$ weighs the evidence against the abilities below the region, and
$\Lambda_n^{-}$ the evidence against those above it. Before the maximum length
$n_{\max}$, the test stops and classifies below the cut if $\Lambda_n^{-} \ge A$,
and above the cut if $\Lambda_n^{+} \ge B$
{cite:p}`Bartroff2008{Equations 8 and 9}`; if both hold, which happens only when
the thresholds are artificially small, it classifies above the cut
{cite:p}`Bartroff2008{Section 2.1}`. At $n = n_{\max}$ it classifies below the
cut if and only if $\hat{\theta}_n < \theta_c + \delta$ and $\Lambda_n^{-} \ge C$
{cite:p}`Bartroff2008{Equation 10}`. Unlike the SPRT statistic, both statistics
can be positive while $\hat{\theta}_n$ lies inside the indifference region, so
the test can stop there, where either classification is acceptable.

The stopper departs from {cite:t}`Bartroff2008` in four ways:

- **Alternative.** Bartroff et al. compare with the *implied alternative*
  $\theta_-^{(N)}$, the ability below $\theta_+$ against which the fixed-length
  likelihood ratio test of their maximum length $N$ has both of their target
  error rates, rather than with $\theta_-$ {cite:p}`Bartroff2008{Section 2.1}`;
  the stopper uses $\theta_c - \delta$, as the SPRT does.
- **Thresholds.** Wald's approximations do not apply to GLR statistics, so
  Bartroff et al. calibrate $A$, $B$ and $C$ to the target error rates by Monte
  Carlo simulation or by normal approximations
  {cite:p}`Bartroff2008{Section 2.1, Equations 11-19}`; in their example,
  $A = 3.7$, $B = 3.3$ and $C = 1.4$ for error rates of .05 and $N = 50$
  {cite:p}`Bartroff2008{Section 3.1}`. The stopper's default is one uncalibrated
  threshold for both decisions, $\log(1/\alpha)$ from the parameter `alpha`,
  about 3.0 at $\alpha = .05$, whose error rates are unknown; `threshold`
  replaces it.
- **Minimum length.** Bartroff et al. allow stopping only from item $\rho N$, a
  fraction $\rho$ of their maximum length, 5 in their example
  {cite:p}`Bartroff2008{Section 3.1}`; a {class}`~catsim.stopping.StopRule`'s
  `min_items` plays that role.
- **Maximum length.** The stopper does not know $n_{\max}$. A test that a length
  cap ends with neither statistic at the threshold is classified by the side of
  the cut score on which $\hat{\theta}_n$ lies, instead of by Equation 10; a
  $\hat{\theta}_n$ exactly at the cut score classifies below it.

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
       one of the simulations of :cite:t:`Eggen1999`;
       :cite:t:`Bartroff2008{Section 3.1}` used .25.
   * - ``alpha``
     - ``0.05``
     - In (0, 1). Sets the default threshold, :math:`\log(1/\alpha)`, and
       nothing else: with one threshold for both decisions, it sets neither error
       rate.
   * - ``threshold``
     - ``None``
     - Threshold of both statistics, positive and finite, in place of the one
       from ``alpha``: for example one calibrated by simulation to the error rates
       a study targets.
```

## Behavior and Comparison

The statistics read the current estimate, the one the engine's estimator gives.
The definition's $\hat{\theta}_n$ is the maximum-likelihood estimate, so pair the
stopper with {class}`~catsim.estimation.MLEstimator`; with another estimator the
statistics are those of its estimate, which is not the test Bartroff et al.
studied. After all-correct or all-incorrect responses, where the
maximum-likelihood estimate is infinite, every catsim estimator returns a finite
one ({doc}`estimation techniques </api/techniques/estimation/index>`), and the
statistics are those of that estimate. Bartroff et al. chose each item by its
Fisher information at the maximum-likelihood estimate, and at the cut score while
that estimate did not exist {cite:p}`Bartroff2008{Section 3.1}`.

The default threshold is not calibrated: `alpha` sets it, not the error rates of
the test. For target error rates of .05, Bartroff et al.'s calibrated $A$ and $B$
were 3.3 to 3.8 and their $C$ 1.4 to 1.47
{cite:p}`Bartroff2008{Sections 3.1 and 3.2}`, but for statistics against their
implied alternative rather than $\theta_c - \delta$, so they do not carry over to
this stopper. For target error rates, find the threshold by simulation, as they
did, and pass it as `threshold`. Combine the stopper with a length cap and a
minimum length in a {class}`~catsim.stopping.StopRule`, such as
`StopRule(GLRStopper(cut_score=0.0), MaxLengthStopper(50), min_items=5)`, which
gives Bartroff et al.'s lengths; `classify` then gives each session's
classification, whichever stopper ended it ({ref}`classifying-examinees`).

In {cite:t}`Bartroff2008{Section 3.1, Table 2}`, with a maximum of 50 items, the
GLR test was shorter than the truncated SPRT at every ability they simulated. At
and above $\theta_+$ it averaged 12.6 to 24.5 items, where the SPRT whose final
threshold was adjusted to the nominal error rate averaged 27.6 to 44.2, and at
every ability up to $\theta_+$ the two classified a similar proportion of
examinees below the cut. With exposure control and content balancing, the GLR
test was shorter than the truncated SPRT at every ability, by around 40% to 50%
at and above $\theta_+$ {cite:p}`Bartroff2008{Section 3.2, Table 3}`.

The {doc}`SPRT stopper's page </api/techniques/stopping/sprt-stopper>` compares
the likelihood-ratio rules with the confidence-interval stopper.

## Guarantees

1. The stopper holds once either statistic reaches the threshold, and only then;
   while the estimate lies inside the indifference region, both statistics can.
2. A statistic at the threshold classifies on its side of the cut score; when
   both reach it, the examinee is classified above the cut score.
3. The stopper never holds before the first response.
4. A test that another stopper, or the end of the item bank, ended first, with
   neither statistic at the threshold, is classified above the cut score if the
   estimate is above it, and below it otherwise.
5. The same items, responses and estimate give the same decision and
   classification; another estimate gives other statistics.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autoclass:: catsim.stopping.GLRStopper
   :members:
   :show-inheritance:
```

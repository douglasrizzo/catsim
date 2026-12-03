---
title: Calibrate the GLR stopper's three thresholds and its implied alternative by simulation
kind: feature
status: ready
priority: 2
effort: L
blocked_by: []
raised_by: [technique-wave report on the GLR stopper PR]
---

# Calibrate the GLR stopper's three thresholds and its implied alternative by simulation

## Problem

Bartroff, Finkelman and Lai's (2008) generalized likelihood ratio test, their modified
Haybittle-Peto test, decides with three thresholds, each with its own job (Section 2.1,
Equations 8 to 10). It tests mastery, $\theta \ge \theta_+$, against non-mastery. $\hat{\theta}_k$ is
the maximum-likelihood estimate after $k$ items, and $N$ is the maximum length. In catsim's
notation, $\Lambda_k^{-}$ is the statistic for classifying below the cut, and $\Lambda_k^{+}$ the one
for classifying above it.

- **$A$, the early decision below the cut.** The test stops before $N$ and classifies below the cut
  when $\hat{\theta}_k < \theta_+$ and
  $\Lambda_k^{-} = \ell_k(\hat{\theta}_k) - \ell_k(\theta_+) \ge A$ (Equation 8).
- **$B$, the early decision above the cut.** The test stops and classifies above the cut when
  $\hat{\theta}_k > \theta_-^{(N)}$ and
  $\Lambda_k^{+} = \ell_k(\hat{\theta}_k) - \ell_k(\theta_-^{(N)}) \ge B$ (Equation 9). The
  comparison point $\theta_-^{(N)}$ is the *implied alternative*: the ability at which the
  fixed-length likelihood ratio test of $N$ items has both target error rates.
- **$C$, the forced decision at $N$.** At $N$ items the test classifies below the cut if and only
  if $\hat{\theta}_N < \theta_+$ and $\Lambda_N^{-} \ge C$ (Equation 10).

The three are set together, by simulation, so that the test has the target error rates. At
$\theta_+$, a share $\varepsilon$ of the rate of classifying below the cut goes to the early
decisions and the rest to the forced one (Equations 12 and 13). At $\theta_-^{(N)}$, only the early
decisions above the cut are set, to their share $\varepsilon$ of that error rate (Equation 11): the
rate there is "close to" its target (Section 2.1). Wald's approximations do not apply to GLR
statistics (Section 2.1).

`GLRStopper` has one threshold for both early decisions, by default $\log(1/\alpha)$, about 3.0 at
$\alpha = .05$. Its error rates are unknown. It compares $\Lambda^{+}$ with $\theta_c - \delta$
rather than with the implied alternative. It has no $C$: a test that a length cap ends is
classified by the side of the cut score on which the estimate lies. A researcher who wants
Bartroff et al.'s test at target error rates cannot get it. They can tune the one threshold by
their own simulation, but they cannot have $A \ne B$, apply Equation 10 at the cap, or compare with
the implied alternative.

Calibrated thresholds belong to one design. Bartroff et al. found $A = 3.7$, $B = 3.3$, $C = 1.4$
and $\theta_-^{(N)} = -1.95$ with selection by maximum information (Section 3.1). With exposure
control and content balancing added on the same item pool, they found $A = 3.7$, $B = 3.8$,
$C = 1.47$ and $\theta_-^{(N)} = -2.11$ (Section 3.2). Their values cannot be reused: each design
needs its own calibration.

## Evidence

- **The thresholds and their calibration:** Bartroff et al. (2008), Section 2.1, Equations 8 to 13.
  Lai and Shih (2004) found $1/3 \le \varepsilon \le 1/2$ to work well, as cited there.
- **The procedure:** Section 3.1, last paragraph. Bartroff et al. ran two routines of 10,000
  simulated tests each, with $\alpha = \beta = .05$, $\varepsilon = 1/2$, $\rho N = 5$ and $N = 50$,
  on their item pool. Routine 1 found $\theta_-^{(N)}$, and Routine 2 then found $B$, $A$ and $C$ in
  that order, each by bracketing and bisection. They report that both routines "are stable and run
  quickly", the four values taking "a matter of minutes".
- **What uncalibrated bounds cost:** in the same section, the truncated SPRT with Wald's bounds at
  a nominal .05 had a Type I error rate of 16.1%.
- **The current state:** the GLR technique page lists the stopper's departures: Alternative,
  Thresholds and Maximum length. Raised in the report on the technique wave after the GLR stopper
  PR (#272), 2026-12-03. The maintainer asked for this card the same day.

## What catsim has now

- `GLRStopper(cut_score, indifference=0.2, alpha=0.05, threshold=None)` in
  `src/catsim/stopping/classification.py`:
  - `statistics(context)` returns $\Lambda^{+}$ and $\Lambda^{-}$ against $\theta_c - \delta$ and
    $\theta_c + \delta$, with $-\infty$ where one is not defined;
  - `stopping_threshold` is `threshold`, or $\log(1/\alpha)$;
  - `stop` holds once either statistic reaches it;
  - `classify` gives above the cut when both reach it, and the side of the cut score on which the
    estimate lies when neither does.
- The stopper does not know $N$. The minimum length $\rho N$ is a `StopRule`'s `min_items`.
- `catsim.exposure.calibrate`, the Sympson-Hetter calibration, takes the user's simulation as a
  callable and iterates on its output. That is the precedent for a calibration that runs the user's
  design without catsim owning a study layer (ADR-0016).
- `Session.estimates` records the estimate after every item. The statistics after each item can be
  recomputed from a finished session's items, responses and estimates.

## Proposal

### What the helper solves

Given a test design and target error rates, the helper returns the implied alternative and the
thresholds $A$, $B$ and $C$ that give the design those error rates, within Monte Carlo error. The
design is the bank, initializer, selector, estimator and exposure control, with the maximum length
$N$ and the minimum length $\rho N$.

### Requirements

1. **The user's design, through a callable.** The error rates depend on the items the selector
   gives, so the helper simulates the user's own design, as Bartroff et al. simulated theirs. As
   Sympson-Hetter's `calibrate` does, it takes the simulation as a callable: `tests(theta)` runs
   tests of $N$ items, capped by a `MaxLengthStopper(N)` with nothing stopping them earlier, for
   examinees at ability `theta`, and returns their sessions. The engine's estimator should be
   `MLEstimator`, the estimate Bartroff et al.'s statistics are defined on. The helper computes the
   statistics from each session's items, responses and estimates by the same rule as the stopper.
   Where the maximum-likelihood estimate does not exist, as with responses all correct or all
   incorrect, that rule is Open Question 7. The card assumes the likelihood's supremum there,
   computed from the responses and the items, not the Dodd's step estimate that `MLEstimator`
   records.
2. **One set of full-length tests per ability.** The thresholds do not change which items an
   examinee gets before the test stops. A stopped test is therefore a prefix of the full-length
   test of the same examinee, given the same random streams (ADR-0013). The helper replays the
   statistics along each session's items. One set of full-length tests at an ability gives the
   stopping length and decision under any $A$, $B$ and $C$, so the bisections need no new
   simulations. This is exact when an examinee's items do not depend on other examinees' test
   lengths. Under exposure control that reads the running exposure rates (an `r_max` cap), shorter
   tests change later examinees' items, so the replay only approximates a run with the calibrated
   stopper.
3. **Bartroff et al.'s order of solves**, in catsim's convention. On the SPRT page, $\alpha$ is the
   rate of classifying above the cut at the lower point and $\beta$ the rate of classifying below
   it at the upper point. Bartroff et al.'s $\alpha$ is catsim's $\beta$, and their $\beta$ is
   catsim's $\alpha$.
   1. $\theta_-^{(N)}$, by bisection on a candidate $\theta_-$. For each candidate, the
      fixed-length statistic $\ell_N(\theta_-) - \ell_N(\theta_+)$ first gets, at $\theta_+$, the
      critical value whose rate of classifying below the cut is $\beta$; then that test's rate of
      classifying above the cut at $\theta_-$ is compared with $\alpha$ (Section 3.1, Routine 1).
      The tests at $\theta_+$ serve every candidate, since only the statistic changes. Each
      candidate needs tests simulated at its own ability: this is the only step that calls `tests`
      more than once.
   2. $B$, at $\theta_-^{(N)}$ with $A = C = \infty$: the rate of an early decision above the cut is
      $\varepsilon\alpha$ (Equation 11).
   3. $A$, at $\theta_+$ with that $B$: the rate of an early decision below the cut, with no
      decision above the cut before it, is $\varepsilon\beta$ (Equation 12).
   4. $C$, at $\theta_+$ with that $A$ and $B$: the rate of a forced decision below the cut at $N$ is
      $(1 - \varepsilon)\beta$ (Equation 13).
4. **The precision of the result.** The helper reports, with the four values, the error rates they
   give on the simulated tests and the Monte Carlo standard error of each. The number of tests per
   ability is the callable's; Bartroff et al. used 10,000.
5. **No study layer.** The helper draws nothing itself: randomness stays in the callable, which
   draws from the generator the user gives it. Seeding every call to `tests` alike gives the
   bisection on $\theta_-$ common random numbers, so its steps are smoother.

### Changes to `GLRStopper`

1. **Three thresholds.** `threshold_below` ($A$) and `threshold_above` ($B$) for the early
   decisions, and `final_threshold` ($C$) for the forced one, in place of `threshold`.
2. **The implied alternative.** A lower comparison point for $\Lambda^{+}$, by default
   $\theta_c - \delta$, which a calibration sets to $\theta_-^{(N)}$.
3. **The maximum length.** `max_items` ($N$): the stopper holds at $N$ by itself, as the
   stochastic-curtailment stopper does, and `classify` there applies Equation 10.
4. **The minimum length** stays a `StopRule`'s `min_items`. The helper's result names the $\rho N$
   it was calibrated for, so the user passes the same value.
5. **The page.** The technique page's departures for the alternative, the thresholds and the
   maximum length become options of the stopper. It gains a short calibration example on a small
   bank, and its guarantees change with the classification at $N$.

The helper lives next to the stopper in `catsim.stopping`, as a function named for the GLR test,
such as `calibrate_glr`. `catsim.exposure` already exports a `calibrate`.

## Tests

- **Replay against simulation:** on a design without rate feedback, each replayed session's stopping
  length and decision under given $A$, $B$ and $C$ equal those of `simulate` with the calibrated
  stopper in a `StopRule(min_items=ρN)`, with the same seeds.
- **Brute force:** on a bank of four items given in a fixed order (`LinearSelector`), with $N = 4$,
  enumerate the 16 sets of responses with their exact probabilities at $\theta_+$ and at
  $\theta_-$, with the supremum for responses all correct or all incorrect, the rule Open
  Question 7 assumes. The error rates the helper reports for given thresholds must match the
  enumeration's within three Monte Carlo standard errors.
- **Hitting the targets:** a fresh simulation, on other seeds, with the calibrated stopper gives
  error rates within three Monte Carlo standard errors of $\varepsilon\alpha$, $\varepsilon\beta$
  and $(1 - \varepsilon)\beta$ at the abilities of Equations 11 to 13.
- **Equation 10:** a hand-worked case on two-parameter items with $b = \theta_+$, where the
  statistics have closed forms, classifies at $N$ by $C$ and not by the side of the cut.
- Bartroff et al.'s own values cannot be reproduced: their item pool is not public.

## Open Questions

1. **The lower point's parameter:** an `alternative` added to `cut_score` and `indifference`, or
   `lower` and `upper` in their place. With Equation 10, the cut score no longer enters any
   decision. The card assumes `alternative`, which keeps the parameters the three classification
   stoppers share.
2. **The uncalibrated default:** keep $A = B = \log(1/\alpha)$, with no $C$ and the side of the cut
   at a cap, so that `GLRStopper(cut_score=0.0)` runs without a calibration; or require the
   thresholds. The card assumes the first, with the page saying its error rates are unknown.
3. **A test that ends before $N$**, by another stopper or the end of the bank, with neither
   statistic at its threshold: Equation 10's rule at the length reached, or the side of the cut.
   The card assumes Equation 10's rule, with the page saying the calibrated error rates hold only
   for tests that reach $N$ or stop early.
4. **The normal approximation:** Equations 15 to 17, solved by recursive numerical integration
   (Jennison & Turnbull, 2000, Chapter 19, as cited there), and Equations 18 and 19, Siegmund's
   (1985) closed forms, give $A$, $B$ and $C$ from $N$, $\rho N$, the error rates and
   $\varepsilon$ alone, with no simulation, though not the implied alternative. The card leaves it
   out: Bartroff et al.'s example used Monte Carlo.
5. **What the helper returns:** a frozen result with the four values, the error rates they give and
   their Monte Carlo standard errors (assumed), or a ready `GLRStopper`.
6. **The default $\varepsilon$:** 1/2, as in Bartroff et al.'s examples (assumed).
7. **Responses all correct or all incorrect:** the maximum-likelihood estimate does not exist, and
   the log-likelihood reaches its supremum only in the limit: $\sum_i \log d_i$ for responses all
   correct and $\sum_i \log(1 - c_i)$ for responses all incorrect, 0 for items without guessing or
   slipping. Bartroff et al.'s statistic is then that supremum minus $\ell_k(\theta_-^{(N)})$, or
   minus $\ell_k(\theta_+)$. `GLRStopper` reads the session's estimate, Dodd's step under
   `MLEstimator`, which gives a smaller statistic and so a later stop.
   The stopper and the helper could use the supremum in that case, faithful to the source, or keep
   the session's estimate, which agrees with the rest of catsim. The card assumes the supremum, in
   both, so that the calibration targets Bartroff et al.'s test. Under the 3PL and 4PL, a mixed set
   of responses can also leave the likelihood with no finite maximum. The supremum, its limit at
   that end of the scale, then applies too.

## References

- Bartroff, J., Finkelman, M. D., & Lai, T. L. (2008). Modern sequential analysis and its
  applications to computerized adaptive testing. *Psychometrika*, 73(3), 473–486.
  https://doi.org/10.1007/s11336-007-9053-9. Open copy: https://arxiv.org/abs/1106.2559 (author
  manuscript).
- Lai, T. L., & Shih, M.-C. (2004). Power, sample size and adaptation considerations in the design
  of group sequential clinical trials. *Biometrika*, 91(3), 507–528.
  https://doi.org/10.1093/biomet/91.3.507. Not read; cited through Bartroff et al. (2008).
- Siegmund, D. (1985). *Sequential analysis: Tests and confidence intervals*. Springer.
  https://doi.org/10.1007/978-1-4757-1862-1. Not read; cited through Bartroff et al. (2008).

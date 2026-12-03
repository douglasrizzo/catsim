# Terms and Notation

The catsim documentation uses one term for each concept. This page lists each term of adaptive
testing and simulation with the synonyms you may know from the literature and the name to look for
in the API, then the symbols that the formulas use. The terms of item response theory are irtlib's.

## Examinees and items

The terms of item response theory, from *examinee* and *ability* to the item parameters, the item
characteristic curve, information and the standard error, are those of irtlib's
{external+irtlib:doc}`Terms and Notation <terms-and-notation>` page, with their synonyms and
definitions. catsim names some of them in its own API:

ability $\theta$
: In a simulation, each examinee's true ability: `true_thetas`.

ability estimate $\hat{\theta}$
: *Provisional* while the test runs, *final* when it ends. `theta` in an `Estimate` and in a
  strategy's context, `current_theta` on a session, the `theta` column of a simulation result's
  tables.

item
: Its row in the item bank, its *index*, counted from 0 (`item`). Its *name* (`name`) is what
  results, plots and error messages show.

item bank
: irtlib's {py:class}`~irtlib.ItemBank`, which a {py:class}`~catsim.CatEngine` holds.

## The adaptive test

response $u_i$
: The examinee's answer to item $i$, scored correct ($u_i = 1$, `True` or 1 in the API) or
  incorrect ($u_i = 0$, `False` or 0).

responses $\mathbf{u}$
: The responses to the administered items, in the order they were given. Also called a *response
  pattern* or *response vector*. In the API: `responses`.

administered items
: The items given so far, in order. In the API: `administered_items`.

excluded items
: Items a session must not be given although it has not had them, such as the items its exposure
  control declined. They do not count toward the test length. In the API: `excluded_items`.

candidate items $C$
: The items a selector may still choose: those neither administered nor excluded. A selector may
  narrow them further, for example to the items below its exposure cap. In these pages a
  *candidate* is always an item, never an examinee. In the API: the `candidates` of the selection
  helpers.

test length $n$
: The number of administered items. In the API: the `test_length` column and metric of a simulation
  result. A `MaxLengthStopper` ends the test at `max_items`; a selector that plans its schedule for a
  test of known length takes it as `test_size`.

session
: One examinee's test, from the initial estimate to the stop. In the API: `Session`, the record of
  the test so far, which each step of `CatEngine` returns anew.

initializer
: The strategy that sets the ability estimate before the first response, the *starting point*
  or *initial ability estimate* of the literature.

selector
: The strategy that chooses the next item. Also called the *item selection rule* or *item selection
  criterion*.

estimator
: The strategy that estimates ability from the responses, such as maximum likelihood (ML),
  expected a posteriori (EAP), maximum a posteriori (MAP) or Warm's weighted likelihood (WLE). Also
  called the *ability estimation method*.

stopper
: The strategy that decides whether the test ends: a stopping criterion. Also called a *stopping
  rule* or *termination criterion*. Every stopper derives from `BaseStopper`, for example
  `MaxLengthStopper` or `StandardErrorStopper`. `StopRule` is the stopper that combines several
  others; these pages say "rule" only for it.

cut score $\theta_c$
: The ability that separates two classifications, such as master and non-master, or pass and
  fail. Also called a *cutting score*, *cut point* or *criterion score*. In the API: the `cut_score`
  of a classification stopper, whose `classify` gives a `Classification`.

indifference region
: The abilities between $\theta_c - \delta$ and $\theta_c + \delta$, close enough to the cut score
  that either classification is acceptable. In the API: its half-width $\delta$, `indifference`.

exposure control
: Keeping items from being given so often that they become known to future examinees. Some
  selectors do it themselves, with an exposure cap `r_max` or by choosing at random. An engine can
  also take an *exposure control*, a `BaseExposureControl`, which may decline the item the selector
  proposes; the session then excludes that item for the rest of its test.

stop reason
: Why a session ended: `StopReason.STOPPER` when its stopper was satisfied, `StopReason.NO_ITEMS`
  when its selector had no item to offer, or none that the exposure control accepted.

standard error $SE(\hat{\theta})$
: The uncertainty of an ability estimate, as irtlib's
  {external+irtlib:doc}`Terms and Notation <terms-and-notation>` page defines it. Each estimator
  computes it by its own formula, which irtlib's page for the estimator gives and the estimator's
  technique page links. In the API: `se` in an `Estimate` and in a
  strategy's context, `current_se` on a session, the `se` column of a simulation result's tables.

## Simulations

simulation
: A run of one session per examinee, by `simulate`, which returns a `SimulationResult`. A run is
  one *condition*; a study compares several.

generated examinee
: A simulated examinee given by a true ability, who answers each item correctly with probability
  $P_i(\theta)$. In the API: an entry of `true_thetas`.

recorded examinee
: A simulated examinee whose answers come from data, as in a *post-hoc* study of a test given
  linearly. In the API: a row of the *response matrix* `responses`, one column per item of the bank,
  with NaN where an answer is missing.

replication
: One of several runs of the same condition with other seeds, which together show how much its
  metrics vary.

common random numbers
: Running the conditions a study compares on the same random draws, so that their difference
  carries less Monte Carlo error. Run on the same seed, catsim's simulated examinees give every
  engine the same answer to each item.

part, worker
: A *part* is a contiguous share of a simulation's examinees, whose sessions run in order with
  exposure counts of their own (`parts`). A *worker* is a process that runs parts (`workers`).

exposure rate $r_i$
: The share of examinees who were given item $i$. In the API: `exposure_rates()` of a simulation
  result, and the `exposure_rates` a selector is given at each step. Exposure-control selectors
  limit it with a cap, `r_max`. `simulate` gives the rule for the rates each session sees.

exposure feedback
: The dependence of a session on the sessions before it through the exposure rates it sees, under a
  selector's `r_max` cap or an exposure control that reads the rates.

proposal rate $s_i$
: The share of examinees for whom the selector proposed item $i$: the item was given or the
  exposure control declined it. In the API: `proposal_rates()` of a simulation result. Without an
  exposure control it equals the exposure rate.

acceptance probability $K_i$
: The probability that an exposure control administers item $i$ when the selector proposes it, as
  in Sympson and Hetter's method. In the API: the `k_values` of `SympsonHetterControl`.

overlap rate
: The expected share of items that two examinees have in common. In the API: `overlap_rate()` of a
  simulation result, `None` unless every session has the same test length.

bias, MSE, RMSE
: How far the final estimates are from the true abilities, over the examinees: the mean of
  $\hat{\theta} - \theta$, the mean of $(\hat{\theta} - \theta)^2$, and its square root. A positive
  bias means abilities are overestimated. In the API: `bias()`, `mse()` and `rmse()` of a
  simulation result.

Monte Carlo standard error
: How much a metric would vary over replications: the uncertainty that the finite number of
  simulated examinees leaves in it. Each metric of a simulation result comes with it, as `mc_se`.

decile
: One tenth of a simulation's examinees by true ability, from decile 0, the lowest abilities, to 9.
  In the API: `deciles()` of a simulation result, and the `decile` argument of its metrics.

## Notation

| Symbol | Meaning | In the API |
|---|---|---|
| $\theta$ | ability; in a simulation, the true ability | `true_thetas` |
| $\hat{\theta}$ | ability estimate | `theta`, `current_theta` |
| $\theta_c$ | cut score | `cut_score` |
| $\delta$ | half-width of an interval around an ability, such as the indifference region around $\theta_c$ | `indifference`; `interval` of the interval-information selector |
| $\alpha$, $\beta$ | nominal error rates of the SPRT and stochastic-curtailment stoppers: the probabilities of classifying above the cut an examinee at $\theta_c - \delta$ and below it an examinee at $\theta_c + \delta$ | `alpha`, `beta` of `SPRTStopper` and `StochasticCurtailmentStopper` |
| $\gamma$, $\gamma'$ | a probability level: the confidence level of an interval; the stochastic-curtailment stopper's thresholds of its agreement probability, $\gamma$ for a decision below the cut and $\gamma'$ for one above | `confidence`; `gamma_below`, `gamma_above` |
| $i$ | item index | `item`, an item's row in the `ItemBank` |
| $a_i$, $b_i$, $c_i$, $d_i$ | discrimination, difficulty, guessing parameter and upper asymptote of item $i$ | `discrimination`, `difficulty`, `pseudo_guessing`, `upper_asymptote` |
| $D$ | scaling constant, which some sources multiply each discrimination by; irtlib's models have none, $D = 1$ | the `D` argument of `ItemBank`, `ItemBank.from_csv` and `ItemBank.to_csv` |
| $P_i(\theta)$ | probability of a correct response to item $i$ | `ItemBank.icc` |
| $Q_i(\theta)$ | $1 - P_i(\theta)$, probability of an incorrect response | |
| $\tilde{P}_i$ | probability of a correct response to item $i$ that the posterior of the responses predicts, $P_i(\theta)$ averaged over the posterior | |
| $I_i(\theta)$ | information of item $i$ | `ItemBank.information` |
| $I(\theta)$ | test information, $\sum_i I_i(\theta)$ over the administered items | |
| $SE(\hat{\theta})$ | standard error of the estimate | `se`, `current_se` |
| $u_i$ | response to item $i$: 1 if correct, 0 if not | an entry of `responses` |
| $\mathbf{u}$ | responses $(u_1, \dots, u_n)$ | `responses` |
| $L(\theta)$ | likelihood of the responses at ability $\theta$ | |
| $\Lambda_n$ | log-likelihood ratio of the first $n$ responses, $\log L(\theta_c + \delta) - \log L(\theta_c - \delta)$ | `log_likelihood_ratio` of `SPRTStopper` and `StochasticCurtailmentStopper` |
| $n$ | test length, the number of administered items | `test_length` |
| $n_{\max}$ | maximum test length | `max_items` |
| $N$ | number of examinees | `len(result.sessions)` |
| $j$ | examinee index | the `session` column of a simulation result's tables |
| $M$ | bank size, the number of items in the item bank | `ItemBank.n_items` |
| $r_i$ | exposure rate of item $i$ | `exposure_rates` |
| $r_{\max}$ | exposure cap | `r_max` |
| $s_i$ | proposal rate of item $i$ | `proposal_rates` |
| $K_i$ | acceptance probability of item $i$ | `k_values` |
| $\tau$ | target standard error | `max_se` |
| $\sigma$, $\sigma_i^{+}$ | posterior standard deviation of $\theta$ given the responses, and its value predicted after a response to item $i$ | |
| $\Delta$ | largest predicted reduction of $\sigma$ over the candidate items | |
| $H^{+}$, $H^{-}$ | hyper and hypo thresholds of the predicted standard error reduction | `hyper`, `hypo` |

A sum over $i$ runs over the administered items unless the text says otherwise. A set of items gets
a letter of its own, such as $R$ for the items not yet administered: $I$ always denotes information.

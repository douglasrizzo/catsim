# Stopping decisions (catR's checkStopRule) for the length, precision, classification and minInfo
# rules.
#
# Each case gives the number of administered items, the estimate and its standard error, and one or
# more rules with their thresholds. "decision" is checkStopRule's for all the rules together, and
# "per_rule" its decision for each rule alone.
#
# The minInfo rule judges the information at the estimate of the items not yet administered, which
# randomCAT passes as `it`: its cases also name a bank of "banks" and the administered items
# (0-based), whose number is n_items. randomCAT passes every item not yet administered, the
# unavailable ones of nAvailable included; a case's "excluded" items are among them, and catsim
# leaves them out. With no item left, catR takes the maximum of no information, -Inf, and stops,
# where catsim's stopper does not hold and its engine ends the session.

z_score <- function(alpha) qnorm(1 - alpha / 2)

STOPPING_CASES <- list(
  list(id = "length/below", rules = "length", thresholds = 10, n_items = 9L, theta = 0.2, se = 0.4),
  list(id = "length/at", rules = "length", thresholds = 10, n_items = 10L, theta = 0.2, se = 0.4),
  list(id = "length/above", rules = "length", thresholds = 10, n_items = 11L, theta = 0.2, se = 0.4),
  list(id = "precision/above", rules = "precision", thresholds = 0.3, n_items = 6L, theta = 0.2, se = 0.3000001),
  list(id = "precision/at", rules = "precision", thresholds = 0.3, n_items = 6L, theta = 0.2, se = 0.3),
  list(id = "precision/below", rules = "precision", thresholds = 0.3, n_items = 6L, theta = 0.2, se = 0.2999),
  list(id = "precision/no_response", rules = "precision", thresholds = 0.3, n_items = 0L, theta = 0, se = Inf),
  list(id = "classification/above_threshold", rules = "classification", thresholds = 0.5, n_items = 8L, theta = 1.2, se = 0.3),
  list(id = "classification/straddles", rules = "classification", thresholds = 0.5, n_items = 8L, theta = 0.8, se = 0.3),
  list(id = "classification/below_threshold", rules = "classification", thresholds = 0, n_items = 8L, theta = -0.4, se = 0.2),
  list(id = "classification/alpha_0.1", rules = "classification", thresholds = 0, n_items = 8L, theta = -0.4, se = 0.24, alpha = 0.1),
  list(id = "classification/alpha_0.01", rules = "classification", thresholds = 0, n_items = 8L, theta = -0.4, se = 0.24, alpha = 0.01),
  list(id = "classification/no_response", rules = "classification", thresholds = 0, n_items = 0L, theta = 0, se = Inf),
  # the interval's lower end 1e-9 above and below the threshold
  list(id = "classification/just_clears", rules = "classification", thresholds = 0.5, n_items = 8L, theta = 0.5 + z_score(0.05) * 0.3 + 1e-9, se = 0.3),
  list(id = "classification/just_straddles", rules = "classification", thresholds = 0.5, n_items = 8L, theta = 0.5 + z_score(0.05) * 0.3 - 1e-9, se = 0.3),
  list(id = "length_or_precision/precision", rules = c("length", "precision"), thresholds = c(10, 0.3), n_items = 7L, theta = 0.2, se = 0.25),
  list(id = "length_or_precision/length", rules = c("length", "precision"), thresholds = c(10, 0.3), n_items = 10L, theta = 0.2, se = 0.5),
  list(id = "length_or_precision/neither", rules = c("length", "precision"), thresholds = c(10, 0.3), n_items = 7L, theta = 0.2, se = 0.5),
  # two classification thresholds: catR stops once the interval clears either of them
  list(id = "two_thresholds/clears_both", rules = c("classification", "classification"), thresholds = c(-1, 1), n_items = 8L, theta = 0.2, se = 0.3),
  list(id = "two_thresholds/clears_one", rules = c("classification", "classification"), thresholds = c(-1, 1), n_items = 8L, theta = 0.9, se = 0.3),
  list(id = "two_thresholds/clears_neither", rules = c("classification", "classification"), thresholds = c(-1, 1), n_items = 8L, theta = 0, se = 0.6)
)

# The minInfo cases' banks: the selection bank, and one whose items give exactly 1/4, 1/16 and less
# at ability 0.5, where item 0 is a 2PL item with a = 1 and b = 0.5
MIN_INFO_BANKS <- list(
  selection = SELECTION_BANK,
  exact = rbind(c(1, 0.5, 0, 1), c(0.5, 0.5, 0, 1), c(2, -2, 0, 1), c(1.5, 2, 0.2, 0.95))
)

# randomCAT's `it`: the items not yet administered, as an item, not a matrix, when one is left
not_administered <- function(bank_name, administered) {
  stopifnot(length(administered) > 0L)
  MIN_INFO_BANKS[[bank_name]][-(administered + 1L), ]
}
item_info <- function(bank_name, items, theta) Ii(theta, rbind(MIN_INFO_BANKS[[bank_name]][items + 1L, ]))$Ii

min_info_case <- function(id, bank, administered, theta, thresholds, excluded = integer(0), rules = "minInfo") {
  list(
    id = id, rules = rules, thresholds = thresholds, n_items = length(administered), theta = theta, se = 0.4,
    bank = bank, administered = administered, excluded = excluded
  )
}

MIN_INFO_CASES <- local({
  theta <- 0.65
  # the five_items context of selection.R, and its remaining items, the most informative first
  administered <- c(5L, 2L, 3L, 8L, 11L)
  left <- setdiff(seq_len(nrow(SELECTION_BANK)) - 1L, administered)
  left <- left[order(-item_info("selection", left, theta))]
  left_info <- item_info("selection", left, theta)
  # every item, the most informative at the estimate first
  ranked <- order(-item_info("selection", seq_len(nrow(SELECTION_BANK)) - 1L, theta)) - 1L
  ranked_info <- item_info("selection", ranked, theta)
  between <- function(info, k) (info[k] + info[k + 1L]) / 2
  # 2PL information is a^2 P (1 - P), which is exactly 1/4 for a = 1 at the difficulty
  stopifnot(identical(item_info("exact", 0:3, 0.5)[1:2], c(0.25, 0.0625)), max(item_info("exact", 2:3, 0.5)) < 0.0625)
  list(
    # the most informative remaining item gives 1e-9 more or less than the threshold
    min_info_case("min_info/above", "selection", administered, theta, left_info[1] - 1e-9),
    min_info_case("min_info/below", "selection", administered, theta, left_info[1] + 1e-9),
    # the most informative remaining item gives exactly the threshold
    min_info_case("min_info/at", "exact", 2L, 0.5, 0.25),
    # the most informative item is administered: the threshold lies between it and the next
    min_info_case("min_info/most_informative_administered", "selection", ranked[1], theta, between(ranked_info, 1L)),
    min_info_case("min_info/one_item_left", "selection", ranked[-1], theta, ranked_info[1] / 2),
    min_info_case("min_info/no_item_left", "selection", ranked, theta, 0.1),
    # the most informative remaining item is unavailable (nAvailable = 0): randomCAT still passes it
    min_info_case("min_info/excluded_item", "selection", administered, theta, between(left_info, 1L), excluded = left[1]),
    min_info_case(
      "length_or_min_info/min_info", "selection", administered, theta, c(10, left_info[1] + 1e-9),
      rules = c("length", "minInfo")
    )
  )
})

stopping_cases <- function() {
  cases <- lapply(c(STOPPING_CASES, MIN_INFO_CASES), function(case) {
    alpha <- if (is.null(case$alpha)) 0.05 else case$alpha
    it <- if (is.null(case$bank)) NULL else not_administered(case$bank, case$administered)
    check <- function(rules, thresholds) {
      rule <- list(rule = rules, thr = thresholds, alpha = alpha)
      if (!is.null(case$bank) && length(it) == 0L) {
        # with no item left, catR's minInfo rule takes max() of no information, -Inf, with a warning
        return(suppressWarnings(checkStopRule(case$theta, case$se, case$n_items, it = it, stop = rule)$decision))
      }
      checkStopRule(case$theta, case$se, case$n_items, it = it, stop = rule)$decision
    }
    recorded <- c(case[c("id", "n_items", "theta", "se")], list(
      rules = as_array(case$rules),
      thresholds = as_array(case$thresholds),
      alpha = alpha,
      decision = check(case$rules, case$thresholds),
      per_rule = as_array(mapply(check, case$rules, case$thresholds))
    ))
    if (!is.null(case$bank)) {
      recorded <- c(recorded, list(
        bank = case$bank, administered = as_array(case$administered), excluded = as_array(case$excluded)
      ))
    }
    recorded
  })
  list(banks = MIN_INFO_BANKS, cases = cases)
}

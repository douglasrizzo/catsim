# The estimate after all-correct and all-incorrect responses (catR's thetaEst) and its standard error
# (semTheta), where catsim's MLEstimator takes Dodd's step from the current estimate.
#
# The estimates of the other responses, and every case of the MAP, EAP and WLE estimators, are
# irtlib's, and irtlib's parity tests compare them with catR (ADR-0024). Every case names catR's
# method and settings; the Python test builds the catsim estimator that matches them. "se_slope" is
# the derivative of catR's standard error in the ability, a central difference of semTheta: the test
# allows for it when the two estimates differ by their tolerance.

ESTIMATION_BANK <- rbind(
  c(1.2, -1.5, 0, 1),
  c(0.8, -0.6, 0, 1),
  c(1.6, 0.0, 0, 1),
  c(1.0, 0.7, 0.2, 1),
  c(2.0, 1.3, 0.15, 1),
  c(1.4, -0.3, 0.1, 0.95),
  c(0.9, 1.9, 0.25, 0.9),
  c(1.7, 0.4, 0, 0.92)
)

PATTERNS <- list(
  one_correct = list(items = 2, responses = 1),
  three_correct = list(items = c(0, 1, 2), responses = c(1, 1, 1)),
  three_incorrect = list(items = c(3, 4, 5), responses = c(0, 0, 0))
)

# One entry per catR configuration: the method, its settings and the patterns it runs on.
ESTIMATORS <- list(
  # Dodd's step for constant patterns: catR's constantPatt = "var", from current.th toward the
  # bank's extreme difficulties
  list(name = "ml_dodd", method = "ML", range = c(-4, 4), constant_pattern = "var", current_theta = 0, patterns = "one_correct"),
  list(name = "ml_dodd", method = "ML", range = c(-4, 4), constant_pattern = "var", current_theta = -0.2, patterns = "three_incorrect"),
  list(name = "ml_dodd", method = "ML", range = c(-4, 4), constant_pattern = "var", current_theta = 0.95, patterns = "three_correct"),
  list(name = "ml_dodd_past_hardest", method = "ML", range = c(-4, 4), constant_pattern = "var", current_theta = 2.5, patterns = "three_correct"),
  # catR's default for constant patterns, constantPatt = NULL: the bound of the range
  list(name = "ml_constant_default", method = "ML", range = c(-4, 4), patterns = c("three_correct", "three_incorrect"))
)

estimate_case <- function(estimator, pattern_name) {
  pattern <- PATTERNS[[pattern_name]]
  items <- rbind(ESTIMATION_BANK[pattern$items + 1, ])
  x <- pattern$responses
  search_range <- estimator$range
  current_theta <- if (is.null(estimator$current_theta)) 0 else estimator$current_theta
  estimate <- function() {
    thetaEst(items, x,
      method = estimator$method, range = search_range, constantPatt = estimator$constant_pattern,
      current.th = current_theta, bRange = range(ESTIMATION_BANK[, 2])
    )
  }
  standard_error <- function(theta) {
    semTheta(theta, items, x, method = estimator$method, constantPatt = estimator$constant_pattern)
  }
  theta <- estimate()
  se <- standard_error(theta)
  step <- 1e-5
  slope <- if (is.finite(se)) (standard_error(theta + step) - standard_error(theta - step)) / (2 * step) else 0
  case <- list(
    id = paste0(estimator$name, "/", pattern_name),
    method = estimator$method,
    items = as_array(as.integer(pattern$items)),
    responses = as_array(x == 1),
    current_theta = current_theta,
    theta = theta,
    se = se,
    se_slope = slope
  )
  case$range <- search_range
  if (!is.null(estimator$constant_pattern)) case$constant_pattern <- estimator$constant_pattern
  case
}

estimation_cases <- function() {
  cases <- list()
  for (estimator in ESTIMATORS) {
    for (pattern_name in estimator$patterns) {
      cases[[length(cases) + 1L]] <- estimate_case(estimator, pattern_name)
    }
  }
  list(bank = ESTIMATION_BANK, cases = cases)
}

q90 <- function(s, w, t) {
  stopifnot(length(s) == length(w), all(is.finite(s)), all(w > 0), t > 0)
  j <- order(s)
  c(s[j], Inf)[which(c(cumsum(w[j]), Inf) >= .9 * (sum(w) + t))[1]]
}
weight <- function(p) 1 / pmax(p, .1)
pseudo <- function(a, y, m0, m1, pi) (a - pi) / (pi * (1 - pi)) * (y - ifelse(a == 1, m1, m0)) + m1 - m0
# Shift each original component, intersect with support, then measure the union.
capped_union <- function(l, h, lower, upper, arm, alg, delta) {
  shifts <- if (alg == 1) c(0, (2 * arm - 1) * delta) else c(0, delta, -delta, delta - delta)
  shifts <- sort(unique(shifts))
  lo <- pmax(lower, l + shifts)
  hi <- pmin(upper, h + shifts)
  keep <- lo <= hi
  if (!any(keep)) {
    return(c(length = 0, above = 0, below = 0, empty = 1))
  }
  lo <- lo[keep]
  hi <- hi[keep]
  width <- sum(pmax(0, hi - pmax(lo, c(-Inf, head(cummax(hi), -1)))))
  c(length = width, above = min(lo) > 0, below = max(hi) < 0, empty = 0)
}

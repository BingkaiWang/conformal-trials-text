design <- function(x, t) {
  x <- x[, vapply(x, function(v) length(unique(v[t][!is.na(v[t])])) > 1, logical(1)), drop = FALSE]
  z <- model.matrix(~., model.frame(~., x, na.action = na.pass))[, -1, drop = FALSE]
  avg <- colMeans(z[t, , drop = FALSE], na.rm = T)
  z <- sweep(z, 2, avg)
  sd <- sqrt(colMeans(z[t, , drop = FALSE]^2, na.rm = T))
  keep <- sd > 1e-10
  cbind(intercept = 1, sweep(z[, keep, drop = FALSE], 2, sd[keep], "/"))
}
ols <- function(x, y) {
  v <- svd(x)
  k <- v$d > max(v$d) * 1e-10
  a <- v$v[, k, drop = FALSE] %*% (crossprod(v$u[, k, drop = FALSE], y) / v$d[k])
  list(coef = a, rank = sum(k), p = ncol(x))
}
logit <- function(x, y) {
  pen <- c(0, rep(1, ncol(x) - 1))
  loss <- function(b) {
    z <- drop(x %*% b)
    sum(pmax(z, 0) + log1p(exp(-abs(z))) - y * z) + sum(pen * b * b) / 2
  }
  grad <- function(b) drop(crossprod(x, plogis(x %*% b) - y)) + pen * b
  f <- optim(rep(0, ncol(x)), loss, grad, method = "L-BFGS-B", control = list(maxit = 500, factr = 10, pgtol = 1e-7))
  b <- f$par
  for (it in 1:20) {
    if (max(abs(grad(b))) < 1e-8) break
    p <- plogis(drop(x %*% b))
    b <- b - drop(solve(crossprod(x, x * (p * (1 - p))) + diag(pen), grad(b)))
  }
  stopifnot(max(abs(grad(b))) < 1e-7)
  b
}

linear_fit <- function(x, rows, task, train, arm, observed, outcome, pseudo_outcome, respondents) {
  z <- design(x, train)
  if (task == "p") {
    b <- logit(cbind(z[rows, , drop = FALSE], arm[rows]), observed[rows])
    lp <- as.numeric(z %*% head(b, -1))
    return(cbind(plogis(lp), plogis(lp + tail(b, 1))))
  }
  rows <- intersect(rows, respondents)
  predict_rows <- function(idx, y) {
    stopifnot(length(idx) > 0)
    as.numeric(z %*% ols(z[idx, , drop = FALSE], y[idx])$coef)
  }
  if (task == "tau") {
    return(predict_rows(rows, pseudo_outcome))
  }
  sapply(0:1, function(a) predict_rows(rows[arm[rows] == a], outcome))
}

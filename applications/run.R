source("applications/conformal.R")
source("applications/linear_models.R")
args <- commandArgs(trailingOnly = TRUE)
learner <- match.arg(if (length(args)) args[1] else "forest", c("forest", "linear"))
workers <- if (length(args) >= 2) as.integer(args[2]) else 1L
reps <- if (length(args) >= 3) as.integer(args[3]) else 1L
stopifnot(workers >= 1L, reps >= 1L)
outdir <- file.path("output", "applications", learner)
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
library(ranger)
options(ranger.num.threads = 1)
inputs <- c(Brighten = "Brighten data.csv", mobile = "mobile_phone_reminders_full.csv", CGM = "CGM_full.csv")
emb <- function(k) as.matrix(read.csv(file.path("cache", "applications", paste0(k, ".csv")), header = FALSE))
sev <- c("Minimal", "Mild", "Moderate", "Moderately severe", "Severe")
providers <- c("gpt", "gemini")
prepare_covariates <- function(X, train) {
  as.data.frame(lapply(X, function(x) {
    if (is.character(x) || is.factor(x)) {
      v <- sort(unique(as.character(x[train])), na.last = NA)
      x <- as.character(x)
      x[!x %in% v] <- names(which.max(table(x[train])))
      factor(x, levels = v)
    } else {
      x[is.na(x)] <- median(x[train], na.rm = TRUE)
      x
    }
  }))
}
principal_components <- function(e, train) {
  f <- prcomp(e[train, ], center = TRUE, scale. = TRUE, rank. = 5)
  predict(f, e)
}
study <- function(name, reps, blocks) {
  brighten <- name == "Brighten"
  mobile <- name == "mobile"
  d <- read.csv(file.path("data", inputs[name]), na.strings = c("", "NA"))
  n <- nrow(d)
  row_ids <- seq_len(n)
  pi <- if (mobile) .5 else 2 / 3
  E <- list()
  extras <- list()
  if (brighten) {
    A <- as.integer(d$treatment != "HealthTips")
    Y <- match(d$outcome_phq9, sev)
    X <- d[c("gender", "education", "working.status", "marital_status", "age", "device")]
    X$phq9sum <- rowSums(sapply(d[paste0("phq9_", 1:9)], function(x) match(x, c("Not at all", "Several days", "More than half the days", "Nearly every day")) - 1))
    E <- list(emb("download_reason"))
    for (m in providers) {
      rr <- d[paste0("missingness_zero_", m, "_Yes", 1:3)]
      stopifnot(all(unlist(rr) %in% c("Observed", "Missing")))
      yy <- sapply(0:1, function(a) rowMeans(sapply(d[paste0("outcome_zero_", m, "_Y", a, c("", "1", "2"))], function(x) match(x, sev))))
      stopifnot(all(is.finite(yy)))
      extras[[m]] <- list(p = data.frame(ret = rowMeans(rr == "Observed")), y = data.frame(y0 = yy[, 1], y1 = yy[, 2]))
    }
  } else {
    A <- if (mobile) as.integer(d$Treatment == "Reminder module") else d$Treatment
    Y <- if (mobile) d$YP_delta_Adherence_6m else d$YP_tir_26wk
    X <- if (mobile) d[grep("^X_", names(d))] else d[c("X_age_0yr", "X_female_0m", "X_edu_0m", "X_income_0m", "X_shhx_0m", "X_bmi_0m", "X_tir_0m")]
    if (!mobile) {
      for (k in c("X_edu_0m", "X_income_0m")) X[[k]] <- ifelse(is.na(X[[k]]), "Missing", as.character(X[[k]]))
      E <- lapply(c("X_conditions_0m", "X_medications_0m"), emb)
    }
    for (m in providers) {
      z <- sapply(0:1, function(a) {
        k <- paste0(m, "_Y", a, if (mobile) "_rep" else "_tir_run")
        v <- rowMeans(d[paste0(k, 1:3)], na.rm = TRUE)
        stored <- d[[paste0(m, "_Y", a, if (mobile) "_mean" else "_tir")]]
        stopifnot(isTRUE(all.equal(v, stored, tolerance = 1e-8)))
        v
      })
      extras[[m]] <- list(y = data.frame(y0 = z[, 1], y1 = z[, 2]))
    }
  }
  R <- as.integer(!is.na(Y))
  respondents <- which(R == 1)
  stopifnot(all(A %in% 0:1), if (brighten) all(R == d$outcome_observed) else all(R == 1))
  methods <- c("structured", if (!mobile) "embedding", providers)
  job <- function(j) {
    run_id <- (j - 1) %/% blocks + 1
    block <- (j - 1) %% blocks + 1
    set.seed(24091 + run_id)
    test <- which(sample(rep_len(1:blocks, n)) == block)
    output <- list()
    for (g in 1:2) {
      seed <- 202612 + 10000 * run_id + 100 * block + g
      set.seed(seed)
      pool <- sample(setdiff(row_ids, test))
      n_train <- if (g == 1) floor(.4 * (n - 1)) else floor((n - 1) / 3)
      train <- pool[1:n_train]
      middle <- if (g == 2) pool[n_train + seq_len(floor(n / 3))] else integer()
      cal <- setdiff(respondents, c(train, middle))
      aux <- rbinom(n, 1, pi)
      stopifnot(!any(test %in% c(train, middle)), length(intersect(train, middle)) == 0)
      make <- function(t) {
        base <- prepare_covariates(X, t)
        z <- list(structured = list(y = base, p = base))
        if (length(E)) {
          u <- as.data.frame(do.call(cbind, lapply(E, principal_components, train = t)))
          names(u) <- paste0("pc", seq_len(ncol(u)))
          z$embedding <- list(y = cbind(base, u), p = cbind(base, u))
        }
        for (m in providers) z[[m]] <- list(y = cbind(base, extras[[m]]$y), p = if (brighten) cbind(base, extras[[m]]$p))
        z
      }
      fit <- function(x, t, task, s) {
        if (learner == "linear") {
          return(linear_fit(x, t, task, nuisance_train, A, R, Y, if (task == "tau") Z, respondents))
        }
        prob <- task == "p"
        tau <- task == "tau"
        if (!prob) t <- intersect(t, respondents)
        if (!tau) x <- cbind(A = A, x)
        response <- if (prob) factor(R[t]) else if (tau) Z[t] else Y[t]
        ranger(
          x = x[t, , drop = FALSE], y = response, probability = prob, num.trees = if (prob || (brighten && g == 1)) 500 else 1000,
          min.node.size = if (prob) if (g == 1) 10 else 50 else 5, seed = s, num.threads = 1, oob.error = FALSE
        )
      }
      predict_model <- function(f, x, rows, a = NULL) {
        if (learner == "linear") {
          return(if (is.null(a)) f[rows] else f[cbind(rows, a + 1)])
        }
        xx <- x[rows, , drop = FALSE]
        if (!is.null(a)) xx <- cbind(A = a, xx)
        v <- predict(f, xx, num.threads = 1)$predictions
        if (is.matrix(v)) v[, "1"] else v
      }
      choices <- matrix(methods, length(methods), 2, dimnames = list(methods, c("y", "p")))
      if (brighten) {
        folds <- integer(n)
        for (h in split(train, interaction(A[train], R[train]))) folds[h] <- sample(rep_len(1:3, length(h)))
        err <- matrix(0, length(methods), 2, dimnames = dimnames(choices))
        for (k in 1:3) {
          t <- train[folds[train] != k]
          v <- train[folds[train] == k]
          nuisance_train <- t
          xx <- make(t)
          for (task in c("y", "p")) {
            for (m in methods) {
              id <- if (task == "y") intersect(v, respondents) else v
              x <- xx[[m]][[task]]
              pr <- predict_model(fit(x, t, task, seed + k), x, id, A[id])
              err[m, task] <- err[m, task] + sum((pr - (if (task == "y") Y else R)[id])^2)
            }
          }
        }
        for (task in c("y", "p")) choices[err[, task] >= err[1, task], task] <- "structured"
      } else {
        choices[, "p"] <- "unit"
      }
      nuisance_train <- train
      xx <- make(train)
      mu <- P <- tau <- zs <- list()
      for (m in methods) {
        if (g == 1 || m %in% choices[, "y"]) {
          x <- xx[[m]]$y
          f <- fit(x, train, "y", seed)
          id <- if (brighten && g == 1) respondents else row_ids
          M <- matrix(NA_real_, n, 2)
          for (a in 0:1) M[id, a + 1] <- predict_model(f, x, id, a)
          mu[[m]] <- M
          if (g == 2) {
            Z <- pseudo(A, Y, M[, 1], M[, 2], pi)
            zs[[m]] <- Z
            tau[[m]] <- predict_model(fit(x, middle, "tau", seed + 10), x, row_ids)
          }
        }
        if (brighten) {
          x <- xx[[m]]$p
          f <- fit(x, train, "p", seed)
          P[[m]] <- sapply(0:1, function(a) predict_model(f, x, row_ids, a))
        }
      }
      for (m in methods) {
        y <- choices[m, "y"]
        p <- choices[m, "p"]
        M <- mu[[y]]
        pp <- if (brighten) P[[p]] else matrix(1, n, 2)
        raw <- pp[cbind(row_ids, A + 1)]
        score <- if (g == 1) abs(Y - M[cbind(row_ids, A + 1)]) else abs(zs[[y]] - tau[[y]])
        rows <- lapply(test, function(i) {
          a <- A[i]
          calibration <- cal[cal != i]
          stopifnot(!i %in% calibration)
          q <- function(h) {
            cc <- if (g == 1) calibration[A[calibration] == h] else calibration
            q90(score[cc], weight(raw[cc]), weight(pp[i, h + 1]))
          }
          fl <- fh <- l <- h <- py <- pr <- NA_real_
          if (g == 1) {
            if (brighten) {
              pr <- P[[m]][i, a + 1]
              py <- mu[[m]][i, a + 1]
            }
            if (R[i]) {
              rad <- q(a)
              fl <- M[i, a + 1] - rad
              fh <- M[i, a + 1] + rad
              center <- (2 * a - 1) * (Y[i] - M[i, 2 - a])
              r <- q(1 - a)
              l <- center - r
              h <- center + r
            }
          } else {
            r <- q(aux[i])
            l <- tau[[y]][i] - r
            h <- tau[[y]][i] + r
          }
          c(
            i = i, A = a, R = R[i], covered = as.numeric(Y[i] >= fl & Y[i] <= fh), l = l, h = h,
            lower = if (brighten && g == 2) -4 else if (brighten && a == 1) Y[i] - 5 else if (brighten) 1 - Y[i] else -Inf,
            upper = if (brighten && g == 2) 4 else if (brighten && a == 1) Y[i] - 1 else if (brighten) 5 - Y[i] else Inf,
            mse = (py - Y[i])^2, brier = (pr - R[i])^2
          )
        })
        output[[paste(g, m)]] <- data.frame(study = name, run = run_id, block, g, m, y, p, do.call(rbind, rows))
      }
    }
    do.call(rbind, output)
  }
  results <- parallel::mclapply(seq_len(reps * blocks), job, mc.cores = workers, mc.preschedule = TRUE)
  if (!all(vapply(results, is.data.frame, logical(1)))) stop("An application fit failed")
  do.call(rbind, results)
}
source("applications/tables.R")
records <- do.call(rbind, lapply(names(inputs), study, reps = reps, blocks = 24L))
write_tables(records, outdir)

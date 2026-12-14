write_tables <- function(records, directory) {
  trials <- c(Brighten = "Brighten", mobile = "Mobile phone reminders", CGM = "Glucose monitoring")
  labels <- c(structured = "Structured-only", embedding = "Embedding", gpt = "Zero-shot (GPT)", gemini = "Zero-shot (Gemini)")
  by_group <- function(x, keys, fn) {
    do.call(rbind, lapply(split(x, x[keys], drop = TRUE), function(rows) {
      cbind(rows[1, keys, drop = FALSE], fn(rows))
    }))
  }
  observed <- subset(records, g == 1 & R == 1)
  eligible <- subset(records, R == 1 | g == 2)
  eligible$width <- with(eligible, pmax(0, pmin(upper, h) - pmax(lower, l)))
  stopifnot(!anyNA(eligible$width), !anyDuplicated(eligible[c("study", "run", "i", "g", "m")]))
  lengths <- by_group(
    eligible, c("study", "run", "m", "g"),
    function(z) data.frame(n = nrow(z), length = mean(z$width))
  )
  factual <- by_group(
    observed, c("study", "run", "m", "A"),
    function(z) data.frame(n = nrow(z), coverage = 100 * mean(z$covered))
  )
  performance <- by_group(
    subset(records, study == "Brighten" & g == 1), c("run", "m"),
    function(z) {
      data.frame(
        n_outcome = sum(z$R), n_observation = nrow(z),
        MSE = mean(z$mse, na.rm = TRUE), Brier = mean(z$brier)
      )
    }
  )
  first <- subset(lengths, run == 1)
  tab <- do.call(rbind, lapply(names(trials), function(study) {
    do.call(rbind, lapply(intersect(names(labels), first$m[first$study == study]), function(method) {
      L <- first[first$study == study & first$m == method, ]
      F <- factual[factual$study == study & factual$m == method & factual$run == 1, ]
      data.frame(
        Trial = unname(trials[study]), Specification = unname(labels[method]),
        Factual0_pct = F$coverage[F$A == 0], Factual1_pct = F$coverage[F$A == 1],
        Algorithm1 = L$length[L$g == 1], Algorithm2 = L$length[L$g == 2]
      )
    }))
  }))
  mnar <- data.frame(delta = seq(-1, 1, .5))
  for (alg in 1:2) {
    z <- subset(eligible, study == "Brighten" & m == "embedding" & g == alg & run == 1)
    stats <- t(sapply(mnar$delta, function(delta) {
      sets <- mapply(capped_union, z$l, z$h, z$lower, z$upper, z$A, alg, delta)
      rowMeans(sets)[1:3] * c(1, 100, 100)
    }))
    colnames(stats) <- paste0("A", alg, "_", c("length", "above_pct", "below_pct"))
    mnar <- cbind(mnar, stats)
  }
  tables <- list(table2 = tab, table7 = mnar, lengths = lengths, factual_coverage = factual, performance = performance)
  for (k in names(tables)) write.csv(tables[[k]], file.path(directory, paste0(k, ".csv")), row.names = FALSE)
}

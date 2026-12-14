library(ggplot2)
directory <- file.path("output", "applications", "forest")
x <- read.csv(file.path(directory, "performance.csv"))
x <- x[x$run == 1, ]
x <- x[match(c("structured", "embedding", "gpt", "gemini"), x$m), ]
df <- data.frame(model = factor(rep(x$m, 2), levels = x$m), value = c(x$MSE, x$Brier), panel = rep(c("A    Outcome MSE", "B    Outcome missingness MSE"), each = 4))
fig <- ggplot(df, aes(model, value, fill = model)) +
  geom_col(width = .65) +
  geom_text(aes(label = sprintf("%.3f", value)), vjust = -.5, size = 3.6) +
  facet_wrap(~panel, scales = "free_y") +
  scale_x_discrete(labels = c("Structured\nonly", "MiniLM", "GPT\nzero-shot", "Gemini\nzero-shot")) +
  scale_y_continuous(expand = expansion(mult = c(0, .16))) +
  scale_fill_manual(values = c("#38556F", "#007C78", "#AD4D27", "#796097")) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.major.x = element_blank(), panel.grid.minor = element_blank(), axis.title = element_blank(), legend.position = "none", strip.text = element_text(face = "bold", hjust = 0, size = 12), axis.text = element_text(colour = "#263441"), panel.spacing = unit(1.5, "lines"), plot.margin = margin(10, 12, 8, 10))
for (ext in c("pdf", "png")) ggsave(file.path(directory, paste0("brighten_prediction_performance.", ext)), fig, width = 8.1, height = 3.15, dpi = 500, bg = "white", device = if (ext == "pdf") grDevices::pdf else ragg::agg_png)

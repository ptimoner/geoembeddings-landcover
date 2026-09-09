library(readxl)
library(ggplot2)
library(dplyr)
library(tidyr)
library(cowplot)

# Figure 8: same code as the original plots.R (lines 283-422), only path/output changed.
# Sheet1 = primary reference (GEOSTAT/LUCAS/ESA WorldCover per region), spatial-block.
# ESA = region control analysis (Bern/Madrid retrained with ESA WorldCover as reference,
# AlphaEarth only, spatial-block; Manaus reused as-is since it's already ESA-calibrated).
# Run from the repo root, or adjust these paths - both are relative to it by default.
path <- "results/review_figures/results_for_R.xlsx"
out_dir <- "results/review_figures/"
b_size <- 30

roi_levels <- c("Bern", "Madrid", "Manaus")

roi_colors <- c(
  "Bern"    = "grey20",  # dark gray
  "Madrid" = "grey50",  # medium gray
  "Manaus" = "grey80"   # light gray
)

data <- read_excel(path, sheet = "Sheet1")
data_cat <- data[data$Category %in% c("Avg") & data$Embedding == "AlphaEarth", ]
data_long <- data_cat %>%
  pivot_longer(
    cols = c(Precision, Recall, `F1-score`),
    names_to = "Metric",
    values_to = "Value"
  )

data_long <- data_long %>%
  mutate(
    Embedding = recode(
      Embedding,
      "Tessera" = "TESSERA",
    )
  )

data_long <- data_long %>%
  mutate(
    ROI = recode(
      ROI,
      "Interlaken" = "Bern",
    )
  )

data_long <- data_long %>%
  mutate(
    Metric = factor(
      Metric,
      levels = c("Precision", "Recall", "F1-score")
    )
  )
p1 <- ggplot(data_long, aes(x = Metric, y = Value, fill = ROI)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7, alpha = 0.8) +
  scale_fill_brewer(palette = "Set2") +
  theme_minimal(base_family = "sans", base_size = b_size) +
  theme(
    legend.position = "top",
    axis.text.x = element_text(angle = 45, hjust = 1)
  ) +
  labs(
    y = "Score",
    x = "Metric (average)"
  )

data <- read_excel(path, sheet = "ESA")
data_cat <- data[data$Category %in% c("Avg") & data$Embedding == "AlphaEarth", ]
data_long <- data_cat %>%
  pivot_longer(
    cols = c(Precision, Recall, `F1-score`),
    names_to = "Metric",
    values_to = "Value"
  )

data_long <- data_long %>%
  mutate(
    Embedding = recode(
      Embedding,
      "Tessera" = "TESSERA",
    )
  )

data_long <- data_long %>%
  mutate(
    ROI = recode(
      ROI,
      "Interlaken" = "Bern",
    )
  )

data_long <- data_long %>%
  mutate(
    Metric = factor(
      Metric,
      levels = c("Precision", "Recall", "F1-score")
    )
  )
p2 <- ggplot(data_long, aes(x = Metric, y = Value, fill = ROI)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7, alpha = 0.8) +
  scale_fill_brewer(palette = "Set2") +
  theme_minimal(base_family = "sans", base_size = b_size) +
  theme(
    legend.position = "top",
    axis.text.x = element_text(angle = 45, hjust = 1)
  ) +
  labs(
    y = "Score",
    x = "Metric (average)"
  )

p1 <- p1 +
  scale_fill_manual(values = roi_colors, breaks = roi_levels) +
  theme(legend.position = "none")

# Legend kept attached to panel B directly, rather than extracted into a separate
# cowplot column via get_legend() - that approach left a persistent thin grey seam
# between the plot area and the legend column that survived stripping every panel's
# border/background, so it was coming from the get_legend()/plot_grid(plots, legend)
# composition itself, not from any single panel's theme.
p2 <- p2 +
  scale_fill_manual(values = roi_colors, breaks = roi_levels) +
  labs(fill = "Region") +
  theme(legend.position = "right")

final_plot <- plot_grid(
  p1, p2,
  labels      = c("A", "B"),
  label_size  = 30,
  ncol        = 2,
  align       = "h",
  axis        = "tb",
  rel_widths  = c(0.85, 1.15)
)

ggsave(
  filename = paste0(out_dir, "figure8_region_control_barplots.png"),
  plot     = final_plot,
  width    = 22,
  height   = 10,
  dpi      = 300,
  bg       = "white"
)

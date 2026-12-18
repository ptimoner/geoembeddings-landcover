library(ggplot2)
library(cowplot)

# Figure 8 of the article: reference swap (A) and accuracy by local heterogeneity (B).
# A: reference-swap experiment (python/run_reference_swap.py): OA of models trained with the
#    in situ reference or with ESA WorldCover, evaluated on the same in situ spatial-block test
#    points against the in situ labels and against the WorldCover labels (95% block-bootstrap CI).
# B: OA by local landscape heterogeneity (python/run_landscape_complexity.py): number of land
#    cover classes in a ~100 m window of ESA WorldCover around each evaluation point.
# Run from the repo root after scripts/build_figure8_r2_data.py, or adjust this path.
dir <- "results/v2/review_figures_r2/"
b_size <- 30
roi_levels <- c("Bern", "Madrid", "Manaus")
roi_colors <- c("Bern" = "grey20", "Madrid" = "grey50", "Manaus" = "grey80")
train_colors <- c("In situ" = "grey20", "ESA WorldCover" = "grey65")

a <- read.csv(paste0(dir, "fig8a.csv"), stringsAsFactors = FALSE)
a$Embedding <- factor(a$Embedding, levels = c("TESSERA", "AlphaEarth"))
a$Training <- factor(a$Training, levels = c("In situ", "ESA WorldCover"))
a$Evaluation <- factor(a$Evaluation, levels = c("In situ labels", "WorldCover labels"),
                       labels = c("In situ\nlabels", "WorldCover\nlabels"))

p1 <- ggplot(a, aes(x = Evaluation, y = OA, colour = Training, shape = Training)) +
  geom_errorbar(aes(ymin = lo, ymax = hi), position = position_dodge(width = 0.5), width = 0.25, linewidth = 1) +
  geom_point(position = position_dodge(width = 0.5), size = 6) +
  facet_grid(Embedding ~ Region) +
  scale_colour_manual(values = train_colors) +
  scale_shape_manual(values = c("In situ" = 16, "ESA WorldCover" = 17)) +
  coord_cartesian(ylim = c(0.6, 1)) +
  theme_minimal(base_family = "sans", base_size = b_size) +
  theme(legend.position = "top") +
  guides(colour = guide_legend(title.position = "top", title.hjust = 0.5),
         shape = guide_legend(title.position = "top", title.hjust = 0.5)) +
  labs(y = "Overall accuracy", x = "Evaluated against", colour = "Training reference", shape = "Training reference")

b <- read.csv(paste0(dir, "fig8b.csv"), stringsAsFactors = FALSE)
b$Embedding <- factor(b$Embedding, levels = c("TESSERA", "AlphaEarth"))
b$Classes <- factor(b$Classes, levels = c("1", "2", "≥3"))
b$Region <- factor(b$Region, levels = roi_levels)

p2 <- ggplot(b, aes(x = Classes, y = OA, fill = Region)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7, alpha = 0.8) +
  facet_grid(Embedding ~ .) +
  scale_fill_manual(values = roi_colors, breaks = roi_levels) +
  coord_cartesian(ylim = c(0, 1)) +
  guides(fill = guide_legend(title.position = "top", title.hjust = 0.5)) +
  theme_minimal(base_family = "sans", base_size = b_size) +
  theme(legend.position = "top") +
  labs(y = "Overall accuracy", x = "Land cover classes in ~100 m window", fill = "Region")

final_plot <- plot_grid(p1, p2, labels = c("A", "B"), label_size = 30, ncol = 2, align = "h",
                        axis = "tb", rel_widths = c(1.15, 0.85))

ggsave(filename = paste0(dir, "figure8_reference_swap_heterogeneity.png"), plot = final_plot,
       width = 22, height = 12, dpi = 300, bg = "white")

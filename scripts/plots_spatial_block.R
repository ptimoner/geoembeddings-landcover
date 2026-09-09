library(readxl)
library(ggplot2)
library(dplyr)
library(tidyr)
library(ggpubr)  # for stat_compare_means
library(cowplot)
library(colorspace)

# --- Only change from the original plots.R: input/output paths (Linux, not OneDrive),
# --- and the final ESA-sheet-dependent barplot section is omitted (out of scope for this
# --- review response - no ESA region-control data to feed it). All plotting/styling code
# --- below is unchanged from the original.
# Run from the repo root, or adjust these paths - both are relative to it by default.
path <- "results/review_figures/results_for_R.xlsx"
out_dir <- "results/review_figures/"
b_size <- 30
data <- read_excel(path, sheet = "Sheet1")
print(data)
data_cat <- data[!data$Category %in% c("Overall", "Avg", "Avg_w"), ]

print(data_cat)

df_long <- data_cat %>%
  pivot_longer(
    cols = c(Precision, Recall, `F1-score`),
    names_to = "Metric",
    values_to = "Value"
  )
print(df_long)

df_long <- df_long %>%
  mutate(
    Category = recode(
      Category,
      "Cat1" = "Artifical Surface",
      "Cat2" = "Cultivated Vegetation",
      "Cat3" = "Natural Vegetation",
      "Cat4" = "Bare Area",
      "Cat5" = "Water"
    )
  )
df_long <- df_long %>%
  mutate(
    Embedding = recode(
      Embedding,
      "Tessera" = "TESSERA",
    )
  )
df_long <- df_long %>%
  mutate(
    ROI = recode(
      ROI,
      "Interlaken" = "Bern",
    )
  )

df_long$Embedding <- factor(df_long$Embedding, levels = c("TESSERA", "AlphaEarth"))
df_long$Category <- factor(df_long$Category, levels = c("Artifical Surface", "Cultivated Vegetation", "Natural Vegetation", "Bare Area", "Water"))

# Your colors
my_colors <- c("#008080", "#009d8a", "#00bb89", "#3ed47e", "#7ee867", "#bff645", "#ffff00")

# Create a perceptually uniform palette using colorRamp
pal_func <- colorRampPalette(rev(my_colors), space = "Lab") # CAM02-UCS not directly supported, but Lab is perceptually uniform

# Example: generate 100-step gradient
pal <- pal_func(100)
# Inverser l'ordre des ROI
df_long$ROI <- factor(df_long$ROI, levels = rev(unique(df_long$ROI)))
# NOTE: original script's unsaved interactive preview plot (identical to `p` below but
# with family="arial", never available on Linux, and never passed to ggsave anyway) is
# omitted here - headless Rscript execution halts on its render, unlike an interactive
# session where the missing font is just a silent fallback. The actual saved figure (p,
# below) is unaffected and unchanged.

p <- ggplot(df_long, aes(x = Category, y = ROI, fill = Value)) +
  geom_tile(color = "white", linewidth = 0.8) +
  geom_text(
    aes(label = ifelse(is.na(Value), "", paste0(sprintf("%.2f", Value), "\n(", Support, ")"))),
    size = 7,          # was 5 — bigger cell text
    lineheight = 0.9,
    # fontface = "bold",
    # family = "Arial"
  ) +
  facet_grid(Metric ~ Embedding) +
  scale_fill_gradientn(colors = pal, na.value = "grey90", breaks = c(0.7, 0.8, 0.9)) +
  theme_minimal(base_size = b_size, base_family = "sans") +  # was 18
  theme(
    axis.text.x        = element_text(angle = 45, hjust = 1, size = 25),
    axis.text.y        = element_text(size = 25),
    axis.title         = element_text(face = "bold"),
    strip.text         = element_text(face = "bold"),  # facet labels
    # legend.title       = element_text(size = 22, face = "bold"),
    # legend.text        = element_text(size = 20),
    panel.grid         = element_blank(),
    panel.spacing      = unit(0.6, "lines")
  ) +
  labs(
    fill = "Score",
    x    = "Land-Cover Class",
    y    = "Region"
  )

ggsave(
  filename = paste0(out_dir, "figure4_replacement_tiles_spatial_block_R.png"),
  plot     = p,
  width    = 22,   # wider to give tiles more breathing room
  height   = 14,   # taller to match
  dpi      = 300
)

# Convert to long format for metrics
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

roi_levels <- c("Bern", "Madrid", "Manaus")

roi_colors <- c(
  "Bern"    = "grey20",  # dark gray
  "Madrid" = "grey50",  # medium gray
  "Manaus" = "grey80"   # light gray
)

data_long <- data_long %>%
  mutate(
    Metric = factor(
      Metric,
      levels = c("Precision", "Recall", "F1-score")
    ),
    Embedding = factor(
      Embedding,
      levels = c("TESSERA", "AlphaEarth")
    )
  )


p1 <- ggplot(data_long, aes(x = Embedding, y = Value)) +
  geom_boxplot(width = 0.5, outlier.shape = NA, fill = "white") +
  geom_jitter(width = 0.15, alpha = 0.6, size = 1.5) +
  facet_wrap(~ Metric) +
  theme_minimal(base_size = b_size) +
  theme(
    axis.text.x  = element_text(angle = 45, hjust = 1),
    panel.border = element_rect(color = "grey80", fill = NA, linetype = "dashed")
  ) +
  labs(y = "Score", x = "Geoembeddings")

p2 <- ggplot(data_long, aes(x = ROI, y = Value, fill = ROI)) +
  geom_boxplot(width = 0.5, outlier.shape = NA, alpha = 0.8) +
  geom_jitter(width = 0.15, alpha = 0.6, size = 1.5) +
  facet_wrap(~ Metric) +
  theme_minimal(base_size = b_size) +
  theme(
    legend.position = "none",
    axis.text.x  = element_text(angle = 45, hjust = 1),
    panel.border = element_rect(color = "grey80", fill = NA, linetype = "dashed")
  ) +
  labs(y = "Score", x = "Region") +
  scale_fill_manual(values = roi_colors, breaks = roi_levels)

combined <- plot_grid(
  p2, p1,
  labels      = c("A", "B"),
  label_size  = 30,   # panel label A/B
  ncol        = 2,
  align       = "hv"
)

ggsave(
  filename = paste0(out_dir, "figure3_replacement_boxplots_spatial_block_R.png"),
  plot     = combined,
  width    = 22,
  height   = 10,
  dpi      = 300
)

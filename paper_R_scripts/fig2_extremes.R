# Figure 2: (a) most crowded route directions, (b) frequent but underused ones

library(ggplot2)
library(dplyr)
library(patchwork)

setwd("~/Desktop/possible_data_mining")
out_dir <- "vilnius_ml_analysis_bundle/outputs"
fig_dir <- "analysis/figures"
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

# Shared style: same group colours as Figure 1
grp_names <- c("1" = "Low use", "2" = "Morning peak",
               "3" = "Busy, both peaks", "4" = "Crowded minibus")
pal <- c("Low use" = "#8C8C8C", "Morning peak" = "#E69F00",
         "Busy, both peaks" = "#0072B2", "Crowded minibus" = "#D55E00")
theme_report <- theme_minimal(base_size = 9) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom",
        plot.tag = element_text(face = "bold"),
        plot.tag.location = "margin",   # put the a/b tags in their own space (ggplot2 >= 3.5)
        plot.margin = margin(4, 10, 4, 4))

mk_label <- function(mode, route, dir) {
  ifelse(mode == "trol", paste0("Trol. ", route, "/", dir),
  ifelse(mode == "expressbus", paste0(route, "/", dir),
                               paste0("Bus ", route, "/", dir)))
}

cl <- read.csv(file.path(out_dir, "route_dir_clusters.csv")) %>%
  mutate(group = factor(grp_names[as.character(kmeans_cluster)], levels = grp_names),
         label = mk_label(mode, route, dir),
         peak  = pmax(am_mlp_p90, pm_mlp_p90),
         minibus = mean_capacity <= 30)

# (a) Top 5 small vehicles and top 5 full-size vehicles by higher rush-hour peak
crowded <- bind_rows(
  cl %>% filter(minibus)  %>% slice_max(peak, n = 5, with_ties = FALSE),
  cl %>% filter(!minibus) %>% slice_max(peak, n = 5, with_ties = FALSE)
) %>%
  mutate(name = paste0(label, " (", round(mean_capacity), ")"),
         name = reorder(name, peak))

p_crowd <- ggplot(crowded, aes(peak * 100, name, colour = group)) +
  geom_vline(xintercept = 58, linetype = "dashed", colour = "grey50") +
  geom_vline(xintercept = 100, colour = "grey70") +
  annotate("text", x = c(57, 99), y = Inf, label = c("58% comfort\nreference", "full\ncapacity"),
           hjust = 1, vjust = 1.1, size = 2.3, colour = "grey30", lineheight = 0.9) +
  geom_segment(aes(x = 0, xend = peak * 100, yend = name), colour = "grey80") +
  geom_point(size = 2) +
  scale_colour_manual(values = pal, name = NULL, drop = FALSE) +
  labs(x = "Higher rush-hour peak (% of capacity)", y = NULL) +
  scale_x_continuous(limits = c(0, 115), breaks = seq(0, 100, 20),
                     expand = expansion(mult = c(0, 0.02))) +
  scale_y_discrete(expand = expansion(add = c(0.6, 1.8))) +
  theme_report + theme(legend.position = "none")

# (b) Frequent route directions (>= 15 trips per weekday) with the lowest fullness
underused <- cl %>% filter(trips_per_weekday >= 15) %>%
  slice_min(daily_cap_util, n = 8, with_ties = FALSE) %>%
  mutate(name = paste0(label, " (", round(trips_per_weekday), "/day)"),
         name = reorder(name, -daily_cap_util))

p_under <- ggplot(underused, aes(daily_cap_util * 100, name, colour = group)) +
  geom_segment(aes(x = 0, xend = daily_cap_util * 100, yend = name), colour = "grey80") +
  geom_point(size = 2) +
  scale_colour_manual(values = pal, name = NULL, drop = FALSE) +
  labs(x = "All-day fullness (% of capacity)", y = NULL) +
  scale_x_continuous(limits = c(0, 6), expand = expansion(mult = c(0, 0.02))) +
  theme_report + theme(legend.position = "none")   # legend shown once, under (a)

fig2 <- (p_crowd | p_under) +
  plot_annotation(tag_levels = "a")

ggsave(file.path(fig_dir, "fig_extremes.pdf"), fig2, width = 6.3, height = 2.4)

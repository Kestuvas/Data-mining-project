# Figure 1: (a) hourly fullness by group, (b) morning vs afternoon peak

library(ggplot2)
library(dplyr)
library(ggrepel)
library(patchwork)

setwd("~/Desktop/possible_data_mining")
out_dir <- "vilnius_ml_analysis_bundle/outputs"
fig_dir <- "analysis/figures"
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

# Shared style: one colourblind-safe colour per group (Okabe-Ito)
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
         label = mk_label(mode, route, dir))

# (a) Hourly profiles: median over route directions, IQR band, rush hours shaded
hr <- read.csv(file.path(out_dir, "route_dir_hourly.csv")) %>%
  inner_join(select(cl, route_dir, group), by = "route_dir") %>%
  filter(hour >= 5, hour <= 23, n_obs >= 10) %>%
  group_by(group, hour) %>%
  summarise(med = median(time_weighted_util),
            q25 = quantile(time_weighted_util, 0.25),
            q75 = quantile(time_weighted_util, 0.75), .groups = "drop")

p_hourly <- ggplot(hr, aes(hour, med * 100, colour = group, fill = group)) +
  annotate("rect", xmin = 6.5,  xmax = 8.5,  ymin = -Inf, ymax = Inf, alpha = 0.07) +
  annotate("rect", xmin = 15.5, xmax = 18.5, ymin = -Inf, ymax = Inf, alpha = 0.07) +
  annotate("text", x = c(7.5, 17), y = Inf, label = c("morning\nrush", "afternoon\nrush"),
           vjust = 1.2, size = 2.3, colour = "grey30", lineheight = 0.9) +
  geom_ribbon(aes(ymin = q25 * 100, ymax = q75 * 100), alpha = 0.15, colour = NA) +
  geom_line(linewidth = 0.8) +
  scale_x_continuous(breaks = seq(5, 23, 2)) +
  scale_y_continuous(expand = expansion(mult = c(0.02, 0.18))) +   # room for the rush labels
  scale_colour_manual(values = pal, name = NULL) +
  scale_fill_manual(values = pal, name = NULL) +
  labs(x = "Hour of weekday", y = "Fullness at recorded stops (% of capacity)") +
  guides(colour = guide_legend(nrow = 1), fill = guide_legend(nrow = 1)) +
  theme_report

# (b) Morning vs afternoon peak: 1:1 line, one shaded >58% area, few labels
lim <- c(0, 112)
pairs  <- filter(cl, route_id %in% c("bus_52", "expressbus_3G"))
labels <- filter(cl, route_dir %in% c("bus_119/1", "bus_119/0", "bus_122/1",
                                      "bus_52/0", "bus_52/1",
                                      "expressbus_3G/0", "expressbus_3G/1",
                                      "trol_7/0", "expressbus_4G/0", "bus_9/0"))

p_ampm <- ggplot(cl, aes(am_mlp_p90 * 100, pm_mlp_p90 * 100)) +
  annotate("rect", xmin = 58, xmax = lim[2], ymin = lim[1], ymax = lim[2], alpha = 0.1) +
  annotate("rect", xmin = lim[1], xmax = 58, ymin = 58, ymax = lim[2], alpha = 0.1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50") +
  annotate("text", x = 84, y = 87, label = "equal peaks", angle = 45,
           size = 2.3, colour = "grey30", vjust = -0.4) +
  geom_line(data = pairs, aes(group = route_id), colour = "grey40", linewidth = 0.4) +
  geom_point(aes(colour = group), size = 1.4, alpha = 0.85) +
  geom_text_repel(data = labels, aes(label = label), size = 2.3,
                  min.segment.length = 0, segment.colour = "grey50",
                  max.overlaps = Inf, seed = 1) +
  annotate("text", x = 110, y = 2, label = "shaded: a peak above 58%",
           hjust = 1, vjust = 0, size = 2.3, colour = "grey30") +
  scale_colour_manual(values = pal, name = NULL) +
  coord_equal(xlim = lim, ylim = lim, expand = FALSE) +
  labs(x = "Morning peak, busiest stop (% of capacity)",
       y = "Afternoon peak, busiest stop (% of capacity)") +
  theme_report + theme(legend.position = "none")   # legend shown once, under (a)

fig1 <- (p_hourly | p_ampm) +
  plot_layout(widths = c(1.15, 1), guides = "collect") +
  plot_annotation(tag_levels = "a",
                  theme = theme(legend.position = "bottom"))

ggsave(file.path(fig_dir, "fig_patterns.pdf"), fig1, width = 6.3, height = 3.4)

# loading packages used for this analysis

#install.packages(c("brms", "bayesplot"))

library(dplyr)
library(brms)
library(bayesplot)
library(ggplot2)
library(tidyr)


# loading data and setting wd
setwd("/work/AlexAnders/Scripts/analysis/")
df <- read.csv("../../Data/CVP_data/CVP_scores_original_data.csv")


# some data pre-processing
df_clean <- df %>%
  mutate(player = as.factor(player),
         gender = as.factor(gender),
         result = as.factor(result),
         log_rank = as.numeric(scale(log(ranking)))) %>%
  select("gender", "result", "log_rank", "player", "interview_id", "cvp") %>%
  drop_na()


# Fitting the model
model <- brm(
  cvp ~ gender + result + log_rank + (1 | player) + (1 | interview_id),
  data = df_clean,
  family = gaussian(),
  
  prior = c(
    prior(normal(0,1), class = Intercept),
    prior(normal(0,1), class = b)
  ),
  chains = 4, cores = 4, iter = 2000, warmup = 1000, seed = 42,
  file = "model_cvp", file_refit = "on_change"
)


# Getting the draws
draws <- as_draws_df(model)

post <- data.frame(
  Women      = draws$b_Intercept,                     # reference level (F)
  Men        = draws$b_Intercept + draws$b_genderM,
  Difference = draws$b_genderM
)



# Checking summary - we want Rhat ≈ 1.00 and large Bulk/Tail ESS
print(summary(model))


# Checking traceplots for obtained fit and saving it.
traces <- plot(model, nvariables = 10, plot = FALSE)[[1]] # traceplots

png("diagnostics.png", width = 10, height = 14, units = "in", res = 300)
plot(model, nvariables = 10, ask = FALSE)
dev.off()


# Checking Cohen's d (for multilevel models)
## Combined standard deviation
total_sd <- sqrt(
  draws$sd_player__Intercept^2 +
    draws$sd_interview_id__Intercept^2 +
    draws$sigma^2
)
## Model-based Cohen's d
d <- draws$b_genderM / total_sd

##Posterior mean and 95% credible interval for cohen's d
mean(d)
quantile(d, c(0.025, 0.975))


# Plotting the distribution plot for each gender
draws <- as.data.frame(as_draws_matrix(post)) %>%
  select(Women, Men) %>%
  pivot_longer(everything(), names_to = "group", values_to = "cvp")

# Center each label above its distribution.
medians <- draws %>%
  group_by(group) %>%
  summarise(mid = median(cvp))

post_plot <- ggplot(draws, aes(cvp, colour = group, fill = group)) +
  geom_density(alpha = .21, linewidth = .9, trim = TRUE) +
  geom_text(data = medians, aes(x = mid, y = Inf, label = paste("Questions to", tolower(group))),
            vjust = 1.2, fontface = "bold", size = 4.5) +
  scale_colour_manual(aesthetics = c("colour", "fill"),
                      values = c(Women = "#10628A", Men = "#AD490E")) +
  scale_x_continuous(breaks = scales::breaks_width(.02)) +
  scale_y_continuous(expand = expansion(mult = c(.01, .2))) +
  labs(x = "Mean CVP score", y = "Posterior density") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none", panel.grid.minor = element_blank(),
        panel.grid.major.y = element_blank(),
        panel.grid.major.x = element_line(colour = "grey92", linewidth = .35),
        axis.text.x = element_text(margin = margin(t = 5)))

print(post_plot)
ggsave("CVP_post.pdf", post_plot, device = cairo_pdf,
       width = 7, height = 3.3, bg = "white")


# Making the difference plot
diff_label <- data.frame(mid = median(post$Difference))


post_difference_plot <- ggplot(post, aes(x = Difference)) +
  geom_density(fill = "#FFE599", colour = "#AD7200", alpha = .7,
               linewidth = .9, adjust = 1.15) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "#677381") +
  geom_text(data = diff_label, aes(x = mid, y = Inf, label = "Estimated difference "),
            inherit.aes = FALSE, colour = "#AD7200",
            vjust = 1.2, fontface = "bold", size = 4.5) +
  scale_x_continuous(breaks = scales::breaks_width(.02)) +
  scale_y_continuous(expand = expansion(mult = c(.01, .16))) +
  labs(x = "Difference in mean CVP score",
       y = "Posterior density") +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(),
        panel.grid.major.y = element_blank(),
        panel.grid.major.x = element_line(colour = "grey92", linewidth = .35),
        axis.text.x = element_text(margin = margin(t = 5)))

print(post_difference_plot)

ggsave("CVP_difference.pdf", post_difference_plot, device = cairo_pdf,
       width = 7, height = 3.3, bg = "white")



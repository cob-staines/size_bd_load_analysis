# reporting and model-check helpers for the contrast workflow (02, 03, 04, 05).
# ported 2026-12-11 (decoupling, README decision log 2026-12-11); each function is copied
# verbatim from its source, only this header and the section comments are new:
#   f_draw_agg                       size_bd_unified/contrast_functions.R (the rest of that file
#                                    is m11g code, not used here)
#   conv_check, loo_check,           size_bd_season/season_check_functions.R (the seasonal
#   prop_zero, mean_log_pos,         checks of that file are not used here)
#   sd_log_pos, ppc_stage
#
# requires: tidyverse, brms, posterior, tidybayes, patchwork loaded (or installed, for the
# pkg:: calls) by the calling script

# ---- posterior summaries ---------------------------------------------------------------------
# posterior summary with median and equal-tailed (quantile) intervals.
# pd: probability of direction. support: "strong" if 0 is outside the 95% interval
# (pd > 0.975), "weak" if 0 is outside the 50% but inside the 95% interval
# (0.75 < pd <= 0.975), otherwise "none". net_effect = 2 * P(> 0) - 1.
f_draw_agg = function(draws, group_vars, agg_var) {

  draws |>
    group_by(across(all_of(group_vars))) |>
    reframe(
      "{agg_var}_lower_50" := tidybayes::median_qi(.data[[agg_var]], .width = 0.50)[, 2],
      "{agg_var}_upper_50" := tidybayes::median_qi(.data[[agg_var]], .width = 0.50)[, 3],
      "{agg_var}_lower_95" := tidybayes::median_qi(.data[[agg_var]], .width = 0.95)[, 2],
      "{agg_var}_upper_95" := tidybayes::median_qi(.data[[agg_var]], .width = 0.95)[, 3],
      "{agg_var}_median"   := median(.data[[agg_var]]),
      "{agg_var}_net_effect" := (sum(.data[[agg_var]] > 0) / n()) * 2 - 1,
      "{agg_var}_pd" := max(mean(.data[[agg_var]] > 0), mean(.data[[agg_var]] < 0))
    ) |>
    mutate("{agg_var}_support" := case_when(
      .data[[paste0(agg_var, "_lower_95")]] > 0 | .data[[paste0(agg_var, "_upper_95")]] < 0 ~ "strong",
      .data[[paste0(agg_var, "_lower_50")]] > 0 | .data[[paste0(agg_var, "_upper_50")]] < 0 ~ "weak",
      .default = "none"))
}

# ---- convergence ---------------------------------------------------------------------------
# one row per fit. targets: max_rhat < 1.01; min_ess_bulk / tail > ~400; n_divergent 0 (a few
# tolerable); n_max_treedepth is an efficiency warning only; min_ebfmi > 0.3
conv_check = function(fit, max_treedepth = 12) {
  np = nuts_params(fit)
  dr = posterior::summarise_draws(posterior::as_draws_df(fit),
                                  posterior::default_convergence_measures())
  tibble(n_obs = nrow(fit$data),
         max_rhat = max(dr$rhat, na.rm = TRUE),
         worst_rhat_par = dr$variable[which.max(dr$rhat)],
         min_ess_bulk = min(dr$ess_bulk, na.rm = TRUE),
         min_ess_tail = min(dr$ess_tail, na.rm = TRUE),
         n_divergent = sum(np$Value[np$Parameter == "divergent__"]),
         n_max_treedepth = sum(np$Value[np$Parameter == "treedepth__"] >= max_treedepth),
         # brms converts cmdstanr output to a stanfit, so rstan can read the sampler energy
         min_ebfmi = min(rstan::get_bfmi(fit$fit)))
}

# ---- loo / pareto k --------------------------------------------------------------------------
# k > 0.7: leave-one-out approximation unreliable for that (influential) observation
loo_check = function(fit) {
  if (is.null(fit$criteria$loo)) {
    return(tibble(n_obs = nrow(fit$data), n_k_gt_0.7 = NA_integer_,
                  pct_k_gt_0.7 = NA_real_, max_k = NA_real_))
  }
  k = loo::pareto_k_values(fit$criteria$loo)
  tibble(n_obs = length(k),
         n_k_gt_0.7 = sum(k > 0.7),
         pct_k_gt_0.7 = round(100 * mean(k > 0.7), 2),
         max_k = max(k))
}

# ---- posterior predictive checks by stage ----------------------------------------------------
# prop_zero -> hurdle (hu) part; mean / sd of log positive load -> mu / sigma
prop_zero = function(y) mean(y == 0)
mean_log_pos = function(y) mean(log(y[y > 0]))
sd_log_pos = function(y) sd(log(y[y > 0]))

# group: the stage column stored in the fit's data ("life_stage_simple" in the seasonal models;
# "stage_c" (-0.5 adult / 0.5 subadult) in the contrast models, whose data hold only model terms)
ppc_stage = function(fit, spp, ndraws = 500, group = "life_stage_simple") {
  stats = list(prop_zero = prop_zero, mean_log_pos = mean_log_pos, sd_log_pos = sd_log_pos)
  plots = imap(stats, function(f, nm) {
    pp_check(fit, type = "stat_grouped", stat = f, group = group, ndraws = ndraws) +
      labs(title = if (nm == "prop_zero") str_to_sentence(gsub("_", " ", spp)) else NULL,
           subtitle = nm) +
      theme(legend.position = "none")
  })
  wrap_plots(plots, nrow = 1)
}

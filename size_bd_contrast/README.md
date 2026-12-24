---
# machine-readable summary. contrast_data_functions.R is the source of truth for the values
# used in code; keep this block in sync with it.
analysis: size_bd_contrast
status: all analyses run on the frozen data (stage 1, predictive model, weather slopes, GAMs); manuscript in progress; one refit planned before publication (README "Open questions")
replaces: size_bd_unified m11g (02/03/05; decided 2026-11-25, README "Relation to the unified model")
uses_from_other_workflows: none (size_bd_unified, size_bd_season, size_bd_gam; README "Decoupling", 2026-12-11)
shared_inputs: "data/ (raw files), python/environmental_timeseries_pull/ (weather cache), RIBBiTR database"   # repo-level, allowed
data: size_bd_contrast/intermediates/00b_model_data_2026-11-12.RData   # frozen copy of the original model data (00b header); 00b_model_data.RData after the refit before publication
response: bd_load_co100_density
family: hurdle_lognormal
stage_coding: {variable: stage_c, adult: -0.5, subadult: 0.5}
groups:
  population: population
  pop_year: population x year
  pop_year_event: population x year x survey run
event:  # survey run, per species x population (round 3; rounds 1-2: 14-day bins of day of year)
  max_gap_days: 5     # a new event starts after a gap of more than 5 days between survey dates
  max_span_days: 14   # longer runs are split at their longest gap until each piece fits
co_sampled_unit:
  prevalence: ">= 5 swabs of each stage"
  load: ">= 5 swabs of each stage and >= 1 positive swab of each stage"
inclusion: ">= 20 swabs of each stage and >= 1 co-sampled population (prevalence definition)"
contrast_rule:  # per part (hu: prevalence counts, mu: load counts); README "Contrast levels"
  # the contrast varies at a level with at least this many co-sampled units there, and only if
  # it also varies at the level above (nested)
  min_co_units: {population: 3, pop_year: 5, pop_year_event: 10}
  # no contrast sd at any level when less than this share of the part's swabs sits in its
  # co-sampled populations: prevalence, all swabs (prevalence definition); load, positive swabs
  # (load definition; 2026-12-15, was the prevalence share for both parts)
  min_pct_swabs_in_co_pop: 25
tiers:  # names for the result: number of levels at which the contrast varies
  A: "population + pop_year + pop_year_event"
  B: "population + pop_year"
  C: "population"
  D: "none: mean contrast only (reason: < 3 co-sampled populations, or between-population)"
  none: "mu only, off the scale: a stage has no positive swabs; no stage term in mu"
flags:  # interpretation caveat only; prevalence co-sampling counts
  time_segregated: "n co-sampled events < n co-sampled pop_years / 2 (so >= 1 co-sampled pop_year)"   # >= 3 pop_years until 2026-11-26
descriptors:  # species-level, reported with results; not flags, change no model
  stage_sampling_conditions: "smd of 30-day temperature and log1p 10-day precipitation, subadult - adult, within population, in pooled sds of the two stages"
nuisance_structure:  # intercept levels and sigma; README "Nuisance structure"
  R2_min_children_per_parent: 1.1   # site-years per site, events per site-year; per part
  R3_sigma_by_population: ">= 3 populations with >= 20 positive swabs"   # 10 until round 3
sensitivity_fits:
  - {taxon_capture: anaxyrus_canorus, variant: sens_tierA, tier_hu: A, tier_mu: A}
priors:
  mu_intercept: normal(5, 4)
  mu_stage_c: normal(0, 3)
  hu_intercept: normal(0, 2)
  hu_stage_c: normal(0, 2)
  sd_intercepts: exponential(1)
  sd_stage_c: exponential(2)
  cor: lkj(2)
  sigma_intercept: normal(0, 1)
  sigma_sd: exponential(1)   # only where sigma varies by population (R3)
rope:  # practical relevance of species mean contrasts; README "Definitions" (decided 2026-12-11).
  # set in 03 ("Summaries"), not contrast_data_functions.R: the cluster fits never use them
  load:        # on the mean contrast (ln fold difference in load density among positives)
    anchor: "swab-to-swab replicate sd 0.45 log10 (flat above 100 ITS1 copies per swab)"
    half_width_ln: 0.518          # 0.5 x 0.45 log10 x ln(10); fold 0.60-1.68
    sensitivity_half_width_ln: [0.259, 1.036]   # 0.25 x and 1.0 x the replicate sd
  prevalence:  # on the mean contrast (log odds ratio of detection); switched from pp 2026-12-11
    half_width_log_or: 0.18       # Kruschke's default (0.1 x pi / sqrt(3)); odds ratio 0.84-1.20
    sensitivity_half_width_log_or: [0.09, 0.36]   # half and double
    secondary_half_width_pp: 5    # absolute difference at a typical site, kept as rope_label_pp
  labels:  # from P(below -r), P(inside), P(above r); mutually exclusive
    strong: "P(beyond r on one side) > 0.975 (95% interval entirely beyond r)"
    weak: "0.75 < P(beyond r on one side) <= 0.975 (50% interval beyond r)"
    negligible: "P(below -r) < 0.025 and P(above r) < 0.025 (95% interval inside the rope)"
    unresolved: "otherwise"
  scope: "species mean contrasts only; correlations and slopes keep pd / support, sds keep sd_label"
---

# size_bd_contrast

Per-species models of the subadult - adult difference in *Bd* infection (the **stage
contrast**) and how consistent it is across sites, years and sampling events within a season,
followed by cross-species models of those contrasts. This is the primary analysis of the stage
contrast; it replaces the unified model (`size_bd_unified/`, m11g). See "Relation to the unified
model" for what moves, what is lost and what is still to do.

## Why this analysis

- m11g describes temporal variation with species-level lagged temperature and precipitation
  terms (plus pooled Köppen-Geiger zones). Those terms are shared by both life stages, are
  symmetric across rising and falling conditions, and are largely confounded with season, which
  also carries behavior (breeding, hibernation, migration, habitat use), cohort growth and
  mortality. Reporting them as "temperature" and "precipitation" effects overstates what is known.
- Pooled terms also force one combined model of all species.
- The all-species seasonal smooth models (`size_bd_season/02_season_all_species.qmd`) mostly
  failed convergence, plausibly because most species are sampled over a narrow part of the year.

This analysis drops weather and climate from the per-species models and instead lets the stage
contrast itself vary at each level, so the data say how consistent it is. Environmental
conditions return in the downstream models, as possible moderators of the contrast (Downstream
models).

The aim is comparable per-species profiles that can inform what drives susceptibility or
resilience (e.g. *R. muscosa* vs *R. sierrae*; *A. canorus* vs *A. americanus* /
*A. fowleri*), not a general cross-species claim.

## Questions

Stage 1 (per species, separately for prevalence and load):

- **Q1. Mean contrast.** Is infection intensity higher in subadults than adults?
- **Q2. Variation.** How does the contrast vary across levels: between sites, between years
  within a site, between events within a site-year? One contrast SD per level, read against its
  prior (an SD that looks like the prior is "not informed at this level", not "consistent"),
  and the variance shares across levels as a per-species profile (where does it vary most?).
  The event level is estimated for tier A parts only.
- **Q3. Contrast and infection intensity.** Does the contrast change with the overall level of
  infection? (correlation between a unit's intercept and its contrast, by level: e.g. are
  subadults hit disproportionately in high-Bd sites, years or events, or does the gap close when
  everyone is infected?)

Stage 2 (Downstream models):

- **Q4. Across species.** Is the species mean contrast phylogenetically structured, or related to
  habitat or life history (extended larval period)? (predictive model; climate and body size
  left out, see Downstream models)
- **Q5. Finer size resolution.** For data-rich species, how do prevalence and load change across
  the post-metamorph size range, and where do metamorphs sit relative to it? (GAM; read
  qualitatively, each curve as informed as the species' stage 1 contrast)
- **Q6. Weather and season.** Within species, does the contrast vary with weather before
  sampling (temperature and precipitation anomalies), once time of year is accounted for? How
  does it change through the season? Exploratory, for species with enough co-sampled events
  (`11_contrast_weather_species.qmd`, on the anomalies of `10_contrast_weather_anomaly.Rmd`;
  "Weather slopes per species" under Downstream models). The site climate and raw-lag screen
  (`04`) is background: its associations are seasonal-environmental, not weather effects. The
  per-species moderation fits (option B) are not part of the question.

Context (descriptive, no models; `08_context_descriptives.Rmd`). Not questions:
these show which variables can and cannot be separated, to support the discussion.

- *Across species*: how phylogeny, extended larval period, adult body size, habitat breadth,
  species climate and region / lab go together (the reasons for what Q4 leaves out). E.g. the
  tree with a trait heatmap, the phylogenetic signal of each trait, trait correlations.
- *Within species*: how life stage, season, environmental conditions (several lag windows) and
  sampling effort go together, and for which species they are separable (the time-segregated
  flag and the asynchrony reading of realized contrasts, Downstream models). The lags are
  related to stage, season and effort only, not to Bd: picking a window by how well it predicts
  infection would tune on results.

Seasonal models (`size_bd_season/`) are not part of these questions.

## Manuscript plan

How each question is presented (2026-11-29; decision log). Results are reported in the
Bayesian language of "How to read the results": in the results text, species mean contrasts by
their support for a direction (pd: strong / weak / none; 2026-12-19), with the ROPE labels in the
supplement and a sentence in the text (none negligible, how many unresolved),
and correlations and slopes whose 95% interval excludes 0 (pd >= 0.975), with the full set in
supplement tables. Species are compared
within a tier, not across tiers (a tier D contrast or an SD that is mostly prior does not answer
the same question as a tier A one).

- **Q1. Mean contrast.** Main text: cascade plots of the stage 1 contrasts (prevalence and load,
  all species; tier D as open symbols), coloured by support for a direction (pd), possibly with
  the median-effect scatter. Supplement: the same cascade coloured by ROPE label; the
  contrasts on the phylogeny. Takeaway: higher subadult prevalence and load in many species, the
  opposite in others, so not a rule across species. Nuance carried with it: tier D contrasts
  partly compare different sites (12 of 31 species are tier D in both parts); realized vs
  same-condition contrasts (*R. muscosa* prevalence 1.29 vs 0.30; probably *R. pipiens*). The
  *A. canorus* tier A sensitivity fit is not reported: *A. canorus* is reported at its tier, like
  every other species.
- **Q2. Variation.** Contrast SDs by level (effect plots, supplement) and variance shares (main
  text, tbd), discussed species by species, within tiers. SD ratio (contrast / intercept SD) and
  sign consistency included (main text or supplement, tbd). Figures label each SD
  data-dominated (power-scaling, `02_powerscale_contrast_sd_prior.csv`) / narrowed,
  prior-sensitive (contraction >= 0.5) / mostly prior (decision log 2026-11-30). Contraction
  alone fails when the posterior moves above the prior and stays wide (*R. muscosa* load
  site-year 1.66 [0.20, 2.52], contraction -0.17, data-dominated by power-scaling; its load site
  SD 1.29 [0.44, 2.06], contraction 0.36, CJS 0.086, is prior-sensitive and labelled mostly
  prior, though its interval sits well above the prior median). *R. muscosa*'s
  between-site variation is discussed with its mix of epizootic and enzootic populations; the
  Sierra Nevada resilience-trajectory classification is not used here (likely a separate paper).
- **Q3. Contrast and infection intensity.** Intercept-contrast correlations at every modeled
  level for all species in a supplement table; the results text names only those whose 95%
  interval excludes 0, restated as subadult sd / adult sd at that level (`age_sd_ratio` in `03`;
  a positive correlation is the same thing as subadult infection varying more across units than
  adult infection, since cov(midpoint, difference) = (var subadult - var adult) / 2). Informed:
  *R. sierrae* event level (data-dominated contrast sds), load 0.77 [0.66, 0.85] (subadult /
  adult sd 2.54 [2.11, 3.04]), prevalence 0.77 [0.56, 0.89] (1.93 [1.47, 2.53]). Intervals
  excluding 0 at mostly-prior contrast sds, reported with that caveat: *R. sierrae* site-year
  prevalence 0.63 [0.06, 0.83] (1.61 [1.01, 2.14]); *R. muscosa* site-level load 0.64 [0.07,
  0.92] (1.50 [1.02, 2.31]). Contrasting example within tier A: *R. cascadae*, whose contrast
  sds are narrowed but small (0.16-0.78), so its correlations (-0.37 to 0.39) span most of the
  LKJ(2) prior (95% about -0.81 to 0.82): not informed, rather than "near 0" (wording corrected
  2026-12-16). Elsewhere the correlations are mostly prior. Event intercepts also carry season,
  so "events with more infection" is not given a cause. Part of each species' story, not a
  general pattern.
- **Q4. Across species.** Main pair (decided 2026-12-21): the models with correlated
  non-phylogenetic species effects, without traits (1b) and with traits (3). One figure (H2, the
  prevalence - load correlations, trait slopes, against their priors) and one supplement table of
  the same values. The restricted versions (1, 2) are not presented (decided 2026-12-24).
  No claim of a phylogenetic effect; correlation and trait associations are
  the results. Quantities: H2 (prevalence, load), the correlations (phylogenetic,
  non-phylogenetic, total), and the
  trait slopes (extended larval period, log habitat breadth, aquatic index). Robustness fits
  (leave-one-species-out, without the
  time-segregated species, same-condition contrasts, ordinal coding of age at metamorphosis as
  the sensitivity on the 12-month cutoff) reported in the text. Trait screen (S1-S8, one forest
  plot) and alternatives (B1-B3) (2026-12-15; "Trait screen and alternative models"). LOO is not
  presented: it was run on the restricted fits only (decision log 2026-12-21). Supplement: the trait
  correlation matrix and tree with traits (`08` A1 / A3), which feed the discussion of what
  "phylogeny" stands for here (larval period, body size, habitat breadth, climate and region go
  together across these species).
- **Q5. Finer size resolution.** GAM curves (prevalence and load) for selected species, read
  against the stage contrasts. Nuance: no stage term, so a change at the SVL cutoff can only
  show as a smooth bend (read with the wiggliness power-scaling, `06_gam_powerscale.csv`); the
  metamorph baseline is its own intercept, so a jump from metamorphs to the smallest subadults
  is allowed by construction (its size, not its presence, is the finding); SVL is a proxy for
  age, and growth is not linear in age; time-segregated species' curves partly reflect when
  each size class was swabbed.
- **Q6. Environment.** Per species rather than pooled across species (2026-11-29): show how
  infection and the contrast move with conditions *together with* what they are confounded with
  (season, life-history timing, sampling), then show for the tier A/A species whether they can
  be told apart. Main presentation (2026-11-29): the season tracks of `08` B4, a visual of how
  life stage, season, sampling effort and Bd status line up, raw Bd by stage, no metamorphs.
  Six species as regional pairs, confounded | separable, so that region, lab and climate are
  shared within a pair: eastern US *P. crucifer* | *R. clamitans*; Panama *L. warszewitschii* |
  *S. flotator*; western US *A. canorus* | *R. sierrae*. *R. cascadae* would duplicate
  *R. sierrae* here (its role is Q2 / Q3); *R. muscosa* and *R. luteiventris* in the text. `09_environment_patterns.Rmd`
  (exploratory, not for the manuscript) holds:
  - *pattern map* (all species): sampling design (`08` B1) | infection ~ conditions (unit
    intercepts) | contrast ~ conditions (co-sampled unit contrasts, only at levels the tier
    models); within site-year (event cells) and between years within site (year cells, with the
    year's sampling timing)
  - *tier A/A species* (*R. sierrae*, *R. cascadae*, *R. muscosa*, *R. clamitans*): event
    contrasts within site against day of season and a temperature anomaly (relative to site and
    day of season, from the species' own events). Option A visual (two scatters); option B
    unique / shared R2 (commonality), plus the event intercept for the overlap with Q3
  - *concept diagram*: the paths (season, weather, life-history timing, survey design, stage
    mix, overall Bd) and where each is measured
  - also at hand: the season and year plots of `03`, `08` B, the flags and the same-condition
    estimators (`04`). The pooled environment screen (`04`) is no longer the Q6 answer.
  - weather (2026-12-21; run 2026-12-22): the per-species weather slopes of `11` (Downstream
    models, "Weather slopes per species"), on the anomalies of `10`: a short results section, with
    the slopes and the combined seasonal figures in the supplement. Replaces the anomaly test
    (`10`) and the anomaly comparison (`04`, option 2) of 2026-12-16, whose results stay recorded
    under Downstream models. Option 3 (stage 1 moderation refits) not pursued.
- **Supplement, also:** naive cutoff bootstrap; stage levels at a typical site (prevalence %,
  median load among positives, `03`); sex composition check; sampling SVL by season heatmap;
  data summary table; fit health and stage 1 prior sensitivity (power-scaling, shrinkage of the
  large negative contrasts; table and scatter from `03` "Prior sensitivity", `contrast_03_i`).

## Definitions

- **Stage contrast**: subadult - adult. Prevalence part on the logit-prevalence scale
  (= -logit(hu)); load part as a difference in mu (mean log load density among positives).
  Positive = subadults higher. Contrasts are compared within species only (labs differ).
- **Event**: a survey run at one site: consecutive survey dates (of the species) with no gap
  over **5 days**. Runs longer than **14 days** are split at their longest gap until each piece
  is 14 days or less. Events follow the survey design rather than the calendar:
  - gaps between survey dates peak at 1 day (consecutive-day designs) and again at 7 and 14
    days (weekly and fortnightly programs). A 5-day gap keeps consecutive days together without
    chaining weekly revisits (a 7-day gap made a 76-day *A. canorus* "event")
  - the 14-day cap splits intensive resurvey periods (visits every 2-5 days for up to 24 days),
    keeping the 2-week resolution of the earlier definition. Within such runs the stage mix can
    shift (*A. canorus* 2021: adults first, then emerging metamorphs), which is why they are split
  - compared with the earlier 14-day bins of day of year (rounds 1-2): 4167 vs 4155 events, 442
    vs 447 co-sampled, no tier changes; the bins had cut 138 visit runs at an arbitrary edge.
    79% of events are a single day. Evidence: `01_contrast_tiers.Rmd` (event screen)
- **Co-sampled unit** (event, site-year or population): both stages swabbed, >= 5 swabs of each
  stage. For load, also >= 1 positive swab of each stage.
- **Inclusion**: >= 20 swabs of each stage and >= 1 co-sampled population. Species without a
  co-sampled population have no within-site comparison; their contrast would rest entirely on
  comparing different populations.
- **Contrast levels** (one rule, applied separately to prevalence and load from their
  co-sampled counts): the contrast varies at a level when there are at least **3 co-sampled
  sites / 5 co-sampled site-years / 10 co-sampled events**, and only if it also varies at the
  level above (an event-level contrast needs a site-year-level one). No level gets a contrast SD
  when **fewer than 25% of the part's swabs fall in its co-sampled sites**: the contrast then
  mostly compares different populations. For prevalence the share counts all swabs in
  prevalence co-sampled sites; for load, *Bd*-positive swabs in load co-sampled sites, since the
  load part is fit to positives only (2026-12-15; decision log).
- **Tiers** name the result, by the number of levels at which the contrast varies:
  - **A** (3): site, site-year and event
  - **B** (2): site and site-year
  - **C** (1): site
  - **D** (0): one mean contrast, no contrast SD. Reported with its reason: *few co-sampled
    sites* (< 3; the mean mostly reflects those sites) or *between-population* (e.g.
    *N. viridescens*: 2.6% of swabs in co-sampled sites). Its interval covers uncertainty about
    the sampled sites only, so it is narrower than it would be for a species-wide mean.
  - **none** (load only, off the scale): one stage has no positive swabs, so there is no load
    contrast and no stage term
- **Flag** (an interpretation caveat; it does not change the model): *time-segregated* when
  there are **fewer co-sampled events than half the number of co-sampled site-years**
  (prevalence definition; e.g. *P. crucifer*, 9 site-years, 1 event). Stages are found in the
  same site-years but rarely in the same survey event, so the contrast partly compares different
  times of year.
  - No minimum number of site-years (until 2026-11-26: >= 3). With 1-2 site-years the ratio is
    lumpy (one event moves it across 0.5), but the minimum left out the most segregated species:
    *L. blairi* (2 site-years, 0 events), *R. sylvatica*, *S. albomaculata*, *S. holbrookii*
    (1, 0). These are tier D (*few co-sampled sites*), a caveat about how many sites, not about
    timing. Threshold sensitivity: *R. luteiventris* sits exactly at the cutoff (2 site-years,
    1 event, ratio 0.5; not flagged).
  - A co-sampled event needs >= 5 swabs of each stage, so a low ratio can also mean both stages
    were swabbed in the same runs but in small numbers (e.g. weekly visits with 2-3 swabs per
    stage), not at different times. Check the species' event counts before reading the flag as
    seasonal separation.
- **Stage sampling conditions** (a descriptor, not a flag; 2026-11-26): standardized mean
  difference (SMD) in 30-day temperature and log1p 10-day precipitation between subadult and
  adult swabs, subadult - adult, in pooled SDs of the two stages. Computed overall, within
  population (the main column: the difference among swabs of the same site) and within site-year
  (within-season timing). Positive = subadults swabbed in warmer / wetter conditions.
  - Drafted as a flag at |SMD| >= 0.25 (the usual covariate-balance cutoff), it would mark 19 of
    31 species (22 with the first, within-population SD): imbalance is a feature of these data,
    tied to life-stage timing (e.g. metamorph emergence) and habitat use, not an exception. The
    data-rich *Rana* are balanced (*R. sierrae*, *R. muscosa*, *R. cascadae*, *R. clamitans*,
    *R. catesbeiana*: |SMD| <= 0.15); several sparse species have subadults swabbed in much warmer
    conditions (*P. crucifer* 2.8, *R. sylvatica* 1.9, *L. blairi* 1.6, *R. pipiens* 1.5,
    *H. versicolor* 1.4, *A. americanus* 1.4). Reading: How to read the results ("As-sampled
    contrasts").
- **Practical relevance (ROPE)** (2026-12-11): a region of practical equivalence around 0 for
  each species mean contrast, so the results can say a difference is meaningful, negligible, or
  not resolved, rather than only whether its sign is known (pd). The load ROPE and the label
  rules were fixed before any labels were computed; the prevalence ROPE was switched from
  percentage points to log odds after the pp labels were seen (decision log 2026-12-11).
  - *Load*: +/- 0.52 on the mean contrast (ln fold difference among positives), i.e. fold
    difference 0.60-1.68. Anchored to measurement noise: swab-to-swab replicate SD of 0.45 log10
    (roughly flat above 100 ITS1 copies per swab, the analysis cutoff; about half of it from
    extraction and qPCR, extract replicate SD 0.29 log10) [source]. The half-width is
    0.5 x that SD (0.225 log10 x ln 10). Reading: the typical subadult and adult differ by less
    than half the noise between two swabs of the same frog. The replicate SD is noise in one
    swab, not in a mean, so it sets the scale; the fraction 0.5 is a judgement.
  - *Prevalence*: +/- 0.18 on the mean contrast (log odds ratio of detection), i.e. odds ratio
    0.84-1.20. Kruschke's default (a standardized difference of 0.1 on the logistic scale,
    0.1 x pi / sqrt(3)): a convention, not a measurement, unlike the load ROPE. On the odds
    scale because (1) susceptibility mechanisms act on the per-animal odds of infection given
    exposure, a relative quantity that carries over across baselines; (2) the odds ratio is less
    tied to lab differences in absolute prevalence than a percentage-point difference; (3) both
    parts are then on a relative scale. The cost: at low prevalence a large odds ratio can be a
    small absolute difference (*Boana faber*: log OR -1.81 [-4.53, 0.27], -5.6 pp
    [-19.8, 1.3]), and +/- 0.18 log OR is +/- 4.5 pp at 50% prevalence but +/- 0.9 pp at 5%.
    The absolute reading, +/- 5 pp in detection at a typical site, year and event (per draw from
    `typical_effect`), is kept as a secondary label (`rope_label_pp`, supplement).
  - *Labels*, from the share of draws below -r, inside, and above r (mutually exclusive):
    **strong support** for a meaningful difference (subadults higher / adults higher) when the
    95% interval lies entirely beyond r on one side (P > 0.975); **weak support** when the 50%
    interval does (0.75 < P <= 0.975); **negligible** when the 95% interval lies inside the ROPE
    (both tail shares < 0.025); **unresolved** otherwise. The strong / weak cutoffs are those of
    the 0-based support labels, moved from 0 to the ROPE edges.
  - *Sensitivity*: labels also at 0.25 x and 1.0 x the replicate SD for load (+/- 0.26 ln,
    fold 0.77-1.30; +/- 1.04 ln, fold 0.35-2.8) and at +/- 0.09 and +/- 0.36 log OR for
    prevalence (half and double).
  - *Scope*: species mean contrasts only. pd and the 0-based support labels are still reported
    (a ROPE-free measure of direction). Correlations and slopes keep the 0-based labels; contrast
    SDs keep `sd_label`. Unit-level contrasts and the predictive model's responses are unchanged.
  - *Tier D*: a negligible tier D contrast is a negligible difference between populations
    sampled for one stage only (Definitions, Tiers).
  - *Display*: each ROPE is one band on its contrast axis (fold difference for load, odds ratio
    for prevalence), the same for every species.

## Stage 1 model

One model per species (and per sensitivity variant), hurdle lognormal, no weather or climate:

```r
# tier A (hu or mu)
~ 1 + stage_c + (1 + stage_c | population) + (1 + stage_c | pop_year) + (1 + stage_c | pop_year_event)
# tier B
~ 1 + stage_c + (1 + stage_c | population) + (1 + stage_c | pop_year) + (1 | pop_year_event)
# tier C
~ 1 + stage_c + (1 + stage_c | population) + (1 | pop_year) + (1 | pop_year_event)
# tier D
~ 1 + stage_c + (1 | population) + (1 | pop_year) + (1 | pop_year_event)
# none (mu only)
~ 1 + (1 | population) + (1 | pop_year) + (1 | pop_year_event)

sigma ~ 1 + (1 | population)   # or sigma ~ 1 (R3)
# (1 | pop_year) and (1 | pop_year_event) are left out where a part cannot separate them (R2)
```

- `stage_c` = -0.5 adult, +0.5 subadult. The intercept is the midpoint of the two stages and the
  `stage_c` coefficient is the full contrast, so each group's `stage_c` SD is directly "how much
  the contrast varies at this level", separate from how much overall *Bd* levels vary (the
  intercept SD). A factor coding would make the contrast SD a derived quantity with no direct
  prior.
- Intercepts vary at every level in every tier: they absorb site, year and event-wide swings
  (outbreaks, seasonal peaks) whether or not both stages were swabbed, which also keeps
  differences in sampling timing between stages from being read as a stage contrast. Contrast
  slopes are only added at levels the data can support (the contrast levels rule).
- All data are used. Contrast SDs are informed mainly by co-sampled units; single-stage units
  inform the intercepts. The >= 5-swab rule chooses model terms, it does not filter data.
- Priors: see the front matter. The contrast SD prior, exponential(2), is tighter than the
  intercept SDs so a consistent contrast is the default and variation must be earned from the
  data (revisit after the prior vs posterior checks).
- Sensitivity: *A. canorus* (tier C prevalence / D load by the rule, but a focal species with
  13 co-sampled events at >= 2 swabs) is also fit with the tier A structure.

## Contrast levels: why this rule

The rule decides which contrast SDs are estimated; everything readers interpret follows from
it. It replaced, in round 3 (2026-11-25), a counts-based tier table plus two exceptions that
answered the same question ("can the data say how much the contrast varies at this level?"):

- Round 2's **R1** (a tier C part with < 3 co-sampled sites gets no contrast SD) is the site
  threshold. In the first fits a site-level contrast SD over one or two sites produced funnels
  (divergences where the SD is near 0).
- The **between-population** condition was a flag; it now removes the contrast SDs. In
  *N. viridescens* (round 2: Rhat 1.03, 34 divergences on the site-level contrast SD) about 276
  of 281 sites have mostly one stage. At such a site only `r_intercept - 0.5 r_contrast` is
  identified, so the site-level contrast SD and its correlation with the intercept sit on
  hundreds of ridges, informed by only 4-5 co-sampled sites.
- **Nesting** (a level's contrast needs the level above) replaced "A: >= 10 events" regardless of
  site-years. It changed one part: *L. chiricahuensis* prevalence (10 events as 14-day bins, 9 as survey
  runs; 4 site-years)
  from A to C. Its round 2 site-year and event contrast SDs were both 0.33 [0.01, 1.59], the
  prior.

Every other species and part kept its round 2 tier. Code: `contrast_tier()` in
`contrast_data_functions.R`.

**Threshold sensitivity** (thresholds fixed a priori, not tuned): the 25% cutoff is robust for
prevalence (*N. viridescens* 2.6%; the next species not in D, *P. crucifer*, 58%). For load,
on the positive-swab share (2026-12-15): *P. crucifer* 21.8% (tier D), then *H. phyllodes* 60.3%
and *L. sphenocephalus* 63.2%. Species exactly at a
threshold: 3 co-sampled sites (*H. phyllodes*, *A. canorus*, *B. faber*, prevalence), 5
site-years (*L. warszewitschii*, *R. pipiens*, *A. fowleri*), 10 events (*C. panamansis*,
*R. catesbeiana*).

**What the data inform**: in round 2, contrast SDs clearly moved away from the prior only in the
data-rich *Rana* (*R. cascadae*, *R. clamitans*, *R. muscosa*, *R. sierrae*; perhaps the
*R. catesbeiana* event level). Tier B and C SDs mostly reflect the prior. They are kept because
they widen the mean contrast's interval for between-site variation, which keeps tiers A-C
comparable; tier D intervals lack this (see Definitions).

## Nuisance structure

Rules for terms that absorb variation but are not interpreted: intercept levels and sigma.
Added after the first cluster fits (2026-11-24), where 13 of 32 jobs failed the convergence
flag. The failures traced to terms the data could not identify, not to the sampler (small
species already ran at adapt_delta 0.99). Details and evidence: `02_contrast_modeling.qmd`
("Fit rounds"). Applied per part, from the swabs that inform it: all swabs for prevalence,
positive swabs for load. Code: `level_structure()` in `contrast_data_functions.R`. (Labels R2
and R3 are kept from round 2, where R1 was the site threshold, now part of the contrast rule.)

- **R2, separable levels**: the site-year (event) intercept is kept only if there are at least
  1.1 site-years per site (events per site-year). Otherwise the two levels are nearly the same
  groups and only their summed variance is identified (e.g. *N. viridescens*: 1.02 and 1.02,
  Rhat 1.12). A contrast slope cannot sit on a dropped level; under the current rule this
  changes no tier.
- **R3, sigma**: sigma varies by population only with at least 3 populations that have at
  least 20 positive swabs; otherwise `sigma ~ 1`. A site's sigma (spread of log load among its
  positives) is learned only from that site's positive swabs, so the count of positives per
  site, not the size of the loads, is what informs it. The threshold was 10 from the first fits
  and was raised to 20 after round 3: the four species with at least 3 sites at 10 but not at
  20 positives (*P. regilla*, *S. albomaculata*, *S. flotator*, *S. sila*) all had a site-level
  SD of log sigma consistent with zero (5% quantile 0.01-0.02), and *S. flotator* had 25
  divergences in that SD's funnel. Every species whose SD was clearly informed (*R. cascadae*,
  *R. catesbeiana*, *R. clamitans*, *R. muscosa*, *R. sierrae*, *N. viridescens*, *R. pipiens*,
  *L. sphenocephalus*; 0.13-0.34) has at least 3 sites with at least 20 positives. The change
  is calibrated on fits (as the first threshold was), applied to every species alike;
  *R. luteiventris* keeps an uninformed SD at exactly 3 such sites and samples cleanly. `sigma ~ 1` is an assumption (same spread of log load at all sites), not
  a finding. Sigma does not enter the load contrast (a difference in mean log load), but where
  sites differ in spread (labs, protocols, outbreak phase), modeling it keeps that noise out of
  the contrast SDs, which is why it is kept where the data support it.

## Stage 1 analyses (`03_contrast_analysis.Rmd`)

- Per species and part: mean contrast (median, 50 / 95% intervals, pd, support via
  `f_draw_agg`), its practical relevance (shares of draws below, inside and above the ROPE, ROPE
  label, and labels at the sensitivity widths; Definitions) with each stage's level at a typical site (prevalence %, median load among
  positives; within-species context), contrast SD per level against its prior, variance shares,
  tier (with the reason for D), the time-segregated flag, and the stage sampling conditions
  (SMDs, share of swabs in co-sampled events).
- Q3: intercept-contrast correlation by level (forest plot; unit scatter as illustration).
- Contrast SD / intercept SD ratio per level (does the gap vary less than overall infection?),
  and intercept vs contrast variance shares over the same levels.
- Per-draw season and year summaries (within-site-year / within-site slopes, late - early,
  seasonal curves) for the contrast (co-sampled units) and, as a supplement, for overall
  infection (intercepts of observed units, every tier). Overall infection is shown relative to
  each species' average sampled event, never as absolute prevalence or load (labs differ):
  prevalence as an odds ratio of a Bd-positive swab (y axis per species, read within species),
  load as a ratio of median load among positives (one y axis for all species; lab offsets
  cancel in a ratio).
- Tier A: event contrasts against day of year (calendar axis from each species' seasonal
  origin), optionally with life-history windows.
- Consistency: *A. canorus* sensitivity vs main fit (kept in the code, not reported: Manuscript
  plan). The checks against m11g (agreed in sign and rough size) and the seasonal models were
  removed 2026-12-11 with the decoupling (both models retired).
- Exports for the downstream models: species, population, site-year and event contrasts (fixed + random parts)
  with posterior mean and sd, a thinned draw set, and the identifiers needed to join climate.

## How to read the results

Examples are from the round 2 fits; numbers will shift with round 3.

**Mean contrast (Q1).** Report the posterior median with its 50% and 95% intervals and the
support label from `f_draw_agg` (pd: the probability the contrast has the sign of its median).
Tier D intervals describe the sampled sites only (Definitions).

The results text describes mean contrasts by their support for a direction (pd; 2026-12-19).
The ROPE label (Definitions, "Practical relevance") is reported alongside, in the supplement:
strong / weak support for a meaningful difference, negligible, or unresolved. A contrast can have pd near 1 and
still be unresolved when its interval reaches into the ROPE (a small but certain difference).
**Unresolved is not negligible**: "negligible" needs the whole 95% interval inside the ROPE,
which only well-informed contrasts reach; wide intervals (many tier C / D species) are
unresolved, i.e. the data cannot rule out a meaningful difference in either direction. No
contrast is negligible at the main widths (2026-12-11). E.g. "*R. catesbeiana* subadults carry
higher loads (fold difference 2.0 [1.3, 2.9]; 0 outside the 95% interval), but the support for a meaningful
difference is weak: 22% of the posterior falls inside the ROPE of 0.60-1.68". Read the label
next to the sensitivity widths when a contrast sits near an edge.

**Contrast SDs (Q2)**, read against the prior (exponential(2): median ~0.35, 95% range
0-1.5). Each SD is variation *of the subadult - adult difference* between units at that level,
beyond the level above (event SD = between events within a site-year). It is not variation in
prevalence or load themselves; that is the intercept SD. Three patterns:

1. **Looks like the prior** (median near 0.35, interval filling the prior range): the data cannot
   answer at this level. Report "not informed", not "consistent". E.g. *R. boylii* prevalence
   site-year, 0.43 [0.01, 1.62]. Expected where few units are co-sampled.
2. **Upper bound well inside the prior range**: the data rule out large variation, i.e. evidence
   the contrast is *consistent* at that level. E.g. *R. cascadae* prevalence site,
   0.18 [0.01, 0.61].
3. **Lower bound clearly above 0**: the contrast *varies* at that level. E.g. *R. sierrae* load
   event, 1.93 [1.64, 2.21].

The lower bound of a weakly informed SD always sits near 0 (an SD cannot be negative), so "does
the interval include 0" is not a test. Look at where the upper bound sits and whether the lower
bound is clearly above 0. The SD label in `03` plots and tables is a reading aid, not a test:
**data-dominated** = the power-scaling check in `02` ("Prior sensitivity") says the posterior
does not follow its prior; **narrowed, prior-sensitive** = the data at least halved the prior
variance (contraction >= 0.5) but the prior still shapes the estimate; **mostly prior** =
neither.
By that check (current fits, 2026-12-17; `03` "Prior sensitivity"), contrast SDs are mostly
prior-shaped in every tier: tier C strongly (sensitivity 0.22-0.42, median 0.35), tier B
(0.11-0.38, median 0.25), tier A less (0.016-0.19, median 0.11). Of 66 main-fit SDs, 4 are
data-dominated (< 0.05: *R. sierrae* load event and site, prevalence event; *R. muscosa* load
site-year), 35 narrowed but prior-sensitive, 27 mostly prior. Read tier A SDs as "better
informed", not as fixed by the data; their upper bounds still carry the reading above. Seven SDs
have negative contraction (posterior wider than the prior; mostly tier B / C, e.g.
*A. americanus* load site -0.44): the data move mass toward larger values without pinning the SD
down, still "mostly prior".

**Size.** An SD is on the scale of the contrast: about 95% of units fall within +/- 2 SD of the
mean contrast. Prevalence (logit): SD 0.5 = within +/- 1 logit (odds ratio x/÷ 2.7). Load (log):
SD 1.9 = within +/- 3.8 log units. Sign consistency combines the SD with the mean: SD 0.5 around a
mean of 2 rarely flips sign, around 0.2 it often does.

**Wording**, e.g. "*R. sierrae* shows clear event-level variation in the load contrast: the
subadult - adult difference in log load among positives varies between survey events within the
same site-year (event SD 1.93, 95% interval 1.64-2.21)." Avoid "significant"; use the posterior
interval and support labels.

**As-sampled contrasts.** A mean contrast is the subadult - adult difference as the two stages
were sampled. It blends two things:

- a *same-condition* contrast, from co-sampled events, where the event intercepts remove weather
  and anything else shared by both stages. Relevant to resistance and tolerance mechanisms.
- a *realized* contrast, from single-stage units: each stage in the conditions it is found in
  (season, weather, habitat use). Relevant to exposure and population dynamics. Being found at a
  different time is part of being a subadult (metamorph emergence), so this is not simply a bias.

The mix depends on how much of a species' information comes from co-sampled events and how
differently the stages are sampled (stage sampling conditions, Definitions). Balanced, data-rich
species (*R. sierrae*, *R. muscosa*, *R. cascadae*, *R. clamitans*, *R. catesbeiana*) are close
to same-condition contrasts; imbalanced, sparse species (*P. crucifer*, *R. sylvatica*,
*L. blairi*, *A. americanus*, *R. pipiens*, ...) lean toward realized ones. Neither is wrong, but
they are not quite the same quantity: say which when comparing species, and carry the
descriptor into any cross-species model. A contrast is also specific to the conditions a species
was sampled in: the environment screen suggests the load gap widens in warmer years, at least in
*R. sierrae* (Downstream models). Event-level contrast SDs, event-level correlations (Q3) and
group contrasts of co-sampled units are within-event comparisons and not affected.

**Model changes vs lack of information.** A term is removed only for computational failure
(divergences, poor mixing, terms the data cannot identify: the contrast levels rule, R2, R3). A
prior-dominated SD is reported as not informed, not removed: removing it would assume zero
variation and narrow the mean contrast's interval without new information.

## Relation to the unified model (m11g)

Decided 2026-11-25: m11g is retired; the contrast models are the primary analysis. In m11g the
weather and climate terms were there to control for distractions from the stage contrast, not
as part of the question, and they are shared by both stages and confounded with season (Why
this analysis). The contrast models drop them and let the contrast vary by site, year and
event instead; environment returns only as a moderator of the contrast (Downstream models).

What replaces what:

| m11g output | Replacement |
|---|---|
| species stage contrasts (`unified_03_c`) | per-species mean contrasts (`03`, `contrast_03_a`) |
| between-population spread, variance components (`unified_03_j/k`) | contrast sds by level, variance shares (`03`) |
| species meta-model with phylogeny and traits (`05`, `unified_05_*`) | predictive model (Downstream models), on `03` outputs |
| environment -> infection (`unified_03_d/e/h/i`) | dropped. The downstream models ask environment -> contrast instead |
| cutoff sensitivity (m11g at co100 / co300 / co1000) | naive bootstrap cutoff check only (`th_sensitivity_analysis.Rmd`, ported from `size_bd_unified/`, naive part; independent of m11g) |
| environment priors for the GAM (`size_bd_gam/02`, m11g new-taxon draws) | not needed: the GAM takes stage 1's nuisance structure (event intercepts) and drops climate terms (Downstream models) |

What is lost, accepted:

- pooling of sparse species toward the across-species distribution (m11g taxon effects).
  The predictive model restores pooling as a second step (species random effect + phylogeny),
  with stage 1 uncertainty carried through.
- six species in m11g without a within-site comparison or with < 20 swabs of a stage
  (*C. crassidigitus*, *C. fitzingeri*, *R. marina*: no co-sampled population; *E. prosoblepon*,
  *H. cinerea*, *L. palustris*: < 20 swabs of a stage). Stated as a limitation: their m11g
  contrast rested on comparing different populations.
- environment effects on overall infection levels; not a target question.

Kept from `size_bd_unified/`: `01_model_data.Rmd` (model data), `env_functions.R`,
`contrast_functions.R` (`f_draw_agg`), `svl_stage_cutoffs.R`, the phylogenetic tree, data
summaries (species / lab stats, sex composition) and the naive cutoff bootstrap. Manuscript
figures and tables re-pointed to the contrast exports 2026-11-27 (decision log). The m11g
consistency check stays in the `03` code, not reported (decided 2026-11-27).

## Downstream models

Decided 2026-11-26. Stage 1 feeds two downstream analyses; the GAM runs separately:

```
stage 1 contrast models (per species)
   |-> predictive model           species mean contrasts ~ phylogeny + traits (no climate)
   |-> environment and contrast   within species: does the contrast move with conditions?
                                  environment screen (04) -> per-species moderation fits if warranted
GAM (06, 07)                      finer age resolution; stage 1 nuisance structure, no climate terms
```

**Predictive model** (replaces `size_bd_unified/05_species_regression.qmd`; decided 2026-11-26).

- *Response*: species mean contrasts, prevalence and load in one multivariate model
  (`mvbf`, `subset()` for load: *B. faber* has no load contrast), so the phylogenetic
  correlation between the two parts is estimated. 31 species for prevalence, 30 for load.
- *Uncertainty*: each species' posterior mean and sd of its mean contrast in
  `se(sd, sigma = TRUE)`. Assumes roughly normal posteriors: checked with half-eye plots of the
  draws (`03`, and `04` for the same-condition contrasts); refits over posterior draws only if
  some are clearly skewed.
- *Tier D*: a tier D interval covers the sampled sites only, so its se is inflated with the
  missing between-site part of a species-wide mean: se_inflated^2 = se^2 + tau^2 / n_co_pops,
  tau = median site-level contrast SD over the species whose site SD is narrowed (contraction
  >= 0.5) in that part, n_co_pops = the species' co-sampled populations (that part's
  definition). Fixed before fitting. Sensitivity to tau in `03` (decision log 2026-11-30).
- *Predictors* (standardized): log habitat breadth, aquatic index, extended larval period
  (binary: age at metamorphosis > 12 months, i.e. overwintering larvae; 8 species: *A. mavortium*,
  *A. canorus*, *R. cascadae*, *R. catesbeiana*, *R. clamitans*, *R. luteiventris*, *R. muscosa*,
  *R. sierrae*; from `data/species_notes_2026-11-26.csv`, coding fixed for *R. catesbeiana*,
  *R. clamitans* and *H. phyllodes* on 2026-11-26), plus a phylogenetic random effect
  (`(1 | p | gr(taxon_capture, cov = A))`, correlation matrix from
  `intermediates/00d_phylo_tree.nwk`). The extended group overlaps partly with
  *Rana* (the phylogenetic effect competes) and with the Sierra Nevada epizootics; the two
  eastern bullfrogs weaken the overlap with region.
- *Left out*:
  - species-typical climate: across species it is almost a region label (the Panama species all
    at ~23 degrees C and ~3500 mm, the Sierra Nevada species at 0-1 degrees C, the Brazilian
    species at ~19 degrees C), entangled with lab and lineage, and within species long-term site
    climate explains little of the contrast (environment screen, below). Available in
    `intermediates/00c_species_bioclim.csv`.
  - body size: correlated with habitat breadth (log adult SVL vs log habitat breadth, r = 0.71).
  - stage gap (subadult / adult SVL): partly reflects sampling (metamorphs vs older juveniles)
    and the SVL cutoff, and is mechanically tied to the load response: load density = copies /
    SVL, so the density contrast = the per-swab contrast - log(gap), and a gap slope would be
    fixed at -1 in part by definition. Size questions belong in the GAM. (*R. luteiventris* has
    no SVL: a constant placeholder of 25 mm, since its swabs used standardized stroke lengths;
    life stage was assigned from morphology. Fine for stage 1; it would have been dropped had
    SVL-based predictors been used.)
  - development mode: 1 direct developer after the coding fixes (*I. henselii*).
  - age at maturity: mostly inferred from congeners at low confidence.
  - candidates for later models: disease history (Bd-associated decline status, e.g.
    Scheele et al. 2019; or epizootic vs enzootic phase), larval habitat (stream vs pond),
    breeding phenology.
- *Variants*: an ordinal version of age at metamorphosis (`mo()`, D < R < M < E) as a
  sensitivity fit; read from its last step, M to E, the closest match to the main slope (D and R
  hold 1 and 2 species).

**Trait screen and alternative models** (specified 2026-12-15, before fitting; run 2026-12-15,
results under "Results" below). The
main model's predictors were chosen a priori and the left-out traits excluded by reasoning
(above). These fits show the data behind those choices. They do not select the reported model:
the main model stays the main result whatever they show.

- *Why not select by LOO*: the aim is to show which species traits go with the contrast, not to
  predict new species. With 31 species, elpd differences between trait models are expected to
  sit within about 1-2 se (phylogeny vs none: -2.6, se 2.7, prevalence; -1.5, se 1.8, load), so
  a LOO rule would pick from noise. Correlated traits (log adult SVL vs log habitat breadth,
  r = 0.71) predict about equally well, so the pick between them would be arbitrary. A selected
  model's slopes are biased away from 0 and their intervals ignore the selection.
  Projection predictive selection (`projpred`) and stacking also target prediction, and do not
  support this `mvbf` model with `se()` and a phylogenetic covariance.
- *Shared settings*: as the main fit: stage 1 mean contrasts of all species (31 prevalence, 30
  load), tier D se inflation, phylogenetic effect, sigma, priors (slopes normal(0, 1)), sampler
  settings. Continuous traits standardized over the 31 species, so every slope is per sd and
  comparable across traits; extended larval period coded +/- 0.5 (slope = extended - other).
- *A. Single-trait screen* (exploratory). One model per trait: the trait + phylogeny.
  | fit | trait | note |
  |---|---|---|
  | S1 | extended larval period | 6 of 8 extended species are *Rana* |
  | S2 | log habitat breadth | r = 0.71 with log adult SVL |
  | S3 | aquatic index | |
  | S4 | log adult SVL (median of sampled adults) | *R. luteiventris* has no SVL (see below) |
  | S5 | mean annual temperature (bio1) | across species close to a region label |
  | S6 | temperature seasonality (bio4) | as S5 |
  | S7 | log annual precipitation (bio12) | as S5; log, as it spans ~700-3500 mm |
  | S8 | precipitation seasonality (bio15) | as S5 |

  Each slope is a marginal association: it includes the effects of every trait correlated with
  it. Reported next to the trait correlation matrix (`08` A1), so a reader sees which
  associations cannot be told apart. Plus H2 per fit, against the phylogeny-only fit: how much
  of the clade structure each trait takes up. (H2 reading dropped 2026-12-21: not informed without
  traits, 1b, so its changes are not informed either.)
- *B. Alternatives to the main model* (one question each):
  | fit | formula | question |
  |---|---|---|
  | B1 | main with log adult SVL in place of log habitat breadth | is the habitat-breadth slope a body-size slope? |
  | B2 | main + log adult SVL | can the two be separated? (wide slopes in both = no, itself the result) |
  | B3 | main + bio1 | does the extended-larval slope hold with a crude climate / region term? (bio1 chosen as the axis that separates the Sierra Nevada, Panama and Brazil groups) |
- *Reporting*: slopes as median, 50 / 95% intervals and pd; screen slopes as one forest plot.
  LOO per part (one response at a time, as brms requires with `subset()`): elpd differences with
  se, screen fits against the phylogeny-only fit, B fits against main. Descriptive only: no fit
  is chosen by it, and |difference| < 2 se is read as "not distinguished". Pareto k reported;
  k > 0.7 noted, not refit with moment matching unless it changes a reading.
- *Reading rules* (fixed now): a trait with support alone (S) but not in the main model (or in
  B2) is "associated, not separable from" the correlated trait (named, with r); a main-model
  slope that holds in B1-B3 is "robust to" that alternative; one that shrinks toward 0 is
  "shared with" it. Climate slopes are read as region / lab / lineage contrasts, not climate
  effects.
- *Not done*: stepwise or all-subsets search, model averaging, a full model with every trait
  (8 correlated slopes on 31 species, uninformative), interactions.
- *R. luteiventris* (no SVL in its data): left out of the body-size fits only (S4, B1, B2: 30
  species for prevalence, 29 for load; decided 2026-12-15). LOO needs the same species in both
  fits, so these are compared with the phylogeny-only and main models refit on the same 30
  species (reference fits, not reported otherwise). Dropping it removes one of the 8 extended
  species from B1 / B2, which is noted when reading their extended-larval slopes.

The mix of same-condition and realized contrasts across species (How to read the results) is
handled in two parts (decided 2026-11-26; a third, the check fit below, removed 2026-12-15):

- *main*: the stage 1 mean contrasts of all species (31 for prevalence, 30 for load), with the
  stage sampling conditions (SMDs, share of swabs in co-sampled events) reported next to every
  species-level result.
- *sensitivity, same-condition response*: the same model on species mean contrasts from
  co-sampled events only (22 species for prevalence, 15 for load). Every species then
  contributes the same kind of contrast. Agreement with the main fit = trait conclusions do not
  rest on the mix; disagreement is itself a result about timing. Prevalence comes from a
  binomial model on the co-sampled events' counts, load from the empirical event contrasts
  (environment screen, fixed-species null model). The empirical prevalence logits were replaced
  on 2026-11-27 (Same-condition prevalence estimators, below); the labelled comparison fit on
  them was removed from `05` on 2026-12-15 (the estimator's effect is documented in `04`).
- *check, descriptor as covariate* (removed 2026-12-15; results below kept as history): one fit adding the share of swabs in co-sampled events
  (prevalence definition for the prevalence part, load definition for the load part; chosen over
  |SMD| of temperature, which would miss timing differences in aseasonal Panama); its slope
  near 0 = the mix does not shift contrasts systematically. Read cautiously: it uses a predictor
  slot, may track data sparsity or lineage, and may absorb real biology (timing is part of being
  a subadult).

Results (`05`, run 2026-12-21, unrestricted fits; medians, 95% intervals; until then from the
restricted fits, which `05_predictive_restriction_check.csv` keeps next to these):

| term | main (3) | same-condition (binomial prevalence) | main on same-condition species |
|---|---|---|---|
| prevalence, extended larval period | +1.46 [0.73, 2.11], pd 1.00 | +0.55 [-0.31, 1.40], pd 0.91 | +1.40 [0.55, 2.17] |
| load, extended larval period | +1.35 [0.38, 2.23], pd 1.00 | +0.75 [-0.74, 2.12], pd 0.85 | +0.80 [-0.56, 2.05] |
| prevalence, log habitat breadth | -0.48 [-0.85, -0.10], pd 0.99 | -0.21 [-0.65, 0.29], pd 0.81 | -0.46 [-0.94, 0.03] |
| load, log habitat breadth | -0.62 [-1.11, -0.10], pd 0.99 | -0.44 [-1.18, 0.35], pd 0.86 | -0.53 [-1.22, 0.19] |
| aquatic index | ~0 | ~0 (load +0.36, pd 0.78) | ~0 |

Same-condition column: rerun 2026-12-24 with load events at >= 1 positive per stage (decision log).

- *restricted vs unrestricted*: 23 of 124 distinct slopes (the csv has 130 rows: `main_svl_species` and
  `drop_rana_luteiventris` are the same fit) move by >= 0.2 posterior sds (largest 0.61, S4
  load), nearly all of them habitat breadth or body size moving toward 0, and extended larval period
  alone (S1) moving away from it. The support label changes for 6: stronger for S1 load (weak ->
  strong); weaker for SVL in B1 prevalence and habitat breadth in the matched fit, prevalence (strong
  -> weak), and for S4 prevalence, S5 prevalence and the aquatic index without time-segregated species,
  load (weak -> none). No main-model label changes.
- *robust*: to any single species (leave-one-out; *A. canorus* moves it most, to +1.05 [0.30, 1.73]
  prevalence and +0.99 [-0.06, 1.94] load, interval just touching 0 for load; *A. mavortium* is
  not the driver, +1.25 load without it), to an ordinal coding of age at metamorphosis (last
  step, M -> E: +1.59 [0.83, 2.27] prevalence, +1.59 [0.51, 2.51] load; the +0.89 / +1.17 given here
  until 2026-12-24 are averages per step, not the total effect), to dropping the 11 time-segregated species, where
  it gets larger (prevalence +1.67 [0.87, 2.37], load +1.62 [0.47, 2.60]; habitat breadth
  unchanged), and to body size and a temperature / region term (alternatives, below). On
  2026-11-27 also to the check fit (co-sampling share slope ~0; fit removed 2026-12-15).
  Pareto k > 0.7 (restricted main fit): *A. canorus*, *L. warszewitschii*, *R. cascadae* and
  *N. viridescens* (both parts); *R. clamitans* (prevalence).
- *weaker on same-condition contrasts*: the extended-larval effect keeps its direction at
  ~40-55% of its main size. For load the gap is the species set (the main model on the
  same-condition species already drops to +0.80); for prevalence it is the response (the main
  model on those species keeps +1.40), concentrated in species whose same-condition estimate is
  realized-dominated in stage 1 (*R. muscosa*, *R. pipiens*) or mostly prior (1-2 co-sampled
  events: *P. crucifer*, *L. sphenocephalus*, *H. versicolor*). The time-segregated species are not
  what carries the main effect (their contrasts are mixed in sign and noisy; dropping them
  sharpens it). For load, the species without co-sampled load events do carry part of it.
- *phylogenetic structure (Q4)*: not informed (revised 2026-12-21; until then read as informed
  without traits). H2 depends on what else may explain the prevalence - load correlation:

  | model | H2 prevalence | H2 load | total correlation |
  |---|---|---|---|
  | 1: phylogeny only | 0.99 [0.70, 1.00] | 0.96 [0.60, 1.00] | 0.82 [0.35, 0.96] |
  | 1b: 1 + correlated species effects | 0.35 [0.00, 1.00] | 0.24 [0.00, 1.00] | 0.75 [0.33, 0.95] |
  | 2: phylogeny + traits (restricted) | 0.88 [0.02, 1.00] | 0.78 [0.01, 1.00] | 0.38 [-0.12, 0.88] |
  | 3: 2 + correlated species effects (main) | 0.49 [0.00, 1.00] | 0.38 [0.00, 0.99] | 0.51 [-0.03, 0.88] |

  In 1 and 2 phylogeny is the only route for covariance between the two contrasts, so fitting a
  strong correlation pushes variance into the phylogenetic effect. Where non-phylogenetic species
  effects can also be correlated (1b, 3), H2 keeps the U shape of its prior (median 0.5, half its
  mass below 0.1 or above 0.9, as both sds are exponential(1)): in 1b 29% of the prevalence draws lie
  below 0.1 and 20% above 0.9, so its median is not "moderate signal". Absence of information, not
  evidence against phylogenetic structure. Loo shows no clear gain from the phylogeny once traits are
  in (elpd difference -2.2, se 2.8, prevalence; -1.9, se 2.0, load). The trait slopes do not depend on
  the choice (model 2 vs 3). The extended effect stays positive with the phylogenetic
  effect included, so there is trait signal beyond relatedness, resting on the species that
  break the overlap: non-*Rana* extended species (*A. canorus*, the most influential;
  *A. mavortium*) and non-extended *Rana* (*R. boylii*, *R. pipiens*, *R. sylvatica*).
- *prevalence - load correlation*: informed. The total cross-species correlation (phylogenetic +
  non-phylogenetic species effects) is 0.75 [0.33, 0.95] without traits (1b) and 0.51 [-0.03, 0.88],
  pd 0.97, with them (3): species with larger prevalence gaps tend to have larger load gaps, and
  traits may explain part of it (the intervals overlap widely). The split into phylogenetic and
  non-phylogenetic parts is not informed. Within-species estimation errors of the two parts are
  uncorrelated (|r| <= 0.013 for every species), so this is not an estimation artefact.
- *asynchrony, narrowed*: some asynchronous, sparsely co-sampled species have strongly negative
  realized prevalence contrasts (*P. crucifer* -2.18, *L. sphenocephalus* -1.40; and, not time-segregated,
  *R. pipiens* -2.05, *P. regilla* -1.76). A plausible mechanism: their subadults are swabbed in
  warmer conditions (*P. crucifer* SMD 2.8, *R. pipiens* 1.5), so if Bd is lower then, realized ~
  same-condition + (change in overall infection with conditions) x (difference in stage
  sampling conditions) comes out negative. But as a group the time-segregated species are mixed
  in sign and do not carry the extended-larval effect, and there was no linear trend in the
  co-sampling share (check fit, 2026-11-27; since removed). Discussed per species, as a hypothesis about realized
  contrasts, not as a general pattern. (The time-segregated flag cannot mark species with no
  co-sampled site-years, e.g. *P. regilla*, *A. varius*, *R. haematiticus*, *S. sila*; the main
  model on the same-condition species covers those.)
- *trait screen* (S1-S8, each trait + phylogeny; marginal slopes, read with the trait
  correlations):

  | fit | trait | prevalence | load | strongest correlations (r) |
  |---|---|---|---|---|
  | S1 | extended larval period | +1.10 [0.41, 1.76], pd 1.00 | +1.00 [0.08, 1.89], pd 0.98 | bio1 -0.59, SVL 0.45 |
  | S2 | log habitat breadth | -0.28 [-0.71, 0.13], pd 0.91 | -0.47 [-0.98, 0.06], pd 0.96 | bio4 0.74, SVL 0.73, bio12 -0.69 |
  | S3 | aquatic index | +0.06, pd 0.61 | -0.01, pd 0.51 | |
  | S4 | log adult SVL | -0.11, pd 0.69 | -0.20, pd 0.75 | habitat breadth 0.73 |
  | S5 | bio1 | -0.09, pd 0.69 | -0.10, pd 0.66 | bio4 -0.82 |
  | S6 | bio4 | -0.25, pd 0.90 | -0.39, pd 0.93 | habitat breadth 0.74 |
  | S7 | log bio12 | +0.10, pd 0.68 | +0.22, pd 0.79 | |
  | S8 | bio15 | +0.49 [0.17, 0.79], pd 1.00 | +0.56 [0.14, 0.98], pd 1.00 | <= 0.29 with all |

  - *suppression*: extended larval period and habitat breadth are each weaker alone than
    together (S1 +1.10 vs main +1.46; S2 -0.28 vs -0.48, prevalence). They correlate positively
    (r = 0.32) but their slopes have opposite signs, so alone each absorbs part of the other's
    opposite effect. The main model's slopes are larger for that reason, not through selection.
  - *temperature seasonality*: weakly negative, r = 0.74 with habitat breadth: "associated, not
    separable from habitat breadth" (reading rule). *body size* alone: weak for load (pd 0.75), none
    for prevalence.
  - *bio15 as a region signal* (decided 2026-12-15): the strongest single-trait association, but
    across these species bio15 sorts by region (western US 36-87%, Panama / Brazil 43-55%,
    eastern US 15-19%), so per the reading rule it is a region / lab / lineage contrast, not a
    precipitation effect: species of the western US region have larger contrasts. It overlaps
    only partly with the extended larval period (r = 0.21): the western group holds extended
    *Rana* and *A. canorus* but also non-extended *R. boylii*, *P. regilla*, *L. blairi* and
    *L. chiricahuensis*. Reported as found by the screen; a post-hoc fit follows (P1, below).
  - *total prevalence - load correlation* left with each trait in: 0.66 (S8) and 0.69 (S1), others
    0.72-0.76, against 0.75 without traits. H2 is not informed in any screen fit.
- *alternatives*:
  - B1 (SVL in place of habitat breadth): SVL -0.32 [-0.69, 0.05] (pd 0.95) prevalence, -0.38
    (pd 0.90) load; extended larval unchanged (+1.50, +1.38). SVL only weakly stands in for habitat
    breadth.
  - B2 (main + SVL): load habitat breadth -0.74 [-1.41, 0.00] (pd 0.975, interval just reaching 0), SVL
    +0.08 (pd 0.59): the habitat-breadth slope is robust to body size for load. Prevalence habitat
    breadth -0.36 [-0.86, 0.14] (pd 0.92), SVL -0.11 (pd 0.67), against -0.43 in main on the same 30
    species: partly shared with body size.
  - B3 (main + bio1): bio1 ~0; extended larval +1.52 prevalence, +1.25 [0.18, 2.26] load: robust
    to a temperature / region term.
  - without *R. luteiventris* (the 30 species with SVL) the main model is unchanged (+1.45,
    +1.35).
- *loo* (descriptive, restricted fits): no screen or alternative fit predicts held-out species better
  than its reference by >= 2 se (best: S1 and S8 prevalence, +1.3, se 2.3). Several are worse than
  phylogeny only by about 2 se or more, by small amounts with small se: S3 load (-1.3, se 0.4), S7
  (-1.3, se 0.5 prevalence; -1.2, se 0.5 load), S1 load (-2.0, se 1.0). Every fit has 3-9 species with
  pareto k > 0.7, so the loo values are approximate.
- *post hoc P1* (main + bio15, added after the screen; exploratory): bio15 +0.36 [0.09, 0.64]
  prevalence, +0.45 [0.08, 0.84] load (pd >= 0.99 both), about 75-80% of its screen size. Extended
  larval period +1.20 [0.49, 1.86] / +1.12 [0.18, 2.00] (pd 0.99): about a sixth smaller than in
  main, "partly shared with" the region. Habitat breadth -0.42 / -0.62 (prevalence slightly
  smaller, load unchanged). loo vs main (restricted fits) +3.5 (se 2.0) prevalence, +1.8 (se 1.9)
  load: below 2 se.
  Reading: species of the western US region have larger contrasts than their larval period and
  habitat breadth predict. Chosen after the screen, so its pd overstates the evidence; the
  region also stands for lab / protocol, epizootic history and lineage, which these data cannot
  separate, and bio15 also orders Panama / Brazil above the eastern US. A hypothesis for further
  work, not a main result.
- *synchrony is not a main covariate* (decided 2026-11-27): the check fit tested it (no
  shift; fit removed 2026-12-15); it is partly caused by life history (overwintering larvae make stages co-occur), so
  adjusting for it would remove part of the trait effect; it reflects survey design as much as
  biology; and the pattern is concentrated in a few species, not linear. Instead: the main fit
  without the 11 time-segregated species (flag set a priori) as a targeted sensitivity fit.
- provisional wording (phylogeny revised 2026-12-21): whether the subadult - adult contrast is
  phylogenetically structured could not be determined;
  species with extended (overwintering) larval periods show larger contrasts in both prevalence
  and load. The trait effect holds whichever single species is dropped and without the
  time-segregated species; it overlaps with phylogeny (most extended species are *Rana*), so its
  signal beyond relatedness rests on a few species; and on within-event (same-condition)
  comparisons it keeps its direction at about 40-55% of its size with weaker support (prevalence
  +0.55, pd 0.90). Species with larger prevalence gaps tend to have larger load gaps (total
  correlation 0.75 [0.33, 0.95] without traits, 0.51, pd 0.97, with them). Wider-ranging species show smaller contrasts in the stage 1-based
  fits, weakly or not at all on same-condition contrasts for prevalence; for load it holds when body
  size is in the model too. Species of the
  western US region have larger contrasts (single-trait screen, bio15 as a region marker),
  partly overlapping with the extended larval period; in a post-hoc fit it holds beyond the main
  traits (P1; a hypothesis, not a main result). Aquatic index: no association.

Not pursued: a balanced-species subset (about 12 species, mostly *Rana*: too few, and
phylogenetically clustered); a potential-bias adjustment (brings back a weather model with m11g's
assumptions); a "timing component" (realized - same-condition) as a stated question: the species
with both estimates are not a representative set, so it is discussed species by species rather
than tested as a general result.

How m11g handled the same issue (for comparison): its stage-shared weather slopes made every
contrast a weather-adjusted one by assumption; timing not captured by weather stayed in the
contrast unreported (no event level, stage-specific site-year intercepts); and where stage and
temperature were nearly collinear within a species (e.g. *P. crucifer*), partial pooling settled
the trade-off by pulling that species' weather slope toward the across-species mean, dominated
by *R. sierrae*. The unified `05` model then treated all contrasts as the same quantity.

**Environment and the contrast** (Q6). No separate pooled climate model: the event intercepts
already absorb weather shared by both stages (weather is near-constant within an event), the GAM
no longer needs climate priors, and environment effects on overall infection are not a target
question. What remains is whether the *contrast* changes with conditions, asked within species:

- *Environment screen* (`04_contrast_environment_screen.qmd`, run 2026-11-26): empirical
  contrasts of co-sampled events (442 events in 22 species for prevalence; 229 in 15 for load,
  >= 2 positives per stage) with their sampling se, meta-regressed on within-season and
  between-year deviations of 30-day temperature and log2 10-day precipitation (species-varying
  within-season slopes, site random effect). Uses no stage 1 output. Results:
  - load: larger subadult - adult gap in warmer site-years, +0.28 log units per degree C
    [0.08, 0.48], pd 0.998; within-season warmth the same direction, weaker (+0.14 [-0.06,
    0.35], pd 0.93). Environment lowers the event-level SD from 1.74 to 1.63 (~12% of the
    variance). The year slopes are shared across species, so in effect event-weighted:
    *R. sierrae* holds 134 of 229 load events.
  - prevalence: smaller gap in wetter site-years, -0.12 per doubling of precipitation
    [-0.24, 0.00], pd 0.97; other terms near 0. The event-level SD is barely identified (the
    sampling se dominates), so variance explained cannot be read.
  - all seasonal-environmental (raw lags; site-year means also shift with when in the season a
    year was sampled), not weather effects.
  - superseded for weather (2026-12-16): with anomalies and day of year on the same events, the
    load between-year temperature slope is not reproduced (+0.27 -> +0.03; "Anomaly comparison"
    below). The prevalence between-year precipitation slope persists (-0.11 -> -0.12, pd 0.97).
- *Per-species moderation fits* (option B; on hold since 2026-11-26), if pursued: stage 1 refits adding `stage_c x`
  within-site-year weather deviations (main effects absorbed by the event intercepts), only for
  parts whose contrast varies at that level (tier A for weather; tiers A-C for site climate), so
  the moderator does not take credit for all unit-to-unit variation. "How much" = the reduction
  in the event (site) contrast SD. Kept as new job variants; the main fits stay the source for
  Q1-Q3. Given the screen, the justified scope would be weather only, for the tier A parts:
  site-climate moderators are low priority.
- *Site climate* (Q6, site level): long-term normals (CHELSA bioclim 1981-2010 at site coordinates,
  `00c_site_climate.Rmd`), not the site mean of swab-date weather ("climate at
  sampling time"). Added to the screen as a third model (`site`: weather terms + annual mean
  temperature, temperature seasonality, log2 annual precipitation, precipitation seasonality,
  each population's climate centered within species, shared slopes). The between-site slopes rest
  on species with co-sampled events at several sites spanning a climate range: *R. sierrae* (42
  populations, 6.1 degrees C range), *R. muscosa* (16), *R. clamitans* (11, 13 degrees C),
  *R. cascadae*, *N. viridescens*, *R. catesbeiana* (5-7). Mean temperature and temperature
  seasonality are correlated (r = -0.73 among co-sampled events), so their separate slopes are
  less certain than their joint effect. Results (run 2026-11-26):
  - the weather slopes do not move when site climate is added (load temp_year +0.30 [0.10, 0.50],
    pd 0.998; prevalence precip_year -0.11 [-0.23, 0.02], pd 0.96): the between-year
    associations are not explained by which climates the sites sit in.
  - site climate shows weak evidence at most. Load: smaller gap at sites with more seasonal
    rainfall, -0.46 per 10 points of precipitation seasonality [-1.08, 0.15], pd 0.93 (1 of 8
    site-climate slopes; mostly the Sierra Nevada *Rana*); mean temperature, temperature
    seasonality and annual precipitation near 0 (pd 0.63-0.77). Prevalence: all four near 0
    (pd 0.54-0.86).
  - load site SD 0.77 -> 0.66 (taken at face value ~27% of the between-site variance in the load
    contrast, but the intervals overlap widely: 0.27-1.23 vs 0.11-1.15); prevalence site SD
    unchanged (0.24 vs 0.23).
  - reading for Q6 at the site level: within species, little sign that long-term site climate shapes the contrast;
    precipitation seasonality for load is a weak, mostly Sierra Nevada candidate.

  A weather interpretation (Q6) needs a climatology / anomaly split (multi-year site x
  day-of-year normals).

**Weather anomalies** (Q6, `10_contrast_weather_anomaly.Rmd`; planned 2026-12-16; first run the
same day, revised after its pre-checks, rerun 2026-12-16; results below).
Season is taken as inseparable from behaviour and phenology (basking, hibernation, food, cohort
timing), so it is removed by construction: within a population, at the same time of year, do
years (and events) with warmer or wetter pre-sampling conditions have a different contrast? No
refit: per-draw least squares on the cached `03` unit contrasts. Fixed before the run:

- *anomaly*: the model data's two windows only (30-day mean daily max temperature; 10-day
  precipitation, log2(mm + 1)) minus a per-cell normal: 6 annual harmonics over every cached day
  (each site's cache is continuous from a year before its first sample to its last). Cells need
  >= 3 cached years. Unit anomaly = mean over its swabs.
- *assumption*: CHIRTS (through 2016) and CHIRTS-ERA5 (from 2017) are one temperature series
  (CHIRTS-ERA5 was built to extend CHIRTS). The per-cell step at the switch is kept as a
  diagnostic only: median +0.52 deg C across cells, which also contains any real 2004-16 vs
  2017-25 difference. The calendar-year set absorbs a trend within a population, not a step.
- *targets*: primary *R. muscosa* load population-year (contrast sd data-dominated, 1.66),
  *R. sierrae* both components at event (data-dominated; Q3) and population-year; secondary
  *R. cascadae*, *R. clamitans* at the levels their tiers model. Co-sampled units in groups
  (population, or population-year for events) with >= 2 of them; >= 5 population-years / 10
  events per target (the tier rule's counts).
- *regression*: unit contrasts and anomalies centered within groups (the cached contrasts include
  their parent levels), both anomalies jointly, per draw: slope, R2 (share of within-group
  variation tracked). Covariate sets: `main` (anomalies), `plus_doy` (+ day of year, centered
  within group), `plus_year` (+ day of year + calendar year; population-years). Reported with the regression's own sampling noise added (t, residual df),
  the honest spread with few units. Same fits on the intercepts (overall Bd: conditions moving Bd
  vs moving the gap). Sensitivity: calendar year added (population-years; trends such as warming
  or recovery). Shrinkage biases slopes toward 0.
- *placebo*: anomalies shuffled within groups (1000 times), slope of the posterior-mean contrasts
  (equal to the posterior-mean slope, since slopes are linear in the contrasts).
- *reading rule*: "tracks pre-sampling conditions" only if the 95% interval (with sampling noise)
  excludes 0 and the posterior-mean slope is beyond the placebo's 95th percentile of |slope|, in
  both `main` and `plus_doy`;
  otherwise "no detectable association", read with the bias toward 0 and the anomaly spread
  (pre-checks: within-group anomaly sd, correlation with year and day of year). (The plan said
  the posterior median; the mean is used because the placebo is exact for it.)
- *not covered*: year-level drivers that are not weather (epizootic phase, cohort strength); for
  *R. muscosa* an epizootic / enzootic split would need a classification table (none in this
  repo). A post-sampling-window placebo would need the cache extended past each site's last
  sample.

Results (`10`, rerun 2026-12-16; 6-harmonic normal, one temperature series; slopes with sampling
noise, `main` -> `plus_doy`):

- *pre-checks*: all 13 targets have enough units (*R. clamitans* restored). Within-group
  temperature anomaly sd 1.0-1.6 deg C, except *R. clamitans* population-years (~0.5, little
  power). The normal fits (monthly mean anomaly within 0.09 deg C), yet within populations later
  years carry cooler anomalies (-0.34 to -0.41, *R. sierrae*, *R. cascadae*) and *R. sierrae*
  events warmer and wetter ones (+0.29 to +0.44): survey timing follows the weather, so
  `plus_doy` is needed. Temperature anomaly vs calendar year within populations +0.37
  (*R. sierrae*, *R. muscosa*: the 2017 step and warming).
- *contrast*: none of 66 slopes meets the rule, in any set. *R. sierrae* between years an
  informative null: load temperature -0.01 [-0.27, 0.23] -> -0.02 [-0.32, 0.24] per deg C,
  prevalence 0.07 -> 0.10 [-0.27, 0.51]; R2 <= 0.10. *R. cascadae* slopes within +/- 0.11.
  *R. sierrae* event slopes shrink once day of year is in (prevalence temperature 0.26 -> 0.14,
  precipitation 0.16 -> 0.01; load precipitation 0.24 -> 0.11): they were timing. Day of year
  itself: *R. sierrae* prevalence contrast +0.017 per day within site-years (placebo share 0.001;
  the late-season subadult surge). Nearest miss: *R. muscosa* load precipitation +0.49 [-0.37,
  1.57] -> +0.56 [-0.40, 1.58] (placebo share 0.050; 20 site-years in 8 sites). Calendar year
  moves no anomaly slope much.
- *overall infection (intercepts)*: *R. cascadae* load among positives lower in warmer years in
  every set: -0.33 [-0.64, -0.00] -> -0.34 [-0.65, -0.01] (plus year -0.45 [-0.80, -0.07]);
  placebo share <= 0.001; R2 ~0.25. Its contrast does not move, so warm years lower both age
  classes together. *R. sierrae* event intercepts rise with the anomalies only without day of
  year.
- *reading for Q6*: within species, the age gap does not detectably follow year-to-year or
  event-to-event weather once season is removed; where there is power, more than ~0.3 log units
  per deg C is ruled out, against year-level contrast sds of ~0.75. Where weather matters
  (*R. cascadae* load) it moves overall infection, not the gap. Caveats: shrinkage (bias toward
  0), modest anomaly ranges, little power for *R. clamitans* and *R. muscosa*, and the day-of-year
  control may absorb weather effects that act through timing.

**Anomaly comparison** (option 2, `04` section "Anomaly comparison"; planned and run 2026-12-16;
results below). The screen's environment model refitted twice on the same events: *raw* (as above) and
*anomaly* (the four weather terms from `10`'s anomalies, split within season / between years as
the raw ones, plus day of year split the same way, per 10 days; within-season day-of-year slope
species-varying, between-year shared; same priors plus exponential(2) on the day-of-year slope
sd). Events: co-sampled events whose swabs all have a usable anomaly (`10_anomaly_events.csv`,
every included species). Empirical contrasts, so no shrinkage from stage 1; same events, so a
change in a slope comes from the covariates. Reading rule, fixed before the run: the screen's
between-year temperature slope for load is "reproduced" only if the anomaly fit's 95% interval
excludes 0 with the raw fit's sign; otherwise "not reproduced". The rest is reported as in the
screen (median, 50 / 95%, pd; sigma and site sd; loo on the same events, descriptive).

Results (run 2026-12-16; 423 of 442 prevalence events, 17 species; 219 of 229 load events, 12
species; all four fits R-hat 1.00, no divergences, ESS > 1000). Raw (same events) -> anomaly:

- *reading rule*: load between-year temperature +0.27 [0.06, 0.47] (pd 0.99; the screen's
  +0.28) -> +0.03 [-0.26, 0.32] (pd 0.58): **not reproduced**. Load within-season temperature
  +0.14 -> +0.03; within-season day of year takes part of it (+0.15 per 10 days [-0.06, 0.35],
  pd 0.93). The screen's load association was seasonal timing, as in `10`.
- prevalence between-year precipitation persists: -0.11 [-0.23, 0.02] -> -0.12 [-0.26, 0.01],
  pd 0.97 in both (smaller gap in wetter-than-normal years). Not a pre-set comparison, interval
  includes 0, a slope shared across 17 species, and absent in *R. sierrae* in `10` (-0.00
  [-0.24, 0.23]): the one weak candidate, not a finding. Prevalence between-year day of year
  -0.08 per 10 days [-0.14, -0.02] (pd 0.996; later-sampled years, smaller gap): seasonal.
- variance: event-level sd and site sd unchanged between the fits (load sigma 1.67 -> 1.63,
  prevalence 0.25 -> 0.24): neither set of covariates explains contrast variation.
- *reading for Q6* (both checks): within species, the subadult - adult gap shows no detectable
  sensitivity to pre-sampling weather once seasonal timing is removed; the one weather
  association meeting the rule is with overall load in *R. cascadae* (both age classes together).

**Weather slopes per species** (Q6, `11_contrast_weather_species.qmd`; planned 2026-12-21; linear
and quadratic forms run 2026-12-22; replaces the per-draw regressions in `10` and the anomaly comparison in `04` as the Q6
weather analysis). Framing: an exploratory demonstration of how a weather pattern in the contrast
can be looked for without assuming seasonal variation is driven by weather; not an exhaustive
test of whether weather matters in any species. Fixed before the run:

- *data*: empirical contrasts of co-sampled events (>= 5 swabs per stage; load also >= 1
  positive per stage; >= 2 until 2026-12-24, decision log, and in the results below) with their sampling se, as in `04`. No stage 1 output, so no shrinkage.
- *covariates*: 30-day max temperature anomaly (per 1 deg C), log2 10-day precipitation anomaly
  (per doubling), day of the season (per 10 days; days since the species' seasonal origin from
  `00g`, as in `03`; calendar day of year until 2026-12-22), each centered within population. Anomalies from `10`
  with 1991-2020 normals per grid cell (CHIRTS-ERA5 and CHIRPS; see the weather data entry,
  decision log 2026-12-21).
- *species rule* (sampling design, no results): events in populations with >= 2 co-sampled
  events; species with >= 10 such events. 2026-11-12 data: prevalence *R. sierrae* 162 events
  (25 populations), *R. cascadae* 83 (7), *R. muscosa* 65 (12), *L. clamitans* 28 (6),
  *S. flotator* 13 (3); load *R. sierrae* 103 (21), *R. cascadae* 47 (7), *R. muscosa* 14 (5).
  Next below: *C. panamensis* 9 prevalence events, *L. clamitans* 9 load events. With the
  1991-2020 anomalies (every event usable) the fits use prevalence 355 events in 54 populations
  (*R. sierrae* 166), load 168 in 34 (*R. sierrae* 107); the other counts are unchanged.
  Since 2026-12-24 (>= 1 positive per stage): load 215 in 42 (*R. sierrae* 120 in 24, *R. cascadae* 63 in 7,
  *R. muscosa* 19 in 7, *L. clamitans* 13 in 4).
- *model*, one per component: `contrast | se(se, sigma = TRUE) ~ 0 + species +
  species:(temp_c + precip_c + doy_c) + (1 | species:population) + (1 | species:pop_year)`.
  Species slopes as fixed effects (no pooling: with 3-5 species an across-species sd would be
  prior-dominated); sigma and the population and population-year sds shared across species.
  Priors as in `04`: species contrasts normal(0, 2) / normal(0, 3), slopes normal(0, 0.5), sds
  and sigma exponential(1).
- *seasonal form* (added 2026-12-22, decision log): each component is fitted twice, reported side
  by side. *Linear*: the model above. *Quadratic*: plus `species:doy2_c` (doy_c^2, centered
  within population; per (10 days)^2; prior normal(0, 0.5)), so the contrast can rise and fall
  within a season; `doy_c` is then the slope at the population's average date. Weather slopes
  are compared between the two (shift in median as a share of the linear 95% interval width,
  support label changes); where they differ, the quadratic is the better description of season.
  Also reported: the curvature per species, where the curve turns (and whether inside the sampled
  range), the sds, and PSIS-LOO between the forms.
- *reporting*: every species x component x weather slope (16) as median, 50 / 95% intervals, pd
  and `f_draw_agg` support label; one forest-plot figure. No multiplicity correction (exploratory);
  about 1 in 20 slopes would reach "strong" by chance. Checks: standardized residual sd per
  species (is a shared sigma reasonable), residuals against day of year per species (is the
  seasonal form adequate; added 2026-12-22), power-scaling prior sensitivity of the slopes.
- *results, linear form* (2026-12-22; 4 chains x 2000 draws, no divergences, R-hat <= 1.003,
  bulk ESS >= 1346): no weather slope reaches pd 0.95; the two highest are *R. cascadae*
  prevalence vs precipitation (-0.14 logit per doubling, 95% -0.32 to 0.03, pd 0.945) and
  *R. muscosa* prevalence vs temperature (-0.29 per deg C, -0.70 to 0.11, pd 0.92; prior-
  sensitive). 2 of 16 at pd >= 0.9, about the 3 expected by chance. Day of year: *R. sierrae*
  load +0.33 log load per 10 days (0.16 to 0.50, pd 1.00), prevalence +0.07 (pd 0.945). Prevalence
  contrasts are mostly sampling noise (event se 1.2-1.7 logits, about the spread of the contrasts;
  sigma 0.21, 0.01 to 0.52); load has large unexplained event-to-event variation (sigma 1.68,
  1.34 to 2.01). Prior-sensitive slopes (power-scaling): *R. muscosa* (prevalence temperature;
  load temperature, precipitation, day of year) and *S. flotator* (prevalence temperature,
  precipitation). The residual check showed a mid-season hump for *R. sierrae* (below), so these
  are reported alongside the quadratic form.
- *results, quadratic form* (2026-12-22; no divergences, R-hat <= 1.005, bulk ESS >= 923):
  - weather slopes: medians move by at most 0.09 of the linear 95% interval width; 3 support
    labels change, all near the weak / none boundary (*R. muscosa* load precipitation weak ->
    none, pd 0.83 -> 0.75; *L. clamitans* and *R. muscosa* prevalence precipitation none -> weak,
    pd 0.71 -> 0.79 and 0.74 -> 0.80). By the rule, both forms are reported; in substance the
    weather result is unchanged: no slope reaches pd 0.95 (highest *R. muscosa* prevalence
    temperature -0.31 per deg C [-0.71, 0.09], pd 0.94; *R. cascadae* prevalence precipitation
    -0.14 per doubling [-0.32, 0.04], pd 0.93).
  - season: *R. sierrae* load curvature -0.109 per (10 days)^2 [-0.178, -0.039] (pd 0.998),
    slope at the average date +0.29 per 10 days [0.12, 0.46]; turning point ~13 days after the
    population's average date (inside the sampled range in 98% of draws). The gap rises by ~3
    log units from 40 days before the average date to the peak, then changes little (~-0.5 by
    +35 days; the downturn rests on few late events). *R. sierrae* prevalence the same shape,
    weaker (curvature -0.032 [-0.069, 0.005], pd 0.95). *L. clamitans* prevalence curvature
    +0.010 [0.000, 0.020] over a ~280-day range with slope and curvature entangled (r = -0.55):
    not interpreted. Others near 0 or prior-sensitive (*R. muscosa* load).
  - LOO: load prefers the quadratic by 4.7 (se 2.8; 3 events with pareto k > 0.7, so rough);
    prevalence no preference (-0.7, se 2.6). Load sigma 1.68 -> 1.55.
  - residuals vs day of year: *R. sierrae* load smoother now nearly flat (thirds -0.29 / +0.46 /
    -0.17, from -0.44 / +0.78 / -0.38); the *S. flotator* mid-season bump (13 events) remains.
  - prior-sensitive (power-scaling): the same species as the linear form, *R. muscosa* (prevalence
    temperature; all load terms) and *S. flotator* (prevalence temperature, precipitation).
  - presentation: weather slopes (both forms) as the figure; the day-of-year terms are controls
    here and season is described by `03` ("Patterns across the season and years"). The
    *R. sierrae* seasonal shape is a cross-check of `03` by a different route (empirical, within
    population across years; `03`: partially pooled, within site-year).
- *results, load at >= 1 positive per stage* (rerun 2026-12-24; replaces the load numbers above, prevalence
  unchanged; no divergences, R-hat <= 1.005, bulk ESS >= 775): conclusions unchanged.
  - weather: none of the 18 slopes (both components, linear) has strong support; no load slope above pd 0.87.
    *L. clamitans* near 0 and wide (temperature +0.03 [-0.65, 0.70], precipitation +0.02 [-0.64, 0.68]).
  - rule comparison, the three earlier species: largest shift 0.14 of the earlier 95% interval width
    (*R. cascadae* temperature, linear, +0.07 -> -0.03); one label change (*R. muscosa* precipitation,
    quadratic, none -> weak, pd 0.75 -> 0.79, shift share 0.02).
  - season: *R. sierrae* +0.33 per 10 days [0.17, 0.49]; curvature -0.114 [-0.178, -0.049].
  - LOO: quadratic ahead by 5.6 (se 3.3; 7 events with pareto k > 0.7), under the ~2 se needed for a
    preference; the curvature estimate is the better evidence. Sigma 1.59 linear, 1.45 quadratic.
  - checks: all *R. muscosa* load slopes prior-sensitive, as before. Standardized residual sd 0.53 in
    *L. clamitans* (0.70-0.94 in the others): the shared sigma is probably wide for it, so its intervals
    are if anything too wide.
- *what it gives up*: the separate between-year slope (one slope per variable mixes between-year
  and within-season variation; population-years remain as an intercept); the intercept (overall
  infection) question. The earlier `10` and `04` anomaly results stay recorded above and are
  reported, not dropped.

**Same-condition prevalence estimators** (`04`, 2026-11-26/27). Three ways to estimate a
species' prevalence contrast from its co-sampled events, compared with stage 1:

| estimator | treats event data as | limitation | *R. sierrae* | *R. muscosa* |
|---|---|---|---|---|
| empirical logits | one Haldane-corrected logit difference per event, normal with known se | capped near +/- 2.4 in small all-or-nothing cells (60% of *R. sierrae*'s subadult cells) | 0.39 | 0.48 |
| Mantel-Haenszel | pooled 2 x 2 tables | assumes one common odds ratio across events | 0.61 | 0.42 |
| binomial model | counts per event and stage, event intercepts and contrasts | one event-contrast SD shared across species | 0.81 | 0.30 |
| (stage 1) | | | 0.99 | 1.29 |

- The binomial model is the stage 1 prevalence part restricted to co-sampled events: a Bernoulli
  model on swabs and a binomial on counts per event and stage give the same likelihood, and the
  event term is the same as stage 1's tier A `(1 + stage_c | pop_year_event)`. Simplifications:
  one model with species as fixed effects (no pooling before the predictive model), one
  event-level contrast SD shared across species, no site-year level. What separates it from
  stage 1 is the data (co-sampled events only), not the structure: the same-condition vs
  realized distinction.
- Result: close to stage 1 for most species (*R. sierrae*, *R. cascadae*, *R. catesbeiana*,
  *L. chiricahuensis*, *A. canorus*), so the earlier same-condition gap was mostly the
  estimators. Real exceptions: *R. muscosa* (0.30 vs 1.29, all three estimators agree) and
  probably *R. pipiens* (-0.84 vs -2.05, 5 events). Deviations go both ways (*C. panamansis*,
  *S. flotator* larger), so stage 1 is not systematically inflated. Species with 1-2 co-sampled
  events are mostly prior (sd 1.3-1.8 vs prior sd 2) and get little weight downstream.
- Stage 1 is not restricted to co-sampled units: that would drop 9 species, cut others to a
  fraction of their swabs, lose the intercept information from single-stage events, and answer
  only the same-condition question. Stage 1 stays the main (as-sampled) estimate; the binomial
  contrasts are the same-condition sensitivity.

**GAM** (`06_gam_modeling.qmd`, `07_gam_analysis.Rmd`; option 1, decided 2026-11-26,
written 2026-11-27; replaces `size_bd_gam/02` and `03`, kept until retired). A secondary,
qualitative model for species in the discussion, kept as close as possible to each species'
stage 1 model:

- same as stage 1: response and family, the nuisance intercepts `(1 | population)`,
  `(1 | pop_year)`, `(1 | pop_year_event)`, which of them each part keeps (the R2 / R3 flags of
  `01_contrast_species.csv`, reused, not recomputed), the nuisance priors, and the event
  definition (`event_ids()`)
- different by design: metamorphs included (an intercept for the metamorph baseline), and a thin
  plate smooth `s(svl_mm, by = is_not_metamorph)` (`s(svl_mm)` without metamorphs) in place of
  `stage_c`. Smooth terms keep brms' default priors: flat on the linear part, half-Student-t(3, 0, s)
  on the wiggliness SDs, with s = 2.5 except *R. sierrae* (6.1), *N. viridescens* (6.4) and
  *L. warszewitschii* (8.6), as brms scales s to the spread of the response
- metamorph definition differs for *R. sierrae* and *R. muscosa*: swabs of 20 to < 30 mm SVL (or with
  a tadpole stage recorded) are metamorphs here (`00f1`) but subadults in stage 1. Reclassified: 1,315 of
  4,194 stage 1 subadult swabs (31%) in *R. sierrae*, 628 of 1,406 (45%) in *R. muscosa*. Their curves
  leave out the smallest stage 1 subadults, so curve and contrast are not directly comparable
- dropped: the climate terms and their m11g prior (nothing used twice), and the stage-specific
  site and site-year intercepts of the earlier GAM (`m3`, inherited from m11g). Those let the
  stage gap vary by site as a step at the SVL cutoff, an artifact of the cutoff for SVL-staged
  species, and asked stage 1's Q2 (site and site-year levels) again. No varying size effect either
- species: the 14 with >= 100 swabs of each stage in the stage 1 data. A post-hoc description of
  the existing GAM data (`size_bd_gam/00`, now `00f1_gam_survey_data.Rmd`; chosen by hand for SVL coverage): all 14 have >= 130,
  every other stage 1 species <= 97 (*A. americanus*, 97 adults). Others can be added by name
  (data prep in `00f1_gam_survey_data.Rmd`), labeled as below the cutoff
- events are built from all the species' swab dates, metamorphs included, so event counts can
  differ slightly from stage 1 (in practice not at all for co-sampled subadult + adult events:
  *R. sierrae* 162 either way). Metamorphs do not shape the smooth (it is off for them), but
  through the shared intercepts they can link events that hold metamorphs + only subadults to
  events with metamorphs + only adults, an indirect subadult - adult comparison that assumes the
  metamorph offset is the same in every event. Such bridges exist mainly in the data-rich *Rana*
  (*R. sierrae* 24 / 28 events, *R. muscosa* 19 / 24) and not at all for *P. crucifer* or
  *A. canorus* (no metamorph + adult-only events)

How informed a curve is: the event intercepts are random effects, so comparisons between events
are down-weighted (by how much events vary anyway), not discarded. The curve rests on the same
comparisons as the species' stage 1 contrast and is about as informed, with the same caveats.
E.g. *P. crucifer*: 1 co-sampled event of 191, time-segregated, yet a stage 1 prevalence contrast
of -2.16 [95%: -3.24, -1.20], pd 1, from comparisons between events within its 9 co-sampled
site-years. Co-sampled event counts therefore describe a curve but are not used to include or
exclude species. `06_gam_species.csv` carries each species' stage 1 tier, counts, co-sampled
events, time-segregated flag and contrast support, for choosing which curves to show. Share of
SVL variance within events vs within site-years: *R. sierrae* 0.56 vs 0.59, *R. muscosa* 0.58 vs
0.61, *P. crucifer* 0.16 vs 0.60, *R. pipiens* 0.27 vs 0.57, *R. catesbeiana* 0.42 vs 0.75 (low
within-event shares: across the stage boundary the curve leans on between-event comparisons,
where size and timing go together). If climate terms are ever needed: per species, not one
global slope (*Bd* has a thermal optimum, so a global slope can have the wrong sign for a
species).

## Files and run order

| File | Role | Status |
|---|---|---|
| `contrast_data_functions.R` | shared constants, grouping columns, co-sampling counts, contrast rule, nuisance structure | written |
| `01_contrast_tiers.Rmd` | event definition screen (unit definitions x swab thresholds), counts, inclusion, tiers, time-segregated flag, stage sampling conditions; writes the event screen, species table and cluster job table | written |
| `contrast_model_functions.R` | data prep, formula and prior builders by tier (copied into the cluster script) | written |
| `report_functions.R` | `f_draw_agg` (posterior summaries, pd, support) and model checks (`conv_check`, `loo_check`, `ppc_stage`); ported verbatim 2026-12-11 from `size_bd_unified/contrast_functions.R` and `size_bd_season/season_check_functions.R` | written |
| `svl_stage_cutoffs.R` | subadult / adult stage rules and their references per species and data source; **source of truth** since 2026-12-11 (ported from `size_bd_unified/`, whose copy is frozen) | written |
| `00a_survey_data.Rmd` | survey and swab records from every source, life stages, Bd cutoffs, populations, site registry; ported 2026-12-11 from `size_bd_unified/00_survey_data.Rmd`, with reproducible RIBBiTR picks (seeded random pick, by a salted hash of the id, of one qPCR result per swab and one swab per capture); writes `00a_survey_clean.rds`, `00a_site_registry.csv`, `00a_survey_stats.csv`. Next: `python/environmental_timeseries_pull/update_env_cache.py --registry size_bd_contrast/intermediates/00a_site_registry.csv` (writes `00a_site_registry_cells.csv`) | written, run (random picks) |
| `00b_model_data.Rmd` | model data: swab-date weather and KG zones joined to the survey records; ported 2026-12-11 from `size_bd_unified/01_model_data.Rmd`; writes `00b_model_data.RData`, `00b_modeling_sites.csv`. **The analysis reads the frozen `00b_model_data_2026-11-12.RData`** (the original output, used by every current fit) until the refit before publication | written, run |
| `00f1_gam_survey_data.Rmd` | GAM survey records (metamorphs kept, bounded SVL ranges, GAM species); ported 2026-12-11 from `size_bd_gam/00_GAM_survey_data.Rmd`, with the seeded RIBBiTR picks of `00a`; writes `00f1_gam_survey_clean.rds`, `00f1_gam_site_registry.csv`. Next: `update_env_cache.py --registry size_bd_contrast/intermediates/00f1_gam_site_registry.csv` | written |
| `00f2_gam_model_data.Rmd` | GAM data: weather and KG zones joined; ported 2026-12-11 from `size_bd_gam/01_GAM_model_data.Rmd`; writes `00f2_gam_data.RData`. **`06` reads the frozen `00f2_gam_data_2026-11-15.RData`** (the original output, used by the current GAM fits) until the refit before publication | written |
| `00c_site_climate.Rmd` | long-term site climate (CHELSA bioclim 1981-2010) and species-typical climate; ported 2026-12-11 from `size_bd_unified/site_bioclim.Rmd`; writes `00c_site_bioclim.csv`, `00c_species_bioclim.csv` | written, run |
| `00d_phylogeny.Rmd` | maximum clade credibility tree (Jetz & Pyron 2018) pruned to the model species; ported 2026-12-11 from `size_bd_unified/03`; writes `00d_phylo_tree.nwk` | written, run |
| `00e_species_habitat.qmd` | IUCN habitat breadth and aquatic index; ported 2026-12-11 from `size_bd_unified/04`; writes `inputs/iucn_habitat_metrics.csv` (tracked in git) only with `query_iucn = TRUE` | written, run |
| `00g_season_origins.Rmd` | seasonal origin per species (middle of the longest sampling gap); ported 2026-12-11 from `size_bd_season/01`; writes `00g_season_origins.csv` | written, run |
| `env_functions.R` | weather windows from the grid-cell cache, for the model data scripts (phase 3); ported verbatim 2026-12-11 from `size_bd_unified/` | written |
| `02_contrast_modeling.qmd` | formula and priors by tier, prior validation, local timing, fit / load, model checks | written |
| `r-brms-contained/size_bd_contrast_modeling.R` + `hpc/` | cluster fits, one job per array index (`hpc/submit_size_bd_contrast.sh` submits the four resource groups) | written |
| `03_contrast_analysis.Rmd` | stage 1 results (mean contrasts, contrast sds, sign consistency, variance shares, group contrasts), prior sensitivity table and scatter (power-scaling and contraction, means and sds: `03_prior_sensitivity.csv`, `03_prior_sensitivity_scatter.png`, manuscript `contrast_03_i_prior_sensitivity.csv`), consistency checks, exports for the downstream models | written; prior sensitivity section drafted 2026-12-17, to run |
| `04_contrast_environment_screen.qmd` | environment screen: empirical contrasts of co-sampled events vs within-season and between-year weather, and long-term site climate (Downstream models) | written, run (weather and site models); anomaly comparison (option 2) added and run 2026-12-16; writes `04_anomaly_screen_slopes.csv`, `04_anomaly_screen_variance.csv` |
| `05_contrast_predictive_model.qmd` | predictive model: species mean contrasts ~ log habitat breadth + aquatic index + extended larval period + phylogeny (main, same-condition, ordinal, signal and robustness fits; trait screen S1-S8 and alternatives B1-B3, 2026-12-15) | run 2026-12-15 |
| `gam_model_functions.R` | GAM formula and prior builders, shared run settings (copied verbatim into the cluster script) | written |
| `06_gam_modeling.qmd` | GAM: per-species prevalence and load by SVL (thin plate smooth + metamorph baseline) with the stage 1 nuisance intercepts; species table, structure check, timing test, fits (local or cluster), fit health, prior sensitivity (Downstream models) | written, run (all 14 fits, 2026-11-30) |
| `r-brms-contained/size_bd_contrast_gam_modeling.R` + `hpc/` | GAM cluster fits, one species per array task (`hpc/submit_size_bd_contrast_gam.sh` submits the four resource groups; provisional until the timing test) | written |
| `07_gam_analysis.Rmd` | GAM curves (average site / site-year / event), figures, manuscript exports (`contrast_07_*`) | written, run |
| `10_contrast_weather_anomaly.Rmd` | weather anomalies only (since 2026-12-21): per-cell 1991-2020 day-of-year normals (6 harmonics) from the weather cache, swab and unit anomalies, normal and coverage checks, comparison with the 2026-12-16 anomalies (`10_anomaly_events_2026-12-16.csv`); no models, no Bd; writes `10_anomaly_cells.csv`, `10_anomaly_units.csv`, `10_anomaly_events.csv` (for `11`), `figures/10_anomaly_normals.png`. The per-draw regressions (run 2026-12-16) are in git, commit e8e7816 | run 2026-12-22 (all 481 cells and 4167 events usable) |
| `11_contrast_weather_species.qmd` | Q6 weather analysis (Downstream models, "Weather slopes per species"): empirical contrasts of co-sampled events vs within-population anomalies and day of year, species-specific slopes, one brms fit per component and seasonal form (linear, quadratic); weather-slope comparison between the forms, turning points, residual vs day-of-year check; writes `11_weather_species_slopes.csv` (both forms, `model` column), `figures/11_weather_species_slopes.png` (weather slopes, both forms), `figures/11_weather_species_season.png` (quadratic seasonal curves per species) | run 2026-12-22 (both forms) |
| `09_environment_patterns.Rmd` | exploratory, not for the manuscript (kept for reviewer questions such as "is it temperature?"): pattern map (design / infection / contrast against conditions, all species), tier A/A season vs temperature-anomaly breakdown (visual and commonality, with the Q3 overlap), concept diagram; least squares on posterior means, no models; writes `09_pattern_map.csv`, `09_layer2_commonality.csv` | written |
| `08_context_descriptives.Rmd` | context for the discussion, no models (Questions): tree with traits, phylogenetic signal (K, lambda) and trait correlations across species; within species, stage SMDs of season day, weather and event size, lag profiles (1-365-day windows from the daily weather cache), example species, and season tracks (B4: six species, swabs by stage, SVL x week, raw prevalence and load by stage, temperature on one season axis); writes `08_context_species_traits.csv`, `08_context_separability.csv`, `08_context_lag_smd.csv` | written |
| `th_sensitivity_analysis.Rmd` | Bd cutoff sensitivity, model-free (supplement): raw prevalence and median positive load by stage over a 10-1000 copies per swab grid, bootstrap intervals, contrast species only; the model-based part of the unified version (m11g refit per cutoff) is dropped; writes `contrast_th_a_naive_cutoff_agg.parquet`, `contrast_th_b_naive_diff_table.csv` to the manuscript | adapted 2026-11-30, to run |
| `th_svl_sensitivity.Rmd` | SVL cutoff sensitivity, model-free (supplement): subadult - adult difference in raw prevalence (proportion and logit) and mean positive log load as the stage cutoff moves over 0.8-1.2 x the literature value, pooled and matched within population-years, bootstrap intervals; 28 contrast species (field-label species have no cutoff); writes `contrast_ths_a_svl_cutoff_agg.parquet`, `contrast_ths_b_svl_cutoff_table.csv` to the manuscript | written 2026-11-30, to run |

Outputs: `intermediates/` (tables), `models/` (fits, not tracked), `figures/`. `inputs/`: inputs
that are not regenerated on every run (an API query), tracked in git through a `.gitignore`
exception.

Upstream: `size_bd_unified/01_model_data.Rmd` (model data); GAM data from `size_bd_gam/00`-`01`
(being removed: "Decoupling" below).

### Decoupling (2026-12-11)

Goal: the workflow runs from repo-level inputs only (`data/`, `python/environmental_timeseries_pull/`
weather cache, the RIBBiTR database), with no reads from `size_bd_unified/`, `size_bd_season/` or
`size_bd_gam/`. "Port" = copy a script or function here and change only what it needs to run
from here (paths, fixed output names, unused code removed), never its method; each port is
checked against the original's output. Where an output cannot be reproduced (database or IUCN
assessments changed since), the original output is kept here as a frozen, documented input, so
decoupling never forces a refit.

| Phase | Ports | Status |
|---|---|---|
| 1 | helper code: `report_functions.R` (`f_draw_agg`, `conv_check`, `loo_check`, `ppc_stage`), `svl_stage_cutoffs.R`, `env_functions.R` | done 2026-12-11: functions identical to the originals (deparse); sources repointed in 02, 03, 04, 05, 06, 08, `th_svl_sensitivity` |
| 2 | small inputs: `00c_site_climate.Rmd`, `00d_phylogeny.Rmd`, `00e_species_habitat.qmd`, `00g_season_origins.Rmd` | done 2026-12-11: tree identical (Newick text, 37 tips), site / species bioclim byte-identical, season origins identical (34 species), IUCN re-query identical for every species except *S. multiplicata* (not in the current model data); readers repointed in 03, 04, 05, 08, 09 |
| 3 | model data: `00a_survey_data.Rmd`, `00b_model_data.Rmd` | done 2026-12-11: rebuild matches the original in rows (57,845), columns, species and stage counts, site table and registry, but not in Bd values: the random in-database picks changed the qPCR result for 1,077 RIBBiTR swabs (963 *R. sierrae*, 111 *R. muscosa*, 2 *P. regilla*, 1 *C. panamansis*; median ratio 0.98, middle half within about +-0.45 log10; 69 detection changes at 100 copies) and the swab for 37 captures (22 *H. phyllodes*, 15 *I. henselii*; *H. phyllodes* prevalence 0.447 -> 0.411). Picks made reproducible (seeded hash pick); the original output frozen as `intermediates/00b_model_data_2026-11-12.RData` (not tracked: survey records) and read by every script; cluster `DATA_FILE` unchanged (same file). Refit on the deterministic data before publication |
| 4 | GAM data: `00f1_gam_survey_data.Rmd`, `00f2_gam_model_data.Rmd`, with the seeded picks of phase 3; original output frozen as `intermediates/00f2_gam_data_2026-11-15.RData` (byte-identical copy) and read by `06`; cluster unaffected (reads `06_gam_model_data.rds`) | done 2026-12-11: rebuild matches the frozen data in rows (56,082), columns, swabs, stage counts, site registry and every non-database source; only the qPCR pick differs (1,026 swabs, mostly MLRG; median log10 shift +0.01, largest prevalence change 0.14 pp, largest mean ln load change 0.017). The 43,008 RIBBiTR swabs shared with `00b` got the same qPCR result in both separate queries (the random picks disagreed on 1,040): the seeded pick is reproducible. `06` exports byte-identical |
| 5 | remove the m11g and seasonal-model consistency sections of `03`; run-order headers; this README | done 2026-12-11: both sections and their exports (`03_contrast_consistency_m11g.csv`, the two consistency figures; read by nothing else) removed; no script reads `size_bd_unified`, `size_bd_season` or `size_bd_gam` (mentions left are provenance notes) |
| 6 | independence test: no reads of the other workflows (grep), re-run with them renamed, manuscript exports unchanged | done 2026-12-11: with `size_bd_unified`, `size_bd_season` and `size_bd_gam` renamed, 00c, 00d, 00g, 01, 03, 04, 08, 09 and both th_ scripts ran, and all 45 exports (33 intermediates, 12 manuscript files) were byte-identical to those before. Not re-run: 00a / 00b / 00f1 / 00f2 (database; checked in phases 3-4), 02 / 05 / 06 (fits), 07 |

## Glossary

- **Stage contrast**: subadult - adult difference; prevalence part on the logit scale, load part
  in mean log load among positives. Positive = subadults higher.
- **Mean contrast**: the `stage_c` coefficient; the contrast at a typical site, year and event.
- **Contrast SD**: SD of the contrast's deviations at one level (site, site-year, event). How much
  the contrast varies between units there. Not the same as the intercept SD (how much Bd varies).
- **Intercept SD**: how much overall Bd levels (prevalence or load, both stages) vary between
  units at a level.
- **Co-sampled unit**: a site, site-year or event with >= 5 swabs of each stage (load: also >= 1
  positive of each stage). Contrast SDs are informed mainly by these.
- **Same-condition vs realized contrast**: the subadult - adult difference under the same
  conditions (co-sampled events) vs as each stage experiences them (timing, weather, habitat
  use). A mean contrast blends the two (How to read the results).
- **SMD (standardized mean difference)**: a difference between two groups in units of their
  pooled SD; here, how differently the stages are sampled (stage sampling conditions).
- **Survey run (event)**: survey dates at a site with no gap over 5 days, split at 14 days.
- **Tier**: number of levels at which the contrast varies (A 3, B 2, C 1, D 0), from the contrast
  levels rule.
- **Partial pooling / shrinkage**: group estimates are pulled toward their parent in proportion
  to how little data they have. Non-co-sampled units sit near the mean by construction.
- **Prior-dominated vs informed**: whether a posterior mostly reflects the prior or the data.
  Judged from the posterior vs prior plot and power-scaling, not from whether 0 is in the
  interval.
- **Contraction**: 1 - posterior variance / prior variance. A rough reading aid; trimming the
  prior's long tail alone can give ~0.5.
- **Sign consistency**: probability a new unit's contrast has the sign of the mean,
  Phi(|mean| / SD).
- **Variance share**: SD^2 of a level / sum over modeled levels (Q2).
- **pd / support**: probability of direction (share of draws with the sign of the median), and
  the labels `f_draw_agg` derives from it (0-based: strong = 0 outside the 95% interval, weak = 0
  outside the 50% interval only). Certainty about the sign, not the size of an effect. Used for
  correlations and slopes; reported for mean contrasts alongside the ROPE label.
- **ROPE (region of practical equivalence)**: an interval around 0 inside which a difference is
  taken as too small to matter, fixed in advance (load +/- 0.52 ln, prevalence +/- 0.18 log
  odds ratio; Definitions). Gives mean contrasts four labels: strong / weak support for a meaningful
  difference, negligible, unresolved.
- **R-hat**: agreement between chains (rank-normalized bulk and folded tail versions; the larger
  is reported). > 1.01 = chains disagree. Fixed by longer runs when chains explore slowly, by
  more chains when one is stuck, and by changing the model when it is not identified.
- **ESS (bulk / tail)**: effective number of independent draws for the center / tails of a
  posterior. > 400 wanted.
- **Divergence**: the sampler failed to follow the posterior's curvature (often a funnel where an
  SD nears 0). Divergent regions are under-explored, which biases estimates; a few are tolerated.
- **adapt_delta**: sampler target acceptance rate. Higher = smaller steps = fewer divergences,
  slower; it changes how the posterior is explored, not the model.
- **Power-scaling** (priorsense): reweight the draws as if the prior (or likelihood) were raised
  to a power alpha, to see whether a posterior depends on it, without refitting. For the
  exponential(2) contrast-SD prior, alpha 0.5 / 2 = exponential(1) / exponential(4).
- **CJS distance** (power-scaling sensitivity): how far the posterior moves when the prior (or
  likelihood) is scaled. It compares the posterior as fitted with the posterior under the scaled
  prior, not prior with posterior. ~0 = the posterior does not follow the prior (data dominate,
  informed); > 0.05 = it does (priorsense's threshold; the prior does part of the work). A
  parameter whose posterior equals its prior has a high value: any prior change passes straight
  through. "Prior-likelihood conflict" = both prior and likelihood values > 0.05; for group SDs
  this is common and mostly means both matter.
- **Funnel**: the geometry where a group SD near 0 squeezes its group deviations together; hard
  to sample, the usual source of divergences in hierarchical models.

## Decision log

Dated one-liners; the reasoning is in the linked sections.

- 2026-11-24: event = 14-day bins; co-sampled unit >= 5 swabs of each stage (`01` event
  screen). Tiers A/B/C from co-sampled counts. Round 1: all 32 jobs; 13 failed the convergence
  flag (`02` "Fit rounds").
- 2026-11-25: round 2 structure rules R1 (< 3 co-sampled sites: no site contrast SD), R2
  (separable levels), R3 (sigma by site); 19 jobs refit (Nuisance structure).
- 2026-11-25: contrast levels rule replaces tiers + R1 + between-population flag; tier D
  replaces "fixed"; *N. viridescens* C -> D, *L. chiricahuensis* prevalence A -> C (Contrast
  levels).
- 2026-11-25: event = survey run (gap <= 5 days, split at 14 days) (Definitions, `01` event
  screen).
- 2026-11-25: every job 2000 warmup + 4000 sampling (16000 draws); *R. sierrae* stays at
  adapt_delta 0.95; *R. muscosa*'s borderline R-hat read as slow tail mixing, accepted if it
  stays ~1.01 with tail ESS > 1000 (`02` "Fit rounds").
- 2026-11-25: LOO off by default (not used); memory and time requests from sacct
  (`r-brms-contained/hpc/run_size_bd_contrast_modeling.sbatch`).
- 2026-11-25: contrast-SD prior sensitivity checked alone by power-scaling (`02` "Prior
  sensitivity"), with the prior's log density rebuilt from the SD draws: works on any fit without
  a refit or the log-likelihood (round 3 was submitted before the `lprior_sdcontrast` tag; the
  tag stays, unused). First result, *H. phyllodes* (round 2, tier C): mean contrasts 0.02-0.03
  (robust), site SDs 0.22-0.27 (prior-dominated). Uninformed SDs are kept, not downgraded (How
  to read the results).
- 2026-11-25: round 3 (all 32 jobs) prepared: `hpc/submit_size_bd_contrast_round3.sh`.
- 2026-11-25: intercepts analysed alongside the contrast in `03` (stage levels at a typical
  site, intercept-contrast correlation as new question Q6 with stage 2 renumbered Q7-Q9, SD
  ratio and variance shares, absolute season / year patterns in the supplement).
- 2026-11-25: m11g retired; contrast models primary (Relation to the unified model). Stage 2a
  replaces unified `05`; cutoff sensitivity from the naive bootstrap only; environment enters as
  a moderator of the contrast (stage 2), not of overall infection; GAM environment terms to be
  re-planned.
- 2026-11-26: round 3 results: 31 of 32 pass; *S. flotator* fails with 25 divergences on
  `sd_population__sigma_Intercept` (5 at the tolerance in round 2). R3 raised from >= 10 to
  >= 20 positive swabs in >= 3 sites, which drops `sigma ~ (1 | population)` from *P. regilla*,
  *S. albomaculata*, *S. flotator* and *S. sila* (none informed); no tier changes. Round 4 refits
  those four (Nuisance structure, `02` "Fit rounds").
- 2026-11-26: time-segregated flag drops its >= 3 co-sampled site-years minimum; the minimum
  had excluded the most segregated species. Flagged: 7 -> 11 species (adds *L. blairi*,
  *R. sylvatica*, *S. albomaculata*, *S. holbrookii*; all tier D, few co-sampled sites). Caveat
  only, no refit (Definitions).
- 2026-11-26: full power-scaling check in `02` ("Prior sensitivity") computes the
  log-likelihood summed per draw in blocks of draws instead of calling priorsense on the
  brmsfit, which built the full draws x swabs matrices and was OOM-killed at 30 GB (*R. sierrae*).
  Same result on *R. clamitans* by both routes.
- 2026-11-26: overall-infection season patterns in `03` shown relative to each species' average
  sampled event (per draw), not as absolute prevalence / load, to keep levels from being
  compared between species. Prevalence as odds ratios (free y per species), load as ratios of
  median load among positives (shared y); season / year tables gain ratio columns. Figures and
  tables renamed `03_absolute_*` -> `03_relative_*` (Stage 1 analyses).
- 2026-11-26: downstream structure (Downstream models): stage 1 feeds a predictive model
  (replaces unified `05`) and within-species environment analyses; no separate pooled climate
  model; GAM option 1 (event intercepts, no climate terms; no m11g prior). Predictive model:
  development mode dropped (2 direct developers), body size and stage gap added.
- 2026-11-26: stage sampling conditions (SMD of weather between stages) added to `01` and the
  job table as a descriptor. Drafted as a flag at |SMD| >= 0.25, it marked most species (19-22
  of 31): imbalance is a feature of the data, so it is reported, not flagged. Mean contrasts read
  as "as sampled" (same-condition vs realized; How to read the results). No refit.
- 2026-11-26: environment screen (option D, `04`): load gap larger in warmer site-years (+0.28
  per degree C, pd 0.998; mostly *R. sierrae*), prevalence gap smaller in wetter site-years
  (-0.12 per doubling, pd 0.97); seasonal-environmental, not weather.
- 2026-11-26: predictive model handles the same-condition / realized mix as main (stage 1 mean
  contrasts, all species, descriptor reported) + sensitivity (same-condition species contrasts
  from the environment screen's null model, 22 / 15 species) + one check fit with the descriptor
  as a covariate. Timing component (realized - same-condition) not a stated question: discussed
  per species (Downstream models).
- 2026-11-26: long-term site climate from CHELSA v2.1 bioclim, 1981-2010, 30 arc-seconds (period
  close to the KG raster's; better mountain precipitation than WorldClim): bio1 annual mean
  temperature, bio4 temperature seasonality, bio12 annual precipitation, bio15 precipitation
  seasonality (`size_bd_unified/site_bioclim.Rmd`). Species-typical climate = mean over the
  species' sites, each site weighted equally.
- 2026-11-26: between-site climate added to the environment screen (`04`, `site` model) from the
  CHELSA site climate; species-typical climate (site-weighted means and ranges) written by
  `site_bioclim.Rmd` for the predictive model.
- 2026-11-26: site-climate screen results (`04`, `site` model): weather slopes unchanged; site
  climate weak at most (load: precipitation seasonality -0.46 per 10 points, pd 0.93; others
  near 0). Q8 read as little within-species evidence. Option B on hold (if revisited: weather
  only, tier A). Species-typical climate left out of the predictive model (regional, entangled
  with lab and lineage; little within-species signal); file kept.
- 2026-11-26: predictive model specified (Downstream models): one multivariate model for both
  parts; predictors log habitat breadth, aquatic index, extended larval period (binary, 8 of 31
  species) + phylogeny; mean / sd in se(); tier D se inflated (se^2 + tau^2 / n_co_pops); body
  size, stage gap, climate, development mode and age at maturity left out; check fit uses the
  share of swabs in co-sampled events (load definition for load); same-condition contrasts from
  a fixed-species null model in `04`.
- 2026-11-27: same-condition prevalence response = binomial model on co-sampled events' counts
  (`04`), replacing the empirical logits, which the Haldane ceiling compressed (Mantel-Haenszel
  in between). Binomial close to stage 1 for most species; *R. muscosa* (0.30 vs 1.29) a real
  exception. Stage 1 stays on all units (Same-condition prevalence estimators). The empirical
  version stays in `05` as a labelled comparison fit.
- 2026-11-27: predictive model robustness (Downstream models): the extended-larval effect holds
  in every leave-one-out fit (not driven by *A. mavortium*; *A. canorus* most influential) and
  keeps its direction, at ~40-55% size, on same-condition contrasts (binomial prevalence +0.55,
  pd 0.91). Synchrony stays a check, not a main covariate (partly caused by life history);
  sensitivity fit without the 11 time-segregated species added.
- 2026-11-27: predictive model checks run (Downstream models): without the time-segregated
  species the extended-larval effect gets larger (prevalence +1.70, load +1.64), so it does not
  rest on their realized contrasts; raw phylogenetic signal of the contrast informed (H2 0.96-0.99
  without traits) and largely taken up by the traits; total prevalence - load correlation 0.51
  (pd 0.97); within-species estimation errors uncorrelated; phylogeny adds no clear predictive
  value once traits are in.
- 2026-11-27: stage 1 power-scaling reviewed (`02`, exports `02_powerscale_all_priors.csv`,
  `02_powerscale_contrast_sd_prior.csv`). Contrast-SD prior alone: 32 of 39 mean contrasts
  < 0.05; the 7 above are mild (0.05-0.10; largest *R. muscosa* prevalence 0.10, the contrast
  with large between-unit variation). So the exponential(2) scale is kept
  without refits. Contrast SDs: 69 of 73 prior-sensitive, tier A less so (How to read the
  results). All priors together: load mean contrasts clean in 26 of 31 (flags = wide tier D
  posteriors and *R. pipiens*); prevalence flagged in 18 of 32 (0.05-0.21; largest
  *R. luteiventris* 3.20 +/- 1.15), not from the contrast-SD prior; split by prior part added
  (`02` "Which prior moves the mean contrast?").
- 2026-11-27: prior split run (`02_powerscale_prior_split.csv`; all pareto k <= 0.65). The
  prevalence flags come mainly from the contrast prior itself (normal(0, 2)); intercept and
  nuisance priors move almost nothing (1 of 63 contrasts > 0.05). 49 of 63 mean contrasts shift
  < 0.2 posterior SD under every prior part (a 95% interval is ~4 SD). Larger shifts are all
  shrinkage toward 0: *R. luteiventris* prevalence (tier D, contrast prior, +/- 0.66 SD;
  prior-shaped, reported as such), *A. mavortium* load (0.43), *R. muscosa* prevalence
  (contrast-SD prior, 0.45), and the large negative prevalence contrasts of *B. faber*,
  *P. regilla*, *R. pipiens*, *P. crucifer* (0.25-0.39). Shrinkage at both ends narrows the
  extended vs other gap, so the extended-larval slope in `05` is conservative with respect to
  the stage 1 priors. No refits: the reweighted posteriors already show the looser-prior answer
  and no fit failed computationally.

- 2026-11-27: manuscript figures and tables re-pointed from m11g to the contrast exports
  (`size-bd-dynamics-manuscript/build_intermediates.Rmd`, captions in `main_text.qmd`; text not
  revised). Species contrasts (cascade, scatters, tree maps, combined rank, contrast table) from
  `contrast_03_a`, tier D drawn as open symbols; phylogenetic signal table and trait figure from
  `contrast_05_b` / `contrast_05_a` (main fit, 50 / 95% intervals); population figures replaced
  by per-population contrasts (`contrast_03_c`) and contrast SDs by level (`contrast_03_b`);
  weather and variance-component figures removed. Data summary table, sex check and seasonal
  size structure restricted to the 31 contrast species (the six m11g-only species dropped).
  Main-text contrast figure = contrasts on the phylogeny (posterior medians, 50 / 95%, support,
  tier D open, extended larval period marked), replacing the cascade (moved to the supplement,
  ranked) and the contMap trees (ancestral states reconstructed from medians, ignoring
  uncertainty). Same-condition estimates left out of the manuscript figures for now. m11g
  consistency check kept in the `03` code, not reported.

- 2026-11-27: GAM option 1 written as `06_gam_modeling.qmd` / `07_gam_analysis.Rmd` in this
  folder (shared event definition, flags and priors; `size_bd_gam/02`-`03` kept until retired).
  Matches each species' stage 1 model except for metamorphs and the SVL smooth: nuisance
  intercepts and their R2 / R3 flags from `01_contrast_species.csv`, stage 1 nuisance priors
  (smooth terms at brms defaults), no climate terms or m11g prior. The `m3` stage-specific site and
  site-year intercepts dropped (a step at the SVL cutoff; stage 1's Q2-Q3). Species: >= 100
  swabs of each stage in the stage 1 data, set post hoc to describe the existing 14 (>= 130 vs
  <= 97 for the rest). A minimum of co-sampled events was considered and rejected: with random
  event intercepts, between-event comparisons are down-weighted, not discarded, so a species'
  curve is about as informed as its stage 1 contrast (*P. crucifer*: 1 co-sampled event, strong
  stage 1 prevalence contrast); tier and flags are carried in `06_gam_species.csv` instead.
  Fits saved as `models/size_bd_contrast_gam/gam_m4_<species>.rds` (moved there 2026-11-28, where the cluster copies land), without LOO (no model comparison). Builders and
  run settings in `gam_model_functions.R`, copied into `r-brms-contained/size_bd_contrast_gam_modeling.R`
  for cluster fits (one species per array task; resource groups provisional, from the stage 1
  fits of the same species, until the timing test in `06`).
- 2026-11-28: questions reorganized to match the analysis as built (Questions). Old Q2-Q5
  (contrast SD per level, variance shares) merged into Q2 "Variation"; old Q6 -> Q3; old Q7 ->
  Q4; old Q8 (site climate) and Q9 (conditions through time) merged into Q5 "Environment",
  asked at the levels of Q2, environment screen only (option B moderation fits not part of it);
  new Q6 for the GAM (finer size resolution, in the study purpose but not in the earlier list).
  Seasonal models (`size_bd_season/`) out of scope. Two descriptive context pieces added as
  non-questions (across-species trait correlations; within-species stage x season x environment
  x effort, lag windows not related to Bd), planned as `08`. Earlier log entries keep the old
  numbering.
- 2026-11-29: context descriptives written as `08` (all 31 included species). Lag windows 1, 7,
  10, 14, 30, 60, 90, 180, 365 days, computed from the daily CHIRPS / CHIRTS cache (no new
  download: 366 days of history before each cell's first swab, no window misses a day). Stage
  separation uses `stage_climate_balance()` (the 01 SMD) for season day, weather windows and event
  size. Adult body size = median SVL of sampled adults (the README's r = 0.71 had no script).
  Region = country, USA split at 100 W.
- 2026-11-29: manuscript plan per question (Manuscript plan). Q1: cascade plots in the main
  text, contrasts on the phylogeny to the supplement (reverses the 2026-11-27 placement);
  *A. canorus* tier A sensitivity not reported. Q2: figure labels "informed" / "mostly prior"
  from the power-scaling diagnosis instead of contraction >= 0.5 (contraction labelled
  *R. muscosa*'s data-dominated load SDs as mostly prior); SD ratio and sign consistency
  included; resilience-trajectory classes not used. Q3: supplement table of all correlations,
  results text names those with 95% intervals excluding 0; comparison *R. sierrae* vs
  *R. cascadae* (both tier A; *R. pipiens*, tier B / C with prior-shaped correlations, dropped).
  Q4: one H2 / correlation / slope table, phylogeny-only and phylogeny + traits side by side;
  LOO and robustness in the text; `08` correlation matrix and tree to the supplement. Q5: to be
  revisited, per species rather than pooled across species. Supplement additions: cutoff
  bootstrap, typical-site stage levels, sex composition, SVL by season heatmap.
- 2026-11-29: Q5 drafted as `09_environment_patterns.Rmd`: per-species pattern map with the
  confounders side by side, tier A/A breakdown of season vs temperature beyond season, concept
  diagram. Built from `03`'s unit contrasts and intercepts (no refit). Minimum units for a cell =
  the tier rule's counts (>= 10 events, >= 5 site-years in groups with >= 2 units). Within-site
  comparisons in the tier A/A part because few co-sampled events share a site-year
  (*R. muscosa* load 2 of 24, *R. sierrae* 44 of 134); temperature anomaly from a within-data
  seasonal curve per species (site offset + smooth of season day), fit on weather only. The pooled
  environment screen (`04`) is set aside as the Q5 answer.
- 2026-11-29: Q5 presentation simplified to the `08` B4 season tracks (six species, raw Bd by
  stage, no metamorphs, month axis); `09` kept as exploratory, not for the manuscript. Species
  as regional pairs (confounded | separable): *P. crucifer* | *R. clamitans*,
  *L. warszewitschii* | *S. flotator*, *A. canorus* | *R. sierrae* (replacing *R. pipiens*,
  *R. muscosa*, *R. cascadae*).
- 2026-11-30: contrast SD labels in `03` (`sd_label`), three classes replacing the binary
  "informed" (contraction >= 0.5): **data-dominated** (power-scaling prior CJS < 0.05, from
  `02_powerscale_contrast_sd_prior.csv`; 4 of 73: *R. sierrae* load event, load site, prevalence
  event; *R. muscosa* load site-year), **narrowed, prior-sensitive** (CJS >= 0.05, contraction
  >= 0.5; 37), **mostly prior** (32). The two diagnostics ask different questions (does the
  posterior follow the prior? did the data narrow it?); most narrowed SDs are small ones where
  the data rule out large values and the prior's mass near 0 sets the exact size. The tier D
  tau stays on contraction (`sd_narrowed`): a power-scaling tau would rest on one load site SD
  (*R. sierrae*, 0.86) and none for prevalence; `05`'s inputs are unchanged. A tau sensitivity
  table (`03`, "Predictive model responses") gives the tier D se / sd at tau = used (load 0.27,
  prevalence 0.24), the prior median (0.35) and the prior 95% quantile (1.5, a ceiling):
  inflation at most 1.09 / 1.15 / 2.65 (*A. canorus* load). Two "mostly prior" SDs sit well above
  the prior median, wide and prior-sensitive (*R. muscosa* load site 1.29 [0.44, 2.06], CJS 0.086;
  *R. sierrae* prevalence site-year 1.35 [0.20, 1.96], CJS 0.074): contraction misses SDs pushed
  above the prior; read them from their intervals. Correction: the Manuscript plan had both
  *R. muscosa* load SDs as data-dominated; only site-year is.
- 2026-11-30: manuscript data descriptives moved from `size_bd_unified/03` to `03` ("Data
  descriptives (manuscript)"), restricted to the contrast species: species and project summaries,
  sex composition check (modeled sign now from the contrast models' mean contrasts, not m11g;
  flags unchanged), sample-level model data, pruned tree. Counts identical to the unified export
  for these species. Cutoff sensitivity moved as `th_sensitivity_analysis.Rmd`, naive sweep only:
  the contrast models were fit at the main cutoff only, and refitting them at other cutoffs was
  not done (would need a decision; ask before any refit). The manuscript reads only
  `contrast_*` exports.
- 2026-11-30: population-year kept as calendar year (checked for the Panama and Brazil species,
  10 species, 3982 swabs). Brazil: swabs September - November only. Panama: the gap between a
  population's last swab of one year and its first of the next is >= 102 days (median 366); no
  bout (dates within 60 days) spans the new year. A season-based year (from the species'
  `origin_doy`) would move only mid-January 2016 surveys (104 swabs, 7 species; mostly
  rio_marta and miguel_de_la_borda), which sit about 170-205 days from the nearest survey on
  either side, so neither year fits them better. Effect: *S. flotator* 58 -> 59 population-years,
  *C. panamansis* co-sampled load population-years 9 -> 10; no tier changes. Events never cross
  the new year (see `contrast_data_functions.R`).
- 2026-11-30: SVL cutoff sensitivity added (`th_svl_sensitivity.Rmd`), naive like the Bd cutoff
  sweep: no refits. Design fixed before any results: cutoff at 0.80-1.20 x each species'
  literature value in steps of 0.05 (relative, since cutoffs span 10.8-95 mm; 0.8-1.2 as a
  typical spread of literature maturity sizes); a class needs >= 20 swabs (inclusion rule; load
  also >= 3 positives); matched version within population-years with >= 3 swabs (positives) of
  each class and >= 3 such population-years (the sex check's thresholds); load as the mean
  positive log(copies / SVL) (mean, so it sums per population-year); bootstrap of individuals
  within species x literature-cutoff class, 500 replicates. The three field-label species
  (*A. mavortium*, *N. viridescens*, *R. luteiventris*) have no cutoff and are left out.
- 2026-12-11: ROPE for species mean contrasts (Definitions, "Practical relevance"), fixed
  before any labels were computed. Load +/- 0.52 ln (0.5 x swab-to-swab replicate SD of 0.45
  log10, flat above 100 copies per swab; chosen over 1.0 x the extract replicate SD, 0.29 log10,
  because each data point is one swab and carries the whole swab-to-swab noise). Prevalence
  +/- 5 pp at a typical site, per draw (chosen over +/- 0.18 log OR, Kruschke's default, whose
  meaning shifts with baseline prevalence; and over a detection-agreement anchor, since
  positive / negative agreement between replicate swabs depends strongly on load). One load ROPE
  for all species because the replicate SD is flat over the analysis' load range; a
  species-specific load ROPE would follow only if it were not. Labels strong / weak / negligible
  / unresolved; sensitivity at 0.25 x / 1.0 x (load) and 2.5 / 10 pp (prevalence). pd and
  0-based support kept for direction; correlations, slopes and SDs unchanged. Cascade plots:
  load ROPE as one band; prevalence ROPE as a per-species segment on the odds ratio axis
  (option a, over no band or a percentage-point axis, which would break the odds ratio scale
  shared with the scatter and phylogeny figures).
- 2026-12-11 (later the same day): prevalence ROPE switched from +/- 5 pp to +/- 0.18 log odds
  ratio (odds ratio 0.84-1.20; Kruschke's default, half / double as sensitivity). Made after the
  pp labels had been computed and looked at, so stated here: the reason is the framing, not the
  labels. The pp ROPE judged absolute differences in how many animals test positive; the
  questions about susceptibility (resistance / tolerance) are about the per-animal odds, which
  carry over across baselines and are less tied to lab differences in absolute prevalence, and
  the odds scale matches the relative (fold) load ROPE. Prompted by *Boana faber* (log OR -1.81,
  only -5.6 pp: unresolved under pp). The pp labels are kept as a secondary column
  (`rope_label_pp`) so the switch can be seen. Under pp (main fits): prevalence 6 / 5 strong
  (subadults / adults higher), 2 / 1 weak, 0 negligible, 17 unresolved. Display simplified: one
  prevalence band, replacing the per-species segments (option a above).

- 2026-12-11: decoupling from `size_bd_unified/`, `size_bd_season/`, `size_bd_gam/` ("Files and
  run order", "Decoupling"). Decisions: (1) repo-level `data/`, the weather cache and the
  database stay shared inputs; (2) data pipelines are ported with a reproduction check, the
  existing model data kept as a frozen input if not reproducible (no refit); (3) IUCN habitat
  metrics ported; first planned as a frozen output, but a re-query reproduced the values, so the
  output is instead one tracked file (`inputs/iucn_habitat_metrics.csv`; a later re-query shows
  as a git diff) and the query runs only on request (token, rate limits); (4) the m11g and
  seasonal-model consistency sections of `03` are dropped (both models retired; the m11g
  agreement was checked when the contrast models replaced it); (5) `size_bd_contrast/
  svl_stage_cutoffs.R` is the source of truth for the stage rules, the `size_bd_unified` copy
  frozen. Phases 1 (helper code) and 2 (phylogeny, site climate, habitat, season origins) done
  the same day; phases 3-6 also, and the independence test passed (README "Decoupling"): the
  workflow now runs with the other three folders absent.
- 2026-12-11: model data ported (decoupling phase 3, `00a` / `00b`). The original picked one
  qPCR result per RIBBiTR swab and one swab per capture at random inside the database, where the
  seed was not honoured, so a rebuild did not reproduce the data the fits used (README
  "Decoupling", phase 3 row). Picks made reproducible. First chosen: the latest qPCR run and the
  first swab by `sample_name`. Replaced the same day by a **seeded random pick** for both (sort
  on md5 of `result_id` / the swab's `sample_id` with a fixed salt, `pick_salt` in `00a`), after
  the latest-run rebuild showed later MLRG runs read systematically higher (1,025 swabs changed,
  median +0.18 log10, mean +0.32): a run-order rule shifts loads in one direction, a random
  pick keeps the original (random) design and leaves differences between runs as noise. The
  switch was made on that shift, not on contrast results (none were looked at). Why MLRG
  reruns read higher (standard, assay, extraction) is not examined here. One result per swab
  kept (not a mean of runs), so every source carries single-result swab noise, as the load ROPE
  assumes. Until the
  refit, the analysis reads the frozen 2026-11-12 data (decision 2); **refit all contrast
  models on the deterministic data before publication** (not immediately; then switch the
  readers and the cluster `DATA_FILE` to `00b_model_data.RData`).
- 2026-12-11: GAM data ported (decoupling phase 4, `00f1` / `00f2`). The original used the same
  random in-database picks, so the same seeded hash pick (same salt) is used, and the current
  GAM fits' data is frozen (`00f2_gam_data_2026-11-15.RData`, read by `06`) until the GAM refit
  before publication, together with the contrast refit.
- 2026-12-15: load between-population share counted on the load part's own data (Contrast
  levels). Until now the 25% rule used one species-level share for both parts: all swabs in
  prevalence co-sampled populations. The load part is fit to *Bd*-positive swabs only, and its
  other rules already count positives (load co-sampling, R2, R3), so its share is now the
  positive swabs in load co-sampled populations (`pct_pos_in_co_load`, `count_co_units()`).
  A correction of the rule's definition to its purpose (no contrast SD when a part rests mostly
  on single-stage populations, where intercept and contrast deviations cannot be told apart),
  not a response to an uninformed or failed fit; decided before refitting. Checked on all
  species: one part changes, *P. crucifer* load C -> D (58.2% on the old share, 21.8% on
  positives; 256 adult and 10 subadult positives, 6 load co-sampled populations; its load
  population SD was 0.28 [0.01, 1.26], prior-sensitive, CJS 0.25). The intermediate definition
  (all swabs in load co-sampled populations, 26.9%) would not have moved it. *S. holbrookii*
  load (already D) changes its D reason from few co-sampled sites to between-population (0%).
  Consequences: refit *P. crucifer* (local); re-run `01` (jobs file), `03` (load tier D tau
  loses *P. crucifer*'s narrowed site SD: 0.269 -> 0.260; *P. crucifer* load se inflated with
  n_co_pops = 6) and `05` (all fits refit on the changed responses). The cluster script reads
  the tiers from the jobs file, so it needs no code change. Manuscript: tier table caption.
- 2026-12-15: predictive model trait screen and alternatives specified before fitting
  (Downstream models, "Trait screen and alternative models"): 8 single-trait fits (S1-S8) and 3
  alternatives to the main model (B1 body size for habitat breadth, B2 + body size, B3 + bio1).
  LOO reported as description, not used to select; the main model stays the main result.
  Reason: the main model's exclusions rested on reasoning only (correlation, region
  entanglement); these fits show the data behind them without the bias of post-hoc selection.
  To be fitted in `05` after the *P. crucifer* refit (its inputs change).
- 2026-12-15: `05` aligned with the reported fits. Removed: the check fit (co-sampling share as a
  covariate; slope ~0 in 2026-11-27, and the same-condition and no-time-segregated fits answer
  the same question more directly) and the same-condition fit on the empirical prevalence logits
  (replaced estimator; its effect is in `04`), with the superseded signal summary
  (`05_predictive_signal.csv`) and the comparison plot that used them. Kept and added to the
  manuscript plan: the ordinal fit, as the sensitivity on the 12-month extended-larval cutoff.
  *R. luteiventris* left out of the body-size fits (S4, B1, B2), with reference fits on the same
  30 species for LOO. New exports: `05_predictive_screen_*`, `05_predictive_alternatives_slopes.csv`,
  `contrast_05_e_screen_loo.csv`; `contrast_05_a` gains the screen and alternative draws.
- 2026-12-15: `05` rerun (after the *P. crucifer* load tier change) with the trait screen and
  alternatives (Downstream models, "Results"). Main slopes moved by <= 0.02. Screen: extended
  larval period and habitat breadth are weaker alone than together (suppression); body size and
  temperature seasonality are not separable from habitat breadth; bio15 is the strongest single
  trait but sorts the species by region, so it is reported as a region signal (western US
  species have larger contrasts), per the reading rule fixed before fitting; no post-hoc region
  fit. Alternatives: the extended-larval slope is robust to body size and bio1; the habitat-breadth
  slope is robust to body size for load, partly shared with it for prevalence. LOO: no fit better
  than its reference by >= 2 se. `05_predictive_signal.csv` is no longer written (the copy of
  2026-11-27 is stale).
- 2026-12-15 (later): post-hoc exploratory fit P1 added to `05` (section "Post hoc: region
  (bio15)"): main + bio15, as a marker of the western US region, to ask whether the region signal
  of the screen holds beyond the main traits. Chosen after seeing the screen, so it is reported
  as post hoc and exploratory (its pd overstates the evidence), kept apart from the pre-specified
  outputs (`05_predictive_posthoc_*`), with LOO against main as description. Revises "no
  post-hoc region fit" from the entry above.
- 2026-12-15: H2 prior described as U-shaped, not "roughly uniform" (Downstream models,
  phylogenetic structure): with both sds exponential(1), H2 depends only on their ratio and puts
  25% of its mass below 0.1 and 25% above 0.9. The reading (informed without traits, prior-like
  with traits) is unchanged.
- 2026-12-15: `03` reprocessed with `refresh = TRUE` (its cache predated the *P. crucifer* refit,
  so `03` outputs and `03_predictive_responses.csv` still held the old tier C load fit), then
  `05` rerun. Numbers updated (Downstream models, "Results"); main slopes within 0.02 of the
  earlier rerun. The screen's loo now shows several single-trait fits worse than phylogeny only
  by >= 2 se (small differences, small se); none better. P1 results added.
- 2026-12-16: Q3 restated as subadult sd / adult sd per level (`03` "Summaries",
  `age_sd_ratio`; derived from cached draws, no refit), a readable equivalent of the intercept -
  contrast correlation. *R. cascadae* described as uninformed on Q3 (intervals span most of the
  LKJ(2) prior), not as "correlations near 0".
- 2026-12-16: Q5 anomaly test planned and written (`10_contrast_weather_anomaly.Rmd`; Downstream
  models, "Weather anomalies"): season removed by day-of-year normals, the comparison is between
  years (and events) of the same population at the same time of year. Windows (the model data's
  two), normal (3 harmonics + product offset, cached years), targets, unit minimums and the
  reading rule fixed before the run. No refit; option B stays on hold unless this shows a signal.
- 2026-12-16 (later): `10` revised after its first run, from the pre-checks and a weather-only
  check of the normal, not from the slopes (none met the rule; one intercept did):
  - CHIRTS and CHIRTS-ERA5 treated as one series (stated assumption; step median +0.52 deg C, a
    diagnostic). The source offset, and dropping cells with < 1 year on one side of the 2017
    switch, had removed every *R. clamitans* cell and 27 of 149 cells.
  - the anomaly was not free of season (temperature vs day of year -0.33 to -0.41 within
    populations; precipitation vs day of year +0.46 to +0.51 within *R. sierrae* site-years).
    The 3-harmonic normal left monthly means off by up to 0.58 deg C over all cached days; 6
    harmonics bring every month within 0.09. Survey timing also appears to follow the weather,
    so day of year (centered within group) is added as covariate set `plus_doy`; a slope must
    meet the rule in both `main` and `plus_doy`.
  - pre-check bug fixed (temperature - year correlation was NA).
  - first-run readings, for the record: no contrast slope met the rule; *R. sierrae* between
    years an informative null (load temperature -0.03 [-0.31, 0.21] per deg C, R2 <= 0.08);
    nearest miss *R. muscosa* load precipitation +0.42 [-0.34, 1.40] (placebo share 0.051);
    *R. cascadae* load intercept lower in warmer years, -0.39 [-0.71, -0.09], placebo share 0.
- 2026-12-16 (rerun): `10` results recorded (Downstream models, "Weather anomalies"): no contrast
  slope meets the rule; *R. sierrae* between years an informative null; the first run's
  *R. sierrae* event slopes were timing (they shrink with day of year); *R. cascadae* load
  intercept lower in warmer years in every set. Q5 weather: one supporting sentence plus a
  supplement figure. Option 2 (anomaly comparison in `04`) chosen as the independent check
  (empirical contrasts, no shrinkage; same events as a raw refit, so the screen's +0.28 per deg C
  can be compared like for like); its reading rule fixed before the run. Option 3 not pursued.
  `10` now builds anomalies for every included species (per-event export for `04`) and draws the
  intercept slopes as a second figure.
- 2026-12-16 (option 2 run): anomaly comparison in `04` recorded (Downstream models, "Anomaly
  comparison"): the screen's load between-year temperature slope not reproduced with anomalies
  and day of year on the same events (+0.27 -> +0.03 per deg C), by the rule fixed before the
  run. The screen's Q5 weather reading marked superseded. Prevalence between-year precipitation
  (-0.12, pd 0.97) noted as a weak candidate, not a finding. Q5 sentence and supplement caption
  drafted in `main_text.qmd`; the `10` figures mark rule-meeting slopes at the panel edge.

- 2026-12-17: prior sensitivity table and scatter added to `03` ("Prior sensitivity: power-scaling
  and contraction"), from 02's saved power-scaling csvs and the cached draws (no refit). One row
  per job x part x parameter (mean contrast; site / site-year / event sd): posterior median and 95%
  interval, contraction, sensitivity to the parameter's own prior (`cjs_own`: the exponential(2)
  prior for an sd, the value behind `sd_label`; the normal stage_c prior for a mean contrast), and
  for mean contrasts the split by prior part, the largest median shift in posterior sds and
  pareto k; all-priors and likelihood sensitivity for every row. Mean contrast contraction is new
  (prior variance 4 prevalence, 9 load); it sits near 1 by construction, so the means are read
  from the cjs and shift columns. No label is defined for mean contrasts. The scatter (contraction
  x, own-prior sensitivity y, log) draws the `sd_label` rules as lines; labels: data-dominated sds,
  sds whose 95% interval lies above the prior median (the case contraction misses), means shifting
  >= 0.2 posterior sd (the 2026-11-27 cut). Exports `03_prior_sensitivity.csv`,
  `03_prior_sensitivity_scatter.png`, manuscript `contrast_03_i_prior_sensitivity.csv`.

- 2026-12-17 (run): `03` prior sensitivity results. The scatter's "data-dominated" region label
  was dropped (y = -Inf turns into NaN on the log scale); placed at y = 0 instead. SD label counts
  refreshed after the round 4 and *P. crucifer* refits: main fits 4 / 35 / 27 of 66
  (data-dominated / narrowed, prior-sensitive / mostly prior; the 2026-11-30 entry's 4 / 37 / 32 of
  73 predates them); the same four data-dominated SDs. Own-prior sensitivity by tier: A 0.016-0.19,
  B 0.11-0.38, C 0.22-0.42 (How to read the results updated). Mean contrasts: contraction median
  0.93 load / 0.92 prevalence (min ~0.40, tier D); own-prior CJS >= 0.05 in 3 of 30 load (all
  tier D) and 7 of 31 prevalence (largest *R. luteiventris* 0.19, *B. faber* 0.14); median shift
  >= 0.2 posterior sd in 3 load and 10 prevalence, the largest *R. luteiventris* 0.66; all
  pareto k <= 0.68. *R. catesbeiana* and *S. flotator* prevalence shift ~0.2 sd through the
  contrast-sd prior with own-prior CJS < 0.01. *A. canorus* tier A sensitivity fit: means robust
  (0.019 / 0.028), all six sds prior-sensitive (0.18-0.33).

- 2026-12-19: Q1 main-text figure is the cascade coloured by support for a direction (pd), and the
  results text uses the pd labels; the ROPE-coloured cascade moves to the supplement. The contrasts on
  the phylogeny are coloured by pd too, to match. Q1 asks about direction, and no contrast is negligible at the main ROPE widths. Labels (strong subadults / weak
  subadults / none or unresolved / weak adults / strong adults), pd: prevalence 7 / 5 / 9 / 5 / 5,
  load 12 / 5 / 7 / 6 / 0; ROPE: prevalence 6 / 4 / 13 / 3 / 5, load 6 / 10 / 9 / 5 / 0. The five
  strong adults-higher prevalence contrasts are the same under both. Legend for open
  symbols (manuscript and `03`) changed from "within-site comparison" / "between-population only (tier D)" to "Co-sampled
  populations: sufficient (tiers A-C) / limited (tier D)": the old label was wrong for most tier D
  contrasts (only 3 of 29, all load, have no co-sampled population). The manuscript says
  "population", not "site", except for physical locations (climate, weather).

- 2026-12-21: GAM curves also exported relative to each species' median adult SVL (`07`,
  `contrast_07_c_gam_svl_relative.parquet`: odds ratio / fold difference, differences taken within
  draws), for the manuscript's main GAM figure on shared axes; absolute curves move to its supplement.
  Reference = median adult SVL, not the SVL cutoff, where curves are often steep. No refit.
- 2026-12-21 (later the same day): trait screen (S1-S8), alternatives (B1-B3), post hoc P1 and the
  sensitivity fits (same-condition, matched, leave-one-out, without time-segregated, ordinal) moved
  to the unrestricted structure (correlated non-phylogenetic species effects), so they match the main
  pair; 25 fits at 2000 + 4000. Reading rules unchanged (fixed 2026-12-15), except that
  H2 in the screen is no longer read as the clade structure a trait takes up (not informed without
  traits, 1b). Set before running: every slope is compared with its restricted version
  (`05_predictive_restriction_check.csv`; flags: median shift >= 0.2 restricted posterior sds, changed
  support label), and the unrestricted slope is reported either way. Loo stays on the restricted
  fits, descriptive, not for the manuscript: with a species effect per observation the psis
  approximation is unreliable. Run the same day: main-model readings unchanged; 6 of 124 distinct slopes change
  support label, all in secondary fits ("Results"). Slopes sampled well in every fit (R-hat <= 1.002,
  bulk ess >= 2400); at most 16 divergences of 16,000 (matched fit). The species sds of S3 and S5 have
  R-hat 1.014 and 1.011, slightly over the 1.01 target; they are not reported.
- 2026-12-21: model 1b run (no divergences, R-hat ~1.01): by the rule set before fitting, H2 is not
  informed for either part (table under Downstream models, "Results"), so the claim that the contrast
  is phylogenetically structured is withdrawn. 1b was added after seeing model 2 vs 3; to be said when
  reported. Its H2 had a bulk ess of ~370-400, so the four main models (1, 1b,
  2, 3) are refit at 2000 + 4000, as stage 1 (new file names, suffix `_s4000`; the other fits stay at
  2000 + 2000). Result: same readings, every reported
  quantity with R-hat <= 1.004 and bulk ess >= 818 (lowest: 1b H2 prevalence); 1 divergence each in
  models 2 and 3 (of 16000 draws), none in 1 and 1b. Medians moved by <= 0.04, the most for H2 in 1b;
  Results table refreshed. Decided: main pair for the manuscript
  1b (no traits) and 3 (traits); 1 and 2 as restricted versions in the supplement table only. Figure and table in `build_intermediates.Rmd`.
- 2026-12-19: model 2 (main) vs model 3 (correlated non-phylogenetic species effects) compared
  parameter by parameter in `05` from the saved fits (`05_predictive_model_2_vs_3.csv`; flag: median
  shift >= 0.2 model 2 posterior sds, set beforehand). *Trait slopes*: same reading; largest shift
  prevalence habitat breadth -0.53 -> -0.48 (0.26 sd, pd 0.99 in both), extended larval period
  +1.42 -> +1.46 / +1.34 -> +1.35. *H2 with traits*: not robust, prevalence 0.89 [0.02, 1.00] ->
  0.51 [0.00, 1.00], load 0.78 [0.01, 1.00] -> 0.39 [0.00, 0.99]: the high medians in model 2 depend
  on phylogeny being its only route for prevalence - load covariance; the intervals span the prior in
  both. *Correlations*: phylogenetic 0.57 -> 0.37, non-phylogenetic 0.60 [-0.38, 0.94], total 0.39
  [-0.12, 0.88] implied by model 2 vs 0.51 [-0.02, 0.88]. The phylogeny only model has the
  same restriction, so its H2 (0.99 / 0.96) may depend on it too: model 1b (phylogeny + correlated
  species effects, no traits) added to `05` (result: 2026-12-21 entry). Reading rule set before fitting: the
  signal holds if the 95% interval of H2 in 1b lies above 0.5 (about the prior median), is weaker
  if only the 50% interval does, and is otherwise not informed.
- 2026-12-21: weather data and the Q5 weather analysis redesigned (after the 2026-12-16 `10` and
  `04` anomaly results). (a) Temperature from CHIRTS-ERA5 for all years (it runs from 1980), not
  CHIRTS to 2016 joined to CHIRTS-ERA5 from 2017: removes the join assumption. (b) Anomaly normals
  per grid cell over a fixed 1991-2020 period (standard climate normal), not each site's cached
  span: every cell gets a normal on the same baseline (before, 340 of 481 cells had < 3 cached
  years and their units were dropped: 513 events, 429 population-years). Streaming by spatial tile
  tested: ~1 GB and ~20 min per year on the UCSB VPN, values identical to the local 2017 file; off
  campus the CHC server rate-limits (HTTP 429). CHIRPS / CHIRTS monthly climatologies exist but do
  not fit day-of-year windows or the log transform, so normals stay computed here (6 harmonics).
  (c) Analysis: `11` (Downstream models, "Weather slopes per species") replaces the per-draw
  regressions of stage 1 contrasts in `10` and the anomaly comparison in `04`: simpler to present
  (one meta-regression per component), species chosen by a data rule rather than by name (the
  2026-12-16 targets leaned partly on stage 1 results), no shrinkage bias. Framed as an
  exploratory demonstration. Changed after seeing results, so: design fixed before the rerun,
  earlier results reported, no emphasis on the one weak earlier lead (prevalence, between-year
  precipitation). Data constraint: co-sampled events limit any design to 5 species (prevalence)
  and 3 (load).
- 2026-12-22: `10` and `11` (linear form) run on the 1991-2020 anomalies (results: Downstream
  models, "Weather slopes per species"). Against the 2026-12-16 anomalies: temperature r = 0.86
  in both periods, mean shift +0.72 deg C from 2017 (same product, so the normal alone: the
  sampling years were warm relative to 1991-2020) and +0.33 deg C before 2017; precipitation
  r = 0.96-0.98. A check of `11`'s residuals against day of year (run after the results, on the
  saved fits) showed that a straight line does not follow the season for *R. sierrae*: mean
  residual by thirds of the season, load -0.44 / +0.78 / -0.38 (se ~0.3), prevalence +0.08 /
  +0.44 / -0.02 (se ~0.2); flat for *R. cascadae* and *R. muscosa*; too few events to judge for
  *S. flotator*, *L. clamitans* and *R. muscosa* load. Anomalies correlate only weakly with day
  of year squared (|r| <= 0.25), so any bias in the weather slopes should be small. A quadratic
  day-of-year form was added and is reported alongside the linear one: the analyst had intended a
  curved seasonal term from the start (seasonal effects need not be monotone) but this was not in
  the written design, so it is recorded as added after the linear results. Both forms are
  reported; the weather slopes are compared between them. Note: within-population correlation of
  doy_c and doy2_c is -0.55 for *L. clamitans* prevalence and 0.37 for *S. flotator* (uneven
  sampling around the average date), so for those two the slope and curvature are partly
  entangled.
- 2026-12-22 (later): quadratic form run (results: Downstream models). Weather slopes barely
  move (<= 0.09 of the interval width; 3 labels change near the weak / none boundary), so the
  weather result does not depend on the seasonal form. *R. sierrae* load: rise, then plateau
  about 2 weeks after the average date. Figures: the main `11` figure shows the weather slopes
  only (both forms); the day-of-year terms move to a seasonal-curve figure, since they are
  controls here and `03` describes season. An absolute (overall infection) version was
  considered and not pursued: it would need a distinct model (stage-level response), as the
  contrast cancels anything shared by both stages.
- 2026-12-22 (later): day of year in `11` replaced by day of the season (days since each species'
  seasonal origin, `00g_season_origins.csv`, as in `03`). Found after the results, while
  preparing a month axis for the seasonal figure: calendar day of year starts on 1 January, so
  for *S. flotator* (Panama; origin day 81) a January event (rio_marta, day 14) sat as the
  earliest point of its population's season, ~160 days before its June events, instead of after
  the November - December events (sophia_stream, days 315 and 345). A specification error, not a
  choice made from results; the origin was fixed earlier from sampling gaps. Every other
  species has no events between its origin and 1 January, so its centered values are unchanged
  (checked: the load fits do not refit). Refit: the two prevalence fits. Two-window sampling
  remains a limit for *S. flotator*: a population's average date can fall between windows (rio_marta
  ~day 125, never sampled), and a quadratic cannot describe two seasons; with 13 events in 3
  populations its seasonal curve is not interpreted. The manuscript seasonal figure now has a month
  axis: each curve placed at the species' average sampling date, approximate since populations'
  average dates differ (sd ~10-25 days for the *Rana* species and *L. clamitans*, ~47 for
  *S. flotator*).
- 2026-12-22 (later): combined seasonal figure planned and drafted (manuscript placement open).
  Per component, columns = the `03` seasonal-curve species (prevalence 7, load 4), rows = `03`
  stage 1 curves (level of the contrast; natural spline per draw, pooled across populations,
  now exported as pointwise median and 50 / 95% bands from up to 1000 draws, with the event
  medians) and `11` quadratic curves (within population, relative to the average date, with the
  main linear model's line). Shared month axis per column, shared vertical span within a row,
  `*` on poorly informed curves (`03`: event sd mostly prior; `11`: seasonal terms flagged by
  power-scaling). No refits: `03`'s cached draws, `11`'s fits.
- 2026-12-22 (later): the combined figure's `11` row moved to the contrast's own scale (option B
  of three considered: re-centre `03` at the average date; add the intercept to `11`; make `03`
  within-population). The curve now adds the species intercept (`b_species`: with every
  covariate centred within population, the contrast at the average date and average weather for
  a typical population) to the seasonal terms, draw by draw, so 1 means no difference between
  stages in both rows. The linear line uses the linear fit's own intercept. Exported as `abs_*`
  columns in `contrast_11_b`; the relative columns stay for the standalone `11` season figure and
  the text. The bands widen with the intercept's uncertainty. The rows still differ in kind:
  `03` is pooled across populations (between-population timing mixed in, bands conditional on
  the sampled events), `11` is within population. Vertical span still shared within each row,
  not across rows (revisit after viewing).
- 2026-12-22 (later): with both rows on the contrast's own scale, the combined figure's y limits
  are now identical within each species column (the range of both rows' 95% bands), so the two
  routes compare directly per species; spans differ between columns (no longer shared within a
  row, so one wide panel, e.g. *R. muscosa* load, no longer compresses other species). The limits
  also cover the event points and the linear lines: with bands alone, 41 of 134 *R. sierrae* load
  points and 93 of 182 *R. sierrae* prevalence points sat at the panel edges.
- 2026-12-23: Q5 reworded from "Environment" to "Weather and season" (Questions; manuscript
  introduction), to match the analysis that answers it (`11`): within-species weather anomalies
  with time of year accounted for, plus the seasonal course. Long-term site climate, asked in the
  earlier version, is background only (`04`). A wording change made after the results were seen;
  no change to the analysis. Manuscript Q6 reworded to match the body-size model (GAM). The
  manuscript now names the models instead of numbering stages: age-class (stage 1; Q1-Q3),
  cross-species (predictive model; Q4), weather (`11`; Q5) and body-size (GAM; Q6). This README
  keeps "stage 1".
- 2026-12-23 (later): Q5 and Q6 swapped, so the questions follow the order of the manuscript
  methods and the most exploratory analysis comes last: Q5 = body size (GAM), Q6 = weather and
  season (`11`). Changed in this README (outside this log), the headers of `10` and `11`, and the
  manuscript introduction and model diagram. Earlier log entries keep the old numbering.
- 2026-12-24: restricted cross-species fits (models 1 and 2, and the restricted versions of the
  screen and sensitivity fits: phylogeny the only route for prevalence - load covariance) dropped
  from the manuscript, including the supplement. Revises the 2026-12-21 placement (supplement table
  only). Reason: Q4 is answered by 1b and 3 alone. The main-model trait slopes barely differ (shifts
  <= 0.04), and the finding that H2 is not informed rests on 1b and 3 matching the prior, not on the
  comparison. The restricted H2 (0.99 / 0.96 without traits) reflects the assumption, so presenting
  it invites misreading. `05` keeps the fits, their exports and the restriction check: the record of
  why the main model changed, and the source of the LOO and posterior predictive checks. Neither
  check carries over simply to the unrestricted fits: with a species effect per observation, psis-loo
  is unreliable and the predictive check passes almost by construction (comments in `05`).
- 2026-12-24 (later): ordinal larval-period fit read correctly. brms's monotonic coefficient is the
  average change per step (3 steps, D < R < M < E), not the total effect as described until now
  (+0.89 prevalence, +1.17 load). The last step, M to E, is the comparison closest to the main slope
  (+1.46 / +1.35) and is reported instead: +1.59 [0.83, 2.27] and +1.59 [0.51, 2.51]. The reading
  (robust to the 12-month cutoff) is unchanged. `05` derives it ("Ordinal larval period") and
  exports it, with the leave-one-out slopes, for the manuscript's sensitivity figure. No refits.
- 2026-12-24 (GAM methods review): manuscript section checked against the fits. Recorded here: the
  metamorph definition mismatch with stage 1 (*R. sierrae*, *R. muscosa*) and the wiggliness prior
  scales, which are not 2.5 for every species (Downstream models). Fit health (`06_gam_fit_health.csv`):
  R-hat <= 1.011; 0-45 divergences of 8,000 (13 of 14 species have some; most in *L. chiricahuensis* 45 and
  *S. flotator* 42); one *R. sierrae* chain at maximum treedepth in every draw. Wiggliness SDs are
  prior-sensitive in 27 of 28 cases, so the curves are read for overall direction, not fine bends. Now stated
  in the manuscript. Proposed for the refit: adapt_delta 0.99 (Refit before publication). No refits.
- 2026-12-24 (positives rule): one definition of a load co-sampled event everywhere, >= 5 swabs and
  >= 1 positive swab of each stage (`min_pos_unit`). `04` and `11` required >= 2, one more than the tier
  rule, so "co-sampled" meant two things in the manuscript. Raising the tier rule to 2 instead was
  considered: from counts only, it would move the load tier of *H. phyllodes* and *R. pipiens* from C to
  D and need stage 1 refits. Lowering to 1 keeps stage 1 as it is. A stage mean from one positive is
  noisy, but the se uses the species' pooled sd, so the event gets little weight. Decided for
  consistency, from definitions and counts, but after the results under >= 2 were known: `11` therefore
  tabulates the earlier species' slopes under both rules (`11_positives_rule_compare.csv`; earlier
  slopes kept in `11_weather_species_slopes_min2pos.csv`). Effect on the events used: `11` load 168 -> 215
  (34 -> 42 populations; *L. clamitans* joins with 13); `04` load 229 -> 278, same 15 species.
  Refits: `11` load (2), `04` load (4), `05` same-condition (2). Unchanged: stage 1, every prevalence fit,
  every other `05` fit. The `04` anomaly comparison (superseded by `11`) is now skipped by default
  (`run_anomaly_comparison`). Rerun and reviewed the same day, no conclusion
  changes: `11` ("Weather slopes per species"), `05` (same-condition column of the main results table;
  extended larval period, load +0.73 -> +0.75), `04` (load between-year temperature +0.28 -> +0.31
  [0.12, 0.49], raw lags, still superseded for weather). The `04` screen and anomaly results in
  "Environment and the contrast" are otherwise left as run under >= 2.

## Open questions

- Load co-sampling uses >= 1 positive of each stage; a stricter positive count may better match
  how much a unit informs the load contrast. (2026-12-24: kept at >= 1 and applied everywhere; >= 2
  gave the same weather conclusions, decision log.)
- R3: whether species with a constant sigma combine data sources with different measurement
  precision (`project`) has not been checked.
- Predictive model inputs written (to run: `01`, `03`, `04`): load-definition co-sampling share
  (`count_co_units()`, `01`); `03_predictive_responses.csv` (species mean / sd of the mean
  contrast, tier D-inflated se, skewness, half-eye plot); `04_same_condition_species_contrasts.csv`
  (fixed-species null model; the random-effect version would pool twice), with a half-eye
  check. Inputs run 2026-11-26: no skewed posteriors (|skew| <= 0.42), so mean / sd suffice;
  tier D inflation small (<= 9%). Three load tier D species have 0 co-sampled load populations
  (*S. sila*, *A. mavortium*, *S. holbrookii*): their load contrasts rest entirely on
  between-population comparisons. Model script: `05_contrast_predictive_model.qmd` (written).
- *H. phyllodes* larval habitat coded D in `data/species_notes_2026-11-26.csv` (stream tadpoles:
  probably A); not used in the model.
- Predictive model: settle the wording of the results (provisional reading in Downstream
  models). Manuscript exports (`contrast_05_*`) and figures enabled 2026-11-27. Optional: prior sensitivity of
  the extended-larval slope (`powerscale_sequence`), since it showed a mild prior-likelihood
  conflict (the prior pulls it in); a simulation of the achievable precision of the residual
  phylogenetic signal (31 species, these se's, this tree).
- *R. muscosa*: its stage 1 prevalence contrast (1.29) is mostly realized (same-condition 0.30 by
  the binomial model, 0.42 Mantel-Haenszel, 0.48 empirical), although its weather is balanced.
  A species-level look at which single-stage events, sites or years carry its subadult signal
  would help its interpretation (*R. muscosa* vs *R. sierrae* is a focal comparison).
- Per-species moderation fits (option B): on hold. If revisited: weather only, tier A parts.
- Potential-bias measure (imbalance x the species' climate slope for overall infection), if any
  imbalanced species becomes central to the paper.
- Climatology / anomaly split, needed only for a weather interpretation.
- GAM (`06`, `07`): all 14 fits run and the manuscript reads `contrast_07_*` (2026-11-30;
  *R. sierrae* max treedepth note in the Manuscript to-do, Q5). Left: *A. americanus* (97 adults)
  can be added if the discussion needs more *Anaxyrus*; retire `size_bd_gam/02`-`03`.
- Check *C. panamansis* development mode in `iucn_habitat_metrics.csv` (probably larval; moot
  for the predictive model, which drops development mode).
- Manuscript methods / results / discussion text still describes m11g (figures and captions
  re-pointed 2026-11-27; text to be revised by the authors once the analysis is final).
- Context descriptives (`08`): written 2026-11-29; A1 / A3 (tree, correlation matrix) go to
  the supplement (Q4), B1 / B3 candidates for Q6.

Refit before publication (one pass, not now; collects the decisions of 2026-12-11, 2026-12-21
and 2026-12-22; the matching items in the Manuscript to-do below point here):

1. Data: model data from the reproducible picks (`00a` seeded hash pick; decision log 2026-12-11).
2. Weather (decision log 2026-12-21): CHIRTS-ERA5 temperature for all years (no CHIRTS /
   CHIRTS-ERA5 join); anomaly normals per grid cell over 1991-2020 (6 harmonics, kept fixed).
3. Precipitation (2026-12-22): switch CHIRPS v2.0 (GEE `UCSB-CHG/CHIRPS/DAILY`, used by every
   current fit) to CHIRPS v3, daily `UCSB-CHC/CHIRPS/V3/DAILY_RNL` (5-day totals split into days
   with ERA5, the same reanalysis as the temperature). Change the collection in
   `python/environmental_timeseries_pull/gee_chirps_chirts_pull.py` (check the band name), re-pull
   all 481 cells from 1991 to the last sampling date. v3 adds gauge undercatch correction (higher
   values), ~4x the station sources and more normals; the anomalies are relative to the same
   product's normals, so a level shift mostly cancels, but day-to-day anomalies can change where
   v3 adds stations (likely more in Panama than the Sierra Nevada). Manuscript: "CHIRPS v3",
   swap the CHIRPS citation (`funk2015` describes v2.0).
4. Rebuild: `00b` and `00f2` (switch readers from the frozen `00b_model_data_2026-11-12.RData`
   and `00f2_gam_data_2026-11-15.RData`), `08`, `09`, `10`.
5. Refit: stage 1 (`03` cluster jobs), `05`, the GAMs (`06`), `11` (all four fits: every one
   takes precipitation), `04` only if still needed; then `07`, `03` exports and
   `build_intermediates.Rmd`.
   For the GAMs, proposed 2026-12-24, to decide before the refit: adapt_delta 0.95 -> 0.99
   (`gam_model_functions.R` and its cluster copy), for the divergences; check the treedepth of
   *R. sierrae* (one chain at the maximum of 12); and whether to align the *R. sierrae* /
   *R. muscosa* metamorph definition with stage 1. Update the convergence numbers in the manuscript.
6. Check what moved against the current results; update the manuscript numbers, the methods
   (data sources, versions, access dates) and this README's results entries.

Manuscript to-do (from the Manuscript plan, 2026-11-29):

- [x] Positives rule (decision log 2026-12-24; done the same day): rerun `04`, `05`, `11`, then `build_intermediates.Rmd`;
  review; update the Q4 same-condition and Q6 results in this README and the manuscript numbers
  (event, population and species counts, 16 -> 18 weather slopes, load slopes, captions)
- [ ] Before publication (see "Refit before publication" above): refit the contrast models on the reproducible model data (`00a`
  seeded picks, decision log 2026-12-11), switch the readers from `00b_model_data_2026-11-12.RData` to
  `00b_model_data.RData`, re-run 03 onward and check what moved; likewise refit the GAMs on
  `00f2_gam_data.RData` (switch `06` from `00f2_gam_data_2026-11-15.RData`)
- [ ] Weather data (now, 2026-12-21; decision log): `update_env_cache.py` pulls with both
  registries and `--reference-period 1991-01-01 2020-12-31` (CHIRTS-ERA5 streamed overnight on
  the UCSB VPN; CHIRPS from GEE). Code switched to CHIRTS-ERA5 only (commit 4505b16). Do not rerun
  `00b`, `00f2` or `08` before the pulls finish (pre-2017 temperatures would be missing).
- [x] `10`: rewritten 2026-12-21 (1991-2020 normals, anomalies only; regressions retired); run
  2026-12-22, all 481 cells and 4167 events usable. `04`'s anomaly comparison reads the new `10_anomaly_events.csv` and would
  refit on a rerun (superseded by `11`; leave it as run on 2026-12-16 unless needed).
- [x] `11`: both forms run 2026-12-22 and reviewed (Downstream models). Day of the season since
  2026-12-22 (decision log): re-render `11` to refit the two prevalence fits (linear and
  quadratic; the load fits are unchanged and load from file), review the *S. flotator* and
  prevalence numbers, then re-render `build_intermediates.Rmd` and update the prevalence numbers
  in the manuscript text (results: *R. muscosa* temperature, *A. cascadae* precipitation,
  *R. sierrae* prevalence season; methods: "day of the season"). Done 2026-12-22: prevalence
  fits refit and reviewed, manuscript text updated.
- [x] Combined seasonal figure (2026-12-22; `build_intermediates.Rmd`, "season_combined"; one
  figure per component: stage 1 curves from `03` above, `11` within-population curves below):
  re-render `03` (export chunks only, refresh = FALSE) for `contrast_03_j_season_curves.parquet`
  and `contrast_03_k_season_events.csv`, and `11` for the linear seasonal line and prior flags in
  `contrast_11_b`; then decide its place in the manuscript. The `fig-weather-season` caption
  wrongly calls the *S. flotator* curve prior-sensitive: only *R. muscosa* load's seasonal terms
  are flagged (its *S. flotator* flags are on weather slopes). Done 2026-12-22: exports run,
  figures reviewed (both rows on the contrast's scale, y limits shared within a species column),
  placed in the supplement as `fig-season-combined-prevalence` / `-load`, replacing
  `fig-weather-season` (and with it the wrong caption); forest plot gained the
  day-of-the-season and curvature columns; manuscript methods, results and captions updated.
- [ ] Housekeeping: stale 2026-12-16 outputs of the old `10` (`10_anomaly_slopes.csv`,
  `10_anomaly_prechecks.csv`, figures `10_anomaly_slopes.png`, `10_anomaly_scatter.png`,
  `10_anomaly_intercept_slopes.png`) to remove or archive; `contrast_10_a_weather_anomaly_slopes.csv`
  and `11_weather_species_season.png` in the manuscript resources are no longer read.
- [ ] Before publication (see "Refit before publication" above): rerun everything that reads the weather data together with the
  reproducible-data refit above: `00b`, `00f2`, `08`, `09`, `10`, `11`, `04`, and the stage 1,
  `05` and GAM fits; then `07` and `build_intermediates.Rmd`.

- [x] Q1: cascade plots to the main text, contrasts on the phylogeny to the supplement
- [x] Q2: replace the contraction-based "informed" label in `03` with the power-scaling
  diagnosis (2026-11-30: three-class `sd_label`; manuscript SD-by-level figure and caption
  switched to it)
- [ ] Q2: add the shares / profile, SD ratio and sign consistency figures to the manuscript
  (main vs supplement tbd)
- [x] Q3: supplement table of the intercept-contrast correlations (2026-11-30:
  `build_intermediates.Rmd` "Intercept-contrast correlations" -> `contrast_correlation_table.csv`,
  `tbl-cor-intercept-contrast`; from `contrast_03_b`). Two of the four intervals excluding 0 sit
  at "mostly prior" SDs (*R. muscosa* load site, *R. sierrae* prevalence site-year; decision log
  2026-11-30)
- [x] Q4: drop the restricted versions (models 1, 2) from the manuscript (decision log
  2026-12-24): supplement text, `tbl-metric_cor` and its caption, Results paragraph on phylogenetic
  signal, methods mentions; filter them out in `build_intermediates.Rmd`. Edits done 2026-12-24 (one
  supplement sentence still mentions the initial assumption); `build_intermediates.Rmd` re-run
- [x] Q4: supplement figures (planned 2026-12-24): (1) trait screen, alternatives and post hoc P1;
  (2) main slopes under each sensitivity fit. `05` re-run and both
  added to `build_intermediates.Rmd` (`05_trait_choice_forest.png`, `05_sensitivity_forest.png`)
  2026-12-24. Methods, captions and results text added to the manuscript the
  same day; `build_intermediates.Rmd` re-run
- [ ] Q4: combined H2 / correlation / slope table (phylogeny only | phylogeny + traits); export
  `08` A1 / A3 for the supplement
- [ ] Q6: `08` B4 season tracks to the supplement (2026-11-30); export it to the manuscript;
  decide whether an all-species version replaces the SVL x season and Bd x season heatmaps
- [x] Q6: run `10` (anomaly test) (2026-12-16; results in "Weather anomalies"); placement: one
  sentence plus a supplement figure
- [x] Q6: rerun `10` (events export, intercept figure), then `04` anomaly comparison (4 small
  fits); record the reading; draft the sentence and caption (2026-12-16)
- [x] Q6: supplement figure from `10_anomaly_slopes.csv`: superseded 2026-12-22 by the `11`
  weather slopes (`fig-weather-species` in `main_text.qmd`)
- [x] Q5: all 14 GAM fits in, `06` / `07` run, `contrast_07_*` exported and read by
  `build_intermediates.Rmd` (2026-11-30). *R. sierrae* hit max treedepth on every draw
  (2000; an efficiency warning: R-hat 1.009, min bulk / tail ESS 768 / 1727, 11 divergences,
  so usable; note it in the methods). Species for the figures still to choose (`show_species` in `07`)
- [x] Manuscript inputs from `size_bd_unified` moved (2026-11-30): data and project summaries,
  sex composition check, sample-level model data and the pruned tree now exported by `03`
  ("Data descriptives (manuscript)": `contrast_03_d` ... `contrast_03_h`), cutoff bootstrap by
  `th_sensitivity_analysis.Rmd` (`contrast_th_a` / `b`); `build_intermediates.Rmd` re-pointed.
  Re-run `03` (export chunks only; no refresh needed) and `th_sensitivity_analysis.Rmd`, then
  the old `unified_*` and `GAM_03_*` files can be removed from the manuscript data folder
- [ ] Supplement: typical-site stage levels (not yet in the manuscript)
- [ ] Supplement: SVL cutoff sensitivity (`th_svl_sensitivity.Rmd`, 2026-11-30): run it, then
  add its figures / table to `build_intermediates.Rmd` and the supplement, next to the Bd
  cutoff check
- [ ] `03` comments still use the old question numbers (e.g. "Q6", "Q2-Q5"); `09` still
  calls the environment question Q5 (now Q6)
- [x] ROPE (2026-12-11) in `03` (constants in "Summaries", not `contrast_data_functions.R`,
  which the cluster script copies): shares below / inside / above, `rope_label`, labels at the
  sensitivity widths and the pp reading (`rope_label_pp`), ROPE edges (`rope_lower` /
  `rope_upper`), all in `contrast_03_a`; `03_contrast_rope_sensitivity.csv`; ROPE bars on the
  mean contrast plot; median effect scatter coloured by the joint ROPE group with both ROPE
  stripes. From cached draws, no refit. Re-run `03` after the switch to log OR (refresh = FALSE)
- [ ] ROPE in the manuscript: `build_intermediates.Rmd` cascade plots coloured by ROPE label,
  one ROPE band per panel, ROPE columns in `contrast_table.csv`, captions;
  methods definition with the replicate-SD source; whether a ROPE version of the net effect /
  median effect scatter follows `03` (joint ROPE group colour, both ROPE stripes, 50% crosshairs;
  net effect scatter kept as direction only)

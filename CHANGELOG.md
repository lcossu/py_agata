# Changelog

## 0.1.0

### Added

- `Agata` reports new metrics in all three entrypoints:
  - `variability`: `gvp`, `mag`, `mad`, `ea1c`, `distance_traveled`, `li`, `sd1`, `sd2`
  - `glycemic_transformation`: `q_score`, `gdi`, `int_hypo`, `hypo_rv`, `int_hyper`, `pgr`
  - `data_quality`: `number_days_at_least_data`
- `Agata` computes one metric family at a time with `analyze_variability`, `analyze_time_in_ranges`, `analyze_risk`, `analyze_glycemic_transformation`, `analyze_events` and `analyze_data_quality`
- `variability`: `positive_auc_glucose`, `sample_entropy`, `multiscale_entropy`
- `variability`: `glucodensity` (Matabuena 2021) and `glucodensity_distance` (2-Wasserstein distance between glucose distributions)
- `variability`: `poincare_sd` (SD1 and SD2 of the Poincaré plot)
- `variability`: `li` (Lability Index, Ryan 2004, CGM readings paired 60 min apart)
- `visualization.plot_glucodensity`: glucodensity curves over the target range, analyzed profile in green and reference in black
- `visualization.plot_lasagna`: mean glucose by time of day, one row per day or per profile, colored by AGP range
- `glycemic_transformation`: comprehensive glucose pentagon (Vigersky 2018) with `comprehensive_glucose_pentagon`, `cgp_axis_lengths` and `pgr` (prognostic glycemic risk), and `int_hyper`. Thresholds default to 70 and 180 mg/dl and can be overridden. `int_hypo` takes its threshold as a parameter
- `error`: `dts_error_grid` (DTS Error Grid, Klonoff 2024)
- `events` module: `after_meal_auc`, `meal_response_metrics` (baseline, peak, rise and recovery, with the peak searched in the 120 min after the meal), `meal_bolus_timing` (delay from each meal to its bolus, with summary statistics), `tdi`
- `inspection`: `number_days_at_least_data`
- `processing`: `merge_additional_data`, `select_time_window`
- `visualization` module: Plotly figures for glucose traces, events, CVGA, Poincaré, ROC histogram, LBGI/HBGI per hour, GRI, comprehensive glucose pentagon, 3D glucose, Clarke and DTS error grids, dynamic risk
  - One shared style, with `width` and `height` parameters on every plot
- `visualization.export_agp_pdf`: one-page AGP report (IDC AGP v5 layout, type 1 diabetes targets)
- `variability.agp_percentiles`: AGP percentile curves over the time of day, pooled across profiles
- `risk.lbgi_hbgi_hourly`: LBGI and HBGI per 1-hour block, or averaged by hour of day
- `variability.agp_summary`: overnight, peak and spread values of the AGP curves
- `variability.mean_glucose_by_time_of_day`: mean glucose in time-of-day bins, per day or pooled
- `variability.roc_histogram`: rate-of-change histogram counts
- `risk.gri_zone`: GRI zone from A to E (Klonoff 2023). A GRI of exactly 20, 40, 60 or 80 belongs to the lower zone, also in the AGP report
- `risk.gri_components`: hypoglycemia and hyperglycemia components of GRI
- `visualization.plot_meal_response`: glucose around one meal with the baseline and peak of `meal_response_metrics`
- Support for pandas 3

### Changed (breaking)

- Time in ranges follow the consensus bounds (Battelino 2019): <54, 54-69, 70-180, 181-250 and >250 mg/dL. Readings at 70 and 180 mg/dL now count as in range, 54 as level 1 hypoglycemia and 250 as level 1 hyperglycemia. The tight target is 70-140 mg/dL inclusive. TIR, TITR, TBR, TAR, GRI, COGI and the AGP time-in-ranges bar change accordingly.
- `cvga` takes one profile or a list of profiles and returns `(profile_assessment, profile_coordinates, best_control_index, best_controlled_coordinates)`. `Agata` still reports the scalar per profile.
- `find_extended_hypoglycemic_events` default threshold moves from 54 to 70 mg/dL, following the Battelino 2023 consensus (>120 min below 70 mg/dL).
- Dependencies use lower bounds instead of exact pins:
  - numpy >= 1.23.5
  - pandas >= 2.2.2
  - scipy >= 1.11
  - statsmodels >= 0.14.5 on Python < 3.11, >= 0.15.0 on Python >= 3.11 (older releases fail to import with numpy 2.1+, scipy 1.16+ or pandas 3)
- `pytest` and `pytest-cov` move to the `dev` extra.

### Fixed

- Profiles with a single sample no longer crash `Agata`. Metrics that need the sampling time return nan, event finders return no events, `impute_glucose` returns the data unchanged, and `plot_comprehensive_glucose_pentagon` raises `ValueError`
- `li` returns nan with a warning when 60 min is not a multiple of the sampling time, so `Agata` no longer fails on such grids
- `roc_histogram`, `plot_roc_histogram` and `plot_poincare` check for a homogeneous time grid, which their pairing of consecutive samples assumes
- `risk.dynamic_risk` no longer prints a debug value on every call
- `conga` and `modd` look up past samples with numpy instead of a Python loop. On 90 days of 5-minute data, `analyze_glucose_profile` drops from 8.5 s to 1.4 s, with identical values.
- `cvga` checks for a homogeneous time grid, as the other metrics do
- `sample_entropy` and `multiscale_entropy` compare windows with numpy instead of a pairwise Python loop. On 13 days of 5-minute data, `sample_entropy` drops from 73 s to 0.2 s, with identical values.
- `retime_glucose` finds the nearest grid time with arithmetic instead of a search over the whole grid. On 28 days of 5-minute data it drops from 7.3 s to 1 ms, with identical values.
- `retime_glucose` keeps the last sample. The grid stopped before it, so the last reading was averaged into the previous one.
- `detrend_glucose`, `impute_glucose` and `retime_glucose` returned unmodified data under pandas 3 (chained assignment).
- `compare_two_arms` now selects tests as MATLAB AGATA `compareTwoArms` does. P-values can change from 0.0.8.
  - Gaussian samples with `is_paired=True` use the paired t-test. 0.0.8 always ran the unpaired one.
  - Paired non-Gaussian samples skipped the Wilcoxon test and reported p = 1 when any single pair was equal. Now only fully identical samples give p = 1.
  - Mann-Whitney U ignores nan values. 0.0.8 returned nan.
  - `is_paired=True` with arms of different length raises `ValueError`.

All 0.0.8 metrics in `Agata` give identical values on the bundled example data.

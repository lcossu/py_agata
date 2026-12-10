import datetime

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from py_agata.input_validator import check_homogeneous_timegrid, check_data_columns, check_dataframe


def _validate_event(data: pd.DataFrame, event_name: str):
    if not event_name in data.columns:
        raise ValueError(
            f"Event column '{event_name}' not found in data. Use processing.merge_additional_data to add event columns.")


def _validate_meal(data: pd.DataFrame):
    _validate_event(data, 'cho')


def after_meal_auc(data: pd.DataFrame, t_span: int = 120) -> list[tuple[datetime.datetime, float]]:
    """
    Computes the area under the glucose curve after each meal, with the trapezoidal rule.

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data to analyze (in mg/dl) and a column `cho`
        with the carbohydrate intake (in g, 0 elsewhere). Must be on a homogeneous time grid.
    t_span: int, optional, default 120
        Length of the window after each meal (in min).

    Returns
    -------
    after_meal_auc: list[tuple[datetime.datetime, float]]
        One (meal time, area) pair per sample with `cho` > 0. The area is in mg/dl*min.

    Raises
    ------
    ValueError
        If the `cho` column is missing or the time grid is not homogeneous.

    See Also
    --------
    meal_response_metrics

    Examples
    --------
    None

    References
    ----------
    Tai, "A mathematical model for the determination of total area under glucose tolerance and other metabolic
    curves", Diabetes Care, 1994, vol. 17, pp. 152-154. DOI: 10.2337/diacare.17.2.152.
    """
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)
    _validate_meal(data)
    sample_time_minutes = data.t.diff().dt.total_seconds().dropna().iloc[0] / 60

    events = data.loc[data.cho > 0, 't']
    aucs = []
    for e in events:
        t_start = e
        t_end = e + pd.Timedelta(minutes=t_span)
        mask = (data.t >= t_start) & (data.t <= t_end)
        glucose_segment = data.loc[mask, 'glucose']
        auc = trapezoid(glucose_segment.values, dx=sample_time_minutes)
        aucs.append(auc)

    return list(zip(events.tolist(), aucs))


def meal_response_metrics(data: pd.DataFrame, pre_meal_window: int = 15, post_meal_window: int = 120) -> list[dict]:
    """
    Computes the glucose response to each meal: rise to peak, time to peak and baseline recovery one hour after the
    peak.

    The baseline is the mean glucose in the `pre_meal_window` before the meal. The peak is the maximum glucose in the
    `post_meal_window` after it. The recovery is the drop from the peak to the mean glucose in the 15 min starting one
    hour after the peak, as a percentage of the rise.

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data to analyze (in mg/dl) and a column `cho`
        with the carbohydrate intake (in g, 0 elsewhere). Must be on a homogeneous time grid.
    pre_meal_window: int, optional, default 15
        Length of the window before each meal used for the baseline (in min).
    post_meal_window: int, optional, default 120
        Length of the window after each meal searched for the peak (in min).

    Returns
    -------
    meal_response_metrics: list[dict]
        One dict per meal with keys `event_time`, `baseline_glucose` (mg/dl), `peak_glucose` (mg/dl),
        `glucose_rise_to_peak` (mg/dl), `time_to_peak` (min) and `percent_baseline_recovery_one_hour_after_peak`
        (%, nan when the rise is 0). Meals without post-meal data are skipped.

    Raises
    ------
    ValueError
        If the `cho` column is missing or the time grid is not homogeneous.

    See Also
    --------
    after_meal_auc

    Examples
    --------
    None

    References
    ----------
    Service, "Glucose variability", Diabetes, 2013, vol. 62, pp. 1398-1404. DOI: 10.2337/db12-1396.
    """
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)
    _validate_meal(data)

    events = data.loc[data.cho > 0, 't']
    metrics = []
    for e in events:
        t_pre_start = e - pd.Timedelta(minutes=pre_meal_window)
        t_post_end = e + pd.Timedelta(minutes=post_meal_window)

        mask_pre = (data.t >= t_pre_start) & (data.t < e)
        baseline_glucose = data.loc[mask_pre, 'glucose'].mean()

        mask_post = (data.t >= e) & (data.t <= t_post_end)
        post_meal_glucose = data.loc[mask_post, 'glucose']

        if post_meal_glucose.empty:
            continue

        peak_glucose = post_meal_glucose.max()
        time_to_peak = (data.loc[post_meal_glucose.idxmax(), 't'] - e).total_seconds() / 60

        one_hour_after_peak_time = data.loc[post_meal_glucose.idxmax(), 't'] + pd.Timedelta(minutes=60)
        mask_one_hour_after = (data.t >= one_hour_after_peak_time) & (
                    data.t < one_hour_after_peak_time + pd.Timedelta(minutes=15))
        glucose_one_hour_after = data.loc[mask_one_hour_after, 'glucose'].mean()

        rise = peak_glucose - baseline_glucose
        percent_recovery = (peak_glucose - glucose_one_hour_after) / rise * 100 if rise != 0 else np.nan

        metrics.append({
            'event_time': e,
            'baseline_glucose': baseline_glucose,
            'peak_glucose': peak_glucose,
            'glucose_rise_to_peak': rise,
            'time_to_peak': time_to_peak,
            'percent_baseline_recovery_one_hour_after_peak': percent_recovery
        })

    return metrics


def meal_bolus_timing(data: pd.DataFrame, pre_meal_window: int = 60, post_meal_window: int = 60) -> dict:
    """
    Computes the delay between each meal and its insulin bolus, with summary statistics over the meals.

    Meals and boluses inside the matching window are paired one to one, closest pairs first. Every sample with `bolus`
    > 0 counts as a bolus, so remove automated microboluses and corrections beforehand.

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose`, a column `cho` with the carbohydrate intake (in g, 0 elsewhere) and a
        column `bolus` with the bolus insulin (in U per sample, 0 elsewhere). Must be on a homogeneous time grid.
    pre_meal_window: int, optional, default 60
        Length of the window before each meal searched for the bolus (in min).
    post_meal_window: int, optional, default 60
        Length of the window after each meal searched for the bolus (in min).

    Returns
    -------
    meal_bolus_timing: dict
        Dict with two keys:
            - events: list[dict]
                One dict per meal with keys `event_time` and `bolus_delay` (min). The delay is negative when the bolus
                precedes the meal, and nan when the meal has no bolus.
            - stats: dict
                - n_meals: number of meals.
                - missed_percentage: meals without a bolus (% of all meals).
                - before_percentage, with_percentage, after_percentage: boluses before, with and after the meal (% of
                  the meals with a bolus).
                - mean_delay, std_delay, median_delay, q1_delay, q3_delay, min_delay, max_delay: delay over the meals
                  with a bolus (min).
                Statistics that cannot be computed are nan.

    Raises
    ------
    ValueError
        If the `cho` or `bolus` column is missing or the time grid is not homogeneous.

    See Also
    --------
    meal_response_metrics

    Examples
    --------
    None

    References
    ----------
    Slattery et al., "Optimal prandial timing of bolus insulin in diabetes management: a review", Diabetic Medicine,
    2018, vol. 35, pp. 306-316. DOI: 10.1111/dme.13525.
    """
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)
    _validate_meal(data)
    _validate_event(data, 'bolus')

    meals = data.loc[data.cho > 0, 't'].tolist()
    boluses = data.loc[data.bolus > 0, 't'].tolist()

    pairs = [(m, b, (b - m).total_seconds() / 60) for m in meals for b in boluses]
    pairs = [p for p in pairs if -pre_meal_window <= p[2] <= post_meal_window]

    delays, used = {}, set()
    for m, b, delay in sorted(pairs, key=lambda p: abs(p[2])):
        if m not in delays and b not in used:
            delays[m] = delay
            used.add(b)

    d = pd.Series(list(delays.values()), dtype=float)
    stats = {
        'n_meals': len(meals),
        'missed_percentage': (1 - len(d) / len(meals)) * 100 if meals else np.nan,
        'before_percentage': (d < 0).mean() * 100 if len(d) else np.nan,
        'with_percentage': (d == 0).mean() * 100 if len(d) else np.nan,
        'after_percentage': (d > 0).mean() * 100 if len(d) else np.nan,
        'mean_delay': d.mean(),
        'std_delay': d.std(),
        'median_delay': d.median(),
        'q1_delay': d.quantile(0.25),
        'q3_delay': d.quantile(0.75),
        'min_delay': d.min(),
        'max_delay': d.max(),
    }

    return {'events': [{'event_time': m, 'bolus_delay': delays.get(m, np.nan)} for m in meals], 'stats': stats}


def tdi(data: pd.DataFrame) -> float:
    """
    Computes the total daily insulin, i.e. the bolus and basal insulin delivered per day.

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose`, a column `bolus` with the bolus insulin (in U per sample, 0 elsewhere)
        and a column `basal` with the basal rate (in U/min). Must be on a homogeneous time grid.

    Returns
    -------
    tdi: float
        The total daily insulin (in U/day), over the number of days the trace covers.

    Raises
    ------
    ValueError
        If the `bolus` or `basal` column is missing or the time grid is not homogeneous.

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Davidson et al., "Analysis of guidelines for basal-bolus insulin dosing: basal insulin, correction factor, and
    carbohydrate-to-insulin ratio", Endocrine Practice, 2008, vol. 14, pp. 1095-1101. DOI: 10.4158/EP.14.9.1095.
    """
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)
    _validate_event(data, 'bolus')
    _validate_event(data, 'basal')

    # Bolus is in U per sample, basal in U/min
    sample_time_minutes = data.t.diff().dt.total_seconds().dropna().iloc[0] / 60
    n_days = data.shape[0] * sample_time_minutes / 1440
    return (data['bolus'].sum() + data['basal'].sum() * sample_time_minutes) / n_days

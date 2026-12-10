from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from scipy.stats import iqr, gaussian_kde
from scipy.signal import find_peaks
from datetime import timedelta

from py_agata.input_validator import *
from py_agata.time_in_ranges import time_in_target, time_in_hypoglycemia


def mean_glucose(data):
    """
    Computes the mean glucose level (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    mean_glucose: float
        The mean glucose level.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Wikipedia on mean: https://en.wikipedia.org/wiki/Mean (Accessed: 2020-12-10).
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Get non-nan values
    values = data.glucose.values[~np.isnan(data.glucose.values)]

    # Return nan if all values are nan
    if values.size == 0:
        return np.nan

    # Return the result
    return np.mean(values)


def median_glucose(data):
    """
    Computes the median glucose level (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    mean_glucose: float
        The median glucose level.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Wikipedia on median: https://en.wikipedia.org/wiki/Median (Accessed: 2020-12-10).
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Get non-nan values
    values = data.glucose.values[~np.isnan(data.glucose.values)]

    # Return nan if all values are nan
    if values.size == 0:
        return np.nan

    # Return the result
    return np.median(values)


def std_glucose(data):
    """
    Computes the std glucose level (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    std_glucose: float
        The std glucose level.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Wikipedia on standard deviation: https://en.wikipedia.org/wiki/Standard_deviation (Accessed: 2020-12-10).
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Get non-nan values
    values = data.glucose.values[~np.isnan(data.glucose.values)]

    # Return nan if all values are nan
    if values.size == 0:
        return np.nan

    # Return the result
    return np.std(values, ddof=1)


def cv_glucose(data):
    """
    Computes the coefficient of variation of glucose (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    cv_glucose: float
        The cv of glucose.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Wikipedia on coefficient of variation: https://en.wikipedia.org/wiki/Coefficient_of_variation (Accessed: 2020-12-10).
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Return the result
    return 100 * std_glucose(data) / mean_glucose(data)


def range_glucose(data):
    """
    Computes the spanned glucose range (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    range: float
        The range of glucose.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Wikipedia on range: https://en.wikipedia.org/wiki/Range_(statistics) (Accessed: 2020-12-10).
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Return the result
    if (data.glucose.values.size == 0):
        return np.nan
    return np.nanmax(data.glucose.values) - np.nanmin(data.glucose.values)


def iqr_glucose(data):
    """
    Computes the interquartile range of glucose values (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    iqr_glucose: float
        The interquartile range of glucose.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Wikipedia on IQR: https://en.wikipedia.org/wiki/Interquartile_range (Accessed: 2020-12-10).
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Get rid of nans
    values = data.glucose.values[~np.isnan(data.glucose.values)]

    # Return the result
    return iqr(values)


def auc_glucose_over_basal(data, basal):
    """
    Computes the area under the glucose curve using a given basal offset (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)
    basal: float
        Glucose level subtracted from the trace (in mg/dl).

    Returns
    -------
    auc_glucose_over_basal: float
        The area under the glucose curve above the basal (in mg/dl*min); values below the basal count as negative.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Tai, "A mathematical model for the determination of total area under glucose tolerance and other metabolic
    curves", Diabetes Care, 1994, vol. 17, pp. 152-154. DOI: 10.2337/diacare.17.2.152.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)
    check_float_parameter(basal)

    # Get non-nan values
    values = data.glucose.values[~np.isnan(data.glucose.values)]

    # Return nan if all values are nan
    if values.size == 0:
        return np.nan

    # Shift the trace
    values = values - basal

    # Get ts
    # The sampling time needs at least two samples
    if data.t.values.size < 2:
        return np.nan

    t0 = pd.to_datetime(data.t.values[0]).to_pydatetime()
    t1 = pd.to_datetime(data.t.values[1]).to_pydatetime()
    ts = (t1 - t0).total_seconds() / 60

    # Return the result
    return np.sum(values * ts)


def positive_auc_glucose(data, basal):
    """
    Computes the area under the glucose curve above a given basal, counting only the samples above it (ignoring nan
    values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)
    basal: float
        Glucose level subtracted from the trace (in mg/dl). Samples below it count as 0.

    Returns
    -------
    positive_auc_glucose: float
        The area under the glucose curve above the basal (in mg/dl*min), or nan with fewer than two samples.

    Raises
    ------
    None

    See Also
    --------
    auc_glucose_over_basal

    Examples
    --------
    None

    References
    ----------
    Brouns et al., "Glycaemic index methodology", Nutrition Research Reviews, 2005, vol. 18, pp. 145-171.
    DOI: 10.1079/NRR2005100.
    """
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Get non-nan values
    values = data.glucose.values[~np.isnan(data.glucose.values)]

    # Return nan if all values are nan
    if values.size == 0:
        return np.nan

    # Shift the trace
    values = values - basal

    values = np.array([x if x > 0 else 0 for x in values])

    # Get ts
    # The sampling time needs at least two samples
    if data.t.values.size < 2:
        return np.nan

    t0 = pd.to_datetime(data.t.values[0]).to_pydatetime()
    t1 = pd.to_datetime(data.t.values[1]).to_pydatetime()
    ts = (t1 - t0).total_seconds() / 60

    # Return the result
    return np.sum(values * ts)


def auc_glucose(data):
    """
    Computes the area under the glucose curve (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    auc_glucose: float
        The area under the glucose curve.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    None
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Return results
    return auc_glucose_over_basal(data, 0.)


def gmi(data):
    """
    Computes the glucose management indicator of the given data (ignoring nan values).
    It should be computed only if more than 12 days are available.

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    gmi: float
        The glucose management indicator of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Bergenstal et al., "Glucose Management Indicator (GMI): A new term
    for estimating A1C from continuous glucose monitoring", Diabetes Care,
    2018, vol. 41, pp. 2275-2280. DOI: 10.2337/dc18-1581.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Return results
    return 3.31 + 0.02392 * mean_glucose(data)


def cogi(data):
    """
    Computes the Continuous Glucose Monitoring Index (COGI) of the given data (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    cogi: float
        The Continuous Glucose Monitoring Index (COGI) of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Leelaranthna et al., "Evaluating glucose control with a novel composite
    Continuous Glucose Monitoring Index", Journal of Diabetes Science and Technology,
    2019, vol. 14, pp. 277-283. DOI: 10.1177/1932296819838525.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Compute TIR component
    tir = time_in_target(data) * 0.5

    # Compute TBR component
    tbr = np.min([15, time_in_hypoglycemia(data)])
    tbr = (100 - 100 / 15 * tbr) * 0.35

    # Compute GV component
    gv = np.min([np.max([std_glucose(data) / 18.018, 1]), 6])
    gv = (120 - 20 * gv) * 0.15

    # Return results
    return tir + tbr + gv


def _lagged_differences(data, lag):
    """
    Returns the difference between each glucose sample and the last sample at least `lag` (a timedelta) older.
    Samples without such a predecessor are left out.
    """
    t = pd.to_datetime(data.t).values
    glucose = data.glucose.values
    j = np.searchsorted(t, t - np.timedelta64(lag), side='right') - 1
    has_past = j >= 0
    return glucose[has_past] - glucose[j[has_past]]


def conga(data):
    """
    Computes the Continuous Overall Net Glycemic Action (CONGA) of the given data (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    conga: float
        The Continuous Overall Net Glycemic Action (CONGA) of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    McDonnell et al., "A novel approach to continuous glucose analysis
    utilizing glycemic variation", Diabetes Technol Ther, 2005, vol. 7,
    pp. 253–263. DOI: 10.1089/dia.2005.7.253.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Set the CONGAOrd hyperparameter to 4 (number of hours in the past it
    # refers to)
    conga_ord = 4

    dc = _lagged_differences(data, timedelta(hours=conga_ord))

    # Return results
    if dc.size == 0:
        return np.nan
    else:
        return np.nanstd(dc, ddof=1)


def j_index(data):
    """
    Computes the J-Index of the given data (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    j_index: float
        The J-Index of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    - Wójcicki, "J-index. A new proposition of the assessment of current
    glucose control in diabetic patients", Hormone and Metabolic Reseach,
    1995, vol. 27, pp. 41-42. DOI: 10.1055/s-2007-979906.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    return 1e-3 * (mean_glucose(data) + std_glucose(data)) ** 2


def mage_plus_index(data):
    """
    Computes the mean amplitude of positive glycemic excursion (MAGE+) index of the given data (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    mage_plus_index: float
        The mean amplitude of positive glycemic excursion (MAGE+) index of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    - Service et al., "Mean amplitude of glycemic excursions, a measure of
    diabetic instability", Diabetes, 1970, vol. 19, pp. 644-655. DOI:
    10.2337/diab.19.9.644.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # Get the first and last day limits
    if data.t.values.size == 0:
        return np.nan

    first_day = pd.to_datetime(data.t.values[0]).to_pydatetime()
    first_day = first_day.replace(hour=0, minute=0, second=0)
    last_day = pd.to_datetime(data.t.values[-1]).to_pydatetime()
    last_day = last_day.__add__(timedelta(days=1)).replace(hour=0, minute=0, second=0)

    # Calculate the number of days and preallocate
    n_days = (last_day - first_day).days
    mage_day_plus = np.empty(shape=(n_days,))

    for d in range(0, n_days):

        # Step 0: parameters

        # Get the day of data
        low_limit = data.t >= (first_day + timedelta(days=d))
        high_limit = data.t < (first_day + timedelta(days=d + 1))
        flags = np.logical_and(low_limit, high_limit)
        day_data = data.glucose.values[flags]

        # Get glucose values (might be nan)
        std_within = np.nanstd(day_data, ddof=1)
        n = day_data.size

        if n > 3:
            # Step 1: turning points are only local extrema
            i_max = find_peaks(day_data)[0]
            i_min = find_peaks(-day_data)[0]
            i_turning = np.union1d([0, n - 1], np.union1d(i_max, i_min)).astype(int)

            turning = day_data[i_turning]
            n_turning = i_turning.size

            # Step 2: Turning points of no interest are removed
            # A turning point is removed if it's not significantly different from
            # BOTH its left and right-hand side RETAINED neighbours.

            to_be_kept = [True] * n_turning

            for i in range(1, n_turning - 1):  # First and last samples are retained

                condition_1 = abs(turning[i] - turning[i - 1]) < std_within
                condition_2 = abs(turning[i + 1] - turning[i]) < std_within
                to_be_kept[i] = not (condition_1 and condition_2)

            i_turning = i_turning[to_be_kept]

            # Step 3: Turning points are removed again or moved appropriately
            i = 1
            while i < len(i_turning) - 1:
                prev = i_turning[i - 1]
                curr = i_turning[i]
                next = i_turning[i + 1]
                prev_slope = day_data[curr] - day_data[prev]
                next_slope = day_data[next] - day_data[curr]

                if prev_slope < 0 and next_slope > 0:  # Minimum
                    # The actual current turning point is the min in the interval
                    temp = np.nanargmin(day_data[prev:(next + 1)]) + prev
                    curr = temp
                    i_turning[i] = curr
                    # The actual previous turning point is the max to the left of the current turning point.
                    temp = np.nanargmax(day_data[prev:curr]) + prev
                    i_turning[i - 1] = temp
                    # The actual following turning point is the max to the right of the current turning point.
                    temp = np.nanargmax(day_data[(curr + 1):(next + 1)]) + curr + 1
                    i_turning[i + 1] = temp

                    i += 1
                elif prev_slope > 0 and next_slope < 0:  # Maximum
                    # The actual current turning point is the max in the interval
                    temp = np.nanargmax(day_data[prev:(next + 1)]) + prev
                    curr = temp
                    i_turning[i] = curr
                    # The actual previous turning point is the min to the left of the current turning point.
                    temp = np.nanargmin(day_data[prev:curr]) + prev
                    i_turning[i - 1] = temp
                    # The actual following turning point is the min to the right of the current turning point.
                    temp = np.nanargmin(day_data[(curr + 1):(next + 1)]) + curr + 1
                    i_turning[i + 1] = temp

                    i += 1
                else:  # Middle point
                    i_turning = np.delete(i_turning, i)

            # Step 4: Remove residual spurious turning points.
            # Turning points not significantly different from EITHER neighbour are
            # removed. Some extra processing is needed for the first and last sample.
            sample1 = day_data[i_turning[0]]
            sample2 = day_data[i_turning[1]]

            if abs(sample2 - sample1) < std_within:
                i_turning = np.delete(i_turning, 0)

            if len(i_turning) > 1:
                # Last sample processing
                sample1 = day_data[i_turning[-2]]
                sample2 = day_data[i_turning[-1]]
                if abs(sample2 - sample1) < std_within:
                    i_turning = np.delete(i_turning, len(i_turning) - 1)

            turning = day_data[i_turning]
            n_turning = len(i_turning)

            # Internal points
            to_be_kept = np.ones(n_turning, dtype=bool)
            for i in range(1, n_turning - 1):
                condition1 = abs(turning[i] - turning[i - 1]) < std_within
                condition2 = abs(turning[i + 1] - turning[i]) < std_within
                to_be_kept[i] = not (condition1 or condition2)

            i_turning = i_turning[to_be_kept]
            turning = day_data[i_turning]

            # Step 5: Compute daily MAGE+
            excursions = np.diff(turning)
            mage_day_plus[d] = np.nanmean(excursions[excursions > 0])
        else:
            mage_day_plus[d] = np.nan

    # Compute index
    mage_day_plus[np.isnan(mage_day_plus)] = 0  # Correct for 'mean' behavior
    mpi = np.mean(mage_day_plus)

    # Manage all nan data
    if np.all(np.isnan(data['glucose'])):
        mpi = np.nan

    return mpi


def mage_minus_index(data):
    """
    Computes the mean amplitude of negative glycemic excursion (MAGE-) index of the given data (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    mage_minus_index: float
        The mean amplitude of negative glycemic excursion (MAGE+) index of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    - Service et al., "Mean amplitude of glycemic excursions, a measure of
    diabetic instability", Diabetes, 1970, vol. 19, pp. 644-655. DOI:
    10.2337/diab.19.9.644.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    if data.t.values.size == 0:
        return np.nan
    # Get the first and last day limits
    first_day = pd.to_datetime(data.t.values[0]).to_pydatetime()
    first_day = first_day.replace(hour=0, minute=0, second=0)
    last_day = pd.to_datetime(data.t.values[-1]).to_pydatetime()
    last_day = last_day.__add__(timedelta(days=1)).replace(hour=0, minute=0, second=0)

    # Calculate the number of days and preallocate
    n_days = (last_day - first_day).days
    mage_day_minus = np.empty(shape=(n_days,))

    for d in range(0, n_days):

        # Step 0: parameters

        # Get the day of data
        low_limit = data.t >= (first_day + timedelta(days=d))
        high_limit = data.t < (first_day + timedelta(days=d + 1))
        flags = np.logical_and(low_limit, high_limit)
        day_data = data.glucose.values[flags]

        # Get glucose values (might be nan)
        std_within = np.nanstd(day_data, ddof=1)
        n = day_data.size

        if n > 3:
            # Step 1: turning points are only local extrema
            i_max = find_peaks(day_data)[0]
            i_min = find_peaks(-day_data)[0]
            i_turning = np.union1d([0, n - 1], np.union1d(i_max, i_min)).astype(int)

            turning = day_data[i_turning]
            n_turning = i_turning.size

            # Step 2: Turning points of no interest are removed
            # A turning point is removed if it's not significantly different from
            # BOTH its left and right-hand side RETAINED neighbours.

            to_be_kept = [True] * n_turning

            for i in range(1, n_turning - 1):  # First and last samples are retained

                condition_1 = abs(turning[i] - turning[i - 1]) < std_within
                condition_2 = abs(turning[i + 1] - turning[i]) < std_within
                to_be_kept[i] = not (condition_1 and condition_2)

            i_turning = i_turning[to_be_kept]

            # Step 3: Turning points are removed again or moved appropriately
            i = 1
            while i < len(i_turning) - 1:
                prev = i_turning[i - 1]
                curr = i_turning[i]
                next = i_turning[i + 1]
                prev_slope = day_data[curr] - day_data[prev]
                next_slope = day_data[next] - day_data[curr]

                if prev_slope < 0 and next_slope > 0:  # Minimum
                    # The actual current turning point is the min in the interval
                    temp = np.nanargmin(day_data[prev:(next + 1)]) + prev
                    curr = temp
                    i_turning[i] = curr
                    # The actual previous turning point is the max to the left of the current turning point.
                    temp = np.nanargmax(day_data[prev:curr]) + prev
                    i_turning[i - 1] = temp
                    # The actual following turning point is the max to the right of the current turning point.
                    temp = np.nanargmax(day_data[(curr + 1):(next + 1)]) + curr + 1
                    i_turning[i + 1] = temp

                    i += 1
                elif prev_slope > 0 and next_slope < 0:  # Maximum
                    # The actual current turning point is the max in the interval
                    temp = np.nanargmax(day_data[prev:(next + 1)]) + prev
                    curr = temp
                    i_turning[i] = curr
                    # The actual previous turning point is the min to the left of the current turning point.
                    temp = np.nanargmin(day_data[prev:curr]) + prev
                    i_turning[i - 1] = temp
                    # The actual following turning point is the min to the right of the current turning point.
                    temp = np.nanargmin(day_data[(curr + 1):(next + 1)]) + curr + 1
                    i_turning[i + 1] = temp

                    i += 1
                else:  # Middle point
                    i_turning = np.delete(i_turning, i)

            # Step 4: Remove residual spurious turning points.
            # Turning points not significantly different from EITHER neighbour are
            # removed. Some extra processing is needed for the first and last sample.
            sample1 = day_data[i_turning[0]]
            sample2 = day_data[i_turning[1]]

            if abs(sample2 - sample1) < std_within:
                i_turning = np.delete(i_turning, 0)

            if len(i_turning) > 1:
                # Last sample processing
                sample1 = day_data[i_turning[-2]]
                sample2 = day_data[i_turning[-1]]
                if abs(sample2 - sample1) < std_within:
                    i_turning = np.delete(i_turning, len(i_turning) - 1)

            turning = day_data[i_turning]
            n_turning = len(i_turning)

            # Internal points
            to_be_kept = np.ones(n_turning, dtype=bool)
            for i in range(1, n_turning - 1):
                condition1 = abs(turning[i] - turning[i - 1]) < std_within
                condition2 = abs(turning[i + 1] - turning[i]) < std_within
                to_be_kept[i] = not (condition1 or condition2)

            i_turning = i_turning[to_be_kept]
            turning = day_data[i_turning]

            # Step 5: Compute daily MAGE+
            excursions = np.diff(turning)
            mage_day_minus[d] = np.nanmean(excursions[excursions < 0])
        else:
            mage_day_minus[d] = np.nan

    # Compute index
    mage_day_minus[np.isnan(mage_day_minus)] = 0  # Correct for 'mean' behavior
    mmi = -np.mean(mage_day_minus)

    # Manage all nan data
    if np.all(np.isnan(data['glucose'])):
        mmi = np.nan

    return mmi


def mage_index(data):
    """
    Computes the mean amplitude of glycemic excursion (MAGE) index of the given data (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    mage_index: float
        The mean amplitude of glycemic excursion (MAGE) index of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    - Service et al., "Mean amplitude of glycemic excursions, a measure of
    diabetic instability", Diabetes, 1970, vol. 19, pp. 644-655. DOI:
    10.2337/diab.19.9.644.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    if np.isnan(mage_plus_index(data)) and np.isnan(mage_minus_index(data)):
        return np.nan
    return np.nanmean([mage_plus_index(data), mage_minus_index(data)])


def ef_index(data):
    """
    Computes the excursion frequency (EF) index of the given data, i.e., the number of excursion > 75 (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    ef_index: float
        The excursion frequency (EF) index of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    - Service et al., "Mean amplitude of glycemic excursions, a measure of
    diabetic instability", Diabetes, 1970, vol. 19, pp. 644-655. DOI:
    10.2337/diab.19.9.644.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    if data.t.values.size == 0:
        return np.nan

    # Set the fixed parameter
    ef_th = 75

    # Get the first and last day limits
    first_day = pd.to_datetime(data.t.values[0]).to_pydatetime()
    first_day = first_day.replace(hour=0, minute=0, second=0)
    last_day = pd.to_datetime(data.t.values[-1]).to_pydatetime()
    last_day = last_day.__add__(timedelta(days=1)).replace(hour=0, minute=0, second=0)

    # Calculate the number of days and preallocate
    n_days = (last_day - first_day).days
    ef_day = np.empty(shape=(n_days,))

    for d in range(0, n_days):

        # Step 0: parameters

        # Get the day of data
        low_limit = data.t >= (first_day + timedelta(days=d))
        high_limit = data.t < (first_day + timedelta(days=d + 1))
        flags = np.logical_and(low_limit, high_limit)
        day_data = data.glucose.values[flags]

        # Get glucose values (might be nan)
        std_within = np.nanstd(day_data, ddof=1)
        n = day_data.size

        if n > 3:
            # Step 1: turning points are only local extrema
            i_max = find_peaks(day_data)[0]
            i_min = find_peaks(-day_data)[0]
            i_turning = np.union1d([0, n - 1], np.union1d(i_max, i_min)).astype(int)

            turning = day_data[i_turning]
            n_turning = i_turning.size

            # Step 2: Turning points of no interest are removed
            # A turning point is removed if it's not significantly different from
            # BOTH its left and right-hand side RETAINED neighbours.

            to_be_kept = [True] * n_turning

            for i in range(1, n_turning - 1):  # First and last samples are retained

                condition_1 = abs(turning[i] - turning[i - 1]) < std_within
                condition_2 = abs(turning[i + 1] - turning[i]) < std_within
                to_be_kept[i] = not (condition_1 and condition_2)

            i_turning = i_turning[to_be_kept]

            # Step 3: Turning points are removed again or moved appropriately
            i = 1
            while i < len(i_turning) - 1:
                prev = i_turning[i - 1]
                curr = i_turning[i]
                next = i_turning[i + 1]
                prev_slope = day_data[curr] - day_data[prev]
                next_slope = day_data[next] - day_data[curr]

                if prev_slope < 0 and next_slope > 0:  # Minimum
                    # The actual current turning point is the min in the interval
                    temp = np.nanargmin(day_data[prev:(next + 1)]) + prev
                    curr = temp
                    i_turning[i] = curr
                    # The actual previous turning point is the max to the left of the current turning point.
                    temp = np.nanargmax(day_data[prev:curr]) + prev
                    i_turning[i - 1] = temp
                    # The actual following turning point is the max to the right of the current turning point.
                    temp = np.nanargmax(day_data[(curr + 1):(next + 1)]) + curr + 1
                    i_turning[i + 1] = temp

                    i += 1
                elif prev_slope > 0 and next_slope < 0:  # Maximum
                    # The actual current turning point is the max in the interval
                    temp = np.nanargmax(day_data[prev:(next + 1)]) + prev
                    curr = temp
                    i_turning[i] = curr
                    # The actual previous turning point is the min to the left of the current turning point.
                    temp = np.nanargmin(day_data[prev:curr]) + prev
                    i_turning[i - 1] = temp
                    # The actual following turning point is the min to the right of the current turning point.
                    temp = np.nanargmin(day_data[(curr + 1):(next + 1)]) + curr + 1
                    i_turning[i + 1] = temp

                    i += 1
                else:  # Middle point
                    i_turning = np.delete(i_turning, i)

            # Step 4: Remove residual spurious turning points.
            # Turning points not significantly different from EITHER neighbour are
            # removed. Some extra processing is needed for the first and last sample.
            sample1 = day_data[i_turning[0]]
            sample2 = day_data[i_turning[1]]

            if abs(sample2 - sample1) < std_within:
                i_turning = np.delete(i_turning, 0)

            if len(i_turning) > 1:
                # Last sample processing
                sample1 = day_data[i_turning[-2]]
                sample2 = day_data[i_turning[-1]]
                if abs(sample2 - sample1) < std_within:
                    i_turning = np.delete(i_turning, len(i_turning) - 1)

            turning = day_data[i_turning]
            n_turning = len(i_turning)

            # Internal points
            to_be_kept = np.ones(n_turning, dtype=bool)
            for i in range(1, n_turning - 1):
                condition1 = abs(turning[i] - turning[i - 1]) < std_within
                condition2 = abs(turning[i + 1] - turning[i]) < std_within
                to_be_kept[i] = not (condition1 or condition2)

            i_turning = i_turning[to_be_kept]
            turning = day_data[i_turning]

            # Step 5: Compute daily MAGE+
            excursions = np.diff(turning)
            ef_day[d] = np.where(abs(excursions) > ef_th)[0].size
        else:
            ef_day[d] = np.nan

    # Compute index
    ei = np.nansum(ef_day) / n_days

    # Manage all nan data
    if np.all(np.isnan(data['glucose'])):
        ei = np.nan

    return ei


def modd(data):
    """
    Computes the mean of daily differences (MODD) of the given data (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    modd: float
        The mean of daily differences (MODD) of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    - Molnar et al., "Day-to-day variation of continuously monitored
    glycaemia: a further measure of diabetic instability", Diabetologia,
    1972, vol. 8, pp. 342–348. DOI: 10.1007/BF01218495.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    dm = np.abs(_lagged_differences(data, timedelta(days=1)))

    # Return results
    if dm.size == 0:
        return np.nan
    else:
        return np.nanmean(dm)


def sddm_index(data):
    """
    Computes the standard deviation of within-day means (SDDM) index of the given data (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    sddm_index: float
        The standard deviation of within-day means (SDDM) index of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    - Rodbard et al., "New and improved methods to characterize glycemic
    variability using continuous glucose monitoring", Diabetes Technology &
    Therapeutics, 2009, vol. 11, pp. 551-565. DOI: 10.1089/dia.2009.0015.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    if data.t.values.size == 0:
        return np.nan
    # Get the first and last day limits
    first_day = pd.to_datetime(data.t.values[0]).to_pydatetime()
    first_day = first_day.replace(hour=0, minute=0, second=0)
    last_day = pd.to_datetime(data.t.values[-1]).to_pydatetime()
    last_day = last_day.__add__(timedelta(days=1)).replace(hour=0, minute=0, second=0)

    # Calculate the number of days and preallocate
    n_days = (last_day - first_day).days
    mean_within = np.zeros(shape=(n_days,))

    for d in range(0, n_days):
        # Get the day of data
        low_limit = data.t >= (first_day + timedelta(days=d))
        high_limit = data.t < (first_day + timedelta(days=d + 1))
        flags = np.logical_and(low_limit, high_limit)
        day_data = data.glucose.values[flags]

        # Get daily mean and std
        mean_within[d] = np.nanmean(day_data)

    # Compute index
    return np.nanstd(mean_within, ddof=1)


def sdw_index(data):
    """
    Computes the mean of within-day standard deviation (SDW) index of the given data (ignoring nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    sdw_index: float
        The mean of within-day standard deviation (SDW) index of the given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    - Rodbard et al., "New and improved methods to characterize glycemic
    variability using continuous glucose monitoring", Diabetes Technology &
    Therapeutics, 2009, vol. 11, pp. 551-565. DOI: 10.1089/dia.2009.0015.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    if data.t.values.size == 0:
        return np.nan
    # Get the first and last day limits
    first_day = pd.to_datetime(data.t.values[0]).to_pydatetime()
    first_day = first_day.replace(hour=0, minute=0, second=0)
    last_day = pd.to_datetime(data.t.values[-1]).to_pydatetime()
    last_day = last_day.__add__(timedelta(days=1)).replace(hour=0, minute=0, second=0)

    # Calculate the number of days and preallocate
    n_days = (last_day - first_day).days
    std_within = np.zeros(shape=(n_days,))

    for d in range(0, n_days):
        # Get the day of data
        low_limit = data.t >= (first_day + timedelta(days=d))
        high_limit = data.t < (first_day + timedelta(days=d + 1))
        flags = np.logical_and(low_limit, high_limit)
        day_data = data.glucose.values[flags]

        # Get daily mean and std
        std_within[d] = np.nanstd(day_data, ddof=1)

    # Compute index
    return np.nanmean(std_within)


def glucose_roc(data):
    """
    Computes the glucose rate-of-change (ROC) trace.
    As defined in the given reference, ROC at time t is defined as the difference
    between the glucose at time t and t-15 minutes divided by 15. By
    definition, the first two samples are always nan (ignores nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    glucose_roc: pd.Dataframe
        Dataframe with column `t` and `glucose_roc` containing the glucose ROC (in mg/dl/min).

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    - Clarke et al., "Statistical Tools to Analyze Continuous Glucose
    Monitor Data", Diabetes Technol Ther, 2009,
    vol. 11, pp. S45-S54. DOI: 10.1089=dia.2008.0138.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    g_roc = np.empty(shape=(data.glucose.values.size,))
    g_roc.fill(np.nan)

    if g_roc.size > 4:

        for t in range(3, g_roc.size):
            g_roc[t] = (data.glucose.values[t] - data.glucose.values[t - 3]) / 15

    return pd.DataFrame(data={'t': data.t.values, 'glucose_roc': g_roc})


def std_glucose_roc(data):
    """
    Computes the standard of glucose rate-of-change of given data (ignores nan values).

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    std_glucose_roc: float
        The standard of glucose rate-of-change of given data.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    - Clarke et al., "Statistical Tools to Analyze Continuous Glucose
    Monitor Data", Diabetes Technol Ther, 2009,
    vol. 11, pp. S45-S54. DOI: 10.1089=dia.2008.0138.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    roc = glucose_roc(data)

    return np.nanstd(roc.glucose_roc.values, ddof=1)


def cvga(glucose_profiles: pd.DataFrame | list[pd.DataFrame]):
    """
    Control Variability Grid Analysis (CVGA) as in Magni et al. (2008).

    Parameters
    ----------
    glucose_profiles : list of pd.DataFrame or pd.DataFrame
        Each DataFrame must have columns `t` and `glucose` (in mg/dL) and a homogeneous time grid.
        If a single DataFrame is provided, it is treated as a single profile.

    Returns
    -------
    profile_assessment : np.ndarray
        Euclidean distance squared from the CVGA origin for each profile.
    profile_coordinates : np.ndarray
        Array of shape (n_profiles, 2) with CVGA (x, y) coordinates for each profile.
    best_control_index : int
        Index of the best-controlled profile (minimum distance).
    best_controlled_coordinates : np.ndarray
        (x, y) coordinates of the best-controlled profile.
    """
    # Accept single DataFrame or list
    if isinstance(glucose_profiles, pd.DataFrame):
        glucose_profiles = [glucose_profiles]

    # Check input
    for profile in glucose_profiles:
        check_dataframe(profile)
        check_data_columns(profile)
        check_homogeneous_timegrid(profile)

    def cvga_coordinates(max_bg, min_bg):
        x = np.clip(110 - min_bg, 0, 60)
        p = np.polyfit([110, 180, 300, 400], [0, 20, 40, 60], 3)
        y = np.polyval(p, max_bg)
        return x, y

    n = len(glucose_profiles)
    min_bg = np.zeros(n)
    max_bg = np.zeros(n)
    profile_coordinates = np.zeros((n, 2))
    profile_assessment = np.zeros(n)

    for i, profile in enumerate(glucose_profiles):
        glucose_values = profile['glucose'].values
        if glucose_values.size == 0 or np.all(np.isnan(glucose_values)):
            min_bg[i] = np.nan
            max_bg[i] = np.nan
        else:
            min_bg[i] = np.nanmin(glucose_values)
            max_bg[i] = np.nanmax(glucose_values)
        profile_coordinates[i, 0], profile_coordinates[i, 1] = cvga_coordinates(max_bg[i], min_bg[i])
        profile_assessment[i] = profile_coordinates[i, 0] ** 2 + profile_coordinates[i, 1] ** 2

    has_valid_assessment = n > 0 and not np.all(np.isnan(profile_assessment))
    best_control_index = int(np.nanargmin(profile_assessment)) if has_valid_assessment else None
    best_controlled_coordinates = (
        profile_coordinates[best_control_index] if best_control_index is not None else (np.nan, np.nan)
    )

    return profile_assessment, profile_coordinates, best_control_index, best_controlled_coordinates


def ea1c(data):
    """
        Computes the estimaned A1C value from CGM data

        Parameters
        ----------
        data: pd.DataFrame
            Pandas dataframe with a column `glucose` containing the glucose data
            to analyze (in mg/dl)

        Returns
        -------
        eA1C: float
            The standard of glucose rate-of-change of given data.

        Raises
        ------
        None

        See Also
        --------
        None

        Examples
        --------
        None

        References
        ----------
        - Nathan et al. "Translating the A1C assay into estimated average glucose values"
            Diabetes Care. 2008;31(8):1473-1478. doi:10.2337/dc08-0545
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    if data.t.values.size == 0:
        return np.nan
    return (46.7 + mean_glucose(data)) / 28.7


def gvp(data):
    """
        Computes the glycemic variability percentage from CGM data

        Parameters
        ----------
        data: pd.DataFrame
            Pandas dataframe with a column `glucose` containing the glucose data
            to analyze (in mg/dl)

        Returns
        -------
        GVP: float
            The GVP calculated from the data

        Raises
        ------
        None

        See Also
        --------
        None

        Examples
        --------
        None

        References
        ----------
        - Peyser et al. "Glycemic Variability Percentage: A Novel Method for Assessing Glycemic Variability from Continuous Glucose Monitor Data."
         Diabetes Technol Ther. 2018;20(1):6-16. doi:10.1089/dia.2017.0187
    """

    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    if data.t.values.size < 2:
        return np.nan

    dx = (data.t.iloc[1] - data.t.iloc[0]).total_seconds() / 60
    L0 = dx * len(data.t[~np.isnan(data.glucose.values)])
    dy = np.diff(data.glucose.values[~np.isnan(data.glucose.values)])
    L = np.sum(np.sqrt(dx ** 2 + dy ** 2))

    return (L / L0 - 1) * 100


def mag(data, n=60):
    """
            Computes the mean absolute glucose (MAG) as the sum of all absolute glucose changes during admission and dividing this by the total time

            Parameters
            ----------
            data: pd.DataFrame
                Pandas dataframe with a column `glucose` containing the glucose data
                to analyze (in mg/dl)
            n = int
                number of minutes of interval to consider for the computation; effectively a down-sampling of the data.
            Returns
            -------
            MAG: float
                The MAG calculated from the data

            Raises
            ------
            None

            See Also
            --------
            None

            Examples
            --------
            None

            References
            ----------
            - Hermanides et al. "Glucose variability is associated with intensive care unit mortality"
             Critical Care Medicine 38(3):p 838-842, March 2010. | DOI: 10.1097/CCM.0b013e3181cc4be9

        """
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    if data.t.values.size < 2:
        return np.nan
    dx = (data.t.iloc[1] - data.t.iloc[0]).total_seconds() / 60
    if n < dx:
        n = dx
        warnings.warn(
            f"The parameter n is required to be at least equal to the sampling time of the data. Proceeding to calculate with n={dx}")

    idx = np.arange(0, data.shape[0], step=round(n / dx))
    idx_gl = data.iloc[idx].glucose.to_numpy().flatten()

    return np.nansum(np.abs(np.diff(idx_gl))) / (np.count_nonzero(~np.isnan(idx_gl)) * n / 60)


def mad(data):
    """
                Computes the mean absolute distance (MAD) as the median of distances of glucose values from their median

                Parameters
                ----------
                data: pd.DataFrame
                    Pandas dataframe with a column `glucose` containing the glucose data
                    to analyze (in mg/dl)

                Returns
                -------
                MAD: float
                    The MAD calculated from the data

                Raises
                ------
                None

                See Also
                --------
                None

                Examples
                --------
                None

                References
                ----------
                - Millard et al. "GLU: a software package for analysing continuously measured glucose levels in epidemiology."
                 Int J Epidemiol. 2020;49(3):744-757. doi:10.1093/ije/dyaa004

            """
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    median = median_glucose(data)
    return np.median(np.abs(data.glucose[~np.isnan(data.glucose)] - median))


def distance_traveled(data):
    """
                   Computes the distance traveled as sum of absolute difference between CGM samples

                   Parameters
                   ----------
                   data: pd.DataFrame
                       Pandas dataframe with a column `glucose` containing the glucose data
                       to analyze (in mg/dl)

                   Returns
                   -------
                   distance_travelled: float
                       The distance traveled calculated from the data

                   Raises
                   ------
                   None

                   See Also
                   --------
                   None

                   Examples
                   --------
                   None

                   References
                   ----------
                   - Marling et al. "Characterizing blood glucose variability using new metrics with continuous glucose monitoring data."
                    J Diabetes Sci Technol. 2011;5(4):871-878. Published 2011 Jul 1. doi:10.1177/193229681100500408

               """
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    if np.all(np.isnan(data.glucose.values)):
        return np.nan

    dy = np.abs(np.diff(data.glucose.values))
    return np.nansum(dy)


def sample_entropy(time_series, m=2, r=0.15):
    """
    Computes the sample entropy of a time series.
    Parameters
    ----------
    time_series: np.ndarray
        1D array of data
    m: int
        Embedding dimension
    r: float
        Tolerance (as a proportion of the std of the data)
    Returns
    -------
    se: float
        Sample entropy
    """
    time_series = np.asarray(time_series)
    N = len(time_series)
    if N <= m + 1 or np.all(np.isnan(time_series)):
        return np.nan
    r *= np.nanstd(time_series)
    def _count_matches(m):
        # Pairs i < j of the windows starting at 0..N-m, skipping windows that contain nan
        windows = np.lib.stride_tricks.sliding_window_view(time_series, m)[:N - m + 1]
        valid = ~np.isnan(windows).any(axis=1)
        windows = windows[valid]
        count = 0
        for i in range(len(windows) - 1):
            count += np.count_nonzero(np.max(np.abs(windows[i + 1:] - windows[i]), axis=1) <= r)
        return count
    B = _count_matches(m)
    A = _count_matches(m + 1)
    if B == 0:
        return np.nan
    if A == 0:
        return -np.log(1.0 / (B + 1))  # add-one smoothing
    return -np.log(A / B)

def multiscale_entropy(data, m=2, r=0.15, max_scale=20):
    """
    Computes the Multi Scale Entropy (MSE) of the data
    Parameters
    ----------
    data: pd.DataFrame
          Pandas dataframe with a column `glucose` containing the glucose data
                       to analyze (in mg/dl)
    m: int
        Embedding dimension for sample entropy
    r: float
        Tolerance (as a proportion of the std of the data)
    max_scale: int
        Maximum scale factor
    Returns
    -------
    mse: float
        The calculated MSE of the data
    """
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)
    values = data.glucose.values[~np.isnan(data.glucose.values)]
    if len(values) < m + 2:
        return np.nan
    mse_values = []
    for scale in range(1, max_scale + 1):
        if len(values) // scale < m + 2:
            break
        # Coarse-graining
        cg = np.mean(values[:len(values) // scale * scale].reshape(-1, scale), axis=1)
        se = sample_entropy(cg, m=m, r=r)
        mse_values.append(se)
    if len(mse_values) == 0:
        return np.nan
    return np.nanmean(mse_values)




def glucodensity(data, grid=None, bw_method=None):
    """
    Computes the glucodensity, the probability density of the glucose values estimated with a Gaussian kernel.
    It is the continuous counterpart of the time in ranges and describes the share of time spent at each
    glucose concentration.

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)
    grid: np.ndarray, optional, default: None
        Glucose values (in mg/dl) where the density is evaluated. None uses 40 to 400 mg/dl in 1 mg/dl steps.
    bw_method: str, float or None, optional, default: None
        Kernel bandwidth, passed to `scipy.stats.gaussian_kde`. None uses Scott's rule.

    Returns
    -------
    glucodensity: pd.DataFrame
        Columns `glucose` (mg/dl) and `density` (1/(mg/dl)). The density is nan when fewer than two distinct
        glucose values are available.

    Raises
    ------
    None

    See Also
    --------
    glucodensity_distance

    Examples
    --------
    None

    References
    ----------
    Matabuena et al., "Glucodensities: a new representation of glucose profiles using distributional data
    analysis", Statistical Methods in Medical Research, 2021, vol. 30, pp. 1445-1464.
    DOI: 10.1177/0962280221998064.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    grid = np.arange(40., 401.) if grid is None else np.asarray(grid, dtype=float)
    values = data.glucose.values[~np.isnan(data.glucose.values)]

    # The kernel estimate is singular on constant data
    if np.unique(values).size < 2:
        return pd.DataFrame({'glucose': grid, 'density': np.nan})

    return pd.DataFrame({'glucose': grid, 'density': gaussian_kde(values, bw_method=bw_method)(grid)})


def glucodensity_distance(data_1, data_2, n_quantiles=1000):
    """
    Computes the 2-Wasserstein distance between the glucose distributions of two profiles, the distance used to
    compare glucodensities. Two profiles that differ by a constant shift of c mg/dl are c mg/dl apart.

    Parameters
    ----------
    data_1: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)
    data_2: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)
    n_quantiles: int, optional, default: 1000
        Number of quantile levels used to approximate the quantile functions.

    Returns
    -------
    glucodensity_distance: float
        The 2-Wasserstein distance (in mg/dl). It is nan when either profile has no glucose values.

    Raises
    ------
    None

    See Also
    --------
    glucodensity

    Examples
    --------
    None

    References
    ----------
    Matabuena et al., "Glucodensities: a new representation of glucose profiles using distributional data
    analysis", Statistical Methods in Medical Research, 2021, vol. 30, pp. 1445-1464.
    DOI: 10.1177/0962280221998064.
    """
    # Check input
    for data in (data_1, data_2):
        check_dataframe(data)
        check_data_columns(data)
        check_homogeneous_timegrid(data)

    values_1 = data_1.glucose.values[~np.isnan(data_1.glucose.values)]
    values_2 = data_2.glucose.values[~np.isnan(data_2.glucose.values)]
    if values_1.size == 0 or values_2.size == 0:
        return np.nan

    # The 1D 2-Wasserstein distance is the L2 distance between the quantile functions
    levels = (np.arange(n_quantiles) + 0.5) / n_quantiles
    return np.sqrt(np.mean((np.quantile(values_1, levels) - np.quantile(values_2, levels)) ** 2))


def li(data, interval=60):
    """
    Computes the Lability Index (LI), the sum of the squared glucose changes divided by the time between readings,
    expressed per week. Readings `interval` minutes apart are paired, and the weekly scaling uses the time covered
    by the valid pairs, so gaps do not lower the index.

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)
    interval: int, optional, default: 60
        Time between paired readings (in minutes). It must be a multiple of the sampling time.

    Returns
    -------
    li: float
        The Lability Index (in (mmol/l)^2/h/week). It is nan, with a warning, when `interval` is not a multiple
        of the sampling time. The thresholds of Ryan et al. come from fingerstick data taken 1 to 12 h apart and
        do not apply to CGM data paired at short intervals.

    Raises
    ------
    None

    See Also
    --------
    None

    Examples
    --------
    None

    References
    ----------
    Ryan et al., "Assessment of the severity of hypoglycemia and glycemic lability in type 1 diabetic subjects
    undergoing islet transplantation", Diabetes, 2004, vol. 53, pp. 955-962. DOI: 10.2337/diabetes.53.4.955.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)
    if len(data) < 2:
        return np.nan

    ts = (pd.to_datetime(data.t.values[1]) - pd.to_datetime(data.t.values[0])).total_seconds() / 60
    step = interval / ts
    if step < 1 or step != int(step):
        warnings.warn(f'li: `interval` ({interval} min) is not a multiple of the sampling time ({ts:g} min).')
        return np.nan
    step = int(step)

    # All pairs of readings `interval` apart, in mmol/l
    g = data.glucose.values / 18.018
    d = g[step:] - g[:-step]
    d = d[~np.isnan(d)]
    if d.size == 0:
        return np.nan

    # sum(d^2 / h) over n pairs, divided by the n * h / 168 weeks they cover
    h = interval / 60
    return 168 * np.mean(d ** 2) / h ** 2


def poincare_sd(data):
    """
    Computes the SD1 and SD2 axes of the Poincaré plot (glucose[n] vs glucose[n+1]), ignoring nan values.

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with a column `glucose` containing the glucose data
        to analyze (in mg/dl)

    Returns
    -------
    sd1: float
        Spread across the identity line (in mg/dl).
    sd2: float
        Spread along the identity line (in mg/dl).
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    x = data.glucose.values[:-1]
    y = data.glucose.values[1:]
    return np.nanstd((y - x) / np.sqrt(2)), np.nanstd((y + x) / np.sqrt(2))


def _prepare_agp_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    df = data.copy()
    df['t'] = pd.to_datetime(df['t'])
    df = df.sort_values('t').dropna(subset=['t'])
    if df.empty:
        raise ValueError('`data` must contain at least one valid timestamp.')

    df['minute_of_day'] = df['t'].dt.hour * 60 + df['t'].dt.minute + df['t'].dt.second / 60
    df['day'] = df['t'].dt.normalize()
    return df


def agp_percentiles(glucose_profiles, bin_minutes: int = 15, smooth_bins: int = 3) -> pd.DataFrame:
    """
    Computes the Ambulatory Glucose Profile (AGP) percentile curves over the time of day.
    Samples of all profiles are pooled in time-of-day bins, and each percentile is smoothed with a circular
    moving average across midnight.

    Parameters
    ----------
    glucose_profiles : pd.DataFrame or list of pd.DataFrame
        One glucose profile or a list of glucose profiles. Each dataframe must contain
        columns `t` and `glucose` and have a homogeneous time grid.
    bin_minutes : int, optional, default: 15
        Width of the time-of-day bins in minutes.
    smooth_bins : int, optional, default: 3
        Half-width of the moving average window in bins.

    Returns
    -------
    pd.DataFrame
        Columns `p05`, `p25`, `p50`, `p75` and `p95` in mg/dL, indexed by minute of day from 0 to 1440
        (bin centers, plus both day edges).

    References
    ----------
    Battelino et al., "Clinical targets for continuous glucose monitoring data
    interpretation: recommendations from the international consensus on time in
    range", Diabetes Care, 2019, vol. 42, pp. 1593-1603. DOI: 10.2337/dci19-0028.
    """
    if isinstance(glucose_profiles, pd.DataFrame):
        glucose_profiles = [glucose_profiles]

    # Check input
    for profile in glucose_profiles:
        check_dataframe(profile)
        check_data_columns(profile)
        check_homogeneous_timegrid(profile)

    data = pd.concat([_prepare_agp_dataframe(d) for d in glucose_profiles], ignore_index=True)
    data = data.dropna(subset=['glucose'])
    if data.empty:
        raise ValueError('`glucose_profiles` must contain at least one non-NaN glucose value.')

    # Pool samples in time-of-day bins, then smooth circularly across midnight
    bins = (data['minute_of_day'] // bin_minutes) * bin_minutes
    agp = data.groupby(bins)['glucose'].quantile([0.05, 0.25, 0.50, 0.75, 0.95]).unstack()
    agp.columns = ['p05', 'p25', 'p50', 'p75', 'p95']
    agp = agp.reindex(np.arange(0, 1440, bin_minutes)).interpolate(limit_direction='both')
    padded = pd.concat([agp.iloc[-smooth_bins:], agp, agp.iloc[:smooth_bins]])
    agp = padded.rolling(2 * smooth_bins + 1, center=True, min_periods=1).mean().iloc[smooth_bins:-smooth_bins]
    agp.index = agp.index + bin_minutes / 2

    # Close the curve at both ends of the day
    edges = agp.iloc[[0, -1]].mean()
    agp.loc[0] = edges
    agp.loc[1440] = edges
    return agp.sort_index()


def roc_histogram(data, bin_width=0.25) -> pd.DataFrame:
    """
    Computes the histogram of the glucose rate of change between consecutive samples.

    Parameters
    ----------
    data : pandas.DataFrame
        Pandas dataframe with columns `t` and `glucose` (in mg/dl).
    bin_width : float, optional, default: 0.25
        Bin width in mg/dL/min. Bins are aligned to multiples of `bin_width`.

    Returns
    -------
    pd.DataFrame
        Columns `bin_start` and `bin_end` (mg/dL/min) and `count` (samples), one row per non-empty bin.
    """
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    # The sampling time needs at least two samples
    if data.t.values.size < 2:
        return pd.DataFrame({'bin_start': [], 'bin_end': [], 'count': []})

    ts = (pd.to_datetime(data.t.values[1]) - pd.to_datetime(data.t.values[0])).total_seconds() / 60
    roc = np.diff(data.glucose.values) / ts
    roc = roc[~np.isnan(roc)]

    counts = pd.Series(np.floor(roc / bin_width) * bin_width).value_counts().sort_index()
    return pd.DataFrame({'bin_start': counts.index, 'bin_end': counts.index + bin_width, 'count': counts.values})


def mean_glucose_by_time_of_day(data, bin_minutes=60, by_day=True) -> pd.DataFrame:
    """
    Computes the mean glucose in time-of-day bins, ignoring nan values.

    Parameters
    ----------
    data: pd.DataFrame
        Pandas dataframe with columns `t` and `glucose` containing the glucose data to analyze (in mg/dl).
    bin_minutes: int, optional, default: 60
        Width of the time-of-day bins (in min).
    by_day: bool, optional, default: True
        If True, returns one row per day. If False, returns one row pooling all days.

    Returns
    -------
    pd.DataFrame
        Mean glucose (in mg/dl), with one column per bin labeled by its first minute of day. Bins without glucose
        values are nan.
    """
    # Check input
    check_dataframe(data)
    check_data_columns(data)
    check_homogeneous_timegrid(data)

    df = _prepare_agp_dataframe(data)
    df['bin'] = (df['minute_of_day'] // bin_minutes) * bin_minutes
    if by_day:
        means = df.groupby(['day', 'bin'])['glucose'].mean().unstack()
    else:
        means = df.groupby('bin')['glucose'].mean().to_frame().T
    return means.reindex(columns=np.arange(0, 1440, bin_minutes))


def agp_summary(glucose_profiles) -> dict:
    """
    Summarizes the Ambulatory Glucose Profile (AGP) curves of `agp_percentiles`, pooling all profiles.

    Parameters
    ----------
    glucose_profiles : pd.DataFrame or list of pd.DataFrame
        One glucose profile or a list of glucose profiles. Each dataframe must contain
        columns `t` and `glucose` and have a homogeneous time grid.

    Returns
    -------
    dict
        - overnight_median: mean of the median curve between 00:00 and 06:00 (in mg/dl)
        - overnight_p25_min: lowest value of the 25th percentile curve between 00:00 and 06:00 (in mg/dl)
        - peak_median: highest value of the median curve (in mg/dl)
        - peak_minute: minute of day of `peak_median`
        - mean_iqr_width: mean distance between the 25th and 75th percentile curves (in mg/dl)
    """
    if isinstance(glucose_profiles, pd.DataFrame):
        glucose_profiles = [glucose_profiles]

    # Check input
    for profile in glucose_profiles:
        check_dataframe(profile)
        check_data_columns(profile)
        check_homogeneous_timegrid(profile)

    agp = agp_percentiles(glucose_profiles)
    night = agp.loc[0:360]
    return {
        'overnight_median': night['p50'].mean(),
        'overnight_p25_min': night['p25'].min(),
        'peak_median': agp['p50'].max(),
        'peak_minute': agp['p50'].idxmax(),
        'mean_iqr_width': (agp['p75'] - agp['p25']).mean(),
    }

import numpy as np
from statsmodels.stats.diagnostic import lilliefors
from scipy.stats import ttest_ind, ttest_rel, wilcoxon, mannwhitneyu

from py_agata.variability import *
from py_agata.time_in_ranges import *
from py_agata.risk import *
from py_agata.glycemic_transformation import *
from py_agata.inspection import *


def _cvga_best_control_zone(data):
    """
    Wraps `cvga` to return just the best-control-zone scalar (the first
    element of `profile_assessment`). `cvga` itself returns a 4-tuple
    (profile_assessment, profile_coordinates, best_control_index,
    best_controlled_coordinates), which cannot be assigned directly into a
    per-profile scalar metric array (as done in `analyze_one_arm` and, via
    it, `compare_two_arms`).
    """
    r_cvga, _, _, _ = cvga(data)
    return r_cvga[0]


def _compare_samples(r1, r2, is_paired, alpha):
    """
    Tests the difference between two samples as AGATA compareTwoArms does. Uses a t-test when either sample has fewer
    than 4 values or both pass the Lilliefors normality test, and a Wilcoxon signed-rank (paired) or Mann-Whitney U
    (unpaired) test otherwise. Nan values are ignored. Returns a dict with the p-value `p` and the rejection flag `h`.
    """
    n1, n2 = np.sum(~np.isnan(r1)), np.sum(~np.isnan(r2))
    p1 = lilliefors(r1[~np.isnan(r1)])[1] if n1 >= 4 else 0
    p2 = lilliefors(r2[~np.isnan(r2)])[1] if n2 >= 4 else 0
    gaussian = (p1 > 0.05 or np.isnan(p1)) and (p2 > 0.05 or np.isnan(p2))

    if n1 < 4 or n2 < 4 or gaussian:
        p = (ttest_rel if is_paired else ttest_ind)(r1, r2, nan_policy="omit").pvalue
    elif is_paired:
        both = ~np.isnan(r1) & ~np.isnan(r2)

        # scipy's wilcoxon fails on all-zero differences; MATLAB signrank returns p = 1
        if np.any(both) and np.all(r1[both] == r2[both]):
            return {"p": 1., "h": 0}
        p = wilcoxon(r1, r2, nan_policy="omit").pvalue
    else:
        p = mannwhitneyu(r1, r2, nan_policy="omit").pvalue

    return {"p": p, "h": np.nan if np.isnan(p) else 1 * (p < alpha)}


class Agata:
    """
    Core class of AGATA.

    ...
    Attributes
    ----------
    glycemic_target: str
        A string defining the set of glycemic targets to use.

    Methods
    -------
    analyze_glucose_profile():
        Analyzes a single glucose profile.
    analyze_variability():
        Computes only the variability metrics of a single glucose profile.
    analyze_time_in_ranges():
        Computes only the time in ranges metrics of a single glucose profile.
    analyze_risk():
        Computes only the risk metrics of a single glucose profile.
    analyze_glycemic_transformation():
        Computes only the glycemic transformation metrics of a single glucose profile.
    analyze_events():
        Computes only the events metrics of a single glucose profile.
    analyze_data_quality():
        Computes only the data quality metrics of a single glucose profile.
    """

    def __init__(self, glycemic_target='diabetes'):
        self.glycemic_target = glycemic_target

    def analyze_glucose_profile(self, data):
        """
        Analyzes a single glucose profile.

        Parameters
        ----------
        data: pd.DataFrame
            Pandas dataframe with a column `glucose` containing the glucose data to analyze (in mg/dl).

        Returns
        -------
        results: dict
            A dictionary containing the results of the analysis i.e.:
            - variability: dict
                A dictionary containing the values of the variability related metrics.
            - time_in_ranges: dict
                A dictionary containing the values of the time in range related metrics.
            - risk: dict
                A dictionary containing the values of the risk related metrics.
            - glycemic_transformation: dict
                A dictionary containing the values of the glycemic_transformation related metrics.
            - data_quality: dict
                A dictionary containing the values of the data quality related metrics.
            - events: dict
                A dictionary containing the values of the events related metrics.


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

        return {
            'variability': self.analyze_variability(data),
            'time_in_ranges': self.analyze_time_in_ranges(data),
            'risk': self.analyze_risk(data),
            'glycemic_transformation': self.analyze_glycemic_transformation(data),
            'events': self.analyze_events(data),
            'data_quality': self.analyze_data_quality(data),
        }

    def analyze_variability(self, data):
        """
        Computes the variability metrics of a single glucose profile.

        Parameters
        ----------
        data: pd.DataFrame
            Pandas dataframe with a column `glucose` containing the glucose data to analyze (in mg/dl).

        Returns
        -------
        results: dict
            The `variability` entry of `analyze_glucose_profile`.
        """
        # Check input
        check_dataframe(data)
        check_data_columns(data)
        check_homogeneous_timegrid(data)

        results = dict()
        results['mean_glucose'] = mean_glucose(data)
        results['median_glucose'] = median_glucose(data)
        results['std_glucose'] = std_glucose(data)
        results['cv_glucose'] = cv_glucose(data)
        results['range_glucose'] = range_glucose(data)
        results['iqr_glucose'] = iqr_glucose(data)
        results['auc_glucose'] = auc_glucose(data)
        results['gmi'] = gmi(data)
        results['cogi'] = cogi(data)
        results['conga'] = conga(data)
        results['j_index'] = j_index(data)
        results['mage_plus_index'] = mage_plus_index(data)
        results['mage_minus_index'] = mage_minus_index(data)
        results['mage_index'] = mage_index(data)
        results['ef_index'] = ef_index(data)
        results['modd'] = modd(data)
        results['sddm_index'] = sddm_index(data)
        results['sdw_index'] = sdw_index(data)
        results['std_glucose_roc'] = std_glucose_roc(data)
        r_cvga,_,_,_ = cvga(data)
        results['cvga'] = r_cvga[0]
        results['gvp'] = gvp(data)
        results['mag'] = mag(data)
        results['mad'] = mad(data)
        results['ea1c'] = ea1c(data)
        results['distance_traveled'] = distance_traveled(data)
        results['li'] = li(data)
        results['sd1'], results['sd2'] = poincare_sd(data)
        return results

    def analyze_time_in_ranges(self, data):
        """
        Computes the time in ranges metrics of a single glucose profile.

        Parameters
        ----------
        data: pd.DataFrame
            Pandas dataframe with a column `glucose` containing the glucose data to analyze (in mg/dl).

        Returns
        -------
        results: dict
            The `time_in_ranges` entry of `analyze_glucose_profile`.
        """
        # Check input
        check_dataframe(data)
        check_data_columns(data)
        check_homogeneous_timegrid(data)

        results = dict()
        results['time_in_target'] = time_in_target(data, self.glycemic_target)
        results['time_in_tight_target'] = time_in_tight_target(data, self.glycemic_target)
        results['time_in_hypoglycemia'] = time_in_hypoglycemia(data, self.glycemic_target)
        results['time_in_l1_hypoglycemia'] = time_in_l1_hypoglycemia(data, self.glycemic_target)
        results['time_in_l2_hypoglycemia'] = time_in_l2_hypoglycemia(data, self.glycemic_target)
        results['time_in_hyperglycemia'] = time_in_hyperglycemia(data, self.glycemic_target)
        results['time_in_l1_hyperglycemia'] = time_in_l1_hyperglycemia(data, self.glycemic_target)
        results['time_in_l2_hyperglycemia'] = time_in_l2_hyperglycemia(data, self.glycemic_target)
        return results

    def analyze_risk(self, data):
        """
        Computes the risk metrics of a single glucose profile.

        Parameters
        ----------
        data: pd.DataFrame
            Pandas dataframe with a column `glucose` containing the glucose data to analyze (in mg/dl).

        Returns
        -------
        results: dict
            The `risk` entry of `analyze_glucose_profile`.
        """
        # Check input
        check_dataframe(data)
        check_data_columns(data)
        check_homogeneous_timegrid(data)

        results = dict()
        results['adrr'] = adrr(data)
        results['lbgi'] = lbgi(data)
        results['hbgi'] = hbgi(data)
        results['bgri'] = bgri(data)
        results['gri'] = gri(data)
        return results

    def analyze_glycemic_transformation(self, data):
        """
        Computes the glycemic transformation metrics of a single glucose profile.

        Parameters
        ----------
        data: pd.DataFrame
            Pandas dataframe with a column `glucose` containing the glucose data to analyze (in mg/dl).

        Returns
        -------
        results: dict
            The `glycemic_transformation` entry of `analyze_glucose_profile`.
        """
        # Check input
        check_dataframe(data)
        check_data_columns(data)
        check_homogeneous_timegrid(data)

        results = dict()
        results['grade_score'] = grade_score(data)
        results['grade_hypo_score'] = grade_hypo_score(data)
        results['grade_hyper_score'] = grade_hyper_score(data)
        results['grade_eu_score'] = grade_eu_score(data)
        results['igc'] = igc(data)
        results['hypo_index'] = hypo_index(data)
        results['hyper_index'] = hyper_index(data)
        results['mr_index'] = mr_index(data)
        results['q_score'] = q_score(data)
        results['gdi'] = gdi(data)
        results['int_hypo'] = int_hypo(data)
        results['hypo_rv'] = hypo_rv(data)
        results['int_hyper'] = int_hyper(data)
        results['pgr'] = pgr(data)
        return results

    def analyze_events(self, data):
        """
        Computes the events metrics of a single glucose profile.

        Parameters
        ----------
        data: pd.DataFrame
            Pandas dataframe with a column `glucose` containing the glucose data to analyze (in mg/dl).

        Returns
        -------
        results: dict
            The `events` entry of `analyze_glucose_profile`.
        """
        # Check input
        check_dataframe(data)
        check_data_columns(data)
        check_homogeneous_timegrid(data)

        results = dict()
        results['hypoglycemic_events'] = find_hypoglycemic_events_by_level(data, glycemic_target=self.glycemic_target)
        results['hyperglycemic_events'] = find_hyperglycemic_events_by_level(data, glycemic_target=self.glycemic_target)
        results['extended_hypoglycemic_events'] = find_extended_hypoglycemic_events(data)
        return results

    def analyze_data_quality(self, data):
        """
        Computes the data quality metrics of a single glucose profile.

        Parameters
        ----------
        data: pd.DataFrame
            Pandas dataframe with a column `glucose` containing the glucose data to analyze (in mg/dl).

        Returns
        -------
        results: dict
            The `data_quality` entry of `analyze_glucose_profile`.
        """
        # Check input
        check_dataframe(data)
        check_data_columns(data)
        check_homogeneous_timegrid(data)

        results = dict()
        results['number_days_of_observation'] = number_days_of_observation(data)
        results['missing_glucose_percentage'] = missing_glucose_percentage(data)
        results['number_days_at_least_data'] = number_days_at_least_data(data)
        return results

    def analyze_one_arm(self, data):
        """
        Analyzes glucose data of one arm.

        Parameters
        ----------
        data: list of pd.DataFrame
            List of pandas dataframes with a column `glucose` containing the glucose data
            to analyze (in mg/dl).

        Returns
        -------
        results: dict
            A dictionary containing the results of the analysis i.e.:
            - variability: dict
                A dictionary containing the values of the variability related metrics.
            - time_in_ranges: dict
                A dictionary containing the values of the time in range related metrics.
            - risk: dict
                A dictionary containing the values of the risk related metrics.
            - glycemic_transformation: dict
                A dictionary containing the values of the glycemic_transformation related metrics.
            - data_quality: dict
                A dictionary containing the values of the data quality related metrics.
            - events: dict
                A dictionary containing the values of the events related metrics.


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
        for d in data:
            # Check input
            check_dataframe(d)
            check_data_columns(d)
            check_homogeneous_timegrid(d)

        results = dict()


        # Variability
        results["variability"] = dict()
        metric_list = [mean_glucose, median_glucose, std_glucose, cv_glucose, range_glucose, iqr_glucose,
                       auc_glucose, gmi, cogi, conga, j_index, mage_index, mage_minus_index, mage_plus_index,
                       ef_index, modd, sddm_index, sdw_index, std_glucose_roc, _cvga_best_control_zone,
                       gvp, mag, mad, ea1c, distance_traveled, li,
                       lambda d: poincare_sd(d)[0], lambda d: poincare_sd(d)[1]]
        metric_list_name = ['mean_glucose', 'median_glucose', 'std_glucose', 'cv_glucose', 'range_glucose',
                            'iqr_glucose',
                            'auc_glucose', 'gmi', 'cogi', 'conga', 'j_index', 'mage_index', 'mage_minus_index',
                            'mage_plus_index',
                            'ef_index', 'modd', 'sddm_index', 'sdw_index', 'std_glucose_roc', 'cvga',
                            'gvp', 'mag', 'mad', 'ea1c', 'distance_traveled', 'li', 'sd1', 'sd2']

        for m in range(len(metric_list_name)):
            results["variability"][metric_list_name[m]] = dict()
            results["variability"][metric_list_name[m]]["values"] = np.zeros(shape=(len(data),))
            for d in range(len(data)):
                results["variability"][metric_list_name[m]]["values"][d] = metric_list[m](data[d])
            results["variability"][metric_list_name[m]]["mean"] = np.nanmean(results["variability"][metric_list_name[m]]["values"])
            results["variability"][metric_list_name[m]]["std"] = np.nanstd(results["variability"][metric_list_name[m]]["values"])
            results["variability"][metric_list_name[m]]["median"] = np.nanmedian(results["variability"][metric_list_name[m]]["values"])
            results["variability"][metric_list_name[m]]["prc_5"] = np.nanpercentile(results["variability"][metric_list_name[m]]["values"], 5)
            results["variability"][metric_list_name[m]]["prc_25"] = np.nanpercentile(results["variability"][metric_list_name[m]]["values"], 25)
            results["variability"][metric_list_name[m]]["prc_75"] = np.nanpercentile(results["variability"][metric_list_name[m]]["values"], 75)
            results["variability"][metric_list_name[m]]["prc_95"] = np.nanpercentile(results["variability"][metric_list_name[m]]["values"], 95)


        # Time in ranges
        results["time_in_ranges"] = dict()
        metric_list = [time_in_target, time_in_tight_target, time_in_hypoglycemia,
                       time_in_l1_hypoglycemia, time_in_l2_hypoglycemia, time_in_hyperglycemia,
                       time_in_l1_hyperglycemia, time_in_l2_hyperglycemia]
        metric_list_name = ['time_in_target', 'time_in_tight_target', 'time_in_hypoglycemia',
                            'time_in_l1_hypoglycemia', 'time_in_l2_hypoglycemia', 'time_in_hyperglycemia',
                            'time_in_l1_hyperglycemia', 'time_in_l2_hyperglycemia']

        for m in range(len(metric_list_name)):
            results["time_in_ranges"][metric_list_name[m]] = dict()
            results["time_in_ranges"][metric_list_name[m]]["values"] = np.zeros(shape=(len(data),))
            for d in range(len(data)):
                results["time_in_ranges"][metric_list_name[m]]["values"][d] = metric_list[m](data[d], self.glycemic_target)
            results["time_in_ranges"][metric_list_name[m]]["mean"] = np.nanmean(
                results["time_in_ranges"][metric_list_name[m]]["values"])
            results["time_in_ranges"][metric_list_name[m]]["std"] = np.nanstd(
                results["time_in_ranges"][metric_list_name[m]]["values"])
            results["time_in_ranges"][metric_list_name[m]]["median"] = np.nanmedian(
                results["time_in_ranges"][metric_list_name[m]]["values"])
            results["time_in_ranges"][metric_list_name[m]]["prc_5"] = np.nanpercentile(
                results["time_in_ranges"][metric_list_name[m]]["values"], 5)
            results["time_in_ranges"][metric_list_name[m]]["prc_25"] = np.nanpercentile(
                results["time_in_ranges"][metric_list_name[m]]["values"], 25)
            results["time_in_ranges"][metric_list_name[m]]["prc_75"] = np.nanpercentile(
                results["time_in_ranges"][metric_list_name[m]]["values"], 75)
            results["time_in_ranges"][metric_list_name[m]]["prc_95"] = np.nanpercentile(
                results["time_in_ranges"][metric_list_name[m]]["values"], 95)

        # Risk
        results["risk"] = dict()
        metric_list = [adrr, lbgi, hbgi, bgri, gri]
        metric_list_name = ['adrr', 'lbgi', 'hbgi', 'bgri', 'gri']

        for m in range(len(metric_list_name)):
            results["risk"][metric_list_name[m]] = dict()
            results["risk"][metric_list_name[m]]["values"] = np.zeros(shape=(len(data),))
            for d in range(len(data)):
                results["risk"][metric_list_name[m]]["values"][d] = metric_list[m](data[d])
            results["risk"][metric_list_name[m]]["mean"] = np.nanmean(
                results["risk"][metric_list_name[m]]["values"])
            results["risk"][metric_list_name[m]]["std"] = np.nanstd(
                results["risk"][metric_list_name[m]]["values"])
            results["risk"][metric_list_name[m]]["median"] = np.nanmedian(
                results["risk"][metric_list_name[m]]["values"])
            results["risk"][metric_list_name[m]]["prc_5"] = np.nanpercentile(
                results["risk"][metric_list_name[m]]["values"], 5)
            results["risk"][metric_list_name[m]]["prc_25"] = np.nanpercentile(
                results["risk"][metric_list_name[m]]["values"], 25)
            results["risk"][metric_list_name[m]]["prc_75"] = np.nanpercentile(
                results["risk"][metric_list_name[m]]["values"], 75)
            results["risk"][metric_list_name[m]]["prc_95"] = np.nanpercentile(
                results["risk"][metric_list_name[m]]["values"], 95)

        # Glycemic transformation
        results["glycemic_transformation"] = dict()
        metric_list = [grade_score, grade_hypo_score, grade_hyper_score,
                       grade_eu_score, igc, hypo_index,
                       hyper_index, mr_index, q_score, gdi, int_hypo, hypo_rv, int_hyper, pgr]
        metric_list_name = ['grade_score', 'grade_hypo_score', 'grade_hyper_score',
                            'grade_eu_score', 'igc', 'hypo_index','hyper_index',
                            'mr_index', 'q_score', 'gdi', 'int_hypo', 'hypo_rv', 'int_hyper', 'pgr']

        for m in range(len(metric_list_name)):
            results["glycemic_transformation"][metric_list_name[m]] = dict()
            results["glycemic_transformation"][metric_list_name[m]]["values"] = np.zeros(shape=(len(data),))
            for d in range(len(data)):
                results["glycemic_transformation"][metric_list_name[m]]["values"][d] = metric_list[m](data[d])
            results["glycemic_transformation"][metric_list_name[m]]["mean"] = np.nanmean(
                results["glycemic_transformation"][metric_list_name[m]]["values"])
            results["glycemic_transformation"][metric_list_name[m]]["std"] = np.nanstd(
                results["glycemic_transformation"][metric_list_name[m]]["values"])
            results["glycemic_transformation"][metric_list_name[m]]["median"] = np.nanmedian(
                results["glycemic_transformation"][metric_list_name[m]]["values"])
            results["glycemic_transformation"][metric_list_name[m]]["prc_5"] = np.nanpercentile(
                results["glycemic_transformation"][metric_list_name[m]]["values"], 5)
            results["glycemic_transformation"][metric_list_name[m]]["prc_25"] = np.nanpercentile(
                results["glycemic_transformation"][metric_list_name[m]]["values"], 25)
            results["glycemic_transformation"][metric_list_name[m]]["prc_75"] = np.nanpercentile(
                results["glycemic_transformation"][metric_list_name[m]]["values"], 75)
            results["glycemic_transformation"][metric_list_name[m]]["prc_95"] = np.nanpercentile(
                results["glycemic_transformation"][metric_list_name[m]]["values"], 95)

        # Data quality
        results["data_quality"] = dict()
        metric_list = [number_days_of_observation, missing_glucose_percentage, number_days_at_least_data]
        metric_list_name = ['number_days_of_observation', 'missing_glucose_percentage', 'number_days_at_least_data']

        for m in range(len(metric_list_name)):
            results["data_quality"][metric_list_name[m]] = dict()
            results["data_quality"][metric_list_name[m]]["values"] = np.zeros(shape=(len(data),))
            for d in range(len(data)):
                results["data_quality"][metric_list_name[m]]["values"][d] = metric_list[m](data[d])
            results["data_quality"][metric_list_name[m]]["mean"] = np.nanmean(
                results["data_quality"][metric_list_name[m]]["values"])
            results["data_quality"][metric_list_name[m]]["std"] = np.nanstd(
                results["data_quality"][metric_list_name[m]]["values"])
            results["data_quality"][metric_list_name[m]]["median"] = np.nanmedian(
                results["data_quality"][metric_list_name[m]]["values"])
            results["data_quality"][metric_list_name[m]]["prc_5"] = np.nanpercentile(
                results["data_quality"][metric_list_name[m]]["values"], 5)
            results["data_quality"][metric_list_name[m]]["prc_25"] = np.nanpercentile(
                results["data_quality"][metric_list_name[m]]["values"], 25)
            results["data_quality"][metric_list_name[m]]["prc_75"] = np.nanpercentile(
                results["data_quality"][metric_list_name[m]]["values"], 75)
            results["data_quality"][metric_list_name[m]]["prc_95"] = np.nanpercentile(
                results["data_quality"][metric_list_name[m]]["values"], 95)

        # Events
        results["events"] = dict()
        results["events"]["hyperglycemic_events"] = dict()
        results["events"]["hyperglycemic_events"]["hyper"] = dict()
        results["events"]["hyperglycemic_events"]["hyper"]["mean_duration"] = dict()
        results["events"]["hyperglycemic_events"]["hyper"]["mean_duration"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["hyperglycemic_events"]["hyper"]["events_per_week"] = dict()
        results["events"]["hyperglycemic_events"]["hyper"]["events_per_week"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["hyperglycemic_events"]["l1"] = dict()
        results["events"]["hyperglycemic_events"]["l1"]["mean_duration"] = dict()
        results["events"]["hyperglycemic_events"]["l1"]["mean_duration"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["hyperglycemic_events"]["l1"]["events_per_week"] = dict()
        results["events"]["hyperglycemic_events"]["l1"]["events_per_week"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["hyperglycemic_events"]["l2"] = dict()
        results["events"]["hyperglycemic_events"]["l2"]["mean_duration"] = dict()
        results["events"]["hyperglycemic_events"]["l2"]["mean_duration"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["hyperglycemic_events"]["l2"]["events_per_week"] = dict()
        results["events"]["hyperglycemic_events"]["l2"]["events_per_week"]["values"] = np.zeros(shape=(len(data),))

        results["events"]["hypoglycemic_events"] = dict()
        results["events"]["hypoglycemic_events"]["hypo"] = dict()
        results["events"]["hypoglycemic_events"]["hypo"]["mean_duration"] = dict()
        results["events"]["hypoglycemic_events"]["hypo"]["mean_duration"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["hypoglycemic_events"]["hypo"]["events_per_week"] = dict()
        results["events"]["hypoglycemic_events"]["hypo"]["events_per_week"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["hypoglycemic_events"]["l1"] = dict()
        results["events"]["hypoglycemic_events"]["l1"]["mean_duration"] = dict()
        results["events"]["hypoglycemic_events"]["l1"]["mean_duration"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["hypoglycemic_events"]["l1"]["events_per_week"] = dict()
        results["events"]["hypoglycemic_events"]["l1"]["events_per_week"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["hypoglycemic_events"]["l2"] = dict()
        results["events"]["hypoglycemic_events"]["l2"]["mean_duration"] = dict()
        results["events"]["hypoglycemic_events"]["l2"]["mean_duration"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["hypoglycemic_events"]["l2"]["events_per_week"] = dict()
        results["events"]["hypoglycemic_events"]["l2"]["events_per_week"]["values"] = np.zeros(shape=(len(data),))

        results["events"]["extended_hypoglycemic_events"] = dict()
        results["events"]["extended_hypoglycemic_events"]["mean_duration"] = dict()
        results["events"]["extended_hypoglycemic_events"]["mean_duration"]["values"] = np.zeros(shape=(len(data),))
        results["events"]["extended_hypoglycemic_events"]["events_per_week"] = dict()
        results["events"]["extended_hypoglycemic_events"]["events_per_week"]["values"] = np.zeros(shape=(len(data),))

        for d in range(len(data)):
            r = find_hyperglycemic_events_by_level(data[d], glycemic_target=self.glycemic_target)
            results["events"]["hyperglycemic_events"]["hyper"]["mean_duration"]["values"][d] = r["hyper"]["mean_duration"]
            results["events"]["hyperglycemic_events"]["hyper"]["events_per_week"]["values"][d] = r["hyper"]["events_per_week"]
            results["events"]["hyperglycemic_events"]["l1"]["mean_duration"]["values"][d] = r["l1"]["mean_duration"]
            results["events"]["hyperglycemic_events"]["l1"]["events_per_week"]["values"][d] = r["l1"]["events_per_week"]
            results["events"]["hyperglycemic_events"]["l2"]["mean_duration"]["values"][d] = r["l2"]["mean_duration"]
            results["events"]["hyperglycemic_events"]["l2"]["events_per_week"]["values"][d] = r["l2"]["events_per_week"]

            r = find_hypoglycemic_events_by_level(data[d], glycemic_target=self.glycemic_target)
            results["events"]["hypoglycemic_events"]["hypo"]["mean_duration"]["values"][d] = r["hypo"]["mean_duration"]
            results["events"]["hypoglycemic_events"]["hypo"]["events_per_week"]["values"][d] = r["hypo"]["events_per_week"]
            results["events"]["hypoglycemic_events"]["l1"]["mean_duration"]["values"][d] = r["l1"]["mean_duration"]
            results["events"]["hypoglycemic_events"]["l1"]["events_per_week"]["values"][d] = r["l1"]["events_per_week"]
            results["events"]["hypoglycemic_events"]["l2"]["mean_duration"]["values"][d] = r["l2"]["mean_duration"]
            results["events"]["hypoglycemic_events"]["l2"]["events_per_week"]["values"][d] = r["l2"]["events_per_week"]

            r = find_extended_hypoglycemic_events(data[d])
            results["events"]["extended_hypoglycemic_events"]["mean_duration"]["values"][d] = r["mean_duration"]
            results["events"]["extended_hypoglycemic_events"]["events_per_week"]["values"][d] = r["events_per_week"]

        stat = ["mean", "std", "median"]
        f_stat = [np.nanmean, np.nanstd, np.nanmedian]
        prc = ["prc_5","prc_25","prc_75","prc_95"]
        qs = [5, 25, 75, 95]
        for s in range(len(stat)):
            results["events"]["hyperglycemic_events"]["hyper"]["mean_duration"][stat[s]] = f_stat[s](results["events"]["hyperglycemic_events"]["hyper"]["mean_duration"]["values"])
            results["events"]["hyperglycemic_events"]["hyper"]["events_per_week"][stat[s]] = f_stat[s](results["events"]["hyperglycemic_events"]["hyper"]["events_per_week"]["values"])
            results["events"]["hyperglycemic_events"]["l1"]["mean_duration"][stat[s]] = f_stat[s](results["events"]["hyperglycemic_events"]["l1"]["mean_duration"]["values"])
            results["events"]["hyperglycemic_events"]["l1"]["events_per_week"][stat[s]] = f_stat[s](results["events"]["hyperglycemic_events"]["l1"]["events_per_week"]["values"])
            results["events"]["hyperglycemic_events"]["l2"]["mean_duration"][stat[s]] = f_stat[s](results["events"]["hyperglycemic_events"]["l2"]["mean_duration"]["values"])
            results["events"]["hyperglycemic_events"]["l2"]["events_per_week"][stat[s]] = f_stat[s](results["events"]["hyperglycemic_events"]["l2"]["events_per_week"]["values"])

            results["events"]["hypoglycemic_events"]["hypo"]["mean_duration"][stat[s]] = f_stat[s](results["events"]["hypoglycemic_events"]["hypo"]["mean_duration"]["values"])
            results["events"]["hypoglycemic_events"]["hypo"]["events_per_week"][stat[s]] = f_stat[s](results["events"]["hypoglycemic_events"]["hypo"]["events_per_week"]["values"])
            results["events"]["hypoglycemic_events"]["l1"]["mean_duration"][stat[s]] = f_stat[s](results["events"]["hypoglycemic_events"]["l1"]["mean_duration"]["values"])
            results["events"]["hypoglycemic_events"]["l1"]["events_per_week"][stat[s]] = f_stat[s](results["events"]["hypoglycemic_events"]["l1"]["events_per_week"]["values"])
            results["events"]["hypoglycemic_events"]["l2"]["mean_duration"][stat[s]] = f_stat[s](results["events"]["hypoglycemic_events"]["l2"]["mean_duration"]["values"])
            results["events"]["hypoglycemic_events"]["l2"]["events_per_week"][stat[s]] = f_stat[s](results["events"]["hypoglycemic_events"]["l2"]["events_per_week"]["values"])

            results["events"]["extended_hypoglycemic_events"]["mean_duration"][stat[s]] = f_stat[s](results["events"]["extended_hypoglycemic_events"]["mean_duration"]["values"])
            results["events"]["extended_hypoglycemic_events"]["events_per_week"][stat[s]] = f_stat[s](results["events"]["extended_hypoglycemic_events"]["events_per_week"]["values"])

        for s in range(len(prc)):
            results["events"]["hyperglycemic_events"]["hyper"]["mean_duration"][prc[s]] = np.nanpercentile(results["events"]["hyperglycemic_events"]["hyper"]["mean_duration"]["values"], qs[s])
            results["events"]["hyperglycemic_events"]["hyper"]["events_per_week"][prc[s]] = np.nanpercentile(results["events"]["hyperglycemic_events"]["hyper"]["events_per_week"]["values"], qs[s])
            results["events"]["hyperglycemic_events"]["l1"]["mean_duration"][prc[s]] = np.nanpercentile(results["events"]["hyperglycemic_events"]["l1"]["mean_duration"]["values"], qs[s])
            results["events"]["hyperglycemic_events"]["l1"]["events_per_week"][prc[s]] = np.nanpercentile(results["events"]["hyperglycemic_events"]["l1"]["events_per_week"]["values"], qs[s])
            results["events"]["hyperglycemic_events"]["l2"]["mean_duration"][prc[s]] = np.nanpercentile(results["events"]["hyperglycemic_events"]["l2"]["mean_duration"]["values"], qs[s])
            results["events"]["hyperglycemic_events"]["l2"]["events_per_week"][prc[s]] = np.nanpercentile(results["events"]["hyperglycemic_events"]["l2"]["events_per_week"]["values"], qs[s])

            results["events"]["hypoglycemic_events"]["hypo"]["mean_duration"][prc[s]] = np.nanpercentile(results["events"]["hypoglycemic_events"]["hypo"]["mean_duration"]["values"], qs[s])
            results["events"]["hypoglycemic_events"]["hypo"]["events_per_week"][prc[s]] = np.nanpercentile(results["events"]["hypoglycemic_events"]["hypo"]["events_per_week"]["values"], qs[s])
            results["events"]["hypoglycemic_events"]["l1"]["mean_duration"][prc[s]] = np.nanpercentile(results["events"]["hypoglycemic_events"]["l1"]["mean_duration"]["values"], qs[s])
            results["events"]["hypoglycemic_events"]["l1"]["events_per_week"][prc[s]] = np.nanpercentile(results["events"]["hypoglycemic_events"]["l1"]["events_per_week"]["values"], qs[s])
            results["events"]["hypoglycemic_events"]["l2"]["mean_duration"][prc[s]] = np.nanpercentile(results["events"]["hypoglycemic_events"]["l2"]["mean_duration"]["values"], qs[s])
            results["events"]["hypoglycemic_events"]["l2"]["events_per_week"][prc[s]] = np.nanpercentile(results["events"]["hypoglycemic_events"]["l2"]["events_per_week"]["values"], qs[s])

            results["events"]["extended_hypoglycemic_events"]["mean_duration"][prc[s]] = np.nanpercentile(results["events"]["extended_hypoglycemic_events"]["mean_duration"]["values"], qs[s])
            results["events"]["extended_hypoglycemic_events"]["events_per_week"][prc[s]] = np.nanpercentile(results["events"]["extended_hypoglycemic_events"]["events_per_week"]["values"], qs[s])

        return results

    def compare_two_arms(self, arm_1, arm_2, is_paired, alpha):
        """
        Analyzes and compares glucose data of one arm.

        Parameters
        ----------
        arm_1: list of pd.DataFrame
            List of pandas dataframes with a column `glucose` containing the glucose data
            to analyze (in mg/dl). These are the data of the first arm
        arm_2: list of pd.DataFrame
            List of pandas dataframes with a column `glucose` containing the glucose data
            to analyze (in mg/dl). These are the data of the second arm
         is_paired: bool
            A boolean flag defining whether to run paired or unpaired analysis. Commonly paired tests are performed
            when data of the same patients are present in both arms, unpaired otherwise
        alpha: float
            The significance level to use during the statistical analysis

        Returns
        -------
        results: dict
            A dictionary containing two dictionaries (`arm_1` and `arm_2`) each containing the results of the analysis
             of the two arms with fields:
            - variability: dict
                A dictionary containing the values of the variability related metrics.
            - time_in_ranges: dict
                A dictionary containing the values of the time in range related metrics.
            - risk: dict
                A dictionary containing the values of the risk related metrics.
            - glycemic_transformation: dict
                A dictionary containing the values of the glycemic_transformation related metrics.
            - data_quality: dict
                A dictionary containing the values of the data quality related metrics.
            - events: dict
                A dictionary containing the values of the events related metrics.

         stats: dict
            A structure that contains for each of the considered metrics the result of the statistical test with
            field `p` (p-value value) and `h` null hypothesis accepted or rejected. Statistical tests are:
                - t-test if the test `is_paired` and the samples are both gaussian distributed
                (checked with the Lilliefors test)
                - unpaired t-test if the test not `is_paired` and the samples are both gaussian distributed
                (checked with the Lilliefors test)
                - Wilcoxon rank test if the test `is_paired` and at least one of the samples is not gaussian distributed
                (checked with the Lilliefors test)
                - Mann-Whitney U-test if the test not `is_paired` and at least one of the samples is not gaussian
                distributed (checked with the Lilliefors test).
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
        for d in arm_1:
            # Check input
            check_dataframe(d)
            check_data_columns(d)
            check_homogeneous_timegrid(d)
        for d in arm_2:
            # Check input
            check_dataframe(d)
            check_data_columns(d)
            check_homogeneous_timegrid(d)

        if is_paired and len(arm_1) != len(arm_2):
            raise ValueError("compare_two_arms: arm_1 and arm_2 must have the same length when is_paired is True.")

        results = dict()
        results["arm_1"] = self.analyze_one_arm(arm_1)
        results["arm_2"] = self.analyze_one_arm(arm_2)
        stats = dict()

        # Variability
        stats["variability"] = dict()
        metric_list_name = ['mean_glucose', 'median_glucose', 'std_glucose', 'cv_glucose', 'range_glucose',
                            'iqr_glucose',
                            'auc_glucose', 'gmi', 'cogi', 'conga', 'j_index', 'mage_index', 'mage_minus_index',
                            'mage_plus_index',
                            'ef_index', 'modd', 'sddm_index', 'sdw_index', 'std_glucose_roc', 'cvga',
                            'gvp', 'mag', 'mad', 'ea1c', 'distance_traveled', 'li', 'sd1', 'sd2']

        for m in metric_list_name:
            r1 = results["arm_1"]["variability"][m]["values"]
            r2 = results["arm_2"]["variability"][m]["values"]

            stats["variability"][m] = _compare_samples(r1, r2, is_paired, alpha)

        # Time in ranges
        stats["time_in_ranges"] = dict()
        metric_list_name = ['time_in_target', 'time_in_tight_target', 'time_in_hypoglycemia',
                            'time_in_l1_hypoglycemia', 'time_in_l2_hypoglycemia', 'time_in_hyperglycemia',
                            'time_in_l1_hyperglycemia', 'time_in_l2_hyperglycemia']

        for m in metric_list_name:
            r1 = results["arm_1"]["time_in_ranges"][m]["values"]
            r2 = results["arm_2"]["time_in_ranges"][m]["values"]

            stats["time_in_ranges"][m] = _compare_samples(r1, r2, is_paired, alpha)
        # Risk
        stats["risk"] = dict()
        metric_list_name = ['adrr', 'lbgi', 'hbgi', 'bgri', 'gri']

        for m in metric_list_name:
            r1 = results["arm_1"]["risk"][m]["values"]
            r2 = results["arm_2"]["risk"][m]["values"]

            stats["risk"][m] = _compare_samples(r1, r2, is_paired, alpha)

        # Glycemic transformation
        stats["glycemic_transformation"] = dict()
        metric_list_name = ['grade_score', 'grade_hypo_score', 'grade_hyper_score',
                                        'grade_eu_score', 'igc', 'hypo_index', 'hyper_index',
                                        'mr_index', 'q_score', 'gdi', 'int_hypo', 'hypo_rv', 'int_hyper', 'pgr']

        for m in metric_list_name:
            r1 = results["arm_1"]["glycemic_transformation"][m]["values"]
            r2 = results["arm_2"]["glycemic_transformation"][m]["values"]

            stats["glycemic_transformation"][m] = _compare_samples(r1, r2, is_paired, alpha)

        # Data quality
        stats["data_quality"] = dict()
        metric_list_name = ['number_days_of_observation', 'missing_glucose_percentage', 'number_days_at_least_data']

        for m in metric_list_name:
            r1 = results["arm_1"]["data_quality"][m]["values"]
            r2 = results["arm_2"]["data_quality"][m]["values"]

            stats["data_quality"][m] = _compare_samples(r1, r2, is_paired, alpha)

        # Events
        stats["events"] = dict()
        stats["events"]["hypoglycemic_events"] = dict()
        stats["events"]["hypoglycemic_events"]["hypo"] = dict()
        stats["events"]["hypoglycemic_events"]["l1"] = dict()
        stats["events"]["hypoglycemic_events"]["l2"] = dict()
        stats["events"]["hyperglycemic_events"] = dict()
        stats["events"]["hyperglycemic_events"]["hyper"] = dict()
        stats["events"]["hyperglycemic_events"]["l1"] = dict()
        stats["events"]["hyperglycemic_events"]["l2"] = dict()

        cat = ["hypoglycemic_events"]
        sub_cat = ['hypo', 'l1', 'l2']
        metric_list_name = ['mean_duration', 'events_per_week']

        for c in cat:
            for s in sub_cat:
                for m in metric_list_name:
                    r1 = results["arm_1"]["events"][c][s][m]["values"]
                    r2 = results["arm_2"]["events"][c][s][m]["values"]
                    stats["events"][c][s][m] = _compare_samples(r1, r2, is_paired, alpha)

        cat = ["hyperglycemic_events"]
        sub_cat = ['hyper', 'l1', 'l2']
        metric_list_name = ['mean_duration', 'events_per_week']

        for c in cat:
            for s in sub_cat:
                for m in metric_list_name:
                    r1 = results["arm_1"]["events"][c][s][m]["values"]
                    r2 = results["arm_2"]["events"][c][s][m]["values"]
                    stats["events"][c][s][m] = _compare_samples(r1, r2, is_paired, alpha)

        stats["events"]["extended_hypoglycemic_events"] = dict()
        for m in metric_list_name:
            r1 = results["arm_1"]["events"]["extended_hypoglycemic_events"][m]["values"]
            r2 = results["arm_2"]["events"]["extended_hypoglycemic_events"][m]["values"]
            stats["events"]["extended_hypoglycemic_events"][m] = _compare_samples(r1, r2, is_paired, alpha)

        return results, stats

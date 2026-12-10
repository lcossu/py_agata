import numpy as np
import pandas as pd
import pytest

from py_agata.events import after_meal_auc, meal_bolus_timing, meal_response_metrics, tdi


def _day():
    t = pd.date_range('2000-01-01', periods=288, freq='5min')
    data = pd.DataFrame({'t': t, 'glucose': 100., 'cho': 0., 'bolus': 0., 'basal': 0.01})

    # Meal at 12:00, peak 200 at 12:30, back to 125 one hour after the peak
    meal = 144
    data.loc[meal, 'cho'] = 50.
    data.loc[meal, 'bolus'] = 5.
    data.loc[meal + 6, 'glucose'] = 200.
    data.loc[meal + 18:meal + 20, 'glucose'] = 125.
    return data


def test_tdi():
    # 5 U bolus + 0.01 U/min over 1440 min
    assert np.isclose(tdi(_day()), 5 + 14.4)


def test_meal_response_metrics():
    m = meal_response_metrics(_day())[0]
    assert m['peak_glucose'] - m['baseline_glucose'] == m['glucose_rise_to_peak']
    assert m['glucose_rise_to_peak'] == 100.
    assert m['time_to_peak'] == 30.
    assert m['percent_baseline_recovery_one_hour_after_peak'] == 75.


def test_meal_response_metrics_finds_late_peak():
    data = _day()
    data.loc[144 + 6, 'glucose'] = 100.
    data.loc[144 + 21, 'glucose'] = 200.
    assert meal_response_metrics(data)[0]['time_to_peak'] == 105.


def test_after_meal_auc():
    data = _day()
    data['glucose'] = 100.
    (_, auc), = after_meal_auc(data, t_span=120)
    assert np.isclose(auc, 100. * 120)


def _bolus_timing(meals, boluses, **kwargs):
    data = _day()
    data[['cho', 'bolus']] = 0.
    data.loc[meals, 'cho'] = 50.
    data.loc[boluses, 'bolus'] = 5.
    return meal_bolus_timing(data, **kwargs)


def _bolus_delays(meals, boluses, **kwargs):
    return [m['bolus_delay'] for m in _bolus_timing(meals, boluses, **kwargs)['events']]


def test_meal_bolus_timing_signs_and_missed_meals():
    # Bolus 15 min early, 20 min late, missed
    np.testing.assert_equal(_bolus_delays([100, 150, 200], [97, 154]), [-15., 20., np.nan])


def test_meal_bolus_timing_window():
    assert _bolus_delays([100], [112]) == [60.]
    np.testing.assert_equal(_bolus_delays([100], [112], post_meal_window=30), [np.nan])


def test_meal_bolus_timing_uses_each_bolus_once():
    # One bolus between two meals goes to the closer one
    np.testing.assert_equal(_bolus_delays([100, 106], [104]), [np.nan, -10.])


def test_meal_bolus_timing_stats():
    # Delays -15, 20, missed, 0
    stats = _bolus_timing([90, 150, 198, 240], [87, 154, 216, 240])['stats']
    assert stats['n_meals'] == 4
    assert stats['missed_percentage'] == 25.
    for side in ['before', 'with', 'after']:
        assert np.isclose(stats[f'{side}_percentage'], 100 / 3)
    expected = {'mean': 5 / 3, 'std': np.std([-15, 20, 0], ddof=1), 'median': 0, 'q1': -7.5, 'q3': 10, 'min': -15,
                'max': 20}
    for k, v in expected.items():
        assert np.isclose(stats[f'{k}_delay'], v)


def test_meal_bolus_timing_stats_without_pairs():
    no_meals = _bolus_timing([], [100])
    assert no_meals['events'] == []
    assert no_meals['stats']['n_meals'] == 0
    assert np.isnan(no_meals['stats']['missed_percentage'])

    all_missed = _bolus_timing([100], [])['stats']
    assert all_missed['missed_percentage'] == 100.
    assert np.isnan(all_missed['mean_delay']) and np.isnan(all_missed['after_percentage'])


@pytest.mark.parametrize('function, column', [
    (after_meal_auc, 'cho'),
    (meal_response_metrics, 'cho'),
    (meal_bolus_timing, 'cho'),
    (meal_bolus_timing, 'bolus'),
    (tdi, 'bolus'),
    (tdi, 'basal'),
])
def test_missing_event_column(function, column):
    with pytest.raises(ValueError, match=f"Event column '{column}' not found"):
        function(_day().drop(columns=column))

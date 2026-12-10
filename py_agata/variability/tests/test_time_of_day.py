import numpy as np
import pandas as pd
import pytest

from py_agata.variability import agp_percentiles, agp_summary, mean_glucose_by_time_of_day
from py_agata.visualization import plot_lasagna


@pytest.fixture
def data():
    # Two days at 100 and 140 mg/dL, with a 60 mg/dL rise from 12:00 to 15:00
    t = pd.date_range('2024-01-01', periods=2 * 288, freq='5min')
    glucose = np.where(t.day == 1, 100., 140.) + np.where((t.hour >= 12) & (t.hour < 15), 60., 0.)
    return pd.DataFrame({'t': t, 'glucose': glucose})


def test_agp_summary(data):
    summary = agp_summary(data)
    agp = agp_percentiles(data)

    assert summary['overnight_median'] == pytest.approx(120)
    assert summary['overnight_p25_min'] == pytest.approx(100)
    assert summary['peak_median'] == pytest.approx(180)
    assert 12 * 60 <= summary['peak_minute'] < 15 * 60
    assert summary['mean_iqr_width'] == pytest.approx((agp['p75'] - agp['p25']).mean())
    assert agp_summary([data, data])['overnight_median'] == pytest.approx(120)


def test_mean_glucose_by_time_of_day(data):
    data.loc[data['t'].dt.hour == 5, 'glucose'] = np.nan
    days = mean_glucose_by_time_of_day(data)
    assert days.shape == (2, 24)
    assert days[0].to_list() == [100, 140]
    assert days[720].to_list() == [160, 200]
    assert days[300].isna().all()
    np.testing.assert_array_equal(plot_lasagna(data).data[0].z, days.values)

    pooled = mean_glucose_by_time_of_day(data, by_day=False)
    assert pooled.shape == (1, 24)
    assert pooled[720].iloc[0] == 180


@pytest.mark.parametrize('function', [agp_summary, mean_glucose_by_time_of_day])
def test_irregular_grid_is_rejected(data, function):
    with pytest.raises(Exception, match='homogeneous timegrid'):
        function(data.drop(index=range(10, 20)))

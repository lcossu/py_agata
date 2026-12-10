import pandas as pd
import numpy as np
import datetime
from datetime import datetime, timedelta

from py_agata.processing import retime_glucose


def test_retime_glucose():
    """
    Unit test of retime_glucose function.

    Parameters
    ----------
    None

    Returns
    -------
    None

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
    # Set test data
    t = np.arange(datetime(2000, 1, 1, 0, 0, 0), datetime(2000, 1, 1, 0, 0, 0)+timedelta(minutes=30), timedelta(minutes=5)).astype(
        datetime)
    t[0] = t[0].replace(second=17)
    t[1] = t[1].replace(second=33)
    t[2] = t[2].replace(second=58)
    t[3] = t[3].replace(second=58)
    t[4] = t[4].replace(second=10)
    t[5] = t[5].replace(second=59)

    glucose = np.ones(shape=(t.size,))
    glucose[0] = 40
    glucose[1] = 50
    glucose[2:4] = [np.nan, np.nan]
    glucose[4:6] = [120, 120]

    d = {'t': t, 'glucose': glucose}
    data = pd.DataFrame(data=d)

    #Tests
    results = retime_glucose(data, 5)

    # 1. check retime (timestep = 5)

    assert results.glucose.values[0] == 40
    assert results.glucose.values[1] == 50
    assert np.isnan(results.glucose.values[2])
    assert np.isnan(results.glucose.values[3])
    assert results.glucose.values[4] == 120
    assert results.glucose.values[5] == 120

    assert pd.to_datetime(results.t.values[0]).to_pydatetime().second == 0
    assert pd.to_datetime(results.t.values[1]).to_pydatetime().second == 0
    assert pd.to_datetime(results.t.values[2]).to_pydatetime().second == 0
    assert pd.to_datetime(results.t.values[3]).to_pydatetime().second == 0
    assert pd.to_datetime(results.t.values[4]).to_pydatetime().second == 0
    assert pd.to_datetime(results.t.values[5]).to_pydatetime().second == 0

    assert pd.to_datetime(results.t.values[0]).to_pydatetime().minute == 0
    assert pd.to_datetime(results.t.values[1]).to_pydatetime().minute == 5
    assert pd.to_datetime(results.t.values[2]).to_pydatetime().minute == 10
    assert pd.to_datetime(results.t.values[3]).to_pydatetime().minute == 15
    assert pd.to_datetime(results.t.values[4]).to_pydatetime().minute == 20
    assert pd.to_datetime(results.t.values[5]).to_pydatetime().minute == 25

    # 2. check retime (timestep = 10)
    results = retime_glucose(data, 10)

    assert results.glucose.values[0] == 40
    assert results.glucose.values[1] == 50
    assert results.glucose.values[2] == 120

    assert pd.to_datetime(results.t.values[0]).to_pydatetime().second == 0
    assert pd.to_datetime(results.t.values[1]).to_pydatetime().second == 0
    assert pd.to_datetime(results.t.values[2]).to_pydatetime().second == 0

    assert pd.to_datetime(results.t.values[0]).to_pydatetime().minute == 0
    assert pd.to_datetime(results.t.values[1]).to_pydatetime().minute == 10
    assert pd.to_datetime(results.t.values[2]).to_pydatetime().minute == 20

    # 3. check retime (timestep = 12)
    results = retime_glucose(data, 12)

    assert results.glucose.values[0] == 45
    assert np.isnan(results.glucose.values[1])
    assert results.glucose.values[2] == 120

    assert pd.to_datetime(results.t.values[0]).to_pydatetime().second == 0
    assert pd.to_datetime(results.t.values[1]).to_pydatetime().second == 0
    assert pd.to_datetime(results.t.values[2]).to_pydatetime().second == 0

    assert pd.to_datetime(results.t.values[0]).to_pydatetime().minute == 0
    assert pd.to_datetime(results.t.values[1]).to_pydatetime().minute == 12
    assert pd.to_datetime(results.t.values[2]).to_pydatetime().minute == 24


def test_retime_glucose_matches_exhaustive_search():
    """
    Each datapoint goes to the nearest timestamp of the grid (the earlier one on a tie), and conflicts are averaged.
    """
    rng = np.random.default_rng(0)
    for timestep in (1, 5, 7, 10, 15):
        n = 288
        t = pd.date_range('2024-03-01 00:02:31', periods=n, freq='5min')
        t = t + pd.to_timedelta(rng.integers(-100, 100, n), unit='s')
        data = pd.DataFrame({'t': t, 'glucose': rng.uniform(40, 400, n)})
        data.loc[rng.random(n) < 0.05, 'glucose'] = np.nan
        data = data[rng.random(n) > 0.1]
        data = pd.concat([data, data.iloc[[3, 50]]]).sort_values('t')

        results = retime_glucose(data, timestep)

        bins = [[] for _ in range(len(results))]
        for t_i, g_i in zip(data.t, data.glucose):
            if not np.isnan(g_i):
                bins[np.argmin(np.abs(results.t - t_i).values)].append(g_i)
        expected = [np.mean(b) if b else np.nan for b in bins]
        np.testing.assert_allclose(results.glucose, expected)


def test_retime_glucose_tie():
    data = pd.DataFrame({'t': pd.to_datetime(['2024-03-01 00:00:00', '2024-03-01 00:02:30', '2024-03-01 00:12:00']),
                         'glucose': [100., 120., 150.]})
    results = retime_glucose(data, 5)
    np.testing.assert_allclose(results.glucose, [110., np.nan, 150.])


def test_retime_glucose_keeps_last_datapoint():
    t = pd.date_range('2024-03-01', periods=4, freq='5min')
    data = pd.DataFrame({'t': t, 'glucose': [100., 100., 100., 200.]})
    results = retime_glucose(data, 5)
    assert list(results.t) == list(t)
    assert list(results.glucose) == [100., 100., 100., 200.]

    # A single datapoint
    assert list(retime_glucose(data[-1:], 5).glucose) == [200.]

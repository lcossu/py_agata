import numpy as np
import pandas as pd
import pytest

from py_agata.py_agata import Agata

FAMILIES = ['variability', 'time_in_ranges', 'risk', 'glycemic_transformation', 'events', 'data_quality']


@pytest.fixture
def data():
    n = 2 * 288
    glucose = 150 + 100 * np.sin(np.arange(n) / 30)
    return pd.DataFrame({'t': pd.date_range('2024-01-01', periods=n, freq='5min'), 'glucose': glucose})


@pytest.mark.parametrize('glycemic_target', ['diabetes', 'pregnancy'])
def test_families_match_full_analysis(data, glycemic_target):
    agata = Agata(glycemic_target)
    full = agata.analyze_glucose_profile(data)

    assert list(full) == FAMILIES
    for family in FAMILIES:
        np.testing.assert_equal(getattr(agata, f'analyze_{family}')(data), full[family])


@pytest.mark.parametrize('method', [f'analyze_{f}' for f in FAMILIES] + ['analyze_glucose_profile'])
def test_input_checks(data, method):
    analyze = getattr(Agata(), method)
    with pytest.raises(Exception, match='homogeneous timegrid'):
        analyze(data.drop(index=range(10, 20)))
    with pytest.raises(Exception, match='`glucose` column'):
        analyze(data[['t']])
    with pytest.raises(Exception):
        analyze(data.glucose.values)

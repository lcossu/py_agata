import numpy as np
import pandas as pd
import pytest

from py_agata.risk import gri_zone


def _data(glucose):
    return pd.DataFrame({'t': pd.date_range('2024-01-01', periods=len(glucose), freq='5min'), 'glucose': glucose})


# Each sample above 250 mg/dL is 1% of the time, worth 1.6 GRI points
@pytest.mark.parametrize('n_above, zone', [(0, 'A'), (12, 'A'), (13, 'B'), (26, 'C'), (38, 'D'), (51, 'E'), (100, 'E')])
def test_gri_zone(n_above, zone):
    assert gri_zone(_data([300.] * n_above + [120.] * (100 - n_above))) == zone


# Each sample in 181-250 mg/dL is 1% of the time, worth 0.8 GRI points
@pytest.mark.parametrize('n_high, zone', [(25, 'A'), (26, 'B'), (50, 'B'), (51, 'C'), (75, 'C'), (76, 'D'), (100, 'D')])
def test_gri_zone_bounds(n_high, zone):
    assert gri_zone(_data([200.] * n_high + [120.] * (100 - n_high))) == zone


def test_gri_zone_without_glucose():
    assert np.isnan(gri_zone(_data([np.nan] * 10)))


def test_gri_zone_rejects_irregular_grid():
    with pytest.raises(Exception, match='homogeneous timegrid'):
        gri_zone(_data([120.] * 10).drop(index=5))

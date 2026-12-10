from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from py_agata.variability import conga, modd


def _reference_differences(data, lag):
    """Differences from the last sample at least `lag` older, found by scanning the whole trace."""
    t = data.t.to_list()
    glucose = data.glucose.to_list()
    out = []
    for i in range(len(t)):
        past = [j for j in range(len(t)) if t[j] <= t[i] - lag]
        if past:
            out.append(glucose[i] - glucose[past[-1]])
    return np.array(out)


# The 7-minute grid never lands exactly on the lag
@pytest.mark.parametrize('timestep', [5, 7, 15])
@pytest.mark.parametrize('nan_fraction', [0, 0.1])
def test_conga_and_modd_match_reference(timestep, nan_fraction):
    rng = np.random.default_rng(0)
    n = 2 * 1440 // timestep
    glucose = rng.normal(150, 40, n)
    glucose[rng.random(n) < nan_fraction] = np.nan
    data = pd.DataFrame({'t': pd.date_range('2024-01-01', periods=n, freq=f'{timestep}min'), 'glucose': glucose})

    assert conga(data) == pytest.approx(np.nanstd(_reference_differences(data, timedelta(hours=4)), ddof=1))
    assert modd(data) == pytest.approx(np.nanmean(np.abs(_reference_differences(data, timedelta(days=1)))))

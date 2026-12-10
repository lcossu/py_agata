import numpy as np
import pandas as pd
import pytest

from py_agata.variability import poincare_sd
from py_agata.visualization import plot_poincare


def test_poincare_sd():
    # Pairs (100, 120), (120, 110), (110, 140) and two dropped nan pairs
    glucose = [100., 120., 110., 140., np.nan, 130.]
    data = pd.DataFrame({'t': pd.date_range('2024-01-01', periods=6, freq='5min'), 'glucose': glucose})

    sd1, sd2 = poincare_sd(data)
    assert sd1 == pytest.approx(np.std([20, -10, 30]) / np.sqrt(2))
    assert sd2 == pytest.approx(np.std([220, 230, 250]) / np.sqrt(2))
    assert f'SD1 = {sd1:.1f} mg/dL<br>SD2 = {sd2:.1f} mg/dL' == plot_poincare(data).layout.annotations[0].text


def test_poincare_sd_rejects_irregular_grid():
    t = pd.to_datetime(['2024-01-01 00:00', '2024-01-01 00:05', '2024-01-01 00:20'])
    with pytest.raises(Exception, match='homogeneous timegrid'):
        poincare_sd(pd.DataFrame({'t': t, 'glucose': [100., 110., 120.]}))

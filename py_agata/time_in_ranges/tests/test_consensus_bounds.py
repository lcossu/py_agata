from datetime import datetime, timedelta

import pandas as pd
import pytest

from py_agata.time_in_ranges import time_in_target, time_in_tight_target, time_in_hypoglycemia, \
    time_in_l1_hypoglycemia, time_in_l2_hypoglycemia, time_in_hyperglycemia, time_in_l1_hyperglycemia, \
    time_in_l2_hyperglycemia


def _profile(values):
    t = [datetime(2000, 1, 1) + timedelta(minutes=5 * i) for i in range(len(values))]
    return pd.DataFrame({'t': t, 'glucose': [float(v) for v in values]})


def test_consensus_bounds():
    """
    Bounds follow Battelino 2019: <54, 54-69, 70-180, 181-250, >250 mg/dL.
    Each of the ten values below falls in exactly one band.
    """

    data = _profile([53, 54, 69, 70, 140, 141, 180, 181, 250, 251])

    assert time_in_l2_hypoglycemia(data) == 10
    assert time_in_l1_hypoglycemia(data) == 20
    assert time_in_hypoglycemia(data) == 30
    assert time_in_target(data) == 40
    assert time_in_tight_target(data) == 20
    assert time_in_l1_hyperglycemia(data) == 20
    assert time_in_l2_hyperglycemia(data) == 10
    assert time_in_hyperglycemia(data) == 30


@pytest.mark.parametrize('target', ['diabetes', 'pregnancy'])
def test_bands_partition(target):
    """
    Below, in and above range sum to 100%, as do the level 1 and level 2 bands.
    """

    data = _profile(range(40, 300))
    below = time_in_hypoglycemia(data, target)
    above = time_in_hyperglycemia(data, target)

    assert below + time_in_target(data, target) + above == pytest.approx(100)
    assert time_in_l1_hypoglycemia(data, target) + time_in_l2_hypoglycemia(data, target) == pytest.approx(below)
    assert time_in_l1_hyperglycemia(data, target) + time_in_l2_hyperglycemia(data, target) == pytest.approx(above)

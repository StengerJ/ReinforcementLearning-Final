import pandas as pd

from tune_baseline import ROBUST_DELAYS_MS, rank_rows


def test_rank_prefers_robust_row_over_faster_knife_edge():
    df = pd.DataFrame([
        dict(name='knife', success_0ms=1.0, robust_success=0.23, mean_time_to_upright_s=1.49),
        dict(name='plateau', success_0ms=1.0, robust_success=1.0, mean_time_to_upright_s=1.76),
        dict(name='weak', success_0ms=0.9, robust_success=0.9, mean_time_to_upright_s=1.0),
    ])
    assert list(rank_rows(df)['name']) == ['plateau', 'knife', 'weak']


def test_rank_breaks_ties_by_speed():
    df = pd.DataFrame([
        dict(name='slow', success_0ms=1.0, robust_success=1.0, mean_time_to_upright_s=2.0),
        dict(name='fast', success_0ms=1.0, robust_success=1.0, mean_time_to_upright_s=1.5),
    ])
    assert list(rank_rows(df)['name']) == ['fast', 'slow']


def test_robustness_delays_are_small_and_even():
    assert ROBUST_DELAYS_MS == (0, 2, 4)

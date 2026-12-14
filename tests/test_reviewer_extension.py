import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.reviewer_extension import fit_calibrator, policy_thresholds, rolling_windows, structured_stress


def test_rolling_windows_are_temporal_with_disjoint_tests() -> None:
    timestamps = pd.Series(pd.date_range("2008-01-01", periods=30).repeat(4)).sample(frac=1, random_state=42)
    windows = rolling_windows(timestamps, first_test=0.6, validation=0.2, count=3)
    all_test_ids = set()
    for window in windows:
        blocks = [timestamps.loc[ids] for ids in (window.train, window.tune, window.calibrate, window.test)]
        assert all(left.max() < right.min() for left, right in zip(blocks[:-1], blocks[1:]))
        assert not all_test_ids.intersection(window.test)
        all_test_ids.update(window.test)
    assert len(all_test_ids) == 48


def test_structured_outages_and_drift_preserve_dates_and_original_missing() -> None:
    X = pd.DataFrame(np.ones((8, 4)), columns=list("abcd"))
    X.iloc[-1, -1] = np.nan
    std = pd.Series(2.0, index=X.columns)
    channel = structured_stress(X, X.columns, std, "channel_outage", 42, 0.25, 0.25, 0.25)
    block = structured_stress(X, X.columns, std, "block_outage", 42, 0.25, 0.25, 0.25)
    drift = structured_stress(X, X.columns, std, "drift", 42, 0.25, 0.25, 0.25)
    assert channel.isna().all().sum() == 1
    new_missing = (block.isna() & X.notna()).any(axis=1)
    assert np.diff(block.index[new_missing]).tolist() == [1]
    pd.testing.assert_frame_equal(drift.isna(), X.isna())
    assert (drift - X).max().max() == 0.5


def test_policy_threshold_and_monotone_calibration() -> None:
    y = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.80, 0.40, 0.20, 0.10, 0.70, 0.50])
    thresholds = policy_thresholds(y, scores, fpr_cap=0.25, costs=[20])
    assert int(((scores >= thresholds["fpr_cap"]) & (y == 0)).sum()) == 1
    assert int(((scores >= thresholds["fpr_cap"]) & (y == 1)).sum()) == 2
    assert fit_calibrator(y, scores, min_failures=3) is None
    slope, intercept = fit_calibrator(y, scores, min_failures=2)
    assert np.all(np.diff(expit(slope * logit(np.sort(scores)) + intercept)) >= 0)

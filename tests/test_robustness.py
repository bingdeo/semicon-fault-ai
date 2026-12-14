import numpy as np
import pandas as pd

from src.robustness import perturb, training_subsets


def test_training_subsets_are_nested_and_stratified() -> None:
    y = pd.Series([0] * 90 + [1] * 10, index=pd.RangeIndex(100, 200, name="row_id"))
    subsets = training_subsets(y, [0.2, 0.5, 1.0], seed=42)

    assert set(subsets[0.2]) < set(subsets[0.5]) < set(y.index)
    assert [(len(rows), y.loc[rows].sum()) for rows in subsets.values()] == [(100, 10), (50, 5), (20, 2)]


def test_perturbations_preserve_original_missing_values_and_do_not_mutate_inputs() -> None:
    frame = pd.DataFrame({"sensor1": [1.0, 2.0, np.nan], "sensor2": [1.0, 1.0, 1.0]})
    original = frame.copy()
    scales = pd.Series({"sensor1": 2.0, "sensor2": 0.0})
    missing = perturb(frame, "missing", 0.40, seed=42, train_std=scales)
    noise = perturb(frame, "noise", 0.05, seed=42, train_std=scales)

    assert missing.isna().to_numpy().sum() == 3
    assert np.isnan(missing.loc[2, "sensor1"])
    pd.testing.assert_frame_equal(noise.isna(), original.isna())
    pd.testing.assert_series_equal(noise["sensor2"], original["sensor2"])
    assert not noise["sensor1"].equals(original["sensor1"])
    pd.testing.assert_frame_equal(frame, original)

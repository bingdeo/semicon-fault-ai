import numpy as np
import pandas as pd

from src.features import MissingSensorPatterns, SensorSelector


def test_sensor_selection_keeps_fitted_columns_and_raw_missing_values() -> None:
    train = pd.DataFrame({
        "signal": [0.0, 1.0, 0.0, 1.0, 7.0, 8.0, 7.0, 8.0],
        "noise": [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0],
    })
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    validation = pd.DataFrame({"noise": [100.0, -100.0], "signal": [np.nan, 3.0]})

    selector = SensorSelector(k=1).fit(train, labels)

    assert selector.selected_columns_ == ["signal"]
    pd.testing.assert_frame_equal(selector.transform(validation), validation[["signal"]])


def test_missing_patterns_use_fitted_flags_and_preserve_raw_sensors() -> None:
    train = pd.DataFrame({"a": [1.0, np.nan], "b": [2.0, 3.0]})
    validation = pd.DataFrame({"b": [np.nan, 4.0], "a": [np.nan, 2.0]}, index=[9, 4])

    transformed = MissingSensorPatterns().fit(train).transform(validation)

    pd.testing.assert_frame_equal(transformed[["a", "b"]], validation[["a", "b"]])
    assert transformed.columns.tolist() == ["a", "b", "missing__a", "missing_sensor_count"]
    assert transformed["missing__a"].tolist() == [1, 0]
    assert transformed["missing_sensor_count"].tolist() == [2, 0]

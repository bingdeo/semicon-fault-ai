import pandas as pd

from src.reference_benchmark import CorrelationFilter


def test_correlation_filter_uses_only_fit_rows() -> None:
    train = pd.DataFrame({
        "sensor_a": [1, 2, 3, 4],
        "sensor_b": [4, 3, 2, 1],
        "sensor_c": [0, 1, 1, 0],
    })
    validation = train.copy()
    validation["sensor_c"] = validation["sensor_a"]

    filtered = CorrelationFilter().fit(train).transform(validation)

    pd.testing.assert_frame_equal(filtered, validation[["sensor_a", "sensor_c"]])

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.reviewer_summary import bootstrap_weights, weighted_average_precision
from src.splits import chronological_split_frame, validate_chronology


def test_chronological_split_keeps_tied_timestamps_together() -> None:
    days = [0, 0, 1, 1, 2, 2, 2, 3, 4, 5, 5, 6]
    labels = np.arange(len(days)) % 2
    frame = pd.DataFrame({"row_id": np.arange(len(days)), "is_fail": labels,
                          "raw_label": 2 * labels - 1,
                          "timestamp": pd.Timestamp("2008-07-01") + pd.to_timedelta(days, unit="D")})
    split = chronological_split_frame(frame.sample(frac=1, random_state=42), 0.50, 0.25)

    assert split.loc[split["row_id"].isin([4, 5, 6]), "split"].tolist() == ["train"] * 3
    assert split.groupby("timestamp")["split"].nunique().eq(1).all()
    split.loc[6, "split"] = "validation"
    with pytest.raises(ValueError, match="boundary timestamps"):
        validate_chronology(split)


def test_bootstrap_average_precision_matches_sklearn_for_ties() -> None:
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.3, 0.2, 0.2, 0.3, 0.1])
    weights = bootstrap_weights(y, draws=20, seed=42)

    assert np.all(weights[:, y == 0].sum(axis=1) == 3)
    assert np.all(weights[:, y == 1].sum(axis=1) == 2)
    expected = [average_precision_score(y, scores, sample_weight=row) for row in weights]
    np.testing.assert_allclose(weighted_average_precision(y, scores, weights), expected)

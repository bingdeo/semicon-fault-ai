"""Validate a Colab A-E1 result and merge its new run into local artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.config import load_config
from src.data import load_secom, project_path
from src.evaluation import binary_metrics, select_max_f1_threshold
from src.splits import load_locked_splits
from src.train import data_version, update_metrics_file


def import_run(archive: Path, config_path: Path) -> str:
    config = load_config(config_path)
    splits = load_locked_splits(config).set_index("row_id")
    targets = load_secom(config).targets
    with ZipFile(archive) as bundle:
        entries = [path for path in bundle.namelist()
                   if path.startswith("results/predictions/A-E1-tabpfn_") and path.endswith(".csv")]
        if len(entries) != 1:
            raise ValueError("Expected one TabPFN prediction CSV in this Colab export.")
        run_id = Path(entries[0]).stem
        with bundle.open(entries[0]) as source:
            predictions = pd.read_csv(source, float_precision="round_trip")
        with bundle.open("results/metrics.csv") as source:
            rows = pd.read_csv(source, float_precision="round_trip")
        metadata = json.loads(bundle.read(f"results/models/{run_id}.json"))

    matches = rows.loc[rows["run_id"] == run_id]
    if len(matches) != 1 or metadata["run_id"] != run_id:
        raise ValueError("Colab metrics and metadata must identify the same single run.")
    row = matches.iloc[0]
    if row["dataset_version"] != data_version() or row["split_id"] != config["experiment"]["split_id"]:
        raise ValueError("Colab used a different dataset or split ID.")
    if (not predictions["run_id"].eq(run_id).all() or not predictions["model"].eq(row["model"]).all()
            or set(predictions["split"]) != {"validation", "test"}):
        raise ValueError("Prediction run IDs, model names, or split names are inconsistent.")

    threshold = float(metadata["selected_threshold"])
    for name in ("validation", "test"):
        frame = predictions.loc[predictions["split"] == name].set_index("row_id").sort_index()
        expected = splits.index[splits["split"] == name].sort_values()
        expected_y = targets.loc[expected]
        if not frame.index.equals(expected) or not np.array_equal(frame["y_true"], expected_y):
            raise ValueError(f"Colab {name} rows or labels do not match the local data.")
        if not frame["y_score"].between(0, 1).all() or not frame["threshold"].eq(threshold).all():
            raise ValueError(f"Invalid probabilities or threshold in {name} predictions.")
        if not frame["y_pred"].eq(frame["y_score"].ge(threshold)).all():
            raise ValueError(f"Prediction labels do not match the threshold in {name}.")
        metric = binary_metrics(expected_y, frame["y_score"], threshold,
                                config["selection"]["recall_fixed_precision"])
        if name == "validation":
            expected_threshold, _ = select_max_f1_threshold(expected_y, frame["y_score"])
            np.testing.assert_allclose([threshold, row["validation_primary_metric"]],
                                       [expected_threshold, metric["average_precision"]], atol=1e-12, rtol=0)
        else:
            np.testing.assert_allclose([row[f"test_{key}"] for key in metric], list(metric.values()),
                                       atol=1e-12, rtol=0)
            np.testing.assert_allclose(row["primary_metric"], metric["average_precision"], atol=1e-12, rtol=0)

    result_dir = project_path(config["paths"]["results"])
    metadata_path = result_dir / "models" / f"{run_id}.json"
    prediction_path = project_path(config["paths"]["predictions"]) / f"{run_id}.csv"
    for path in (metadata_path, prediction_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    predictions.to_csv(prediction_path, index=False)
    update_metrics_file(result_dir / "metrics.csv", [row.to_dict()])
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/tabpfn.yaml"))
    args = parser.parse_args()
    print(f"Imported {import_run(args.archive, args.config)}")


if __name__ == "__main__":
    main()

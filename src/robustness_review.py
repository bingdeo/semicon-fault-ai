"""Verify a stage-4 Colab export and consolidate it with local benchmark results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.config import load_config
from src.data import load_secom, project_path
from src.evaluation import binary_metrics
from src.splits import load_locked_splits


KEYS = ["phase", "condition", "level", "seed"]
GROUPS = KEYS[:-1]
PROTOCOL_KEYS = ("split_id", "dataset_version", "locked_split_sha256", "settings",
                 "train_row_ids", "label_assumption")
CPU_MODELS = ("logistic_regression", "xgboost")


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    return metrics.groupby(["model", *GROUPS], as_index=False).agg(
        mean_ap=("average_precision", "mean"), sd_ap=("average_precision", "std"),
        mean_ap_drop=("ap_drop", "mean"), mean_top_hits=("failures_at_budget", "mean"),
        repeats=("average_precision", "size"),
    )


def review(archive: Path, config_path: Path) -> pd.DataFrame:
    config = load_config(config_path)
    root = project_path(config["paths"]["results"]) / "robustness"
    settings = config["robustness"]
    variant = config["tabpfn"]
    model = f"tabpfn_{variant['version']}_{variant['device']}_n{variant['n_estimators']}"
    prefix = f"results/robustness/{model}"
    with ZipFile(archive) as bundle:
        protocol = json.loads(bundle.read(f"{prefix}/protocol.json"))
        skips = json.loads(bundle.read(f"{prefix}/skips.json"))
        with bundle.open(f"{prefix}/metrics.csv") as source:
            gpu = pd.read_csv(source, float_precision="round_trip")
        with bundle.open(f"{prefix}/predictions.csv") as source:
            predictions = pd.read_csv(source, float_precision="round_trip")

    classical = []
    for name in CPU_MODELS:
        cpu_protocol = json.loads((root / name / "protocol.json").read_text(encoding="utf-8"))
        if any(protocol[key] != cpu_protocol[key] for key in PROTOCOL_KEYS):
            raise ValueError(f"Colab experiment protocol differs from {name}.")
        cpu = pd.read_csv(root / name / "metrics.csv", float_precision="round_trip")
        if not gpu.set_index(KEYS).index.sort_values().equals(cpu.set_index(KEYS).index.sort_values()):
            raise ValueError(f"Colab scenario grid differs from {name}.")
        classical.append(cpu)

    if protocol["model_parameters"] != variant or not gpu["model"].eq(model).all() or skips:
        raise ValueError("Unexpected Colab model settings, model name, or skipped conditions.")
    predictions_by_trial = predictions.groupby(KEYS)
    lookup = gpu.set_index(KEYS, verify_integrity=True)
    if len(predictions_by_trial) != len(lookup) or not predictions["model"].eq(model).all():
        raise ValueError("Predictions must match the model and scenario grid.")
    split = load_locked_splits(config).set_index("row_id")
    test_ids = split.index[split["split"] == "test"].sort_values()
    y_test = load_secom(config).targets.loc[test_ids]
    first_seed = settings["seeds"][0]
    clean_ap = lookup.loc[("low_data", "clean", 1.0, first_seed), "average_precision"]
    clean_threshold = lookup.loc[("low_data", "clean", 1.0, first_seed), "threshold"]
    for key, frame in predictions_by_trial:
        phase, _, level, seed = key
        rows = frame.set_index("row_id").sort_index()
        row = lookup.loc[key]
        threshold = row["threshold"]
        if not rows.index.equals(test_ids) or not np.array_equal(rows["y_true"], y_test):
            raise ValueError(f"Test IDs or labels differ for {key}.")
        if not rows["y_score"].between(0, 1).all() or not rows["threshold"].eq(threshold).all():
            raise ValueError(f"Invalid probabilities or threshold for {key}.")
        fraction = level if phase == "low_data" else 1.0
        train_ids = protocol["train_row_ids"][str(seed)][str(fraction)]
        if row["train_rows"] != len(train_ids) or row["train_failures"] != split.loc[train_ids, "is_fail"].sum():
            raise ValueError(f"Training counts differ for {key}.")
        metrics = binary_metrics(y_test, rows["y_score"], threshold,
                                 config["selection"]["recall_fixed_precision"])
        np.testing.assert_allclose(row[list(metrics)].to_numpy(dtype=float), list(metrics.values()),
                                   atol=1e-12, rtol=0, err_msg=str(key))
        top = rows.sort_values("y_score", ascending=False, kind="stable").head(settings["alert_budget"])
        if top["y_true"].sum() != row["failures_at_budget"]:
            raise ValueError(f"Alert-budget failure count differs for {key}.")
        if phase == "robustness":
            np.testing.assert_allclose([row["ap_drop"], threshold],
                                       [clean_ap - metrics["average_precision"], clean_threshold], atol=1e-12, rtol=0)

    output = root / model
    output.mkdir(parents=True, exist_ok=True)
    gpu.to_csv(output / "metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    (output / "skips.json").write_text(json.dumps(skips) + "\n", encoding="utf-8")
    summarize(gpu).drop(columns="model").to_csv(output / "summary.csv", index=False)
    all_metrics = pd.concat([*classical, gpu], ignore_index=True)
    results = summarize(all_metrics)
    results.to_csv(root / "comparison_summary.csv", index=False)
    ap = all_metrics.pivot(index=KEYS, columns="model", values="average_precision")
    ap["tabpfn_minus_xgboost"] = ap[model] - ap["xgboost"]
    ap.reset_index().to_csv(root / "paired_ap.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/robustness.yaml"))
    args = parser.parse_args()
    print(review(args.archive, args.config).to_string(index=False))


if __name__ == "__main__":
    main()

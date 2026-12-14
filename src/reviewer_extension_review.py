"""Validate a Colab rolling-window export before joining it to the local comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, confusion_matrix

from src.config import load_config
from src.data import project_path
from src.evaluation import binary_metrics
from src.reviewer_extension import inspection_rows, summarize
from src.reviewer_validation import load_partition


KEYS = ["model", "window", "scenario", "stress_seed"]


def review(archive: Path, config_path: Path) -> None:
    config = load_config(config_path)
    options = config["tabpfn"]
    results = project_path(config["paths"]["results"])
    root = results / "reviewer" / "extension"
    settings = config["extension"]
    seed = config["project"]["random_seed"]
    original = f"A-E1-tabpfn_tabpfn_{options['version']}_{options['device']}_n{options['n_estimators']}_seed{seed}.json"
    checkpoints = json.loads((results / "models" / original).read_text(encoding="utf-8"))["checkpoints"]
    prefix = "results/reviewer/extension/tabpfn"
    with ZipFile(archive) as bundle:
        protocol = json.loads(bundle.read(f"{prefix}/protocol.json"))
        selections = json.loads(bundle.read(f"{prefix}/selection.json"))
        tables = {}
        for name in ("metrics", "predictions", "capacity", "policies"):
            with bundle.open(f"{prefix}/{name}.csv") as source:
                tables[name] = pd.read_csv(source, float_precision="round_trip")
    expected_protocol = json.loads((root / "xgboost" / "protocol.json").read_text(encoding="utf-8"))
    if protocol != expected_protocol or protocol["settings"] != settings:
        raise ValueError("TabPFN used a different rolling-window or stress protocol.")
    if not all(frame["model"].eq("tabpfn").all() for frame in tables.values()):
        raise ValueError("Unexpected model labels in the Colab export.")

    _, y, _, _ = load_partition(config)
    windows = {window["window"]: window["row_ids"] for window in protocol["windows"]}
    selected = {row["window"]: row for row in selections}
    if len(selections) != len(windows) or set(selected) != set(windows):
        raise ValueError("Expected one model selection record per time window.")
    for window, selection in selected.items():
        failures = int(y.loc[windows[window]["calibrate"]].sum())
        if (selection["parameters"] != options or selection["calibration_failures"] != failures
                or selection["checkpoint_sha256"] not in {item["sha256"] for item in checkpoints}):
            raise ValueError(f"Unexpected parameters, calibration count, or checkpoint in window {window}.")

    metrics = tables["metrics"].set_index(KEYS[1:], verify_integrity=True)
    cpu_metrics = pd.read_csv(root / "xgboost" / "metrics.csv").set_index(KEYS[1:], verify_integrity=True)
    if not metrics.index.sort_values().equals(cpu_metrics.index.sort_values()):
        raise ValueError("TabPFN did not evaluate the same time windows and scenarios as XGBoost.")
    trials = tables["predictions"].groupby(KEYS[1:])
    if len(trials) != len(metrics):
        raise ValueError("Expected predictions for each of the benchmark trials.")

    capacities, policies = [], []
    for (window, scenario, stress_seed), frames in trials:
        selection = selected[window]
        ordered = frames.set_index("row_id")
        target = y.loc[windows[window]["test"]]
        pd.testing.assert_series_equal(ordered["y_true"], target, check_names=False, check_dtype=False)
        scores = ordered["y_score"].to_numpy()
        if not ordered["y_score"].between(0, 1).all():
            raise ValueError(f"Invalid probabilities for window {window}/{scenario}/{stress_seed}.")
        values = metrics.loc[(window, scenario, stress_seed)]
        expected = binary_metrics(target, scores, selection["thresholds"]["fpr_cap"])
        expected.update(test_rows=len(target), test_failures=int(target.sum()))
        if selection["calibration"] is None:
            if ordered["calibrated_score"].notna().any() or pd.notna(values["calibrated_brier"]):
                raise ValueError(f"Unexpected calibrated scores for window {window}.")
        else:
            slope, intercept = selection["calibration"]
            calibrated = expit(slope * logit(np.clip(scores, 1e-6, 1 - 1e-6)) + intercept)
            np.testing.assert_allclose(ordered["calibrated_score"], calibrated, atol=1e-12, rtol=0)
            expected["calibrated_brier"] = brier_score_loss(target, calibrated)
        np.testing.assert_allclose(values[list(expected)].to_numpy(dtype=float), list(expected.values()),
                                   atol=1e-12, rtol=0)
        capacities.extend(inspection_rows("tabpfn", window, scenario, stress_seed, target, scores,
                                          settings["inspection_rates"]))
        if scenario == "clean":
            for policy, threshold in selection["thresholds"].items():
                tn, fp, fn, tp = confusion_matrix(target, scores >= threshold, labels=[0, 1]).ravel()
                ratio = int(policy.split("_")[1]) if policy.startswith("cost_") else None
                policies.append({"model": "tabpfn", "window": window, "scenario": scenario, "stress_seed": stress_seed,
                                 "policy": policy, "threshold": threshold, "fp": fp, "tp": tp,
                                 "fpr": fp / (fp + tn), "recall": tp / (fn + tp),
                                 "cost_units": fp + ratio * fn if ratio is not None else None,
                                 "cost_flag_none": ratio * (fn + tp) if ratio is not None else None})

    for name, rows, parameter in (("capacity", capacities, "inspection_rate"), ("policies", policies, "policy")):
        keys = [*KEYS, parameter]
        pd.testing.assert_frame_equal(tables[name].sort_values(keys).reset_index(drop=True),
                                      pd.DataFrame(rows).sort_values(keys).reset_index(drop=True),
                                      check_dtype=False, atol=1e-12, rtol=0)

    output = root / "tabpfn"
    output.mkdir(parents=True, exist_ok=True)
    for name in ("metrics", "predictions", "capacity", "policies"):
        tables[name].to_csv(output / f"{name}.csv", index=False)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    (output / "selection.json").write_text(json.dumps(selections, indent=2) + "\n", encoding="utf-8")
    summarize(root, ("dummy", "logistic_regression", "xgboost", "tabpfn"))
    print(f"Verified and imported {len(metrics)} TabPFN trials.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/reviewer.yaml"))
    args = parser.parse_args()
    review(args.archive, args.config)


if __name__ == "__main__":
    main()

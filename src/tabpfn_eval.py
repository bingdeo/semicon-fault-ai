"""Evaluate TabPFN on the same locked SECOM rows as the classical baseline."""

from __future__ import annotations

import argparse
import json
import os
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
from sklearn.datasets import make_classification
from sklearn.pipeline import Pipeline

from src.config import load_config
from src.data import load_secom, project_path, sha256_file
from src.evaluation import binary_metrics, select_max_f1_threshold
from src.features import TrainOnlyColumnFilter
from src.models.baseline import positive_class_probability
from src.splits import load_locked_splits
from src.train import data_version, update_metrics_file


WEIGHT_LICENSES = {
    "v2": "https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt",
    "v3.5-fast": "https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE",
}


def build_predictor(config: dict[str, Any]) -> Pipeline:
    cache_dir = project_path("checkpoints/tabpfn")
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(cache_dir))
    os.environ.setdefault("HF_HOME", str(cache_dir / "hf"))
    os.environ.setdefault("SKB_DATA_DIRECTORY", str(cache_dir / "skrub"))
    os.environ.setdefault("TABPFN_NO_BROWSER", "true")
    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    options = config["tabpfn"]
    device = options["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a GPU runtime in Colab or use --device cpu.")
    if device == "cpu":
        torch.set_num_threads(config["runtime"]["cpu_threads"])
    return Pipeline([
        ("column_filter", TrainOnlyColumnFilter(**config["features"])),
        ("model", TabPFNClassifier.create_default_for_version(
            ModelVersion(options["version"]),
            device=device,
            n_estimators=options["n_estimators"],
            random_state=config["project"]["random_seed"],
        )),
    ])


def score(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    probabilities = positive_class_probability(model, X).astype(float)
    if probabilities.shape != (len(X),) or not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("Expected one finite probability in [0, 1] per input row.")
    return probabilities


def smoke_test(config: dict[str, Any]) -> None:
    seed = config["project"]["random_seed"]
    X, y = make_classification(n_samples=48, n_features=8, random_state=seed)
    X[0, 0] = np.nan
    features = pd.DataFrame(X, columns=[f"sensor_{index}" for index in range(X.shape[1])])
    model = build_predictor(config).fit(features.iloc[:32], y[:32])
    probabilities = score(model, features.iloc[32:])
    print(f"TabPFN smoke test passed with {len(probabilities)} synthetic predictions.", flush=True)


def run(config: dict[str, Any]) -> None:
    options = config["tabpfn"]
    dataset = load_secom(config)
    split = load_locked_splits(config).set_index("row_id")
    if split.sort_index()["is_fail"].tolist() != dataset.targets.tolist():
        raise ValueError("Locked split labels do not match the current raw dataset.")
    ids = {name: split.index[split["split"] == name] for name in ("train", "validation", "test")}
    seed = config["project"]["random_seed"]
    model_name = f"tabpfn_{options['version']}_{options['device']}_n{options['n_estimators']}"
    run_id = f"{config['experiment']['id']}_{model_name}_seed{seed}"
    model = build_predictor(config)

    print(f"Preparing {model_name} with {len(ids['train'])} training rows ...", flush=True)
    start = time.perf_counter()
    model.fit(dataset.features.loc[ids["train"]], dataset.targets.loc[ids["train"]])
    fit_seconds = time.perf_counter() - start
    fitted_columns = model.named_steps["column_filter"].selected_columns_

    start = time.perf_counter()
    print(f"Scoring validation rows with {len(fitted_columns)} sensors ...", flush=True)
    validation = score(model, dataset.features.loc[ids["validation"]])
    validation_seconds = time.perf_counter() - start
    y_val = dataset.targets.loc[ids["validation"]]
    threshold, _ = select_max_f1_threshold(y_val, validation)
    fixed_precision = config["selection"]["recall_fixed_precision"]
    val_metrics = binary_metrics(y_val, validation, threshold, fixed_precision)

    results = project_path(config["paths"]["results"])
    models = results / "models"
    predictions = project_path(config["paths"]["predictions"])
    for directory in (models, predictions):
        directory.mkdir(parents=True, exist_ok=True)
    checkpoints = model.named_steps["model"].model_path
    paths = checkpoints if isinstance(checkpoints, (list, tuple)) else [checkpoints]
    model_metadata = {
        "run_id": run_id,
        "best_parameters": {**options, "random_seed": seed},
        "package_versions": {package: version(package) for package in ("tabpfn", "torch", "scikit-learn")},
        "weights_license": WEIGHT_LICENSES[options["version"]],
        "checkpoints": [{"filename": Path(path).name, "sha256": sha256_file(Path(path))}
                        for path in paths if Path(path).is_file()],
        "train_rows": len(ids["train"]),
        "split_id": config["experiment"]["split_id"],
        "selected_sensors": fitted_columns,
        "selected_threshold": threshold,
        "validation_average_precision": val_metrics["average_precision"],
        "validation_seconds": validation_seconds,
    }
    metadata_path = models / f"{run_id}.json"
    metadata_path.write_text(json.dumps(model_metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Scoring test rows with the validation threshold {threshold:.6f} ...", flush=True)
    start = time.perf_counter()
    test_scores = score(model, dataset.features.loc[ids["test"]])
    test_seconds = time.perf_counter() - start
    y_test = dataset.targets.loc[ids["test"]]
    metrics = binary_metrics(y_test, test_scores, threshold, fixed_precision)
    tables = []
    for name, probabilities in (("validation", validation), ("test", test_scores)):
        tables.append(pd.DataFrame({
            "run_id": run_id, "model": model_name, "split": name, "row_id": ids[name],
            "y_true": dataset.targets.loc[ids[name]].to_numpy(), "y_score": probabilities,
            "threshold": threshold, "y_pred": (probabilities >= threshold).astype(int),
        }))
    pd.concat(tables, ignore_index=True).to_csv(predictions / f"{run_id}.csv", index=False)
    row = {
        "run_id": run_id, "dataset_version": data_version(), "split_id": config["experiment"]["split_id"],
        "model": model_name, "model_version": version("tabpfn"),
        "input_modalities": "590 anonymized numeric process measurements",
        "train_budget": json.dumps({"rows": len(ids["train"]), "candidate_count": 1}),
        "primary_metric": metrics["average_precision"], "validation_primary_metric": val_metrics["average_precision"],
        "secondary_metrics": json.dumps({key: value for key, value in metrics.items() if key != "average_precision"}),
        "latency_ms": test_seconds * 1000 / len(ids["test"]),
        "process_rss_mb": psutil.Process().memory_info().rss / (1024 ** 2),
        "fit_seconds": fit_seconds, "selected_feature_count": len(fitted_columns),
        "notes": "Fixed checkpoint and inference settings. Latency is one test batch per row, not a repeated benchmark.",
        **{f"test_{key}": value for key, value in metrics.items()},
    }
    update_metrics_file(results / "metrics.csv", [row])
    print(json.dumps({"run_id": run_id, "validation_ap": val_metrics["average_precision"], **metrics}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--version", choices=WEIGHT_LICENSES)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--n-estimators", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    for name in ("version", "device", "n_estimators"):
        value = getattr(args, name)
        if value is not None:
            config["tabpfn"][name] = value
    if config["tabpfn"]["n_estimators"] < 1:
        parser.error("--n-estimators must be positive")
    (smoke_test if args.smoke else run)(config)


if __name__ == "__main__":
    main()

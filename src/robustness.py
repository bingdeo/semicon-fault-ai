"""A-E2 training-set subsampling and A-E3 held-out sensor perturbations."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_config
from src.data import load_secom, project_path, sha256_file
from src.evaluation import binary_metrics, select_max_f1_threshold
from src.models.baseline import build_logistic, build_xgboost
from src.splits import load_locked_splits
from src.tabpfn_eval import build_predictor, score
from src.train import data_version


MODELS = ("logistic_regression", "xgboost", "tabpfn")


def training_subsets(y_train: pd.Series, fractions: list[float], seed: int) -> dict[float, pd.Index]:
    """Generate nested stratified subsets of the locked training rows."""
    subset = y_train.index
    subsets = {1.0: subset}
    for fraction in sorted(set(fractions) - {1.0}, reverse=True):
        selected, _ = train_test_split(
            subset.to_numpy(), train_size=round(len(y_train) * fraction),
            stratify=y_train.loc[subset], random_state=seed,
        )
        subset = pd.Index(np.sort(selected), name=y_train.index.name)
        subsets[fraction] = subset
    return subsets


def perturb(X: pd.DataFrame, kind: str, level: float, seed: int, train_std: pd.Series) -> pd.DataFrame:
    """Perturb only observed measurements and retain the original row/column order."""
    values = X.to_numpy(dtype=float, copy=True)
    rng = np.random.default_rng(seed)
    if kind == "missing":
        observed = np.flatnonzero(~np.isnan(values))
        count = round(level * len(observed))
        values.flat[rng.permutation(observed)[:count]] = np.nan
    elif kind == "noise":
        scales = train_std.reindex(X.columns).fillna(0).to_numpy()
        values += rng.standard_normal(values.shape) * scales * level
    else:
        raise ValueError(f"Unknown perturbation: {kind}")
    return pd.DataFrame(values, index=X.index, columns=X.columns)


def build_model(config: dict[str, Any], name: str) -> tuple[Any, dict[str, Any]]:
    if name == "tabpfn":
        tabpfn_config = {**config, "features": {
            key: config["features"][key] for key in ("max_missing_fraction", "drop_constant")
        }}
        return build_predictor(tabpfn_config), config["tabpfn"]
    seed = config["project"]["random_seed"]
    baseline = project_path(config["paths"]["results"]) / "models" / f"A-E1-baseline_{name}_seed{seed}.json"
    params = json.loads(baseline.read_text(encoding="utf-8"))["best_parameters"]
    if name == "xgboost":
        return build_xgboost(config["features"], params, seed, config["runtime"]["n_jobs"]), params
    return build_logistic(config["features"], params, seed), params


def run(config: dict[str, Any], name: str) -> pd.DataFrame:
    settings = config["robustness"]
    dataset = load_secom(config)
    splits = load_locked_splits(config).set_index("row_id")
    if not np.array_equal(splits.sort_index()["is_fail"], dataset.targets):
        raise ValueError("Locked split labels do not match the current raw dataset.")
    ids = {label: splits.index[splits["split"] == label] for label in ("train", "validation", "test")}
    X, y = dataset.features, dataset.targets
    X_val, y_val = X.loc[ids["validation"]], y.loc[ids["validation"]]
    X_test, y_test = X.loc[ids["test"]], y.loc[ids["test"]]
    std = X.loc[ids["train"]].std(ddof=0)
    seeds = settings["seeds"]
    fractions = settings["train_fractions"]
    subsets = {seed: training_subsets(y.loc[ids["train"]], fractions, seed) for seed in seeds}
    label = name if name != "tabpfn" else f"tabpfn_{config['tabpfn']['version']}_{config['tabpfn']['device']}_n{config['tabpfn']['n_estimators']}"
    output = project_path(config["paths"]["results"]) / "robustness" / label
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    predictions: list[pd.DataFrame] = []
    failures: list[dict] = []
    fixed_precision = config["selection"]["recall_fixed_precision"]

    def save_result(
        phase: str, condition: str, level: float, seed: int, train_ids: pd.Index,
        threshold: float, probabilities: np.ndarray, clean_ap: float | None = None,
    ) -> dict:
        row = {"model": label, "phase": phase, "condition": condition, "level": level, "seed": seed}
        metrics = binary_metrics(y_test, probabilities, threshold, fixed_precision)
        frame = pd.DataFrame({**row, "row_id": ids["test"], "y_true": y_test.to_numpy(),
                              "y_score": probabilities, "threshold": threshold})
        top = frame.sort_values(["y_score", "row_id"], ascending=[False, True]).head(settings["alert_budget"])
        record = {**row, **metrics, "train_rows": len(train_ids), "train_failures": int(y.loc[train_ids].sum()),
                  "failures_at_budget": int(top["y_true"].sum()),
                  "ap_drop": clean_ap - metrics["average_precision"] if clean_ap is not None else None}
        records.append(record)
        predictions.append(frame)
        print(f"{label} {phase}/{condition}/{level} seed={seed}: AP={metrics['average_precision']:.4f}", flush=True)
        return record

    def fit_on(rows: pd.Index) -> tuple[Any, dict, float]:
        model, parameters = build_model(config, name)
        model.fit(X.loc[rows], y.loc[rows])
        threshold, _ = select_max_f1_threshold(y_val, score(model, X_val))
        return model, parameters, threshold

    full_model, params, full_threshold = fit_on(ids["train"])
    clean_scores = score(full_model, X_test)
    clean = save_result("low_data", "clean", 1.0, seeds[0], ids["train"], full_threshold, clean_scores)
    for fraction in fractions:
        if fraction == 1:
            continue
        for seed in seeds:
            rows = subsets[seed][fraction]
            if y.loc[rows].sum() < settings["min_train_failures"]:
                failures.append({"phase": "low_data", "seed": seed, "level": fraction,
                                 "train_failures": int(y.loc[rows].sum()), "reason": "too few training failures"})
                continue
            model, _, threshold = fit_on(rows)
            save_result("low_data", "clean", fraction, seed, rows, threshold, score(model, X_test))
            del model

    for condition, levels in (("missing", settings["extra_missing_fractions"]),
                              ("noise", settings["noise_std_multipliers"])):
        for level in levels:
            for seed in seeds:
                affected = perturb(X_test, condition, level, seed, std)
                save_result("robustness", condition, level, seed, ids["train"], full_threshold,
                            score(full_model, affected), clean["average_precision"])

    protocol = {
        "split_id": config["experiment"]["split_id"], "dataset_version": data_version(),
        "locked_split_sha256": hashlib.sha256(
            project_path(config["experiment"]["split_file"]).read_text(encoding="utf-8").encode("utf-8")
        ).hexdigest(),
        "settings": settings, "model": label, "model_parameters": params,
        "versions": {item: version(item) for item in ("numpy", "pandas", "scikit-learn")},
        "train_row_ids": {str(seed): {str(fraction): rows.tolist() for fraction, rows in by_fraction.items()}
                          for seed, by_fraction in subsets.items()},
        "label_assumption": "Test labels are held fixed under synthetic measurement perturbations.",
    }
    if name == "tabpfn":
        checkpoint = Path(full_model.named_steps["model"].model_path)
        protocol["checkpoint_sha256"] = sha256_file(checkpoint)
        protocol["versions"].update({item: version(item) for item in ("tabpfn", "torch")})
    elif name == "xgboost":
        protocol["versions"]["xgboost"] = version("xgboost")
    metrics = pd.DataFrame(records)
    metrics.to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    (output / "skips.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
    summary = metrics.groupby(["phase", "condition", "level"], as_index=False).agg(
        mean_ap=("average_precision", "mean"), sd_ap=("average_precision", "std"),
        mean_ap_drop=("ap_drop", "mean"), mean_top_hits=("failures_at_budget", "mean"),
        repeats=("average_precision", "size"),
    )
    summary.to_csv(output / "summary.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/robustness.yaml")
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    print(run(load_config(args.config), args.model).to_string(index=False))


if __name__ == "__main__":
    main()

"""Temporal evaluation and low-data retuning on prespecified SECOM splits."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold

from src.config import load_config
from src.data import load_secom, project_path, sha256_file
from src.evaluation import binary_metrics, select_max_f1_threshold
from src.models.baseline import build_dummy
from src.robustness import build_model, training_subsets
from src.splits import VALID_SPLITS, load_locked_splits, split_summary
from src.tabpfn_eval import score


BASELINES = ("logistic_regression", "xgboost")


def load_partition(config: dict[str, Any]):
    data = load_secom(config)
    split = load_locked_splits(config).set_index("row_id")
    if not np.array_equal(split.sort_index()["is_fail"], data.targets):
        raise ValueError("Locked split labels do not match the current raw dataset.")
    if not pd.to_datetime(split["timestamp"], errors="raise").equals(data.timestamps.loc[split.index]):
        raise ValueError("Locked split timestamps do not match the raw dataset.")
    ids = {name: split.index[split["split"] == name] for name in VALID_SPLITS}
    return data.features, data.targets, ids, split_summary(split)


def tuning_grid(config: dict, name: str, anchor: dict) -> list[dict]:
    review = config["review"]
    if name == "logistic_regression":
        choices = [{**anchor, **p} for p in ParameterGrid(review["logistic_grid"])]
    elif name == "xgboost":
        choices = [{**anchor, **profile, **p} for profile in review["xgboost_tree_profiles"]
                   for p in ParameterGrid(review["xgboost_grid"])]
    else:
        raise ValueError(f"Unknown tuned baseline: {name}")
    # The original baseline is the first candidate and wins exact ties.
    return [{f"model__{key}": [value] for key, value in candidate.items()}
            for candidate in [anchor, *(item for item in choices if item != anchor)]]


def search_fit(config, name, X_search, y_search, cv, X_fit, y_fit):
    estimator, anchor = build_model(config, name)
    if name == "xgboost":
        estimator.set_params(model__n_jobs=1)
    jobs = min(config["runtime"]["n_jobs"], config["review"]["inner_jobs"])
    search = GridSearchCV(estimator, tuning_grid(config, name, anchor), scoring="average_precision",
                          cv=cv, n_jobs=jobs, pre_dispatch=jobs, refit=False, error_score="raise")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        search.fit(X_search, y_search)
    fitted = clone(estimator).set_params(**search.best_params_).fit(X_fit, y_fit)
    candidates = pd.DataFrame(search.cv_results_).filter(regex=r"^(params|rank_test_score|mean_test_score|split\d+_test_score)$")
    candidates["params"] = candidates["params"].map(lambda params: json.dumps(params, sort_keys=True))
    return fitted, search.best_params_, candidates


def predict_frame(model, X, y, ids, labels, threshold) -> pd.DataFrame:
    return pd.DataFrame({**labels, "row_id": ids, "y_true": y.loc[ids].to_numpy(),
                         "y_score": score(model, X.loc[ids]), "threshold": threshold})


def result_metrics(frame: pd.DataFrame, budgets: list[int]) -> dict:
    threshold = float(frame["threshold"].iloc[0])
    metrics = binary_metrics(frame["y_true"], frame["y_score"], threshold)
    ranked = frame.sort_values(["y_score", "row_id"], ascending=[False, True])
    for budget in budgets:
        metrics[f"failures_at_{budget}"] = int(ranked.head(budget)["y_true"].sum())
    return metrics


def run_temporal(config: dict, names: tuple[str, ...]) -> None:
    if config["split"]["strategy"] != "chronological":
        raise ValueError("Temporal evaluation requires a chronological split.")
    X, y, ids, summaries = load_partition(config)
    train, validation, test = (ids[name] for name in VALID_SPLITS)
    search_ids = train.append(validation)
    cv = [(np.arange(len(train)), np.arange(len(train), len(search_ids)))]
    root = project_path(config["paths"]["results"]) / "reviewer" / "chronological"
    for name in names:
        output = root / name
        output.mkdir(parents=True, exist_ok=True)
        if name == "dummy":
            model = build_dummy(config["features"]).fit(X.loc[train], y.loc[train])
            parameters = {}
        elif name == "tabpfn":
            model, parameters = build_model(config, name)
            model.fit(X.loc[train], y.loc[train])
        else:
            model, parameters, candidates = search_fit(config, name, X.loc[search_ids], y.loc[search_ids],
                                                       cv, X.loc[train], y.loc[train])
            candidates.to_csv(output / "candidates.csv", index=False)
        val_scores = score(model, X.loc[validation])
        threshold, _ = select_max_f1_threshold(y.loc[validation], val_scores)
        selected = {"model": name, "split_id": config["experiment"]["split_id"], "splits": summaries,
                    "parameters": parameters, "threshold": threshold,
                    "validation_ap": float(average_precision_score(y.loc[validation], val_scores))}
        if name == "tabpfn":
            checkpoint = Path(model.named_steps["model"].model_path)
            selected["checkpoint"] = {"filename": checkpoint.name, "sha256": sha256_file(checkpoint)}
            selected["versions"] = {package: version(package) for package in ("tabpfn", "torch", "scikit-learn")}
        (output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
        val_frame = pd.DataFrame({"split": "validation", "row_id": validation, "y_true": y.loc[validation].to_numpy(),
                                  "y_score": val_scores, "threshold": threshold})
        test_frame = predict_frame(model, X, y, test, {"split": "test"}, threshold)
        pd.concat([val_frame, test_frame], ignore_index=True).to_csv(output / "predictions.csv", index=False)
        metrics = result_metrics(test_frame, config["review"]["inspection_budgets"])
        pd.DataFrame([{"model": name, "validation_ap": selected["validation_ap"], **metrics}]).to_csv(
            output / "metrics.csv", index=False,
        )
        print(f"chronological {name}: test AP={metrics['average_precision']:.6f}", flush=True)


def run_retuning(config: dict, names: tuple[str, ...]) -> None:
    reference = load_config(project_path(config["review"]["robustness_config"]))
    X, y, ids, _ = load_partition(reference)
    train, validation, test = (ids[name] for name in VALID_SPLITS)
    fractions = reference["robustness"]["train_fractions"]
    seeds = reference["robustness"]["seeds"]
    subsets = {seed: training_subsets(y.loc[train], fractions, seed) for seed in seeds}
    folds = config["review"]["inner_folds"]
    root = project_path(config["paths"]["results"]) / "reviewer" / "low_data_retuned"
    for name in names:
        output = root / name
        output.mkdir(parents=True, exist_ok=True)
        trials, searches, prepared = [], [], []
        for fraction in fractions:
            for seed in (seeds[:1] if fraction == 1.0 else seeds):
                rows = subsets[seed][fraction]
                X_train, y_train = X.loc[rows], y.loc[rows]
                if y_train.value_counts().min() < folds:
                    raise ValueError("Each training class needs at least one example per inner fold.")
                cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
                tuned, params, candidates = search_fit(config, name, X_train, y_train, cv, X_train, y_train)
                fixed, fixed_params = build_model(config, name)
                if name == "xgboost":
                    fixed.set_params(model__n_jobs=1)
                fixed.fit(X_train, y_train)
                searches.append(candidates.assign(fraction=fraction, seed=seed))
                for condition, model, parameters in (("fixed", fixed, fixed_params), ("retuned", tuned, params)):
                    val_scores = score(model, X.loc[validation])
                    threshold, _ = select_max_f1_threshold(y.loc[validation], val_scores)
                    key = {"model": name, "condition": condition, "fraction": fraction, "seed": seed}
                    trials.append({**key, "train_ids": rows.tolist(), "train_failures": int(y_train.sum()),
                                   "parameters": parameters, "threshold": threshold,
                                   "validation_ap": float(average_precision_score(y.loc[validation], val_scores))})
                    prepared.append((key, model, threshold, len(rows), int(y_train.sum())))
                print(f"retune {name}: train fraction={fraction} seed={seed} selected", flush=True)

        (output / "selection.json").write_text(json.dumps(trials, indent=2) + "\n", encoding="utf-8")
        pd.concat(searches, ignore_index=True).to_csv(output / "candidates.csv", index=False)
        records, predictions = [], []
        for key, model, threshold, train_rows, train_failures in prepared:
            frame = predict_frame(model, X, y, test, key, threshold)
            predictions.append(frame)
            records.append({**key, "train_rows": train_rows, "train_failures": train_failures,
                            **result_metrics(frame, config["review"]["inspection_budgets"])})
        metrics = pd.DataFrame(records)
        metrics.to_csv(output / "metrics.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
        summary = metrics.groupby(["condition", "fraction"], as_index=False).agg(
            mean_ap=("average_precision", "mean"), sd_ap=("average_precision", "std"),
            mean_failures_at_26=("failures_at_26", "mean"), repeats=("average_precision", "size"),
        )
        summary.to_csv(output / "summary.csv", index=False)
        print(f"{name}\n{summary.to_string(index=False)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/reviewer.yaml")
    parser.add_argument("--analysis", choices=("chronological", "retune"), required=True)
    parser.add_argument("--model", choices=("dummy", *BASELINES, "tabpfn"), action="append")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.analysis == "chronological":
        run_temporal(config, tuple(args.model or ("dummy", *BASELINES)))
    else:
        names = tuple(args.model or BASELINES)
        if any(name not in BASELINES for name in names):
            parser.error("--analysis retune supports logistic_regression and xgboost")
        run_retuning(config, names)


if __name__ == "__main__":
    main()

"""Rolling-origin SECOM evaluation with alert budgets and structured sensor stress."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix

from src.config import load_config
from src.data import project_path, sha256_file
from src.evaluation import binary_metrics
from src.features import TrainOnlyColumnFilter
from src.models.baseline import build_dummy
from src.reviewer_validation import BASELINES, load_partition, search_fit
from src.robustness import build_model
from src.tabpfn_eval import score
from src.train import data_version


@dataclass(frozen=True)
class Window:
    train: pd.Index
    tune: pd.Index
    calibrate: pd.Index
    test: pd.Index


def rolling_windows(timestamps: pd.Series, first_test: float, validation: float, count: int) -> list[Window]:
    """Expand training history while keeping validation and test times strictly later."""
    if not 0 < validation < first_test < 1 or count < 1 or timestamps.isna().any():
        raise ValueError("Invalid rolling-window configuration or missing timestamp.")
    ordered = timestamps.sort_index().sort_values(kind="stable")
    size = len(ordered)
    first = int(size * first_test)
    val_rows = int(size * validation)

    def start_of_timestamp(position: int) -> int:
        return int(ordered.searchsorted(ordered.iloc[position], side="left")) if position < size else size

    cuts = [start_of_timestamp(int(i)) for i in np.linspace(first, size, count + 1, dtype=int)]
    windows = []
    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
        if start < val_rows:
            raise ValueError("Rolling window does not leave enough rows before the test cutoff.")
        train_end = start_of_timestamp(start - val_rows)
        tune_end = start_of_timestamp(start - val_rows // 2)
        if not 0 < train_end < tune_end < start < end:
            raise ValueError("Rolling window has an empty segment after timestamp grouping.")
        ids = ordered.index
        windows.append(Window(ids[:train_end], ids[train_end:tune_end], ids[tune_end:start], ids[start:end]))
    return windows


def structured_stress(X: pd.DataFrame, active: pd.Index, std: pd.Series, scenario: str,
                      seed: int, sensor_fraction: float, block_fraction: float, drift_std: float) -> pd.DataFrame:
    """Apply a persistent channel outage, block outage, or shared-direction sensor drift."""
    observed = X.copy()
    rng = np.random.default_rng(seed)
    channels = rng.choice(active, size=max(1, round(len(active) * sensor_fraction)), replace=False)
    if scenario == "channel_outage":
        observed.loc[:, channels] = np.nan
    elif scenario == "block_outage":
        length = max(1, round(len(X) * block_fraction))
        start = int(rng.integers(0, len(X) - length + 1))
        observed.loc[X.index[start:start + length], channels] = np.nan
    elif scenario == "drift":
        ramp = np.linspace(0, drift_std, len(X))[:, None]
        observed.loc[:, channels] += ramp * std.loc[channels].fillna(0).to_numpy()
    else:
        raise ValueError(f"Unknown stress scenario: {scenario}")
    return observed


def fit_calibrator(y: np.ndarray, predictions: np.ndarray, min_failures: int) -> np.ndarray | None:
    """Fit a regularized, non-decreasing sigmoid on a separate historical segment."""
    if np.count_nonzero(y) < min_failures or np.count_nonzero(y == 0) < min_failures:
        return None
    logits = logit(np.clip(predictions, 1e-6, 1 - 1e-6))

    def objective(params: np.ndarray) -> float:
        slope, intercept = params
        values = slope * logits + intercept
        return float(np.sum(np.logaddexp(0, values) - y * values) + (slope - 1) ** 2 / 2)

    fitted = minimize(objective, [1.0, 0.0], bounds=[(0.0, None), (None, None)], method="L-BFGS-B")
    if not fitted.success:
        raise RuntimeError(f"Probability calibration failed: {fitted.message}")
    return fitted.x


def policy_thresholds(y: np.ndarray, scores: np.ndarray, fpr_cap: float, costs: list[int]) -> dict[str, float]:
    """Choose a false-alarm-constrained policy and illustrative cost rules using past data."""
    thresholds = np.r_[2.0, np.unique(scores)[::-1]]
    alarms = scores[None, :] >= thresholds[:, None]
    fp = (alarms & (y == 0)).sum(axis=1)
    tp = (alarms & (y == 1)).sum(axis=1)
    fn = (y == 1).sum() - tp
    eligible = np.flatnonzero(fp <= fpr_cap * (y == 0).sum())
    constrained = max(eligible, key=lambda index: (tp[index], -fp[index]))
    return {"fpr_cap": float(thresholds[constrained]),
            **{f"cost_{cost}": float(thresholds[np.argmin(fp + cost * fn)]) for cost in costs}}


def inspection_rows(model: str, window: int, scenario: str, seed: int, y: pd.Series,
                    predictions: np.ndarray, rates: list[float]) -> list[dict]:
    ranked = pd.DataFrame({"score": predictions, "label": y.to_numpy()}, index=y.index)
    ranked = ranked.sort_values(["score", "row_id"], ascending=[False, True])
    rows = []
    for rate in rates:
        count = max(1, round(len(y) * rate))
        hits = int(ranked["label"].head(count).sum())
        rows.append({"model": model, "window": window, "scenario": scenario, "stress_seed": seed,
                     "inspection_rate": rate, "inspected": count, "failures_found": hits,
                     "false_alarms": count - hits, "random_expected_failures": count * float(y.mean()),
                     "available_failures": int(y.sum()), "available_rows": len(y)})
    return rows


def summarize(root: Path, names: tuple[str, ...]) -> None:
    window_metrics = pd.concat([pd.read_csv(root / name / "metrics.csv") for name in names], ignore_index=True)
    clean = window_metrics.loc[window_metrics["scenario"] == "clean"].copy()
    baseline = clean.set_index(["model", "window"])["average_precision"]
    clean.to_csv(root / "window_comparison.csv", index=False)
    calibrations = []
    for name in names:
        for item in json.loads((root / name / "selection.json").read_text(encoding="utf-8")):
            calibrations.append({"model": name, "window": item["window"],
                                 "calibration_failures": item["calibration_failures"],
                                 "calibration_fitted": item["calibration"] is not None})
    clean[["model", "window", "brier_score", "calibrated_brier"]].merge(
        pd.DataFrame(calibrations), on=["model", "window"], validate="one_to_one",
    ).to_csv(root / "calibration_comparison.csv", index=False)
    stress = window_metrics.loc[window_metrics["scenario"] != "clean"].copy()
    if not stress.empty:
        stress["ap_drop"] = [baseline.loc[(row.model, row.window)] - row.average_precision
                             for row in stress.itertuples(index=False)]
        (stress.groupby(["model", "scenario"], as_index=False).agg(
            mean_ap=("average_precision", "mean"), mean_ap_drop=("ap_drop", "mean"),
            min_ap=("average_precision", "min"), evaluations=("average_precision", "size"),
        ).to_csv(root / "stress_comparison.csv", index=False))
        rows = [pd.read_csv(root / name / "capacity.csv") for name in names if name != "dummy"]
        capacity = pd.concat(rows, ignore_index=True).query("scenario == 'clean'")
        summaries = []
        for (model, rate), group in capacity.groupby(["model", "inspection_rate"]):
            random_mass = np.array([1.0])
            for row in group.itertuples(index=False):
                null = hypergeom(row.available_rows, row.available_failures, row.inspected)
                support = np.arange(min(row.available_failures, row.inspected) + 1)
                random_mass = np.convolve(random_mass, null.pmf(support))
            bounds = np.searchsorted(random_mass.cumsum(), [0.025, 0.975])
            summaries.append({"model": model, "inspection_rate": rate,
                              "inspected": int(group["inspected"].sum()),
                              "failures_found": int(group["failures_found"].sum()),
                              "false_alarms": int(group["false_alarms"].sum()),
                              "random_expected_failures": group["random_expected_failures"].sum(),
                              "random_lower_95": int(bounds[0]), "random_upper_95": int(bounds[1])})
        pd.DataFrame(summaries).to_csv(root / "capacity_comparison.csv", index=False)
        pd.concat([pd.read_csv(root / name / "policies.csv") for name in names if name != "dummy"],
                  ignore_index=True).to_csv(root / "policy_comparison.csv", index=False)


def run(config: dict, names: tuple[str, ...]) -> None:
    settings = config["extension"]
    X, y, _, _ = load_partition(config)
    split = pd.read_csv(project_path(config["experiment"]["split_file"])).set_index("row_id")
    times = pd.to_datetime(split["timestamp"], errors="raise")
    windows = rolling_windows(times, settings["first_test_fraction"], settings["validation_fraction"], settings["test_windows"])
    root = project_path(config["paths"]["results"]) / "reviewer" / "extension"
    protocol = {"dataset_version": data_version(), "settings": settings, "windows": [
        {"window": number, "row_ids": {key: getattr(window, key).tolist() for key in Window.__dataclass_fields__},
         "test_start": times.loc[window.test].min().isoformat(), "test_end": times.loc[window.test].max().isoformat()}
        for number, window in enumerate(windows, 1)
    ]}
    for name in names:
        output = root / name
        output.mkdir(parents=True, exist_ok=True)
        prepared = []
        for number, window in enumerate(windows, 1):
            if any(y.loc[getattr(window, label)].nunique() != 2 for label in Window.__dataclass_fields__):
                raise ValueError(f"Window {number} does not contain both classes in every segment.")
            train_X, train_y = X.loc[window.train], y.loc[window.train]
            if name == "dummy":
                model = build_dummy(config["features"]).fit(train_X, train_y)
                parameters = {}
            elif name == "tabpfn":
                model, parameters = build_model(config, name)
                model.fit(train_X, train_y)
            else:
                search_ids = window.train.append(window.tune)
                cv = [(np.arange(len(window.train)), np.arange(len(window.train), len(search_ids)))]
                model, parameters, candidates = search_fit(config, name, X.loc[search_ids], y.loc[search_ids],
                                                           cv, train_X, train_y)
                candidates.to_csv(output / f"candidates_{number}.csv", index=False)

            calibration_scores = score(model, X.loc[window.calibrate])
            calibration_y = y.loc[window.calibrate].to_numpy()
            calibrated = fit_calibrator(calibration_y, calibration_scores, settings["calibration_min_failures"])
            thresholds = policy_thresholds(calibration_y, calibration_scores,
                                           settings["validation_fpr_cap"], settings["missed_failure_costs"])
            selected = {"window": number, "parameters": parameters, "thresholds": thresholds,
                        "calibration": calibrated.tolist() if calibrated is not None else None,
                        "calibration_failures": int(calibration_y.sum())}
            if name == "tabpfn":
                path = Path(model.named_steps["model"].model_path)
                selected["checkpoint_sha256"] = sha256_file(path)
            prepared.append((window, model, selected))
            print(f"{name}: window {number} prepared", flush=True)

        (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        (output / "selection.json").write_text(json.dumps([sel for _, _, sel in prepared], indent=2) + "\n", encoding="utf-8")
        records, capacities, policy_records, predictions = [], [], [], []
        for window, model, selected in prepared:
            number = selected["window"]
            X_test, y_test = X.loc[window.test], y.loc[window.test]
            column_filter = TrainOnlyColumnFilter(max_missing_fraction=config["features"]["max_missing_fraction"])
            active = pd.Index(column_filter.fit(X.loc[window.train]).selected_columns_)
            std = X.loc[window.train, active].std(ddof=0)
            scenarios = [("clean", -1)] if name == "dummy" else [
                ("clean", -1), *((scenario, seed) for scenario in ("channel_outage", "block_outage", "drift")
                                 for seed in settings["stress_seeds"])
            ]
            for scenario, seed in scenarios:
                affected = X_test if scenario == "clean" else structured_stress(
                    X_test, active, std, scenario, seed, settings["stress_sensor_fraction"],
                    settings["outage_block_fraction"], settings["drift_std"],
                )
                probabilities = score(model, affected)
                base = {"model": name, "window": number, "scenario": scenario, "stress_seed": seed}
                probabilities_calibrated = None
                if selected["calibration"] is not None:
                    slope, intercept = selected["calibration"]
                    probabilities_calibrated = expit(slope * logit(np.clip(probabilities, 1e-6, 1 - 1e-6)) + intercept)
                primary_threshold = selected["thresholds"]["fpr_cap"]
                metrics = binary_metrics(y_test, probabilities, primary_threshold)
                records.append({**base, **metrics, "test_failures": int(y_test.sum()), "test_rows": len(y_test),
                                "calibrated_brier": (brier_score_loss(y_test, probabilities_calibrated)
                                                     if probabilities_calibrated is not None else None)})
                predictions.append(pd.DataFrame({**base, "row_id": y_test.index, "y_true": y_test.to_numpy(),
                                                 "y_score": probabilities, "calibrated_score": (
                                                     probabilities_calibrated if probabilities_calibrated is not None
                                                     else np.full(len(y_test), np.nan)
                                                 )}))
                if name != "dummy":
                    capacities.extend(inspection_rows(name, number, scenario, seed, y_test, probabilities,
                                                      settings["inspection_rates"]))
                if scenario == "clean" and name != "dummy":
                    for policy, threshold in selected["thresholds"].items():
                        tn, fp, fn, tp = confusion_matrix(y_test, probabilities >= threshold, labels=[0, 1]).ravel()
                        ratio = int(policy.split("_")[1]) if policy.startswith("cost_") else None
                        policy_records.append({**base, "policy": policy, "threshold": threshold,
                                               "fp": fp, "tp": tp, "fpr": fp / (fp + tn), "recall": tp / (fn + tp),
                                               "cost_units": fp + ratio * fn if ratio is not None else None,
                                               "cost_flag_none": ratio * (fn + tp) if ratio is not None else None})

        pd.DataFrame(records).to_csv(output / "metrics.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
        if capacities:
            pd.DataFrame(capacities).to_csv(output / "capacity.csv", index=False)
            pd.DataFrame(policy_records).to_csv(output / "policies.csv", index=False)
        print(f"{name}: {len(records)} window/scenario runs saved", flush=True)
    summarize(root, names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/reviewer.yaml")
    parser.add_argument("--model", choices=("dummy", *BASELINES, "tabpfn"), action="append")
    args = parser.parse_args()
    run(load_config(args.config), tuple(args.model or ("dummy", *BASELINES)))


if __name__ == "__main__":
    main()

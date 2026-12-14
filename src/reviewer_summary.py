"""Summarize paired low-data comparisons, keeping the same test draw across seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import load_config
from src.data import project_path
from src.evaluation import select_max_f1_threshold
from src.reviewer_validation import load_partition, result_metrics


def weighted_average_precision(y: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute AP for each bootstrap weight row, giving ties a single threshold."""
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
    cumulative_weight = np.cumsum(weights[:, order], axis=1)[:, ends]
    cumulative_positives = np.cumsum(weights[:, order] * y[order], axis=1)[:, ends]
    precision = np.divide(cumulative_positives, cumulative_weight,
                          out=np.zeros_like(cumulative_positives, dtype=float), where=cumulative_weight > 0)
    added_positives = np.diff(cumulative_positives, axis=1, prepend=0)
    return (precision * added_positives).sum(axis=1) / cumulative_positives[:, -1]


def bootstrap_weights(y: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """Resample normal and failed test products separately at the observed class counts."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(y)), dtype=int)
    for label in (0, 1):
        columns = np.flatnonzero(y == label)
        weights[:, columns] = rng.multinomial(len(columns), np.full(len(columns), 1 / len(columns)), size=draws)
    return weights


def summarize(config_path: Path) -> pd.DataFrame:
    config = load_config(config_path)
    settings = config["review"]
    root = project_path(config["paths"]["results"])
    reviewer = root / "reviewer" / "low_data_retuned"
    foundation = root / "robustness" / "tabpfn_v3.5-fast_cuda_n4"
    tabpfn = (pd.read_csv(foundation / "predictions.csv", float_precision="round_trip")
              .query("phase == 'low_data'").rename(columns={"level": "fraction"}))
    reference = json.loads((foundation / "protocol.json").read_text(encoding="utf-8"))
    inputs = {"tabpfn": tabpfn}
    for model in ("xgboost", "logistic_regression"):
        frozen = json.loads((reviewer / model / "selection.json").read_text(encoding="utf-8"))
        for record in frozen:
            expected = reference["train_row_ids"][str(record["seed"])][str(record["fraction"])]
            if record["train_ids"] != expected:
                raise ValueError(f"Low-data training rows differ from the TabPFN trial for {model}.")
        frame = pd.read_csv(reviewer / model / "predictions.csv", float_precision="round_trip")
        for mode in ("fixed", "retuned"):
            inputs[f"{model}_{mode}"] = frame.loc[frame["condition"] == mode]

    expected_rows = tabpfn.loc[tabpfn["fraction"] == 1.0].set_index("row_id").sort_index()["y_true"]
    if len(expected_rows) != 314 or not expected_rows.index.is_unique:
        raise ValueError("Expected 314 unique test rows.")
    weights = bootstrap_weights(expected_rows.to_numpy(), settings["bootstrap_draws"], settings["bootstrap_seed"])
    points, intervals = [], []
    pairs = (("xgboost_retuned", "xgboost_fixed"), ("logistic_regression_retuned", "logistic_regression_fixed"),
             ("tabpfn", "xgboost_retuned"), ("tabpfn", "logistic_regression_retuned"))
    for fraction, reference_frame in tabpfn.groupby("fraction"):
        seeds = sorted(reference_frame["seed"].unique())
        replicates = {}
        for label, frame in inputs.items():
            sample = frame.loc[frame["fraction"] == fraction]
            if sorted(sample["seed"].unique()) != seeds:
                raise ValueError(f"Low-data seeds differ for {label}/{fraction}.")
            bootstrap = []
            for seed, trial in sample.groupby("seed"):
                trial = trial.set_index("row_id").sort_index()
                pd.testing.assert_series_equal(trial["y_true"], expected_rows)
                if not trial["y_score"].between(0, 1).all():
                    raise ValueError(f"Invalid probability in {label}/{fraction}/{seed}.")
                scores = trial["y_score"].to_numpy()
                truth = expected_rows.to_numpy()
                hits = trial.sort_values("y_score", ascending=False, kind="stable")["y_true"]
                points.append({"variant": label, "fraction": fraction, "seed": seed,
                               "average_precision": average_precision_score(truth, scores),
                               **{f"failures_at_{n}": int(hits.head(n).sum())
                                  for n in settings["inspection_budgets"]}})
                bootstrap.append(weighted_average_precision(truth, scores, weights))
            replicates[label] = np.vstack(bootstrap).mean(axis=0)
        for challenger, baseline in pairs:
            lower, upper = np.quantile(replicates[challenger] - replicates[baseline], [0.025, 0.975])
            intervals.append({"fraction": fraction, "candidate": challenger, "reference": baseline,
                              "lower_95": lower, "upper_95": upper, "bootstrap_draws": len(weights)})

    trials = pd.DataFrame(points)
    summary = trials.groupby(["fraction", "variant"], as_index=False).agg(
        mean_ap=("average_precision", "mean"), sd_ap=("average_precision", "std"),
        repeats=("average_precision", "size"),
        **{f"mean_failures_at_{n}": (f"failures_at_{n}", "mean") for n in settings["inspection_budgets"]},
    )
    lookup = summary.set_index(["fraction", "variant"])["mean_ap"]
    contrasts = pd.DataFrame(intervals)
    contrasts["mean_ap_difference"] = [lookup.loc[(row.fraction, row.candidate)] - lookup.loc[(row.fraction, row.reference)]
                                       for row in contrasts.itertuples(index=False)]
    trials.to_csv(reviewer / "paired_trials.csv", index=False)
    contrasts.to_csv(reviewer / "paired_bootstrap.csv", index=False)
    summary.to_csv(reviewer / "comparison_summary.csv", index=False)
    return summary


def import_chronological(archive: Path, config_path: Path) -> pd.DataFrame:
    config = load_config(config_path)
    results = project_path(config["paths"]["results"])
    root = results / "reviewer" / "chronological"
    _, targets, ids, split = load_partition(config)
    options = config["tabpfn"]
    seed = config["project"]["random_seed"]
    run_id = f"A-E1-tabpfn_tabpfn_{options['version']}_{options['device']}_n{options['n_estimators']}_seed{seed}"
    reference = json.loads((results / "models" / f"{run_id}.json").read_text(encoding="utf-8"))
    prefix = "results/reviewer/chronological/tabpfn"
    with ZipFile(archive) as bundle:
        selected = json.loads(bundle.read(f"{prefix}/selection.json"))
        with bundle.open(f"{prefix}/predictions.csv") as source:
            predictions = pd.read_csv(source, float_precision="round_trip")
        with bundle.open(f"{prefix}/metrics.csv") as source:
            reported = pd.read_csv(source, float_precision="round_trip")

    if (selected["model"] != "tabpfn" or selected["split_id"] != config["experiment"]["split_id"]
            or selected["splits"] != split or selected["parameters"] != options
            or selected["checkpoint"] not in reference["checkpoints"]):
        raise ValueError("Colab run does not match the chronological split and reference checkpoint.")
    if len(reported) != 1 or reported.iloc[0]["model"] != "tabpfn":
        raise ValueError("Expected one TabPFN metrics row.")
    if set(predictions["split"]) != {"validation", "test"}:
        raise ValueError("Expected only validation and test predictions.")
    frames = {}
    threshold = float(selected["threshold"])
    for name in ("validation", "test"):
        frame = (predictions.loc[predictions["split"] == name]
                 .set_index("row_id").sort_index())
        expected = targets.loc[ids[name]].sort_index()
        pd.testing.assert_series_equal(frame["y_true"], expected, check_names=False, check_dtype=False)
        if not frame["y_score"].between(0, 1).all() or not frame["threshold"].eq(threshold).all():
            raise ValueError(f"Invalid probabilities or threshold in chronological {name}.")
        frames[name] = frame.reset_index()
    validation = frames["validation"]
    expected_threshold, _ = select_max_f1_threshold(validation["y_true"], validation["y_score"])
    validation_ap = average_precision_score(validation["y_true"], validation["y_score"])
    np.testing.assert_allclose([threshold, selected["validation_ap"], reported.iloc[0]["validation_ap"]],
                               [expected_threshold, validation_ap, validation_ap], rtol=0, atol=1e-12)
    metrics = result_metrics(frames["test"], config["review"]["inspection_budgets"])
    np.testing.assert_allclose(reported.iloc[0][list(metrics)].to_numpy(dtype=float), list(metrics.values()),
                               rtol=0, atol=1e-12)

    output = root / "tabpfn"
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    (output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    tabpfn = pd.DataFrame([{"model": "tabpfn", "validation_ap": validation_ap, **metrics}])
    tabpfn.to_csv(output / "metrics.csv", index=False)
    classical = [pd.read_csv(root / model / "metrics.csv", float_precision="round_trip")
                 for model in ("dummy", "logistic_regression", "xgboost")]
    summary = pd.concat([*classical, tabpfn], ignore_index=True).sort_values("average_precision", ascending=False)
    summary.to_csv(root / "comparison_summary.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/reviewer.yaml"))
    parser.add_argument("--chronological-zip", type=Path, help="Validate and import a Colab temporal run.")
    args = parser.parse_args()
    summary = (import_chronological(args.chronological_zip, args.config) if args.chronological_zip
               else summarize(args.config))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

"""Evaluate published SECOM Random Forest ideas on the project's locked split."""

from __future__ import annotations

import argparse
import json
from functools import partial
from importlib.metadata import version
from typing import Any

import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.compare import ALERT_BUDGET
from src.config import load_config
from src.data import load_secom, project_path
from src.evaluation import binary_metrics, select_max_f1_threshold
from src.features import TrainOnlyColumnFilter
from src.models.baseline import positive_class_probability
from src.splits import load_locked_splits


SOURCES = {
    "anova_200": "https://github.com/Spalding13/secom-fault-detection#6-final-results",
    "correlation_mi_50": "https://github.com/joshleh/secom-fault-detection/blob/main/src/train.py",
}


class CorrelationFilter(TransformerMixin, BaseEstimator):
    """Keep the first sensor in input order when two sensors are highly correlated."""

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CorrelationFilter":
        correlation = X.corr().abs()
        self.selected_columns_ = []
        for column in X.columns:
            if not correlation.loc[self.selected_columns_, column].gt(self.threshold).any():
                self.selected_columns_.append(column)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "selected_columns_")
        return X.loc[:, self.selected_columns_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "selected_columns_")
        return np.asarray(self.selected_columns_, dtype=object)


def build_models(seed: int) -> dict[str, Pipeline]:
    def forest(*selection_steps: tuple[str, Any]) -> Pipeline:
        return Pipeline([
            ("column_filter", TrainOnlyColumnFilter(max_missing_fraction=0.50)),
            ("imputer", SimpleImputer(strategy="median").set_output(transform="pandas")),
            *selection_steps,
            ("model", RandomForestClassifier(
                n_estimators=100, class_weight="balanced", min_samples_leaf=5,
                random_state=seed, n_jobs=1,
            )),
        ])

    return {
        "all": forest(),
        "anova_200": forest(("selector", SelectKBest(k=200))),
        "correlation_mi_50": forest(
            ("correlation_filter", CorrelationFilter()),
            ("selector", SelectKBest(score_func=partial(mutual_info_classif, random_state=seed), k=50)),
        ),
    }


def run(config: dict[str, Any]) -> None:
    data = load_secom(config)
    splits = load_locked_splits(config).set_index("row_id")
    if splits.sort_index()["is_fail"].tolist() != data.targets.tolist():
        raise ValueError("Locked split labels do not match the current raw dataset.")
    development_ids = splits.index[splits["split"].isin(["train", "validation"])]
    X_dev, y_dev = data.features.loc[development_ids], data.targets.loc[development_ids]
    settings = config["comparison"]
    outer = RepeatedStratifiedKFold(
        n_splits=settings["outer_folds"], n_repeats=settings["outer_repeats"], random_state=settings["seed"],
    )
    threshold_cv = StratifiedKFold(
        n_splits=settings["outer_folds"], shuffle=True, random_state=settings["seed"] + outer.get_n_splits() + 1,
    )
    models = build_models(config["project"]["random_seed"])
    output = project_path(config["paths"]["results"]) / "tuning" / "reference_benchmark"
    output.mkdir(parents=True, exist_ok=True)
    n_jobs = min(config["runtime"]["n_jobs"], outer.get_n_splits())
    scores_by_model = {}
    thresholds = {}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for name, model in models.items():
            print(f"Evaluating Random Forest/{name} on {outer.get_n_splits()} folds ...", flush=True)
            scores = cross_val_score(model, X_dev, y_dev, scoring="average_precision", cv=outer,
                                     n_jobs=n_jobs, error_score="raise")
            scores_by_model[name] = scores
            oof = cross_val_predict(model, X_dev, y_dev, cv=threshold_cv, method="predict_proba", n_jobs=n_jobs)
            thresholds[name], _ = select_max_f1_threshold(y_dev, oof[:, 1])
            model.fit(X_dev, y_dev)
            print(f"  mean AP={scores.mean():.6f}", flush=True)

    fold_scores = pd.DataFrame(scores_by_model)
    fold_scores.insert(0, "fold", fold_scores.index % settings["outer_folds"] + 1)
    fold_scores.insert(0, "repeat", fold_scores.index // settings["outer_folds"] + 1)
    fold_scores.to_csv(output / "outer_folds.csv", index=False)
    metadata = {
        "split_id": config["experiment"]["split_id"], "sources": SOURCES,
        "scikit_learn_version": version("scikit-learn"), "thresholds": thresholds,
        "model_parameters": models["all"].named_steps["model"].get_params(),
        "alert_budget": ALERT_BUDGET,
    }
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    test_ids = splits.index[splits["split"] == "test"]
    X_test, y_test = data.features.loc[test_ids], data.targets.loc[test_ids]
    results, predictions = [], []
    for name, model in models.items():
        test_scores = positive_class_probability(model, X_test)
        frame = pd.DataFrame({
            "variant": name, "row_id": test_ids, "y_true": y_test.to_numpy(), "y_score": test_scores,
            "threshold": thresholds[name], "y_pred": (test_scores >= thresholds[name]).astype(int),
        })
        top = frame.sort_values(["y_score", "row_id"], ascending=[False, True]).head(ALERT_BUDGET)
        metrics = binary_metrics(y_test, test_scores, thresholds[name], config["selection"]["recall_fixed_precision"])
        results.append({
            "variant": name, "development_mean_ap": scores_by_model[name].mean(),
            "sensor_count": len(model[:-1].get_feature_names_out()),
            "failures_at_budget": int(top["y_true"].sum()), **metrics,
        })
        predictions.append(frame)
    pd.concat(predictions, ignore_index=True).to_csv(output / "test_predictions.csv", index=False)
    summary = pd.DataFrame(results)
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    run(load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()

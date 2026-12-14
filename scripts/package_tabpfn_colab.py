"""Package the local benchmark code, locked split, and baseline artifacts for Colab."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
XGB_MODEL = "results/models/A-E1-baseline_xgboost_seed42"


def main() -> None:
    paths = [
        "pyproject.toml", "configs/base.yaml", "configs/experiments/tabpfn.yaml",
        "configs/experiments/robustness.yaml", "configs/experiments/benchmark.yaml",
        "data/data_manifest.json", "data/splits/secom_stratified_seed42_v1.csv",
        "data/splits/secom_stratified_seed42_v1.manifest.json", "results/metrics.csv",
        *[f"src/{module}.py" for module in (
            "__init__", "config", "data", "evaluate", "evaluation", "features",
            "splits", "tabpfn_eval", "robustness", "benchmark", "train", "models/__init__", "models/baseline",
        )],
        *[f"results/predictions/A-E1-baseline_{model}_seed42.csv"
          for model in ("dummy", "logistic_regression", "xgboost")],
        *[f"results/models/A-E1-baseline_{model}_seed42.json"
          for model in ("logistic_regression", "xgboost")],
    ]
    chronological = "data/splits/secom_chronological_v1"
    if (ROOT / f"{chronological}.csv").is_file():
        paths.extend([f"{chronological}.csv", f"{chronological}.manifest.json",
                      "configs/experiments/reviewer.yaml", "src/reviewer_validation.py",
                      "src/reviewer_extension.py"])
    for path in paths:
        if not (ROOT / path).is_file():
            raise FileNotFoundError(f"Missing Colab input: {path}")
    local_model = ROOT / f"{XGB_MODEL}.joblib"
    if local_model.is_file():
        import joblib

        # The artifact was trained by this project's src.train command.
        fitted = joblib.load(local_model)
        native = ROOT / f"{XGB_MODEL}.ubj"
        fitted.named_steps["model"].save_model(native)
        paths.append(native.relative_to(ROOT).as_posix())
    output = ROOT / "results/colab/secom_tabpfn_colab.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".zip.tmp")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED) as bundle:
        for path in paths:
            bundle.write(ROOT / path, path)
    pending.replace(output)
    print(output)


if __name__ == "__main__":
    main()

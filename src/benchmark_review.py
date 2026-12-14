"""Verify and integrate stage-5 benchmark measurements exported from Colab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.benchmark import summarize
from src.config import load_config
from src.data import project_path


SHARED = ("experiment_id", "dataset_version", "split_id", "timing_scope", "warmup_runs",
          "measurement_runs", "train_row_ids", "batch_test_row_ids")


def verify_timings(summary: pd.DataFrame, timings: pd.DataFrame, protocol: dict) -> None:
    sizes = {int(size) for size in protocol["batch_test_row_ids"]}
    if set(timings["batch_rows"]) != sizes or set(summary["batch_rows"]) != sizes:
        raise ValueError("Benchmark batches do not match the protocol.")
    if not np.isfinite(timings["batch_ms"]).all() or not timings["batch_ms"].gt(0).all():
        raise ValueError("All elapsed times must be finite and positive.")
    repetitions = set(range(1, protocol["measurement_runs"] + 1))
    for batch_rows, group in timings.groupby("batch_rows"):
        if len(group) != len(repetitions) or set(group["repetition"]) != repetitions:
            raise ValueError(f"Missing or duplicated measurement for batch {batch_rows}.")
        row = summary.set_index("batch_rows", verify_integrity=True).loc[batch_rows]
        computed = summarize(group["batch_ms"].tolist(), int(batch_rows))
        np.testing.assert_allclose(row[list(computed)].to_numpy(dtype=float), list(computed.values()),
                                   rtol=1e-12, atol=1e-12)
        if row["rss_peak_sampled_mib"] < row["rss_start_mib"]:
            raise ValueError("Peak resident memory cannot be smaller than initial resident memory.")
        if protocol["device"] == "cuda":
            if not 0 < row["gpu_peak_allocated_mib"] <= row["gpu_peak_reserved_mib"] <= protocol["gpu_capacity_mib"]:
                raise ValueError("CUDA memory measures are outside the GPU capacity.")


def review(archive: Path, config_path: Path) -> pd.DataFrame:
    config = load_config(config_path)
    results = project_path(config["paths"]["results"])
    root = results / "benchmark"
    baseline_protocol = json.loads((root / "local/xgboost/protocol.json").read_text(encoding="utf-8"))
    variants = {"xgboost": "cpu", "tabpfn": "cuda"}
    stage1 = pd.read_csv(results / "metrics.csv").set_index("run_id")
    seed = config["project"]["random_seed"]
    tabpfn = config["tabpfn"]
    tabpfn_run = f"A-E1-tabpfn_tabpfn_{tabpfn['version']}_{tabpfn['device']}_n{tabpfn['n_estimators']}_seed{seed}"
    tabpfn_record = json.loads((results / "models" / f"{tabpfn_run}.json").read_text(encoding="utf-8"))
    references = {
        "xgboost": (f"A-E1-baseline_xgboost_seed{seed}", baseline_protocol["checkpoint"]),
        "tabpfn": (tabpfn_run, tabpfn_record["checkpoints"][0]),
    }
    cloud = {}
    with ZipFile(archive) as bundle:
        for model, device in variants.items():
            prefix = f"results/benchmark/colab/{model}"
            protocol = json.loads(bundle.read(f"{prefix}/protocol.json"))
            with bundle.open(f"{prefix}/summary.csv") as source:
                summary = pd.read_csv(source, float_precision="round_trip")
            with bundle.open(f"{prefix}/timings.csv") as source:
                timings = pd.read_csv(source, float_precision="round_trip")
            if any(protocol[key] != baseline_protocol[key] for key in SHARED):
                raise ValueError(f"Colab {model} used a different measurement protocol or inputs.")
            flags = {"model": model, "device": device, "environment": "colab"}
            if any(protocol[key] != label or not summary[key].eq(label).all() for key, label in flags.items()):
                raise ValueError(f"Invalid model, device, or environment for {model}.")
            run_id, checkpoint = references[model]
            if protocol["checkpoint"] != checkpoint:
                raise ValueError(f"Colab {model} used a different checkpoint.")
            verify_timings(summary, timings, protocol)
            np.testing.assert_allclose(summary.set_index("batch_rows").loc[314, "full_test_ap"],
                                       stage1.loc[run_id, "primary_metric"], rtol=0, atol=1e-12)
            cloud[model] = protocol, summary, timings
    shared_hardware = ("platform", "python", "cpu", "cpu_threads", "cpu_logical_count", "ram_mib")
    if any(cloud["xgboost"][0][key] != cloud["tabpfn"][0][key] for key in shared_hardware):
        raise ValueError("Colab models report different runtime environments.")
    for model, (protocol, summary, timings) in cloud.items():
        output = root / "colab" / model
        output.mkdir(parents=True, exist_ok=True)
        (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        summary.to_csv(output / "summary.csv", index=False)
        timings.to_csv(output / "timings.csv", index=False)

    frames = []
    for path in sorted(root.glob("*/*/summary.csv")):
        protocol = json.loads(path.with_name("protocol.json").read_text(encoding="utf-8"))
        frame = pd.read_csv(path, float_precision="round_trip")
        frames.append(frame.assign(cpu_threads=protocol["cpu_threads"], gpu=protocol["gpu_name"]))
    comparison = pd.concat(frames, ignore_index=True)
    comparison.to_csv(root / "comparison_summary.csv", index=False)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/benchmark.yaml"))
    args = parser.parse_args()
    frame = review(args.archive, args.config)
    print(frame.loc[frame["environment"] == "colab"].to_string(index=False))


if __name__ == "__main__":
    main()

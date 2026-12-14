"""Repeat the saved XGBoost benchmark in fresh processes and compare session variability."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.benchmark_review import verify_timings
from src.config import load_config
from src.data import project_path


def run(config_path: Path) -> pd.DataFrame:
    config = load_config(config_path)
    output = project_path(config["paths"]["results"]) / "reviewer" / "cost_repeats"
    output.mkdir(parents=True, exist_ok=True)
    reference = None
    frames = []
    for session in range(1, config["extension"]["latency_sessions"] + 1):
        # Alternate order to limit systematic warm-machine effects.
        thread_order = (1, 8) if session % 2 else (8, 1)
        for threads in thread_order:
            directory = output / f"session_{session}" / f"threads_{threads}"
            subprocess.run([sys.executable, "-u", "-m", "src.benchmark", "--model", "xgboost",
                            "--environment", "local", "--cpu-threads", str(threads),
                            "--output-dir", str(directory)], check=True)
            measured = pd.read_csv(directory / "summary.csv", float_precision="round_trip")
            raw = pd.read_csv(directory / "timings.csv", float_precision="round_trip")
            protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
            verify_timings(measured, raw, protocol)
            identity = protocol["checkpoint"], protocol["train_row_ids"], protocol["batch_test_row_ids"]
            if reference is not None and identity != reference:
                raise ValueError("Model checkpoint or batch inputs changed across sessions.")
            reference = identity
            frames.append(measured.assign(session=session, threads=threads))
    runs = pd.concat(frames, ignore_index=True)
    runs.to_csv(output / "session_summary.csv", index=False)
    summary = runs.groupby(["threads", "batch_rows"], as_index=False).agg(
        median_of_session_medians_ms=("median_batch_ms", "median"),
        min_session_median_ms=("median_batch_ms", "min"),
        max_session_median_ms=("median_batch_ms", "max"),
        sessions=("session", "nunique"),
    )
    summary.to_csv(output / "comparison_summary.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/reviewer.yaml"))
    args = parser.parse_args()
    print(run(args.config).to_string(index=False))


if __name__ == "__main__":
    main()

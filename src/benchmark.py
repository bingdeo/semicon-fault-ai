"""A-E4 repeated inference latency and memory on frozen SECOM baselines."""

from __future__ import annotations

import argparse
import json
import platform
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from typing import Any

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from src.config import load_config
from src.data import load_secom, project_path, sha256_file
from src.robustness import MODELS, build_model
from src.splits import load_locked_splits
from src.tabpfn_eval import score
from src.train import data_version


MIB = 1024 ** 2


@contextmanager
def sample_rss(interval: float):
    """Sample resident process memory in the enclosing phase, including its endpoints."""
    process = psutil.Process()
    start = process.memory_info().rss
    memory = {"start_mib": start / MIB, "peak_sampled_mib": start / MIB}
    stop = Event()

    def track() -> None:
        while not stop.wait(interval):
            memory["peak_sampled_mib"] = max(memory["peak_sampled_mib"], process.memory_info().rss / MIB)

    thread = Thread(target=track, daemon=True)
    thread.start()
    try:
        yield memory
    finally:
        stop.set()
        thread.join()
        memory["peak_sampled_mib"] = max(memory["peak_sampled_mib"], process.memory_info().rss / MIB)


def summarize(samples: list[float], batch_rows: int) -> dict[str, float]:
    median = float(np.median(samples))
    return {
        "median_batch_ms": median,
        "p95_batch_ms": float(np.percentile(samples, 95)),
        "median_ms_per_row": median / batch_rows,
        "rows_per_second_at_median": 1000 * batch_rows / median,
    }


def run(config: dict[str, Any], name: str, environment: str, output_dir: Path | None = None) -> pd.DataFrame:
    setup = config["benchmark"]
    dataset = load_secom(config)
    split = load_locked_splits(config).set_index("row_id")
    if not np.array_equal(split.sort_index()["is_fail"], dataset.targets):
        raise ValueError("Locked split labels do not match the current raw dataset.")
    train_ids = split.index[split["split"] == "train"]
    test_ids = split.index[split["split"] == "test"]
    X_train, y_train = dataset.features.loc[train_ids], dataset.targets.loc[train_ids]
    X_test, y_test = dataset.features.loc[test_ids], dataset.targets.loc[test_ids]
    batch_sizes = setup["batch_sizes"]
    if not batch_sizes or any(not 1 <= size <= len(X_test) for size in batch_sizes):
        raise ValueError("Batch sizes must be positive and fit in the locked test set.")

    device = config["tabpfn"]["device"] if name == "tabpfn" else "cpu"
    torch = None
    gpu_name, gpu_capacity = None, None
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable. Select a GPU accelerator before running A-E4.")
        torch.cuda.init()
        gpu_name = torch.cuda.get_device_name()
        gpu_capacity = torch.cuda.get_device_properties(0).total_memory / MIB

    def sync() -> None:
        if torch is not None:
            torch.cuda.synchronize()

    threads = config["runtime"]["cpu_threads"]
    interval = setup["memory_sample_seconds"]
    records, timings = [], []
    # Apply native CPU limits after constructing the predictor so loaded libraries are visible.
    model, parameters = build_model(config, name)
    print(f"{environment}/{name}: {device}, {len(train_ids)} train rows, {threads} CPU threads", flush=True)
    with threadpool_limits(limits=threads):
        with sample_rss(interval) as fit_memory:
            start = time.perf_counter()
            frozen_checkpoint = None
            if name == "xgboost":
                seed = config["project"]["random_seed"]
                frozen_checkpoint = project_path(config["paths"]["results"]) / "models" / f"A-E1-baseline_xgboost_seed{seed}.ubj"
                if not frozen_checkpoint.is_file():
                    raise FileNotFoundError("Generate the frozen XGBoost checkpoint with scripts/package_tabpfn_colab.py.")
                model.named_steps["column_filter"].fit(X_train, y_train)
                model.named_steps["model"].load_model(frozen_checkpoint)
                model.set_params(model__n_jobs=threads)
            else:
                model.fit(X_train, y_train)
            sync()
            preparation_seconds = time.perf_counter() - start

        first_batches: dict[str, float] = {}
        for size in batch_sizes:
            batch = X_test.iloc[:size]
            sync()
            start = time.perf_counter_ns()
            score(model, batch)
            sync()
            first_batches[str(size)] = (time.perf_counter_ns() - start) / 1e6
            for _ in range(setup["warmup_runs"] - 1):
                score(model, batch)
                sync()

            if torch is not None:
                torch.cuda.reset_peak_memory_stats()
            samples = []
            with sample_rss(interval) as memory:
                for repetition in range(1, setup["measurement_runs"] + 1):
                    sync()
                    start = time.perf_counter_ns()
                    probabilities = score(model, batch)
                    sync()
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    samples.append(elapsed)
                    timings.append({"batch_rows": size, "repetition": repetition, "batch_ms": elapsed})

            flags = {"model": name, "device": device, "environment": environment, "batch_rows": size}
            if torch is not None:
                gpu_stats = {"gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
                             "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB}
            else:
                gpu_stats = {"gpu_peak_allocated_mib": None, "gpu_peak_reserved_mib": None}
            stats = summarize(samples, size)
            full_ap = float(average_precision_score(y_test, probabilities)) if size == len(test_ids) else None
            records.append({**flags, **stats, **gpu_stats, "rss_start_mib": memory["start_mib"],
                            "rss_peak_sampled_mib": memory["peak_sampled_mib"], "full_test_ap": full_ap})
            print(f"  batch={size}: p50={stats['median_batch_ms']:.3f} ms, p95={stats['p95_batch_ms']:.3f} ms", flush=True)

    versions = {package: version(package) for package in ("numpy", "pandas", "scikit-learn")}
    for package in {"xgboost": ("xgboost",), "tabpfn": ("tabpfn", "torch")}.get(name, ()):
        versions[package] = version(package)
    metadata = {
        "experiment_id": "A-E4", "dataset_version": data_version(), "split_id": config["experiment"]["split_id"],
        "model": name, "parameters": parameters, "environment": environment, "device": device,
        "platform": platform.platform(), "python": platform.python_version(), "cpu": platform.processor(),
        "cpu_threads": threads, "cpu_logical_count": psutil.cpu_count(), "ram_mib": psutil.virtual_memory().total / MIB,
        "gpu_name": gpu_name, "gpu_capacity_mib": gpu_capacity, "versions": versions,
        "preparation": "load fitted weights and recover train-only filter" if frozen_checkpoint else "fit",
        "preparation_seconds": preparation_seconds, "preparation_rss": fit_memory, "first_warmup_ms": first_batches,
        "warmup_runs": setup["warmup_runs"], "measurement_runs": setup["measurement_runs"],
        "memory_sample_seconds": interval, "train_row_ids": train_ids.tolist(),
        "batch_test_row_ids": {str(size): test_ids[:size].tolist() for size in batch_sizes},
        "timing_scope": "Synchronous predict_proba including pipeline transform; excludes loading and output writes.",
        "memory_scope": "Sampled process RSS includes library and fitted-model memory. CUDA allocator peaks exclude driver overhead.",
    }
    if name == "tabpfn":
        checkpoint = Path(model.named_steps["model"].model_path)
        metadata["checkpoint"] = {"filename": checkpoint.name, "sha256": sha256_file(checkpoint)}
    elif frozen_checkpoint:
        metadata["checkpoint"] = {"filename": frozen_checkpoint.name, "sha256": sha256_file(frozen_checkpoint)}
        if len(test_ids) in batch_sizes:
            ap_reference = pd.read_csv(project_path(config["paths"]["results"]) / "metrics.csv")
            expected = ap_reference.loc[ap_reference["run_id"] == f"A-E1-baseline_xgboost_seed{seed}", "primary_metric"]
            measured_ap = next(row["full_test_ap"] for row in records if row["full_test_ap"] is not None)
            if len(expected) != 1 or not np.isclose(measured_ap, expected.iloc[0], atol=1e-12, rtol=0):
                raise ValueError("Frozen XGBoost benchmark does not reproduce the original test AP.")
    output = output_dir if output_dir is not None else project_path(config["paths"]["results"]) / "benchmark" / environment / name
    output.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(records)
    result.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(timings).to_csv(output / "timings.csv", index=False)
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/benchmark.yaml")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--environment", choices=("local", "local-1-thread", "colab"), required=True)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            parser.error("--cpu-threads must be positive")
        config["runtime"].update(cpu_threads=args.cpu_threads, n_jobs=args.cpu_threads)
    if args.environment == "local-1-thread":
        if args.cpu_threads not in (None, 1):
            parser.error("local-1-thread requires one CPU thread")
        config["runtime"].update(cpu_threads=1, n_jobs=1)
    print(run(config, args.model, args.environment, args.output_dir).to_string(index=False))


if __name__ == "__main__":
    main()

"""Run the four-way MARIDA pilot on the official held-out test scenes."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import yaml

from qplastic.data.features import get_xy
from qplastic.data.splits import load_frames
from qplastic.eval.classifier import eval_subset
from qplastic.selection import classical
from qplastic.selection.qaoa_solver import solve_qaoa
from qplastic.selection.qubo import energy, qubo_matrix, repair_to_k, safe_lambda
from qplastic.selection.relevance import relevance_redundancy


def main(config, seed, reps, output):
    if output.exists():
        raise FileExistsError(output)
    frames = load_frames(config["data"]["parquet"])
    features = config["features"]
    train, names, train_labels, train_confidence = get_xy(frames["train"], features)
    test, _, test_labels, _ = get_xy(frames["test"], features)
    debris_id = config["debris_class_id"]
    k = config["k"]
    alpha, lam = config["qubo"]["alpha"], config["qubo"]["lam"]
    maxiter = config["qaoa"]["maxiter"]
    if lam <= safe_lambda(k, alpha, margin=0.0):
        raise ValueError("The cardinality penalty must exceed the safe bound.")

    start = perf_counter()
    rel, red = relevance_redundancy(
        train, train_labels, debris_id, seed, config["data"]["balanced_per_class"]
    )
    matrix, const = qubo_matrix(rel, red, k, alpha, lam)
    qubo_seconds = perf_counter() - start

    start = perf_counter()
    exact, optimum = classical.exact_search(matrix, const, k)
    exact_seconds = perf_counter() - start
    start = perf_counter()
    random = classical.random_subset(len(names), k, seed)
    random_seconds = perf_counter() - start
    start = perf_counter()
    raw = solve_qaoa(matrix, const, reps, maxiter, seed)
    repaired = int(raw.sum()) != k
    qaoa = repair_to_k(raw, rel, k) if repaired else raw
    qaoa_seconds = perf_counter() - start

    rows = []
    for method, selection, selection_seconds in (
        ("all", None, None),
        ("random", random, random_seconds),
        ("exact_qubo", exact, exact_seconds),
        ("qaoa", qaoa, qaoa_seconds),
    ):
        if selection is None:
            columns = list(range(len(names)))
            selected_energy, gap = None, None
        else:
            columns = np.flatnonzero(selection).tolist()
            selected_energy = energy(selection, matrix, const)
            gap = selected_energy - optimum
            if len(columns) != k or gap < -1e-9:
                raise RuntimeError(f"Invalid five-feature comparison for {method}.")

        start = perf_counter()
        metrics = eval_subset(
            train, train_labels, train_confidence, test, test_labels, columns,
            config["classifier"], debris_id, seed,
        )
        row = {
            "method": method,
            "features": [names[i] for i in columns],
            "energy": selected_energy,
            "energy_gap": gap,
            "selection_seconds": selection_seconds,
            "fit_predict_score_seconds": perf_counter() - start,
            **metrics,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    report = {
        "seed": seed,
        "qaoa_reps": reps,
        "qaoa_maxiter": maxiter,
        "qaoa_raw_features": [names[i] for i in np.flatnonzero(raw)],
        "qaoa_raw_energy": energy(raw, matrix, const),
        "qaoa_repaired": repaired,
        "qubo_build_seconds": qubo_seconds,
        "config": config,
        "splits": {
            name: {
                "scenes": int(frame["scene"].nunique()),
                "labeled_pixels": len(frame),
                "debris_pixels": int((frame["label"] == debris_id).sum()),
            }
            for name, frame in frames.items()
        },
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "versions": {
            name: version(name)
            for name in ("numpy", "pandas", "pyarrow", "qiskit", "rasterio", "scipy", "scikit-learn")
        },
        "results": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(yaml.safe_load(args.config.read_text()), args.seed, args.reps, args.out)

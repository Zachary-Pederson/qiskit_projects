"""Build the QUBO per seed and run exact, greedy, annealing, random and QAOA selectors."""
import argparse

import numpy as np
import yaml

from qplastic.data.features import get_xy
from qplastic.data.splits import load_frames
from qplastic.selection import classical
from qplastic.selection.qaoa_solver import solve_qaoa
from qplastic.selection.qubo import energy, qubo_matrix, repair_to_k, safe_lambda
from qplastic.selection.relevance import relevance_redundancy
from qplastic.utils.runlog import new_run, save_json
from qplastic.utils.seeding import set_seed


def main(cfg):
    frames = load_frames(cfg["data"]["parquet"])
    Ftr, names, ytr, _ = get_xy(frames["train"], cfg["features"])   # training split only
    k, alpha, lam = cfg["k"], cfg["qubo"]["alpha"], cfg["qubo"]["lam"]
    if lam <= safe_lambda(k, alpha, margin=0.0):
        print(f"WARNING: lam={lam} is not above the safe bound {safe_lambda(k, alpha, 0.0):.2f}; "
              "the k-bit constraint may be violated at the QUBO optimum.")

    run = new_run(cfg)
    records = []
    for seed in cfg["seeds"]:
        set_seed(seed)
        rel, red = relevance_redundancy(
            Ftr, ytr, cfg["debris_class_id"], seed, cfg["data"]["balanced_per_class"]
        )
        Q, const = qubo_matrix(rel, red, k, alpha, lam)
        x_exact, e_opt = classical.exact_search(Q, const, k)

        def rec(method, x, **extra):
            e = energy(x, Q, const)
            sel = np.flatnonzero(x)
            records.append(dict(
                method=method, seed=seed, cols=sel.tolist(), names=[names[i] for i in sel],
                n_selected=int(len(sel)), energy=e, gap=e - e_opt,
                is_optimal=bool(abs(e - e_opt) < 1e-9), **extra,
            ))

        top_mi = np.zeros(len(names), dtype=int)
        top_mi[np.argsort(-rel, kind="stable")[:k]] = 1
        rec("top_mi", top_mi)
        rec("exact", x_exact)
        rec("greedy", classical.greedy_search(Q, const, k)[0])
        rec("anneal", classical.simulated_annealing(Q, const, k, cfg["sa"]["steps"], seed=seed)[0])
        rec("random", classical.random_subset(len(names), k, seed))

        for reps in cfg["qaoa"]["reps"]:
            x_raw = solve_qaoa(Q, const, reps, cfg["qaoa"]["maxiter"], seed)
            violated = int(x_raw.sum()) != k
            x_final = repair_to_k(x_raw, rel, k) if violated else x_raw
            rec(f"qaoa_p{reps}", x_final, reps=reps, violated=violated, raw_energy=energy(x_raw, Q, const))
        print(f"seed {seed} done")

    save_json({"feature_names": names, "records": records}, run / "selection.json")
    print("saved", run / "selection.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    main(yaml.safe_load(open(p.parse_args().config)))

"""Train a random forest on each selected subset (plus the full feature set) and score on test."""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from qplastic.data.features import get_xy
from qplastic.data.splits import load_frames
from qplastic.eval.classifier import eval_subset
from qplastic.utils.runlog import load_json, resolve_run

p = argparse.ArgumentParser()
p.add_argument("--run", default="latest")
a = p.parse_args()

run = resolve_run(a.run)
cfg = yaml.safe_load((run / "config.yaml").read_text())
sel = load_json(run / "selection.json")
frames = load_frames(cfg["data"]["parquet"])

Ftr, names, ytr, ctr = get_xy(frames["train"], cfg["features"])
Fte, _, yte, _ = get_xy(frames["test"], cfg["features"])
debris, ccfg = cfg["debris_class_id"], cfg["classifier"]

rows = []
all_cols = list(range(len(names)))
for seed in cfg["seeds"]:
    m = eval_subset(Ftr, ytr, ctr, Fte, yte, all_cols, ccfg, debris, seed)
    rows.append(dict(method="full", seed=seed, n_selected=len(all_cols), **m))

for r in sel["records"]:
    m = eval_subset(Ftr, ytr, ctr, Fte, yte, r["cols"], ccfg, debris, r["seed"])
    rows.append(dict(method=r["method"], seed=r["seed"], n_selected=r["n_selected"],
                     energy=r["energy"], gap=r["gap"], is_optimal=r["is_optimal"], **m))

df = pd.DataFrame(rows)
df.to_csv(run / "metrics.csv", index=False)

summary = df.groupby("method")[["debris_iou", "debris_f1", "macro_f1"]].agg(["mean", "std"])
Path("results/tables").mkdir(parents=True, exist_ok=True)
summary.to_csv(f"results/tables/{run.name}_summary.csv")
print(summary)

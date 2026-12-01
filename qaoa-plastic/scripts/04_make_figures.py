"""Bar chart of debris IoU per method (mean +/- std over seeds) and QAOA energy gap by depth."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from qplastic.utils.runlog import resolve_run

p = argparse.ArgumentParser()
p.add_argument("--run", default="latest")
a = p.parse_args()

run = resolve_run(a.run)
df = pd.read_csv(run / "metrics.csv")
out = Path("results/figures")
out.mkdir(parents=True, exist_ok=True)

g = df.groupby("method")["debris_iou"].agg(["mean", "std"]).sort_index()
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(g.index, g["mean"], yerr=g["std"].fillna(0), capsize=3)
ax.set_ylabel("Debris IoU (test)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
fig.savefig(out / f"{run.name}_debris_iou.png", dpi=150)

q = df[df["method"].str.startswith("qaoa")]
if not q.empty:
    gq = q.groupby("method").agg(gap=("gap", "mean"), optimal=("is_optimal", "mean")).sort_index()
    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
    ax2.bar(gq.index, gq["optimal"])
    ax2.set_ylabel("Fraction of seeds reaching the optimum")
    ax2.set_ylim(0, 1)
    plt.tight_layout()
    fig2.savefig(out / f"{run.name}_qaoa_optimal_fraction.png", dpi=150)

print("figures written to", out)

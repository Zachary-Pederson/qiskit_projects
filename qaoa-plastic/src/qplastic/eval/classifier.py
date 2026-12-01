"""Random forest evaluation mirroring the MARIDA paper's settings (125 trees, depth 20,
class weighting, confidence-based sample weights 1, 2/3, 1/3)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .metrics import debris_metrics


def conf_weights(conf):
    # VERIFY confidence coding: 1=high, 2=moderate, 3=low
    w = np.ones(len(conf), dtype=float)
    w[conf == 2] = 2 / 3
    w[conf == 3] = 1 / 3
    return w


def eval_subset(Ftr, ytr, ctr, Fte, yte, cols, cfg, debris_id, seed):
    rng = np.random.default_rng(seed)
    # DEVIATION from the paper: cap training size, always keeping every debris pixel.
    deb = np.flatnonzero(ytr == debris_id)
    rest = np.flatnonzero(ytr != debris_id)
    cap = cfg.get("max_train")
    if cap and len(ytr) > cap:
        rest = rng.choice(rest, max(cap - len(deb), 1), replace=False)
    idx = np.concatenate([deb, rest])

    rf = RandomForestClassifier(
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        class_weight=cfg["class_weight"],
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(Ftr[idx][:, cols], ytr[idx], sample_weight=conf_weights(ctr[idx]))
    return debris_metrics(yte, rf.predict(Fte[:, cols]), debris_id)

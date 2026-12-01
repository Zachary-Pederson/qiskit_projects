"""Relevance (mutual information with debris) and redundancy (|correlation|) terms."""
import numpy as np
from sklearn.feature_selection import mutual_info_classif


def balanced_idx(y, n_per_class, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for cls in np.unique(y):
        ii = np.flatnonzero(y == cls)
        parts.append(rng.choice(ii, min(n_per_class, ii.size), replace=False))
    return np.concatenate(parts)


def relevance_redundancy(F, y, debris_id, seed, n_per_class=5000):
    b = balanced_idx(y, n_per_class, seed)
    Fb = F[b]
    target = (y[b] == debris_id).astype(int)   # debris vs everything else
    rel = mutual_info_classif(Fb, target, random_state=seed)
    if rel.max() > 0:
        rel = rel / rel.max()
    red = np.nan_to_num(np.abs(np.corrcoef(Fb, rowvar=False)))
    np.fill_diagonal(red, 0.0)
    return rel, red

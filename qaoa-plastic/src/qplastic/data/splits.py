"""Load the cached pixel table split into train/val/test."""
import warnings

import pandas as pd


def check_scene_overlap(frames, strict=False):
    """Return scenes that appear in more than one split. Warn, or raise if strict."""
    owner, overlap = {}, set()
    for name, d in frames.items():
        for s in d["scene"].unique():
            if owner.setdefault(s, name) != name:
                overlap.add(s)
    if overlap:
        msg = f"{len(overlap)} scene(s) appear in more than one split, e.g. {sorted(overlap)[:5]}"
        if strict:
            raise ValueError(msg)
        warnings.warn(msg)
    return sorted(overlap)


def load_frames(parquet):
    df = pd.read_parquet(parquet)
    frames = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    check_scene_overlap(frames, strict=True)
    return frames

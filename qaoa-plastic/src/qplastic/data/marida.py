"""Extract annotated MARIDA pixels using the official patch split files."""
from pathlib import Path

import pandas as pd
import rasterio

from .features import BAND_NAMES


def read_split_ids(splits_dir):
    ids = {}
    for split in ("train", "val", "test"):
        f = Path(splits_dir) / f"{split}_X.txt"
        for token in f.read_text().split():
            if token in ids:
                raise ValueError(f"Duplicate MARIDA patch ID {token!r} in {f}.")
            ids[token] = split
    return ids


def extract(root, splits_dir, out_path):
    root = Path(root)
    ids = read_split_ids(splits_dir)
    frames = []
    matched = set()
    for cl_path in sorted(root.rglob("*_cl.tif")):
        base = cl_path.name[: -len("_cl.tif")]
        key = base[3:] if base.startswith("S2_") else base
        split = ids.get(key)
        if split is None:
            continue
        if key in matched:
            raise ValueError(f"Duplicate MARIDA class mask for {key!r}.")
        matched.add(key)
        with rasterio.open(cl_path.with_name(base + ".tif")) as f:
            x = f.read()
        with rasterio.open(cl_path) as f:
            y = f.read(1)
        with rasterio.open(cl_path.with_name(base + "_conf.tif")) as f:
            c = f.read(1)
        assert x.shape[0] == len(BAND_NAMES), f"{base}: expected {len(BAND_NAMES)} bands, got {x.shape[0]}"
        keep = y > 0
        if not keep.any():
            continue
        df = pd.DataFrame(x[:, keep].T.astype("float32"), columns=BAND_NAMES)
        df["label"] = y[keep].astype("int16")
        df["conf"] = c[keep].astype("int8")
        df["scene"] = base.rsplit("_", 1)[0]
        df["split"] = split
        frames.append(df)
    missing = ids.keys() - matched
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} MARIDA class masks, including {sorted(missing)[:5]}."
        )
    if not frames:
        raise RuntimeError("No patches matched the split files. Check paths and the naming assumptions above.")
    out = pd.concat(frames, ignore_index=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path)
    return out

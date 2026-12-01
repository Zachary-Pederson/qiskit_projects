"""Feature construction for MARIDA Sentinel-2 pixels."""
import numpy as np

# Band order in the MARIDA Sentinel-2 patches.
BAND_NAMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
INDEX_NAMES = ["ndvi", "ndwi", "ndmi", "fdi"]


def compute_features(bands: np.ndarray, pool: list):
    """bands: (n, 11) array in BAND_NAMES order.
    pool: list drawn from ['bands', 'ndvi', 'ndwi', 'ndmi', 'fdi'].
    Returns (F, names)."""
    B = {n: bands[:, i] for i, n in enumerate(BAND_NAMES)}
    eps = 1e-9
    # Match the MARIDA random forest baseline's FDI implementation.
    fdi_base = B["B6"] + 10 * (B["B11"] - B["B6"]) * (833.0 - 740.0) / (1614.0 - 740.0)
    idx = {
        "ndvi": (B["B8"] - B["B4"]) / (B["B8"] + B["B4"] + eps),
        "ndwi": (B["B3"] - B["B8"]) / (B["B3"] + B["B8"] + eps),
        "ndmi": (B["B8"] - B["B11"]) / (B["B8"] + B["B11"] + eps),
        "fdi": B["B8"] - fdi_base,
    }
    cols, names = [], []
    for item in pool:
        if item == "bands":
            cols.append(bands)
            names += BAND_NAMES
        else:
            cols.append(idx[item][:, None])
            names.append(item)
    F = np.hstack(cols)
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0), names


def get_xy(df, pool):
    """From a pixel DataFrame return (F, names, labels, confidence)."""
    F, names = compute_features(df[BAND_NAMES].to_numpy(dtype="float64"), pool)
    return F, names, df["label"].to_numpy(), df["conf"].to_numpy()

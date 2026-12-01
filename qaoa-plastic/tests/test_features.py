import numpy as np

from qplastic.data.features import BAND_NAMES, compute_features


def test_shapes_and_names():
    X = np.random.default_rng(0).random((10, len(BAND_NAMES)))
    F, names = compute_features(X, ["bands", "ndvi", "fdi"])
    assert F.shape == (10, len(BAND_NAMES) + 2)
    assert names[-2:] == ["ndvi", "fdi"]
    assert np.isfinite(F).all()

    b6, b8, b11 = (X[:, BAND_NAMES.index(name)] for name in ("B6", "B8", "B11"))
    expected_fdi = b8 - (b6 + (b11 - b6) * (930 / 874))
    np.testing.assert_allclose(F[:, -1], expected_fdi)

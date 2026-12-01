import pandas as pd
import pytest

from qplastic.data.splits import check_scene_overlap


def test_overlap_strict_raises():
    frames = {"train": pd.DataFrame({"scene": ["a", "b"]}), "test": pd.DataFrame({"scene": ["b"]})}
    with pytest.raises(ValueError):
        check_scene_overlap(frames, strict=True)


def test_no_overlap_returns_empty():
    frames = {"train": pd.DataFrame({"scene": ["a"]}), "test": pd.DataFrame({"scene": ["b"]})}
    assert check_scene_overlap(frames) == []

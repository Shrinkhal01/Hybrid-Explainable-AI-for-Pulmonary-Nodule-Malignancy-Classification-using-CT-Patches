"""Phase 7 step A: the 'image' feature set must contain no radiologist rating.

    python -m pytest tests/test_feature_sets.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")  # pipelines.common imports torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.common import (FEATURE_COLS, FEATURE_SETS, IMAGE_FEATURE_COLS,  # noqa: E402
                              RATING_FEATURE_COLS, NoduleDataset, TabularScaler)


def test_image_set_has_no_ratings_and_keeps_order():
    assert len(IMAGE_FEATURE_COLS) == 12
    assert not set(IMAGE_FEATURE_COLS) & set(RATING_FEATURE_COLS)
    assert IMAGE_FEATURE_COLS == [c for c in FEATURE_COLS if c in IMAGE_FEATURE_COLS]
    assert FEATURE_SETS["all"] == FEATURE_COLS and len(FEATURE_COLS) == 15


def test_dataset_uses_only_the_chosen_columns(tmp_path):
    n = 4
    df = pd.DataFrame({c: np.arange(n, dtype=float) + i for i, c in enumerate(FEATURE_COLS)})
    df["diameter_mm"] = 999.0  # a rating: must NOT reach the model in the image set
    for i in range(n):
        np.save(tmp_path / f"p{i}.npy", np.zeros((32, 32, 32), np.float32))
    df["patch_path"] = [str(tmp_path / f"p{i}.npy") for i in range(n)]
    df["label"] = [0, 1, 0, 1]
    scaler = TabularScaler().fit(df[IMAGE_FEATURE_COLS].to_numpy())
    ds = NoduleDataset(df, scaler, feature_cols=IMAGE_FEATURE_COLS)
    assert ds[0]["tabular"].shape == (12,)
    np.testing.assert_allclose(ds.tabular.numpy(), scaler.transform(df[IMAGE_FEATURE_COLS].to_numpy()))


def test_shape_set_is_image_plus_measured_and_has_no_ratings():
    from models.shape_features import SHAPE_COLS
    assert FEATURE_SETS["shape"] == IMAGE_FEATURE_COLS + SHAPE_COLS and len(FEATURE_SETS["shape"]) == 24
    assert not set(FEATURE_SETS["shape"]) & set(RATING_FEATURE_COLS)


def test_load_split_merges_measured_features(tmp_path):
    """Phase 8: shape_features.csv is joined by nodule_id; without it 'shape' fails with a clear hint."""
    from models.shape_features import SHAPE_COLS
    from pipelines.common import load_split
    n = 4
    df = pd.DataFrame({c: np.arange(n, dtype=float) for c in FEATURE_COLS})
    df["nodule_id"] = [f"n{i}" for i in range(n)]
    df["patch_path"] = [str(tmp_path / f"p{i}.npy") for i in range(n)]
    df["label"] = [0, 1, 0, 1]
    for i in range(n):
        np.save(tmp_path / f"p{i}.npy", np.zeros((32, 32, 32), np.float32))
    df.to_csv(tmp_path / "val.csv", index=False)
    plain = load_split("val", tmp_path)
    with pytest.raises(KeyError, match="06_shape_features"):
        NoduleDataset(plain, TabularScaler().fit(np.zeros((2, 24))), feature_cols=FEATURE_SETS["shape"])
    shape = pd.DataFrame({c: np.arange(n, dtype=float) * 10 for c in SHAPE_COLS})
    shape.insert(0, "nodule_id", [f"n{i}" for i in (3, 2, 1, 0)])          # a different row order
    shape.to_csv(tmp_path / "shape_features.csv", index=False)
    merged = load_split("val", tmp_path)
    assert merged.loc[merged["nodule_id"] == "n3", "meas_diameter_mm"].item() == 0.0
    assert merged.loc[merged["nodule_id"] == "n0", "meas_diameter_mm"].item() == 30.0
    shape.iloc[:3].to_csv(tmp_path / "shape_features.csv", index=False)     # one nodule missing
    with pytest.raises(ValueError, match="rerun"):
        load_split("val", tmp_path)


def test_modality_dropout_blanks_whole_samples():
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("train02", Path(__file__).resolve().parents[1] / "pipelines" / "02_train.py")
    train02 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train02)
    vol = torch.ones(2000, 1, 4, 4, 4)
    out = train02.blank_volumes(vol, 0.3)
    per_sample = out.flatten(1).sum(1)
    assert set(per_sample.unique().tolist()) <= {0.0, 64.0}              # all-or-nothing per sample
    assert 0.25 < (per_sample == 0).float().mean().item() < 0.35
    assert train02.blank_volumes(vol, 0.0) is vol

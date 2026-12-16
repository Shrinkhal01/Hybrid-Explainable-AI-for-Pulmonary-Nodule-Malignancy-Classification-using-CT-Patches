#!/usr/bin/env python3
"""
pipelines/06_shape_features.py -- Phase 8 rung 1: measure every nodule from its own CT patch.

Writes data/processed/shape_features.csv (nodule_id + the 12 meas_* columns of models/shape_features.py).
numpy + pandas only, about 5-50 ms per patch, so it runs on a laptop.

The measurement has one setting (FILL_FRAC). It is chosen on the TRAIN split only, by how well the
measured diameter agrees with the radiologists' diameter. The radiologist diameter is used only to
check the ruler here; it is never an input of the measured features.

    python pipelines/06_shape_features.py                      # FILL_FRAC from models/shape_features.py
    python pipelines/06_shape_features.py --sweep 0.5 0.6 0.7  # report train agreement per setting, then exit
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.shape_features import FILL_FRAC, SHAPE_COLS, measure  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"


def load_all(processed: Path) -> pd.DataFrame:
    parts = []
    for name in ("train", "val", "test"):
        d = pd.read_csv(processed / f"{name}.csv")
        d["split"] = name
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def patch_of(p: str) -> np.ndarray:
    path = Path(p)
    return np.load(path if path.is_absolute() else PROJECT_ROOT / path)


def agreement(df: pd.DataFrame) -> str:
    """How well the measured diameter tracks the radiologists' diameter (train only)."""
    a, b = df["diameter_mm"].to_numpy(float), df["meas_diameter_mm"].to_numpy(float)
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return (f"pearson {np.corrcoef(a, b)[0, 1]:.3f} | spearman {np.corrcoef(ra, rb)[0, 1]:.3f} | "
            f"median |error| {np.median(np.abs(a - b)):.2f} mm | not found {int((df['meas_found'] == 0).sum())}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED)
    ap.add_argument("--fill-frac", type=float, default=FILL_FRAC)
    ap.add_argument("--sweep", type=float, nargs="+", help="FILL_FRAC values to compare on the train split")
    args = ap.parse_args()
    df = load_all(args.processed_dir)
    train = df[df["split"] == "train"].reset_index(drop=True)

    if args.sweep:
        patches = [patch_of(p) for p in train["patch_path"]]
        for f in args.sweep:
            m = pd.DataFrame([measure(p, f) for p in patches])
            print(f"FILL_FRAC {f:.2f}: TRAIN (n={len(train)}) " + agreement(pd.concat([train, m], axis=1)))
        return 0

    t0 = time.time()
    feats = pd.DataFrame([measure(patch_of(p), args.fill_frac) for p in df["patch_path"]])
    out = pd.concat([df[["nodule_id", "split"]], feats], axis=1)
    out.drop(columns="split").to_csv(args.processed_dir / "shape_features.csv", index=False)
    full = pd.concat([df, feats], axis=1)
    print(f"measured {len(df)} nodules in {time.time() - t0:.0f} s (FILL_FRAC {args.fill_frac})")
    print("TRAIN agreement with the radiologists' diameter: " + agreement(full[full["split"] == "train"]))
    print(f"saved {args.processed_dir / 'shape_features.csv'} with columns {SHAPE_COLS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

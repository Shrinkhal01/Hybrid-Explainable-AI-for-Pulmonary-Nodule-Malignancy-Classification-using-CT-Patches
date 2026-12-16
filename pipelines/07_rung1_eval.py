#!/usr/bin/env python3
"""
pipelines/07_rung1_eval.py -- Phase 8 rung 1: do the code-measured shape features help?

Classical models only (CPU, seconds). Every number here is on the VALIDATION split: the test split
is touched once, for the final model at the end of Phase 8 (pipelines/09_final.py), never for choices.

Feature sets compared (all fitted on train, scored on val):
  image        12 HU statistics of the patch (Phase 7 "image")
  shape        12 measured size/shape features (models/shape_features.py, needs shape_features.csv)
  image+shape  both (24)
  all          Phase 7 "all": image + the 3 radiologist ratings (reference ceiling, circular)
  diameter     the radiologists' diameter alone (reference)

    python pipelines/06_shape_features.py          # once, writes data/processed/shape_features.csv
    python pipelines/07_rung1_eval.py              # prints the table, writes results/phase8_rung1/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.baseline_rf import build_balanced_rf  # noqa: E402
from models.shape_features import SHAPE_COLS  # noqa: E402
from pipelines.common import FEATURE_COLS, IMAGE_FEATURE_COLS  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
N_BOOT = 2000


def load(processed: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    shape = pd.read_csv(processed / "shape_features.csv")
    out = []
    for name in ("train", "val"):
        d = pd.read_csv(processed / f"{name}.csv").merge(shape, on="nodule_id", how="left", validate="1:1")
        if d[SHAPE_COLS].isna().any().any():
            raise ValueError(f"{name}: nodules missing from shape_features.csv -- rerun 06_shape_features.py")
        out.append(d)
    return out[0], out[1]


def boot_ci(y: np.ndarray, p: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI of the AUC (resampling validation nodules)."""
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            aucs.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "phase8_rung1")
    args = ap.parse_args()
    train, val = load(args.processed_dir)
    ytr, yva = train["label"].to_numpy(int), val["label"].to_numpy(int)

    sets = {
        "image": IMAGE_FEATURE_COLS,
        "shape": SHAPE_COLS,
        "image+shape": IMAGE_FEATURE_COLS + SHAPE_COLS,
        "all (ratings, reference)": FEATURE_COLS,
        "diameter (rating, reference)": ["diameter_mm"],
    }
    rows, preds = [], {"nodule_id": val["nodule_id"], "label": yva}
    for name, cols in sets.items():
        Xtr, Xva = train[cols].to_numpy(float), val[cols].to_numpy(float)
        rf = [build_balanced_rf(s).fit(Xtr, ytr).predict_proba(Xva)[:, 1] for s in SEEDS]
        rf_auc = [roc_auc_score(yva, p) for p in rf]
        rf_mean = np.mean(rf, axis=0)
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
        lr_p = lr.fit(Xtr, ytr).predict_proba(Xva)[:, 1]
        lo, hi = boot_ci(yva, rf_mean)
        llo, lhi = boot_ci(yva, lr_p)
        rows.append({"features": name, "n_features": len(cols),
                     "rf_val_auc_mean": float(np.mean(rf_auc)), "rf_val_auc_sd": float(np.std(rf_auc)),
                     "rf_ensemble_val_auc": float(roc_auc_score(yva, rf_mean)), "rf_ci95": [lo, hi],
                     "lr_val_auc": float(roc_auc_score(yva, lr_p)), "lr_ci95": [llo, lhi]})
        preds[f"rf_{name.split()[0]}"] = rf_mean
        preds[f"lr_{name.split()[0]}"] = lr_p

    # which measured features carry the signal (RF importance on image+shape, seed 42)
    cols = IMAGE_FEATURE_COLS + SHAPE_COLS
    imp = build_balanced_rf(42).fit(train[cols].to_numpy(float), ytr).feature_importances_
    top = sorted(zip(cols, imp.round(3).tolist()), key=lambda t: -t[1])[:8]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "rung1_val.json").write_text(json.dumps({"split": "val", "n_val": int(len(val)),
                                                             "rows": rows, "rf_top_importance": top}, indent=2))
    pd.DataFrame(preds).to_csv(args.out_dir / "rung1_val_predictions.csv", index=False)
    print(f"VALIDATION (n={len(val)}, {int(yva.sum())} malignant) -- AUC, 95% bootstrap CI")
    print(f"{'features':30s} {'n':>3s}  {'RF 5 seeds':>14s}  {'RF ensemble [CI]':>24s}  {'LR [CI]':>24s}")
    for r in rows:
        print(f"{r['features']:30s} {r['n_features']:3d}  {r['rf_val_auc_mean']:.3f} ± {r['rf_val_auc_sd']:.3f}  "
              f"{r['rf_ensemble_val_auc']:.3f} [{r['rf_ci95'][0]:.3f}, {r['rf_ci95'][1]:.3f}]  "
              f"{r['lr_val_auc']:.3f} [{r['lr_ci95'][0]:.3f}, {r['lr_ci95'][1]:.3f}]")
    print("RF importance (image+shape):", ", ".join(f"{c} {v}" for c, v in top))
    return 0


if __name__ == "__main__":
    sys.exit(main())

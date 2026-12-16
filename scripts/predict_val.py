#!/usr/bin/env python3
"""
scripts/predict_val.py -- Phase 8: validation predictions for finished runs (GPU ~1 min per run).

For every seed folder under the given run folders (results/<run>/<feature set>/seed_<n>/) writes
val_predictions.csv with:
  prob_rf, prob_resnet, prob_hybrid        P(malignant) on the VALIDATION split (from the saved models)
  prob_hybrid_tab_shuffled                 Hybrid with the table rows shuffled between nodules (mean of 5)
  prob_hybrid_img_shuffled                 Hybrid with the CT patches shuffled between nodules (mean of 5)
The shuffled columns measure how much the Hybrid relies on each input (rung 2: modality dropout
should make it use the table). Phase 7 runs were trained before 02_train saved validation
predictions, so this rebuilds them from the checkpoints; for new runs it adds the shuffle columns.

    python scripts/predict_val.py results/phase7_R results/phase8_shape results/phase8_shape_md30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.hybrid_net import HybridNoduleNet, Pure3DResNet  # noqa: E402
from pipelines.common import (  # noqa: E402
    FEATURE_SETS, PROCESSED_DIR, NoduleDataset, TabularScaler, get_device, load_split,
)

REPEATS = 5


def load(cls, path: Path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cols = ckpt["feature_cols"]
    if cols not in FEATURE_SETS.values():
        raise ValueError(f"{path}: unknown feature set")
    model = cls(n_tabular=len(cols)) if cls is HybridNoduleNet else cls()
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cols, TabularScaler.from_dict(ckpt["scaler"])


@torch.no_grad()
def probs(model, vols, tabs, device, bs: int = 64) -> np.ndarray:
    out = [torch.sigmoid(model(vols[i:i + bs].to(device), tabs[i:i + bs].to(device)).float()).squeeze(1).cpu()
           for i in range(0, len(vols), bs)]
    return torch.cat(out).numpy().astype(np.float64)


def seed_dirs(run: Path) -> list[Path]:
    return sorted(p for p in run.glob("*/seed_*") if (p / "best_hybrid_net.pth").exists())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()
    device = get_device(require_cuda=not args.allow_cpu)
    val = load_split("val", args.processed_dir)
    y = val["label"].to_numpy(int)
    rng = np.random.default_rng(0)
    perms = [rng.permutation(len(val)) for _ in range(REPEATS)]

    for run in args.runs:
        dirs = seed_dirs(run)
        if not dirs:
            print(f"{run}: no seed folders with checkpoints -- skipped")
        for d in dirs:
            out = pd.DataFrame({"nodule_id": val["nodule_id"], "label": y})
            if (d / "baseline_rf.joblib").exists():
                blob = joblib.load(d / "baseline_rf.joblib")
                rf = blob["model"]
                p = rf.predict_proba(val[blob["feature_cols"]].to_numpy(np.float64))
                out["prob_rf"] = p[:, list(rf.classes_).index(1)]
            for key, cls, ck in (("resnet", Pure3DResNet, "best_pure_resnet.pth"),
                                 ("hybrid", HybridNoduleNet, "best_hybrid_net.pth")):
                if not (d / ck).exists():
                    continue
                model, cols, scaler = load(cls, d / ck, device)
                ds = NoduleDataset(val, scaler, feature_cols=cols)
                out[f"prob_{key}"] = probs(model, ds.volumes, ds.tabular, device)
                if key == "hybrid":
                    out["prob_hybrid_tab_shuffled"] = np.mean(
                        [probs(model, ds.volumes, ds.tabular[p], device) for p in perms], axis=0)
                    out["prob_hybrid_img_shuffled"] = np.mean(
                        [probs(model, ds.volumes[p], ds.tabular, device) for p in perms], axis=0)
            out.to_csv(d / "val_predictions.csv", index=False)
            print(f"{d}: wrote val_predictions.csv ({', '.join(c for c in out.columns if c.startswith('prob'))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

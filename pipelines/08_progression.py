#!/usr/bin/env python3
"""
pipelines/08_progression.py -- Phase 8: the "staircase" table, then ONE look at the test set.

Step 1 (any number of times): every rung scored on the VALIDATION split only.
    python pipelines/08_progression.py
  -> results/phase8/PROGRESSION.md, progression_val.csv, reliability_val.png

Step 2 (once, after choosing the final rung from step 1):
    python pipelines/08_progression.py --final R3
  -> results/phase8/FINAL.md (test metrics of the chosen model, compared with rung R0).
  Refuses to run twice (the test set is used once); --force overrides and is written into FINAL.md.

Rungs (folders from scripts/train_on_gpu.sh; validation predictions from 02_train / scripts/predict_val.py):
  R0  Phase 7 Hybrid, 12 HU statistics                     results/phase7_R/image        prob_hybrid
  R1  Random Forest + 12 measured size/shape features      results/phase8_shape/shape    prob_rf
  R2a Hybrid + measured shape                              results/phase8_shape/shape    prob_hybrid
  R2b Hybrid + measured shape + modality dropout 0.3       results/phase8_shape_md30/shape prob_hybrid
  R3  5-seed ensemble of the better R2 rung + calibration (Platt scaling fitted on validation)

Per rung: AUC per seed (mean ± SD), AUC of the 5-seed average [95% bootstrap CI], Brier score, ECE
(10 bins), and for the Hybrid the "table reliance" = AUC lost when the table rows are shuffled.
Calibration on validation is scored by 5-fold cross-fitting (fit on 4/5, score the left-out 1/5),
so the validation ECE of R3 is not graded on the same nodules it was fitted on.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
DOI = "https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX"
N_BOOT = 2000


@dataclass
class Rung:
    key: str
    title: str
    run: str            # results/<run>/<feature set>
    col: str            # prediction column


RUNGS = [
    Rung("R0", "Phase 7 Hybrid, 12 HU statistics", "phase7_R/image", "prob_hybrid"),
    Rung("R1", "Random Forest + 12 measured size/shape features", "phase8_shape/shape", "prob_rf"),
    Rung("R2a", "Hybrid + measured shape", "phase8_shape/shape", "prob_hybrid"),
    Rung("R2b", "Hybrid + measured shape + modality dropout 0.3", "phase8_shape_md30/shape", "prob_hybrid"),
]


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: |mean predicted - observed rate| per probability bin, weighted."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Platt:
    """p' = sigmoid(a * logit(p) + b), fitted by logistic regression (keeps the ranking, so the AUC)."""

    def fit(self, y: np.ndarray, p: np.ndarray) -> "Platt":
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
        return self

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(logit(p)[:, None])[:, 1]

    @property
    def params(self) -> tuple[float, float]:
        return float(self.lr.coef_[0, 0]), float(self.lr.intercept_[0])


def crossfit_calibrated(y: np.ndarray, p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Calibrated probabilities where each nodule's calibrator never saw that nodule."""
    out = np.zeros_like(p)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(p, y):
        out[te] = Platt().fit(y[tr], p[tr])(p[te])
    return out


def boot_ci(y: np.ndarray, p: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            aucs.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def paired_diff(y: np.ndarray, a: np.ndarray, b: np.ndarray, seed: int = 0) -> tuple[float, float, float, float]:
    """AUC(a) - AUC(b) on the same nodules: difference, 95% CI, two-sided bootstrap p."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(roc_auc_score(y, a) - roc_auc_score(y, b)), float(np.percentile(d, 2.5)), \
        float(np.percentile(d, 97.5)), float(min(p, 1.0))


def youden(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_preds(results: Path, rung: Rung, split: str) -> pd.DataFrame | None:
    """nodule_id x seed matrix of rung.col from <split>_predictions.csv (None if not trained yet)."""
    files = sorted((results / rung.run).glob(f"seed_*/{split}_predictions.csv"))
    frames = {}
    for f in files:
        d = pd.read_csv(f).set_index("nodule_id")
        if rung.col in d.columns:
            frames[f.parent.name] = d[rung.col]
            frames.setdefault("label", d["label"])
    if len(frames) < 2:
        return None
    return pd.DataFrame(frames)


def score(df: pd.DataFrame, extra: pd.DataFrame | None = None) -> dict:
    y = df["label"].to_numpy(int)
    seeds = [c for c in df.columns if c.startswith("seed_")]
    ens = df[seeds].mean(axis=1).to_numpy()
    per_seed = [roc_auc_score(y, df[s]) for s in seeds]
    lo, hi = boot_ci(y, ens)
    row = {"n_seeds": len(seeds), "auc_seed_mean": float(np.mean(per_seed)), "auc_seed_sd": float(np.std(per_seed)),
           "auc_ensemble": float(roc_auc_score(y, ens)), "auc_ci_low": lo, "auc_ci_high": hi,
           "brier": float(brier_score_loss(y, ens)), "ece": ece(y, ens)}
    if extra is not None:
        row["auc_table_shuffled"] = float(roc_auc_score(y, extra.mean(axis=1).to_numpy()))
        row["table_reliance"] = row["auc_ensemble"] - row["auc_table_shuffled"]
    return row


def shuffled(results: Path, rung: Rung) -> pd.DataFrame | None:
    if rung.col != "prob_hybrid":
        return None
    r = Rung(rung.key, rung.title, rung.run, "prob_hybrid_tab_shuffled")
    d = load_preds(results, r, "val")
    return None if d is None else d.drop(columns="label")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def best_r2(rows: list[dict]) -> str | None:
    cands = [r for r in rows if r["rung"] in ("R2a", "R2b")]
    return max(cands, key=lambda r: (r["auc_ensemble"], r["auc_seed_mean"]))["rung"] if cands else None


def reliability_plot(y, curves: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect")
    for name, p in curves.items():
        idx = np.minimum((p * 10).astype(int), 9)
        xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 3]
        ys = [y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 3]
        ax.plot(xs, ys, marker="o", lw=1.5, label=f"{name} (ECE {ece(y, p):.3f})")
    ax.set_xlabel("predicted P(malignant)")
    ax.set_ylabel("observed fraction malignant (radiologist label)")
    ax.set_title("Validation reliability")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "phase8")
    ap.add_argument("--final", choices=["R1", "R2a", "R2b", "R3"], help="score this rung on the TEST set (once)")
    ap.add_argument("--force", action="store_true", help="allow a second look at the test set (recorded)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- step 1: validation staircase -------------------------------------
    rows, ens_val = [], {}
    for rung in RUNGS:
        df = load_preds(args.results, rung, "val")
        if df is None:
            print(f"{rung.key}: no validation predictions in results/{rung.run} yet -- skipped")
            continue
        rows.append({"rung": rung.key, "title": rung.title, **score(df, shuffled(args.results, rung))})
        ens_val[rung.key] = df
    r2 = best_r2(rows)
    calib = None
    if r2:
        df = ens_val[r2]
        y = df["label"].to_numpy(int)
        ens = df[[c for c in df.columns if c.startswith("seed_")]].mean(axis=1).to_numpy()
        cal = crossfit_calibrated(y, ens)
        base = next(r for r in rows if r["rung"] == r2)
        rows.append({"rung": "R3", "title": f"{r2} 5-seed ensemble + Platt calibration", **{
            k: base[k] for k in ("n_seeds", "auc_seed_mean", "auc_seed_sd", "auc_table_shuffled", "table_reliance")
            if k in base},
            "auc_ensemble": float(roc_auc_score(y, cal)), "auc_ci_low": boot_ci(y, cal)[0],
            "auc_ci_high": boot_ci(y, cal)[1], "brier": float(brier_score_loss(y, cal)), "ece": ece(y, cal)})
        calib = Platt().fit(y, ens)
        reliability_plot(y, {f"{r2} ensemble": ens, "R3 calibrated (cross-fitted)": cal},
                         args.out_dir / "reliability_val.png")
    if not rows:
        print("nothing to score yet")
        return 1
    table = pd.DataFrame(rows)
    table.to_csv(args.out_dir / "progression_val.csv", index=False)

    def f(v, d=3):
        return "–" if pd.isna(v) else f"{v:.{d}f}"
    n_val = len(next(iter(ens_val.values())))
    md = ["# Phase 8 progression (VALIDATION split only)", "",
          f"n = {n_val} validation nodules from 82 patients. Labels are radiologist malignancy ratings "
          "(LIDC-IDRI, mean score; 3.0 excluded), not biopsy truth.", "",
          "| rung | what changed | AUC per seed (mean ± SD) | AUC 5-seed average [95% CI] | Brier ↓ | ECE ↓ | table reliance |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['rung']} | {r['title']} | {f(r['auc_seed_mean'])} ± {f(r['auc_seed_sd'])} | "
                  f"{f(r['auc_ensemble'])} [{f(r['auc_ci_low'])}, {f(r['auc_ci_high'])}] | {f(r['brier'])} | "
                  f"{f(r['ece'])} | {f(r.get('table_reliance', np.nan))} |")
    md += ["", "- **table reliance** = validation AUC lost when the Hybrid's table rows are shuffled between "
           "nodules (0 = the table is ignored).",
           "- **R3** = its R2 rung's 5-seed average passed through Platt scaling. Calibration fixes the "
           "probabilities, not the ranking; R3's validation numbers are cross-fitted (5 folds), so its AUC can "
           "move by a hair across fold boundaries.",
           f"- R3 is built on **{r2}**, the R2 rung with the higher validation AUC." if r2 else "",
           "", f"Data: LIDC-IDRI, The Cancer Imaging Archive, {DOI}"]
    (args.out_dir / "PROGRESSION.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # ---- step 2: the one look at the test set -----------------------------
    if not args.final:
        return 0
    final_md = args.out_dir / "FINAL.md"
    if final_md.exists() and not args.force:
        raise SystemExit(f"{final_md} exists: the test set was already used. Use --force only if you must "
                         "(it will be recorded).")
    key = r2 if args.final == "R3" else args.final
    if key not in ens_val:
        raise SystemExit(f"{args.final}: no validation predictions for {key} -- train it first")
    rung = next(r for r in RUNGS if r.key == key)
    val_df, test_df = ens_val[key], load_preds(args.results, rung, "test")
    r0 = load_preds(args.results, RUNGS[0], "test")
    seeds = [c for c in test_df.columns if c.startswith("seed_")]
    yt = test_df["label"].to_numpy(int)
    pt = test_df[seeds].mean(axis=1).to_numpy()
    yv = val_df["label"].to_numpy(int)
    pv = val_df[seeds].mean(axis=1).to_numpy()
    if args.final == "R3":
        pt, pv = calib(pt), calib(pv)
    thr = youden(yv, pv)
    pred = (pt >= thr).astype(int)
    tp, fn = int(((pred == 1) & (yt == 1)).sum()), int(((pred == 0) & (yt == 1)).sum())
    tn, fp = int(((pred == 0) & (yt == 0)).sum()), int(((pred == 1) & (yt == 0)).sum())
    lo, hi = boot_ci(yt, pt)
    res = {"final_rung": args.final, "built_on": key, "n_test": int(len(yt)), "auc": float(roc_auc_score(yt, pt)),
           "auc_ci95": [lo, hi], "brier": float(brier_score_loss(yt, pt)), "ece": ece(yt, pt),
           "threshold_from_val": thr, "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
           "tp": tp, "fn": fn, "tn": tn, "fp": fp, "forced_second_look": bool(final_md.exists())}
    if calib is not None and args.final == "R3":
        res["platt_a_b"] = calib.params
    lines = ["# Phase 8 final model -- TEST split (used once)", "",
             f"Final model: **{args.final}** ({'calibrated ' if args.final == 'R3' else ''}5-seed average of {key}: "
             f"{rung.title}). Chosen on validation only (PROGRESSION.md).", "",
             f"- n = {len(yt)} test nodules (82 patients, never used for any choice)",
             f"- **AUC {res['auc']:.3f} [95% CI {lo:.3f}, {hi:.3f}]**",
             f"- Brier {res['brier']:.3f}, ECE {res['ece']:.3f}",
             f"- threshold {thr:.3f} (Youden's J on validation): sensitivity {res['sensitivity']:.3f} "
             f"({tp}/{tp + fn}), specificity {res['specificity']:.3f} ({tn}/{tn + fp})"]
    if r0 is not None:
        p0 = r0[[c for c in r0.columns if c.startswith("seed_")]].reindex(test_df.index).mean(axis=1).to_numpy()
        d, dlo, dhi, p = paired_diff(yt, pt, p0)
        res["vs_R0"] = {"auc_R0": float(roc_auc_score(yt, p0)), "diff": d, "ci95": [dlo, dhi], "p": p}
        lines.append(f"- vs R0 (Phase 7 Hybrid, 12 HU statistics, 5-seed average): AUC {res['vs_R0']['auc_R0']:.3f}; "
                     f"difference {d:+.3f} [95% CI {dlo:+.3f}, {dhi:+.3f}], paired bootstrap p = {p:.3f}")
    if res["forced_second_look"]:
        lines.append("- ⚠ this is NOT the first look at the test set (--force)")
    lines += ["", "Labels are radiologist ratings, not biopsy truth; one dataset, no external validation.",
              "", f"Data: LIDC-IDRI, The Cancer Imaging Archive, {DOI}"]
    final_md.write_text("\n".join(lines) + "\n")
    (args.out_dir / "final_test.json").write_text(json.dumps(res, indent=2))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

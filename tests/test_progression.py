"""Phase 8 rung 3: calibration maths and the 'test once' guard of pipelines/08_progression.py.

    python -m pytest tests/test_progression.py -v      (sklearn + matplotlib, no torch)
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prog08", ROOT / "pipelines" / "08_progression.py")
prog = importlib.util.module_from_spec(spec)
sys.modules["prog08"] = prog          # @dataclass looks the module up while the file is executed
spec.loader.exec_module(prog)


def test_ece_is_zero_when_probabilities_match_rates_and_large_when_overconfident():
    y = np.array([0] * 8 + [1] * 2 + [0] * 2 + [1] * 8)
    p = np.array([0.2] * 10 + [0.8] * 10)                       # 20% / 80% observed -> calibrated
    assert prog.ece(y, p) == pytest.approx(0.0)
    assert prog.ece(y, np.where(p > 0.5, 0.99, 0.01)) == pytest.approx(0.19, abs=1e-9)


def test_platt_fixes_overconfidence_and_keeps_the_ranking():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.uniform(size=4000) < true_p).astype(int)
    over = 1 / (1 + np.exp(-3 * prog.logit(true_p)))           # same ranking, 3x too confident
    cal = prog.Platt().fit(y, over)(over)
    assert prog.ece(y, cal) < prog.ece(y, over) / 3
    assert np.array_equal(np.argsort(cal, kind="stable"), np.argsort(over, kind="stable"))
    assert prog.Platt().fit(y, over).params[0] == pytest.approx(1 / 3, abs=0.05)


def fake_run(results: Path, run: str, ids, y, cols: dict, rng):
    for s in (42, 43, 44):
        d = results / run / f"seed_{s}"
        d.mkdir(parents=True, exist_ok=True)
        for split in ("val", "test"):
            df = pd.DataFrame({"nodule_id": ids[split], "label": y[split]})
            for c, strength in cols.items():
                df[c] = 1 / (1 + np.exp(-(strength * (2 * y[split] - 1) + rng.normal(0, 1, len(y[split])))))
            df.to_csv(d / f"{split}_predictions.csv", index=False)


def test_staircase_then_test_only_once(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(1)
    ids = {s: [f"{s}{i}" for i in range(120)] for s in ("val", "test")}
    y = {s: rng.integers(0, 2, 120) for s in ("val", "test")}
    fake_run(tmp_path, "phase7_R/image", ids, y, {"prob_hybrid": 0.3, "prob_hybrid_tab_shuffled": 0.3}, rng)
    fake_run(tmp_path, "phase8_shape/shape", ids, y, {"prob_rf": 0.5, "prob_hybrid": 0.5,
                                                       "prob_hybrid_tab_shuffled": 0.3}, rng)
    fake_run(tmp_path, "phase8_shape_md30/shape", ids, y, {"prob_hybrid": 0.9, "prob_hybrid_tab_shuffled": 0.3}, rng)
    monkeypatch.setattr(prog, "N_BOOT", 200)                    # fast test; the real run uses 2000
    out = tmp_path / "phase8"
    argv = ["08", "--results", str(tmp_path), "--out-dir", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    assert prog.main() == 0
    table = pd.read_csv(out / "progression_val.csv").set_index("rung")
    assert list(table.index) == ["R0", "R1", "R2a", "R2b", "R3"]
    assert table.loc["R2b", "auc_ensemble"] > table.loc["R0", "auc_ensemble"]
    assert table.loc["R2b", "table_reliance"] > table.loc["R0", "table_reliance"]
    assert "R2b" in table.loc["R3", "title"]                    # R3 built on the better R2 rung
    assert (out / "reliability_val.png").exists() and not (out / "FINAL.md").exists()

    monkeypatch.setattr(sys, "argv", argv + ["--final", "R3"])
    assert prog.main() == 0
    assert "TEST split (used once)" in (out / "FINAL.md").read_text()
    with pytest.raises(SystemExit, match="already used"):
        prog.main()

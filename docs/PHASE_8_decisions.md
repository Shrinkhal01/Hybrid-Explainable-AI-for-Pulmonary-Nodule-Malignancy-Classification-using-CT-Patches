# Phase 8 decisions log: the "staircase" (Claude's working log; your own notes go in PHASE_8.md)

**Goal:** show a real progression, one step at a time, where every step is **judged on validation** and the
**test set is opened once**, for the final model only.
**Mental image:** a staircase. Each rung must be higher than the one below it **on the validation floor**;
the test set is the roof you look at once, at the end.

**Rungs (acronym BRIC):**
- **B**aseline: **R0** = Phase 7 Hybrid with the 12 HU statistics (no radiologist input).
- **R**uler: **R1** = the code measures the nodule's size and shape itself.
- **I**nputs balanced: **R2** = Hybrid + measured shape, then + modality dropout.
- **C**alibrated: **R3** = 5-seed average + Platt calibration.

## Rung 1: measuring size and shape from the patch (`models/shape_features.py`)

Numbers from `python pipelines/06_shape_features.py --sweep ...` (train split only) and
`python pipelines/07_rung1_eval.py` (validation only). Tests: `python -m pytest tests/test_shape_features.py`.

| Used | Why | Rejected alternative | Number that justified it |
|---|---|---|---|
| **Flood fill from the patch centre** at HU > −500 | the nodule is at the centre of every patch (LUNA22 coordinates) → no detector needed | threshold the whole cube (picks up vessels and the chest wall) | 10 mm test ball → 10 mm (`test_ball_of_10mm...`) |
| **Opening** (erode + dilate, 1 voxel) | cuts 1–2 mm vessels and pleura bridges | no opening | 2 mm vessel through an 8 mm ball → 8 mm, not the whole vessel (`test_thin_vessel...`) |
| **"Stop when the cup is full"**: plateau rule, else largest ball still ≥ 60% filled | a wall-attached nodule otherwise leaks into the wall | slowest-growth radius | wall-attached 6.7 mm nodule measured **22.7 mm** before; slowest-growth gave pearson **0.54** |
| **FILL_FRAC = 0.6** | best agreement band on TRAIN, middle value kept (differences are tiny) | 0.5 / 0.7 | train pearson **0.651 / 0.677 / 0.683**, spearman **0.709 / 0.729 / 0.736** |
| **Retry ladder**: opened −500 → raw −500 → opened −700 → raw −700 | ground-glass (−750 to −450 HU) and tiny nodules were invisible | one threshold | train nodules not found: **49 → 10** |
| **First ball ≥ distance of the seed** (`r0`) | an off-centre seed (3–6 mm) sat outside the 3 mm ball → empty region | start at 3 mm always | not found: **10 → 0** |
| **`contact_pct` uses the level that found the nodule** | a ground-glass nodule found at −700 must measure contact at −700 | always −500 | design choice; NOT MEASURED separately |

**Agreement of the code's ruler with the radiologists' diameter (TRAIN, n = 703):** pearson **0.677**,
spearman **0.729**, median |error| **2.62 mm**, not found **0**. The code reads **smaller** (median signed
error **+2.48 mm**) **because** it reports the diameter of the equal-volume sphere, while the
radiologists' diameter is closer to the longest axis.

### Rung 1 result (VALIDATION, n = 146, 64 malignant; 95% bootstrap CI)

| Features (all measured by code unless marked) | n | RF 5 seeds | RF 5-seed average [CI] | Logistic regression [CI] |
|---|---|---|---|---|
| image (12 HU statistics, Phase 7) | 12 | 0.647 ± 0.006 | 0.651 [0.554, 0.738] | 0.694 [0.606, 0.778] |
| **shape (12 measured size/shape)** | 12 | **0.881 ± 0.003** | **0.882 [0.819, 0.933]** | 0.842 [0.771, 0.905] |
| image + shape | 24 | 0.873 ± 0.003 | 0.875 [0.812, 0.928] | 0.860 [0.793, 0.918] |
| all 15 (incl. 3 radiologist ratings, reference) | 15 | 0.914 ± 0.001 | 0.915 [0.867, 0.956] | 0.942 [0.903, 0.974] |
| radiologist diameter alone (reference) | 1 | 0.856 ± 0.003 | 0.856 [0.789, 0.915] | 0.868 [0.801, 0.923] |

- **Worked example:** the RF on 12 HU statistics ranks a random malignant nodule above a random benign one
  **65%** of the time; with the code's own ruler **88%**: **+0.23 AUC**, CIs do not overlap.
- For scale: the Phase 7 3D CNNs reached a best validation AUC of about **0.87–0.92** (epoch picked on
  validation, so slightly optimistic: 0.870–0.919 over 20 runs). A 12-feature forest you can read now sits in the same band.
- Top RF features (image + shape): `meas_log_volume` 0.155, `meas_diameter_mm` 0.149,
  `meas_major_axis_mm` 0.108, `meas_std_hu` 0.096, `meas_sphericity` 0.065 → **size first, then texture
  and roundness**, the same order radiologists use (Lung-RADS is size-driven).
- **Honesty:** size is also what the radiologists looked at when they gave the malignancy rating, so a
  measured size still partly shares their reasoning. It is no longer **their number**, though: the code
  measures it from the pixels.

## Rungs 2 and 3: code ready, waiting for one GPU session

| Used | Why | Rejected alternative |
|---|---|---|
| **Feature set `shape`** = 12 HU stats + 12 measured (24) | everything the code measures, still zero radiologist input | shape only (12): equal on RF validation (0.882 vs 0.875, inside noise) → keep the richer table for the Hybrid |
| **Modality dropout 0.3** (Hybrid only, `--modality-dropout`) | Phase 7: shuffling the table cost only **0.001** AUC → the Hybrid ignored it; blanking the CT for 30% of training samples forces the table branch to learn | loss re-weighting; dropping the table instead (wrong direction) |
| **R2a and R2b as separate runs** | the staircase must show which change helped | one run with both changes |
| **Validation predictions saved** (`val_predictions.csv`; `scripts/predict_val.py` rebuilds them for Phase 7 runs) | calibration and rung choices need validation probabilities, not test | choose on test (leakage into the final number) |
| **Platt scaling** fitted on validation, scored by **5-fold cross-fitting** | 2 parameters → safe on 146 nodules; cross-fitting avoids grading the calibrator on its own training nodules | isotonic regression (overfits at n = 146) |
| **Test once** (`08_progression.py --final`, refuses a second run) | a number you looked at many times is not a test number | report every rung on test |

### Commands (GPU server)
```bash
GPU=1 FEATURES="shape" bash scripts/train_on_gpu.sh phase8_shape                                  # R1 + R2a
GPU=2 FEATURES="shape" EXTRA_ARGS="--modality-dropout 0.3" bash scripts/train_on_gpu.sh phase8_shape_md30  # R2b
python scripts/predict_val.py results/phase7_R results/phase8_shape results/phase8_shape_md30
python pipelines/08_progression.py             # validation staircase -> results/phase8/PROGRESSION.md
python pipelines/08_progression.py --final R3  # ONCE -> results/phase8/FINAL.md
```

### Limits still open after rung 1
- The measured region is a **threshold flood fill**, not a segmentation model: part-solid nodules may be
  measured by their solid core only. Median |error| on TRAIN: solid (texture ≥ 4, n = 609) **2.39 mm**,
  part-solid (2–4, n = 50) **4.28 mm**, ground-glass (≤ 2, n = 44) **6.60 mm**; only **8** nodules needed
  the −700 HU level.
- Equal-volume diameter ≠ longest-axis diameter → the code's numbers are **consistently smaller**.
- Labels are **radiologist ratings**, not biopsy; one dataset, no external validation.

Data: LIDC-IDRI, The Cancer Imaging Archive, https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX

# AZO λmax predictor — Streamlit app bundle

A self-contained folder for serving the pre-trained AZO-dye **λmax** (π→π*
absorption maximum, nm) SVR model as a Streamlit web app. Drop in a SMILES
string (one or many) and get a predicted λmax per molecule, a batch image of
all the molecule structures, and — per molecule — a **training-space
similarity** score with an explicit **out-of-distribution (OOD) flag** when a
prediction falls outside the training dye space.

## What ships here (2026-12-12)

This bundle carries the **shipped fold-3 SVR** from the parent repo's
leave-one-carbamate-scaffold-out study (`shipped_fold_model_svr.pkl`) — a
fitted sklearn `Pipeline` over the merged 646-molecule training pool.

> ⚠️ **Model swap (SVR, not MLP).** The previous bundle shipped the fold-4
> MLP. Both models were chosen by the same *validation-MAE* arbiter, but on the
> single honest test dye of the fold-3 deployment (`NO2-NO2Ph`, 407 nm) the
> MLP misses by **70.5 nm** while this SVR lands at **0.08 nm**. Per decision
> of the model owner, this bundle therefore ships the SVR. The fold-3 MLP
> artifacts remain in the parent repo's `streamlit_app/` for reference; the
> old fold-4 MLP files are backed up in `_old_fold4_mlp/`.

## Files in this folder

| File | What it is |
|---|---|
| `shipped_fold_model_svr.pkl` | Fitted sklearn `Pipeline`: `DescriptorCleaner(corr=1.0, var=-1.0)` → `StandardScaler` → `PCA(95% var, random_state=132)` → `SVR(C=150, degree=2, epsilon=0.5, coef0=7, kernel='poly')`. |
| `descriptor_cleaning.py` | The `DescriptorCleaner` class the pickle needs importable at load time (must sit next to the app). |
| `train_ood_reference.npz` | OOD reference: the 646 pool molecules' post-PCA vectors (`reference_vecs`, 646×95), their SMILES (`smiles`), the flag threshold (`ood_threshold` = 0.706), and build metadata. Optional — without it, OOD scoring is skipped. |
| `azo_predictor.py` | Self-contained inference module: Mordred featurizer, OOD reference scorer, and the `AZOPredictor` (SVR pipeline + OOD). Also runnable as a CLI. |
| `azo_worker.py` | Persistent worker subprocess (prediction + molecule-grid rendering over newline-JSON). |
| `app.py` | The Streamlit UI. |
| `test_serve_svr.py` | One-shot verification: serving path must reproduce the shipped model's 25 holdout predictions to <1e-3 nm, the honest dye to <1 nm, and render a batch PNG. |
| `requirements.txt` | Minimal runtime deps (torch is **not** needed for the SVR path). |
| `_old_fold4_mlp/` | Backed-up artifacts of the superseded fold-4 MLP bundle. |

The app does **not** depend on the parent repo's training code, the
`pooled_Mordred.pkl` descriptor cache, or any CSV.

## Prediction pipeline

1. **Featurize**: SMILES → ion-clean → RDKit mol → 2D Mordred descriptors
   (`skfp.MordredFingerprint(use_3D=False)`), a fixed 1613-column matrix in a
   fixed order — the same columns/order the model was trained on. (Verified at
   build time: a fresh featurization reproduces the training cache **exactly**
   — max difference 0.000.)
2. **The pickled Pipeline** does the rest: inf → nan, median-impute (no column
   drops at these thresholds), standardize, PCA → 95 components, poly-kernel
   SVR → λmax in **nm** (raw targets, no inverse).
3. **OOD score** per valid molecule: its post-PCA vector is compared by
   **cosine similarity** to the 646 reference vectors; the score is the
   **maximum** (its nearest training molecule). ~1.0 → inside the training
   dye space; below the **0.706 threshold** (5th percentile of the within-pool
   nearest-neighbour cosine distribution) → flagged **OOD**. Score + nearest
   training SMILES are returned with every prediction; the UI shows the score
   in the result table and tags the molecule image legend (`… nm · OOD (43%)`).

Invalid SMILES are caught at parse time: skipped (not fed to the model),
reported in the UI, and given a NaN prediction rather than crashing the batch.
Batch mode renders **all** valid molecules in one grid image (the worker lays
them out four per row; OOD-flagged molecules carry the tag in the legend).

## Quickstart

```bash
# this repo's own env (sl-env), or any venv with requirements.txt installed
./sl-env/bin/streamlit run app.py
```

Open the printed `http://localhost:8501` URL. Paste SMILES (one per line),
click **Predict**.

> macOS note: the predictor pins `OMP_NUM_THREADS=1` internally because
> Mordred's OpenMP backend can segfault with unconstrained threads on macOS.

## Using the predictor without Streamlit

```python
from azo_predictor import AZOPredictor
p = AZOPredictor()
preds, invalid, ood = p.predict(["N=Nc1ccccc1", "bad_smiles"])
# ood is aligned with the VALID rows (index 0 -> first valid row):
# [{"cos": 0.99, "nn_smiles": "...", "ood": False}, ...]
```

```bash
OMP_NUM_THREADS=1 ./sl-env/bin/python azo_predictor.py "N=Nc1ccccc1" "CNC1=CC=C(/N=N/C2=NC=C([N+]([O-])=O)S2)C3=CC=CC=C31"
```

## Verification

`test_serve_svr.py` (run in `sl-env`) must print `ALL CHECKS PASSED`:

1. Serving-path predictions on the 25 merged-holdout dyes reproduce the
   shipped model's own record (`runs/shipped_fold_model_26preds.csv` in the
   parent repo) to < 1e-3 nm — this proves the fresh featurizer is
   column-aligned with the training cache.
2. The honest holdout dye `NO2-NO2Ph` (407 nm reference) lands within 1 nm.
3. OOD scores are finite, in [0, 1], and in-training dyes are not flagged.
4. The structured-grid renderer returns a PNG for a mixed batch.

Sanity behaviour of the OOD score (build-time report): in-pool azo dyes score
cos ≈ 1.000; non-azo controls score well below the threshold (aspirin 0.625,
caffeine 0.653 → **OOD**). The flag is a heuristic reference line — molecules
just above 0.706 can still be genuinely unusual; just above the threshold the
number itself (not the yes/no) is what to look at.

## Provenance / caveats

- **Training set**: the 646-molecule pool = 621 curated azo dyes + 17 new-azo
  + 8 gen2 iBu-carbamate dyes (the 2026-08-20 holdout revision: two
  data-quality casualties removed, `NO2-NO2Ph` added; parent
  `config.py` `pooled`; featurizer cached as `pooled_Mordred.pkl`). Targets
  are raw λmax (nm), no transform. The shipped fold-3 split is
  **train 582 / val 63 / test 1**: 12 of 13 carbamates in training, the single
  honest carbamate holdout dye is `NO2-NO2Ph`.
- **Model selection (the arbiter)**: validation MAE, *not* holdout MAE. The
  63-molecule validation set is a fixed scaffold carve from the 621
  non-carbamate dyes (seed 132), disjoint from every carbamate test scaffold.
- **Generalization evidence**: the leave-one-carbamate-scaffold-out scheme —
  matched-11 honest holdout carbamates SVR 18.4 nm / MLP 22.6 nm across folds
  (overall n=13: SVR 28.4). For this shipped fold specifically, the only
  honest number on the deployed model is the single-dye test: **0.08 nm**
  (`NO2-NO2Ph`). `NO2-NO2Ph` and 24 of the 25 holdout dyes are IN TRAINING —
  predictions on them are in-sample, not a holdout.
- **Applicability domain**: azo dyes, including the carbamate chemistry the
  original 621 lacked. Predictions are **not** reliable for non-azo scaffolds
  or substituent patterns far from the pool — that is exactly what the
  similarity score / OOD flag is for. Treat outputs as estimates.

## Regenerating the artifacts

Re-running the parent repo's `leave_carbamate_scaffold_out.py` refreshes
`shipped_fold_model_svr.pkl` (plus the MLP artifacts). Re-running
`make_ood_reference.py` (parent repo) rebuilds `train_ood_reference.npz`
against whatever pipeline is in the parent repo root. If a **new pipeline** is
shipped, copy it here **together with** a freshly built
`train_ood_reference.npz` — the OOD reference must live in the shipped
pipeline's own post-PCA space, so a mismatched pair silently mis-scores OOD.

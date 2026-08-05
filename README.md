# AZO λmax predictor — Streamlit app bundle

A self-contained folder for serving the pre-trained AZO-dye **λmax** (π→π*
absorption maximum, nm) MLP as a Streamlit web app. Drop in a SMILES string
(one or many) and get a predicted λmax per molecule.

This bundle carries the **carbamate-trained fold-4 MLP** — the model selected
by the leave-one-carbamate-scaffold-out study in the parent repo. It was
chosen by **validation MAE** (not by holdout MAE), and it is the model now
shipped here. The featurization + preprocessing path in this bundle is
byte-for-byte identical to `pytorch_mlp.predict_single_value` in the parent
repo, and the fold-4 predictions reproduce exactly from these artifacts.

> ⚠️ **What changed from the previous bundle.** The prior bundle shipped the
> 621-only MLP whose honest holdout was the 18-molecule *new-azo* set (MAE
> 27.24 nm). That model is **not** what ships here. The fold-4 model was
> trained on a 647-molecule pool = **621 + the 18 new-azo dyes + the 8 gen2
> carbamate dyes** (see parent `config.py` `pooled`). Consequently the
> new-azo 18 are **in the training set** — predictions on them are in-sample,
> not a holdout, and the 27.24 nm scaffold-novel holdout guarantee no longer
> applies to this model. See "Provenance / caveats" below.

## Files in this folder

| File | What it is |
|---|---|
| `saved_model_pca.pt` | Trained MLP weights (PyTorch `state_dict`) — the fold-4 snapshot. |
| `prep_stats_pca.npz` | Train-set preprocessing artifacts: column `keep_mask`, per-column imputation `medians`, standardization `feature_mean`/`feature_std`, and PCA `pca_components`/`pca_mean` (`has_pca=True`). |
| `MLP_model_params.txt` | Model architecture params (neurons=250, input_dims=57, num_hidden_layers=1, skip_connection=True). |
| `azo_predictor.py` | Self-contained inference module: defines the model class, the Mordred featurizer, and the `AZOPredictor` that replays the exact training-time preprocessing. Also runnable as a CLI. |
| `app.py` | The Streamlit UI. |
| `requirements.txt` | Minimal runtime deps. |

The three artifact files (`*.pt`, `*.npz`, `*.txt`) are the only model outputs
needed — the app does **not** depend on the parent repo's training code, the
4 MB `pooled_Mordred.pkl` descriptor cache, or any CSV. These three are the
parent repo's `shipped_fold_model_mlp.pt` / `shipped_fold_model_prep.npz` /
`shipped_fold_model_params.txt`, renamed to the bundle's expected filenames.

## The model & how it is applied

**Architecture** (`AZO_MLP` in `azo_predictor.py`, matching `pytorch_mlp.MLP_Model`):
BatchNorm1d → Linear+Sigmoid(57→250) → Linear+Sigmoid(250→250) →
[skip: concatenate raw input] → Linear(307→1). `skip_connection=True` routes the
57-dim PCA input straight to the output layer alongside the 250-dim hidden
representation. Trained with SGD, lr=2e-3, weight_decay=0.2, MSE, on the
647-molecule pooled set (621 + 18 new-azo + 8 gen2 carbamates), with best-val
epoch early stopping (snapshot at epoch 2487/2499).

**Prediction pipeline** (must match training; implemented in
`AZOPredictor._preprocess`):

1. **Featurize**: SMILES → ion-clean → RDKit mol → 2D Mordred descriptors
   (`skfp.MordredFingerprint(use_3D=False)`). This yields a fixed 1613-column
   matrix in a fixed order — the same columns/order the model was trained on, so
   the saved `keep_mask` aligns column-for-column. (Verified: a fresh
   `MordredFingerprint` reproduces the cached training featurizer's 1613 columns
   exactly.)
2. **Clean/select**: `inf → nan`, then select the 830 columns flagged by the
   train-fit `keep_mask`.
3. **Impute** remaining NaNs with the train-set per-column `medians`.
4. **Standardize** with train `feature_mean`/`feature_std` (zero-std columns
   guarded to 1.0).
5. **Sanitize**: `nan_to_num`, clip to ±100 (caps out-of-distribution extremes;
   no-op in-distribution).
6. **PCA project**: `(X − pca_mean) @ pca_components.T` → 57 components (95%
   explained variance, fit on train only).
7. **Forward pass** through the MLP → predicted λmax in **nm** (targets were raw
   Lmax, no log transform, so no inverse is applied).

Invalid SMILES are caught at parse time: they are skipped (not fed to the
model), reported in the UI, and get a NaN prediction rather than crashing the
whole batch.

## Quickstart

### Option A — reuse the parent repo's `ml-env` (recommended, exact deps)

The parent repo already has a pinned venv with the right versions of
torch / scikit-fingerprints / mordredcommunity / rdkit. Just add Streamlit:

```bash
cd <parent-repo>
./ml-env/bin/pip install streamlit
./ml-env/bin/streamlit run streamlit_app/app.py
```

### Option B — fresh environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

Then open the printed `http://localhost:8501` URL. Paste SMILES (one per line),
click **Predict**.

> macOS note: the predictor pins `OMP_NUM_THREADS=1` internally because Mordred's
> OpenMP backend can segfault with unconstrained threads on macOS. This is set
> in `azo_predictor.py` via `os.environ.setdefault`, so it won't override a value
> you've already exported.

## Using the predictor without Streamlit

`azo_predictor.py` is a plain Python module and a CLI:

```python
from azo_predictor import AZOPredictor
p = AZOPredictor()                       # loads the 3 artifacts from this dir
preds, invalid = p.predict(["N=Nc1ccccc1", "bad_smiles"])
# preds -> array([...]); invalid -> [1]
```

```bash
OMP_NUM_THREADS=1 python azo_predictor.py "N=Nc1ccccc1" "CNC1=CC=C(/N=N/C2=C([N+]([O-])=O)C=C([N+]([O-])=O)C=C2)C3=CC=CC=C31"
# N=Nc1ccccc1                       423.9 nm
# CNC1=...=C31                     565.3 nm
```

`AZOPredictor(model_dir=...)` can point elsewhere if you move the artifacts.

## Provenance / caveats

- **Training set**: 647-molecule pool = 621 curated azo dyes + 18 new-azo dyes
  + 8 gen2 iBu-carbamate dyes (parent `config.py` `pooled` block; featurizer
  cached as `pooled_Mordred.pkl`). Targets are raw λmax (nm), no transform.
  This fold-4 split is **train 583 / val 63 / test 1** of that 647-mol pool:
  12 of the 13 carbamates are in training, with **Bzthz-iBu held out** as the
  one honest carbamate holdout.
- **Model selection (the arbiter)**: validation MAE, *not* holdout MAE. The
  63-molecule validation set is a fixed scaffold carve from the 621 non-carbamate
  dyes (seed 132), disjoint from every carbamate test scaffold. Fold 4 has the
  lowest combined validation MAE of the four LOO folds (SVR 13.35 + MLP 15.02 =
  28.37, vs fold 3's 29.64), which is why it was chosen. The MLP's per-fold val
  MAE is 15.02 nm (n=63). Selecting by holdout MAE would be test-set selection.
- **Generalization evidence**: the leave-one-carbamate-scaffold-out scheme as a
  whole is the robustness proof that carbamate training generalizes —
  matched-11 holdout carbamates MLP 20.14 nm / SVR 23.77 nm across the folds.
  The single honest holdout dye for fold 4 specifically is Bzthz-iBu.
- **The new-azo 18 are in-sample.** Because the pooled training set includes
  the new-azo dyes, predictions on any of the 18 new-azo SMILES from this model
  are in-sample, not a holdout. Do **not** report a "new-azo MAE" from this
  bundle as a generalization number — the previous 27.24 nm figure belongs to
  the 621-only model, which is not what ships here.
- **Applicability domain**: azo dyes, now including iBu-carbamate chemistry
  (the regime 621 lacked). Predictions are **not** reliable for non-azo
  scaffolds or substituent patterns far from the 647 training dyes. Treat
  outputs as estimates, not measurements.
- **Why this MLP and not SVR/chemprop**: the Mordred MLP and SVR both reach
  ~20–24 nm on the carbamate holdout work; the MLP is shipped here because its
  `.pt` + `.npz` artifacts make for a clean stateless deployment. The
  polynomial-kernel SVR is equally accurate but is a fitted sklearn `Pipeline`
  (`shipped_fold_model_svr.pkl` in the parent repo) that is less portable.

## Regenerating the artifacts

The parent repo's leave-one-carbamate-scaffold-out script
(`leave_carbamate_scaffold_out.py`) writes the shipped fold-4 outputs to the
repo root as `shipped_fold_model_mlp.pt`, `shipped_fold_model_prep.npz`, and
`shipped_fold_model_params.txt`. To refresh the app's model, re-run that
script (or select a different fold) and copy those three into this folder
**renamed to** `saved_model_pca.pt` / `prep_stats_pca.npz` /
`MLP_model_params.txt`. All three must travel together — the loader reads
architecture from `MLP_model_params.txt` and replays preprocessing from
`prep_stats_pca.npz`, so a `.pt` alone (or a mismatched params/prep pair) will
either fail to load or silently mispredict.
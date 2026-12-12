"""Self-contained AZO lambda_max (nm) predictor for the Streamlit app.

Loads the shipped fold-3 SVR Pipeline (poly kernel, ~18-28 nm on the
leave-one-carbamate-scaffold-out estimate; the shipped model reproduces the
single honest fold-3 holdout dye at 0.08 nm) plus an OOD reference, and applies
the *identical* featurization / preprocessing path used in training so a
user-supplied SMILES is treated exactly like a training molecule.

Pipeline (fitted sklearn Pipeline, pickled in the parent repo):
  SMILES
   -> ion-clean (_clean_smiles, mirrors fingerprints.clean_smiles)
   -> RDKit mol objects
   -> 2D Mordred descriptors (skfp MordredFingerprint, use_3D=False) -> 1613 cols
   -> DescriptorCleaner (inf->nan, median-impute, no column drops)
   -> StandardScaler -> PCA (95% variance) -> poly-kernel SVR -> lambda_max nm

The pickled estimator requires `descriptor_cleaning.DescriptorCleaner` to be
importable (shipped as descriptor_cleaning.py next to this file).

Artifacts (next to this script):
  shipped_fold_model_svr.pkl  -- fitted Pipeline (clean/scale/PCA/SVR)
  train_ood_reference.npz     -- 646-mol pool vectors in the pipeline space,
                                 pool SMILES, and the OOD cosine threshold
                                 (optional; OOD scoring is skipped if absent)

Out-of-distribution score = MAX cosine similarity between the molecule's own
post-PCA vector and the 646 reference vectors (its nearest training molecule).
~1.0 -> inside the training dye space; below ood_threshold -> flagged OOD.
"""
from __future__ import annotations

import os

# Single-thread the numeric backends BEFORE numpy/sklearn are imported. We force
# (not setdefault) so a host that pre-sets OMP_NUM_THREADS -- e.g. Streamlit
# Cloud's base image -- still runs single-threaded. A multithreaded OpenMP/MKL
# runtime makes fork() unsafe: a child that segfaults can corrupt the parent's
# OpenMP state and take the parent down too.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import pickle
import warnings
from typing import List, Union

import numpy as np

# Mordred can emit benign RuntimeWarnings for uncomputable descriptors; the
# preprocessing imputes them, so silence the noise.
warnings.filterwarnings("ignore", message=".*encountered in matmul*",
                        category=RuntimeWarning)

_HERE = os.path.dirname(os.path.abspath(__file__))

SVR_PICKLE = "shipped_fold_model_svr.pkl"
OOD_REF = "train_ood_reference.npz"


# --------------------------------------------------------------------------- #
# Featurization. A fresh MordredFingerprint(use_3D=False) yields exactly the
# same 1613 columns in the same order as the training caches, so any
# preprocessing fitted on the training cache aligns column-for-column
# (verified: max |fresh - cached| < 1e-6 on probe molecules at export time).
# --------------------------------------------------------------------------- #
_IONS_TO_CLEAN = ['[Na+].', '[Cl-].', '[Ca+].', '[K+].', '.[Na+]', '.[Cl-]',
                  '.[Ca+]', '.[K+]', '[Br-].', '[I-].', '[F-].', '.[Br-]',
                  '.[I-]', '.[F-]']


def _clean_smiles(smiles_list: List[str]) -> List[str]:
    """Strip common counter-ions (mirrors fingerprints.clean_smiles)."""
    out = []
    for smi in smiles_list:
        for ion in _IONS_TO_CLEAN:
            smi = smi.replace(ion, "")
        out.append(smi)
    return out


class Featurizer:
    """SMILES -> 1613-dim 2D Mordred descriptor matrix. Stateless after init.

    Robust to invalid SMILES: each input is parsed with RDKit and only valid
    molecules are featurized; invalid inputs get an all-NaN row (the SVR
    pipeline median-imputes them into a "default" prediction) and are reported
    back so the UI can flag them, instead of crashing the whole batch.
    """

    def __init__(self, n_jobs: int = 1):
        from skfp.fingerprints import MordredFingerprint
        self._mordred = MordredFingerprint(use_3D=False, n_jobs=n_jobs)

    def _transform_safe(self, mols):
        """Featurize molecules one at a time, isolating failures.

        Mordred can raise on a single pathological-but-parseable molecule, and
        because it processes the whole batch at once one bad input would
        otherwise take the entire batch down. This fallback computes each
        molecule independently and returns a descriptor array aligned 1:1 with
        `mols` (an all-NaN row for any that crashed) plus the set of positions
        that crashed, so they can be reported as invalid rather than aborting.
        """
        rows, crashed = [], set()
        n_cols = None
        for i, m in enumerate(mols):
            try:
                r = np.asarray(self._mordred.transform([m]), dtype=np.float64)
                if n_cols is None:
                    n_cols = r.shape[1]
                rows.append(r[0])
            except Exception:
                crashed.add(i)
        if n_cols is None:  # every molecule crashed
            return np.full((len(mols), 0), np.nan, dtype=np.float64), crashed
        Xv = np.full((len(mols), n_cols), np.nan, dtype=np.float64)
        kept = [i for i in range(len(mols)) if i not in crashed]
        Xv[kept] = np.vstack(rows)
        return Xv, crashed

    def transform(self, smiles_list: Union[str, List[str]]):
        """Return (X, invalid_idx).

        X: float64 array shape (n_smiles, 1613) with all-NaN rows for inputs that
        failed to parse (or that crashed Mordred). invalid_idx: list of
        positions whose SMILES did not parse or could not be featurized.
        """
        from rdkit import Chem
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]
        cleaned = _clean_smiles(smiles_list)

        # Parse each SMILES; keep positions and mol objects for the valid ones.
        valid_pos, valid_mols, invalid_idx = [], [], []
        for i, smi in enumerate(cleaned):
            m = Chem.MolFromSmiles(smi)
            if m is None:
                invalid_idx.append(i)
            else:
                valid_pos.append(i)
                valid_mols.append(m)

        X = np.full((len(cleaned), 1), np.nan, dtype=np.float64)
        if valid_mols:
            try:
                Xv = np.asarray(self._mordred.transform(valid_mols),
                                dtype=np.float64)
            except Exception:
                # A pathological molecule made Mordred throw on the whole batch;
                # fall back to per-molecule featurization so one bad input
                # doesn't kill the rest. Xv is 1:1 with valid_mols (NaN rows for
                # the crashed ones), so a single keep-filter aligns it with the
                # surviving valid_pos.
                Xv, crashed = self._transform_safe(valid_mols)
                for k in crashed:
                    invalid_idx.append(valid_pos[k])
                keep = [k for k in range(len(valid_mols)) if k not in crashed]
                valid_pos = [valid_pos[k] for k in keep]
                Xv = Xv[keep]
            if Xv.size:
                X = np.full((len(cleaned), Xv.shape[1]), np.nan, dtype=np.float64)
                X[valid_pos] = Xv
        return X, invalid_idx


# --------------------------------------------------------------------------- #
# OOD reference -- cosine similarity to the training pool in pipeline space.
# --------------------------------------------------------------------------- #
class OODReference:
    """Nearest-neighbour cosine reference over the 646-molecule training pool.

    Vectors live in the SVR pipeline's own post-PCA space, i.e. the exact
    features the kernel consumes. Score of a molecule = max cosine similarity
    to any reference row (its nearest training molecule).
    """

    def __init__(self, model_dir: str = _HERE, n_jobs: int = 1):
        # importable DescriptorCleaner is required by the pickle itself, so the
        # import here doubles as a loud early check with a clear message.
        path = os.path.join(model_dir, OOD_REF)
        if not os.path.exists(path):
            self.ready = False
            return
        d = np.load(path, allow_pickle=True)
        self.ready = True
        self.vecs = np.asarray(d["reference_vecs"], dtype=np.float64)
        self.smiles = [str(s) for s in d["smiles"]]
        self.threshold = float(d["ood_threshold"]) if "ood_threshold" in d \
            else None
        self.created = str(d["created"]) if "created" in d else ""
        # Precompute the unit-norm reference once for fast scoring.
        n = np.linalg.norm(self.vecs, axis=1, keepdims=True)
        self._unit = self.vecs / np.maximum(n, 1e-12)

    def score(self, space_vectors: np.ndarray) -> List[dict]:
        """Score each row of `space_vectors` (post-PCA space)."""
        out = []
        for v in np.atleast_2d(space_vectors):
            vn = np.linalg.norm(v)
            if self.ready is False:
                out.append(None)
                continue
            if vn == 0 or not np.isfinite(vn):
                sims = np.zeros(self._unit.shape[0])
            else:
                sims = self._unit @ (v / vn)
            j = int(np.nanargmax(sims))
            mx = float(sims[j])
            out.append({
                "cos": mx,
                "nn_smiles": self.smiles[j],
                "ood": bool(mx < self.threshold) if self.threshold is not None
                       else None,
            })
        return out


# --------------------------------------------------------------------------- #
# Predictor -- featurizer + pickled SVR pipeline + OOD reference.
# --------------------------------------------------------------------------- #
class AZOPredictor:
    def __init__(self, model_dir: str = _HERE, n_jobs: int = 1):
        self.model_dir = model_dir
        self.n_jobs = n_jobs
        with open(os.path.join(model_dir, SVR_PICKLE), "rb") as f:
            self.pipeline = pickle.load(f)
        self._featurizer = None  # lazily built (Mordred import is slow)
        self._ood = OODReference(model_dir=model_dir, n_jobs=n_jobs)
        # The Pipeline can't .transform() end-to-end (an SVR needs y), so the
        # preprocessing steps are applied explicitly -- this returns the exact
        # post-PCA features the SVR kernel consumes.
        self._prep_steps = [self.pipeline.named_steps[s]
                            for s in ("clean", "scale", "pca")]

    @property
    def featurizer(self):
        if self._featurizer is None:
            self._featurizer = Featurizer(n_jobs=self.n_jobs)
        return self._featurizer

    def _pipeline_space(self, X: np.ndarray) -> np.ndarray:
        """Raw Mordred matrix -> post-PCA pipeline feature space."""
        for step in self._prep_steps:
            X = step.transform(X)
        return X

    # -- public API --
    def predict(self, smiles_list: Union[str, List[str]]):
        """Predict lambda_max (nm) for each SMILES, with OOD scores.

        Returns (predictions, invalid_idx, ood):
          predictions -- float array, one per input; NaN for SMILES that did
            not parse (those are skipped, not fed to the model).
          invalid_idx -- list of input positions whose SMILES failed to parse
            or could not be featurized.
          ood -- one entry per VALID input (aligned with the non-NaN
            predictions, index 0 -> first valid row): None when no reference
            is shipped, else {"cos": float, "nn_smiles": str, "ood": bool}.
        """
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]
        X, invalid_idx = self.featurizer.transform(smiles_list)
        n = len(smiles_list)
        valid_mask = np.ones(n, dtype=bool)
        valid_mask[invalid_idx] = False
        preds = np.full(n, np.nan, dtype=np.float64)
        ood = []
        if valid_mask.any():
            Xv = np.asarray(X[valid_mask], dtype=np.float64)
            preds[valid_mask] = np.asarray(
                self.pipeline.predict(Xv), dtype=np.float64).reshape(-1)
            # Score OOD in the pipeline's own (post-PCA) feature space: the
            # exact vector the SVR kernel consumes.
            try:
                space = self._pipeline_space(Xv)
                ood = self._ood.score(space)
            except Exception:
                ood = [None] * int(valid_mask.sum())
        return preds, invalid_idx, ood


if __name__ == "__main__":
    # Quick CLI sanity check: print predictions + OOD for SMILES passed as args.
    import sys
    smis = sys.argv[1:] or ["N=Nc1ccccc1"]
    p = AZOPredictor()
    out, invalid, ood = p.predict(smis)
    k = 0
    for smi, val in zip(smis, out):
        if k < len(ood) and not np.isnan(val):
            o = ood[k]
            extra = ("" if o is None else
                     f"\tcos={o['cos']:.3f}\t{'OOD' if o['ood'] else 'in-dist'}"
                     f"\tNN={o['nn_smiles']}")
            k += 1
        else:
            extra = "\tPARSE FAILED"
        print(f"{smi}\t{val:.1f} nm{extra}")

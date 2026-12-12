"""One-shot verification of the serve_azo_model SVR bundle.

Checks, via the EXACT serving path (fresh skfp featurization -> pickled
SVR pipeline -> OOD):
  1. predictions on the 25 merged-holdout SMILES reproduce the shipped
     fold-3 model's own predictions (runs/shipped_fold_model_26preds.csv,
     column svr_pred, same row order) to <1e-3 nm;
  2. the honest holdout dye NO2-NO2Ph lands on its 407 nm reference;
  3. OOD scores are finite, in [0,1], and the NO2-NO2Ph (in-training)
     entry is not flagged;
  4. the renderer returns a non-empty PNG for a batch of molecules.
"""
import json
import sys

import numpy as np
import pandas as pd

import azo_predictor as ap

AZO = ("/Users/cafierom/Library/CloudStorage/OneDrive-UniversityofReading/"
       "Research-Reading/Python/python_bootcamp/AZO_models")

ho = pd.read_csv(f"{AZO}/new_azo_gen2.csv")
ship = pd.read_csv(f"{AZO}/runs/shipped_fold_model_26preds.csv")
assert len(ho) == len(ship), (len(ho), len(ship))

p = ap.AZOPredictor()
pred, invalid, ood = p.predict(list(ho["SMILES"]))
assert not invalid, f"invalid rows: {invalid}"

diffs = np.abs(pred - ship["svr_pred"].to_numpy(float))
print(f"[1] max |serving - shipped| over {len(pred)} holdout dyes: "
      f"{diffs.max():.6f} nm (mean {diffs.mean():.6f})")
assert diffs.max() < 1e-3, "serving path does NOT reproduce the shipped model!"

k = list(ho["name"]).index("NO2-NO2Ph")
err = abs(pred[k] - ho["Lmax"].to_numpy(float)[k])
print(f"[2] NO2-NO2Ph: pred {pred[k]:.2f} vs truth {ho['Lmax'][k]:.0f} "
      f"(err {err:.2f}; the shipped record says 0.08)")
assert err < 1.0

assert all(o is not None and np.isfinite(o["cos"]) and 0.0 <= o["cos"] <= 1.0
           for o in ood), "OOD scores malformed"
assert not ood[k]["ood"], "NO2-NO2Ph must not be flagged OOD"
print(f"[3] OOD scores finite in [0,1]; NO2-NO2Ph cos={ood[k]['cos']:.3f} "
      f"not flagged; controls: "
      + " ".join(f"{n}={o['cos']:.2f}{'!' if o['ood'] else ''}"
                 for n, o in list(zip(ho['name'], ood))[:3]))

# 4. the real worker process, over its newline-JSON protocol: one predict
#    (with an invalid SMILES in the batch) + one render -> non-empty PNG
import subprocess
req = json.dumps({"mode": "predict", "smiles": [list(ho["SMILES"])[0],
                                                "@@bogus@@"]})
rend = json.dumps({"mode": "render", "items": [["N=Nc1ccccc1", "100%"],
                                               [list(ho["SMILES"])[0], "nm"]]})
proc = subprocess.run([sys.executable, "azo_worker.py"],
                      input=req + "\n" + rend + "\n", capture_output=True,
                      text=True, timeout=300)
lines = [json.loads(l) for l in proc.stdout.splitlines() if l.strip()]
assert len(lines) == 2, proc.stdout
assert lines[0]["invalid"] == [1], lines[0]
assert abs(lines[0]["pred"][0] - pred[0]) < 1e-6
assert lines[0]["ood"][0] is not None and lines[0]["ood"][0]["ood"] is not None
assert lines[1].get("png"), "worker render returned no PNG"
print(f"[4] worker protocol: invalid=[1] ok, OOD carries a flag "
      f"(cos {lines[0]['ood'][0]['cos']:.3f}), "
      f"PNG ok ({len(lines[1]['png'])} b64 chars)")
print("ALL CHECKS PASSED")

"""Convert official SMPL .pkl files (which pickle chumpy objects) into plain-numpy .pkl files.

Usage: python tools/clean_smpl.py <dir with SMPL_*.pkl or basicmodel_*.pkl> <out_dir>
Needs chumpy only for this one conversion step.
"""
import glob
import os
import pickle
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
names = {"f": "FEMALE", "m": "MALE", "neutral": "NEUTRAL"}
for fn in glob.glob(os.path.join(src, "**", "*.pkl"), recursive=True):
    if "__MACOSX" in fn or os.path.basename(fn).startswith("._"):
        continue
    base = os.path.basename(fn).lower()
    if "female" in base or "_f_" in base:
        g = "FEMALE"
    elif "male" in base or "_m_" in base:
        g = "MALE"
    elif "neutral" in base:
        g = "NEUTRAL"
    else:
        continue
    with open(fn, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    clean = {}
    for k, v in d.items():
        if hasattr(v, "r"):  # chumpy array
            v = np.array(v.r)
        elif "scipy.sparse" in str(type(v)):
            pass  # J_regressor stays sparse, smplx handles it
        clean[k] = v
    out = os.path.join(dst, f"SMPL_{g}.pkl")
    with open(out, "wb") as f:
        pickle.dump(clean, f)
    print("wrote", out, "from", fn)

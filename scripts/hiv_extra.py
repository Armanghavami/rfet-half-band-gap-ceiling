#!/usr/bin/env python3
"""Paper 2: extend the high-voltage sweep (V_DD 2-3 V) to the smallest lambdas (0.75-1.5 nm) so the
minimum penalty is not capped by the 1.5 V limit of ceiling_map.py. Appends to device_check.json."""
import json, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from device_check import hiv_job  # noqa: E402
from ceiling_map import MATS  # noqa: E402
if __name__ == "__main__":
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "device_check.json")
    D = json.load(open(f))
    J = [(n, p["Eg"], p["m"], lam, V) for n, p in MATS.items() for lam in (0.75, 1.0, 1.25, 1.5) for V in (2.0, 2.5, 3.0)]
    with Pool(4) as pool:
        r = pool.map(hiv_job, J, chunksize=1)
    D["high_v"] += r
    json.dump(D, open(f, "w"), indent=1)
    print(len(r), sum(1 for x in r if x["Ion"]))

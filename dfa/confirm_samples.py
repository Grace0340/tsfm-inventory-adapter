"""Three disjoint samples of 10,000 series from the 30,000 that no earlier run has used, in the format of frn_prepare.

    FRN_CACHE=<folder> python confirm_samples.py PART        PART in 0, 1, 2
"""
import sys

import numpy as np

from frn_common import ROOT

part = int(sys.argv[1])
sys.argv = ["frn_prepare.py"]
source = open("frn_prepare.py", encoding="utf-8").read()
old = "pick = keys[np.sort(rng.choice(len(keys), args.series, replace=False))]\n"
assert source.count(old) == 1
new = """used = {tuple(k) for c in ("cache_frn", "cache_frn_fresh") for k in np.load(ROOT / c / "world.npz", allow_pickle=True)["keys"].tolist()}
keys = np.array([k for k in keys if tuple(k.tolist()) not in used])
assert len(keys) == 30000
pick = keys[np.sort(np.random.default_rng(606).permutation(30000)[10000 * part : 10000 * (part + 1)])]
"""
exec(compile(source.replace(old, new), "frn_prepare.py", "exec"), globals())

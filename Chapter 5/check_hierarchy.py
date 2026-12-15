"""
check_hierarchy.py
==================
Quick check of the perturbative hierarchy for every run already saved by
Allinone.py. For each source and running form it prints, at the peak of the
total spectrum,

    |Omega1 / Omega0|   and   |Omega2 / Omega1|

Both should be comfortably below 1 for the expansion to be well behaved.
Runs that haven't been computed yet are skipped. No new physics is run.
"""
import os
import sys
import numpy as np
import fnl_config as cfg

# "python check_hierarchy.py --quick" reads the quick test runs from run_all.py
if "--quick" in sys.argv:
    cfg.DATA_DIR = cfg.DATA_DIR + "/quick"

DBPL_SETS = [dict(Ar=5e-4, kl=1, kh=10, nl=2, nm=0, nh=-3),
             dict(Ar=1e-3, kl=1, kh=10, nl=4, nm=-1, nh=-4)]

SOURCES = ["Mono", "lognormal", "Gaussian", "PL", "BPL", "DBPL", "USR"]
FORMS = ["pl", "tanh"]

print(f"{'source':<10} {'run':<14} {'k_peak':>9} {'|O1/O0|':>9} {'|O2/O1|':>9}")
def runs():
    for ps in SOURCES:
        if ps == "DBPL":
            for p in DBPL_SETS:
                cfg.PS_PARAMS["DBPL"] = p
                yield f"DBPL{p['nl']}{p['nm']}{p['nh']}", ps
        else:
            yield ps, ps

for name, ps in runs():
    # constant-fNL run is identical for both templates: use whichever file exists
    const = [nf for nf in ("pl", "tanh")
             if os.path.exists(cfg.data_path(sca_dep=False, nfform=nf, psform=ps))][:1]
    for sca_dep, forms in ((False, const), (True, FORMS)):
        for nf in forms:
            path = cfg.data_path(sca_dep=sca_dep, nfform=nf, psform=ps)
            if not os.path.exists(path):
                continue
            if sca_dep and ps == "USR" and nf == "pl":
                continue   # power-law running not used for USR
            d = np.load(path)
            k, tot, o0, o1, o2 = d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 4]
            good = np.isfinite(tot)
            i = np.nanargmax(np.where(good, np.abs(tot), -np.inf))
            r1 = abs(o1[i] / o0[i]) if o0[i] != 0 else np.inf
            r2 = abs(o2[i] / o1[i]) if o1[i] != 0 else np.inf
            label = f"{nf} running" if sca_dep else "constant fNL"
            flag = "  <-- check" if (r1 > 1 or r2 > 1) else ""
            print(f"{name:<10} {label:<14} {k[i]:>9.3g} {r1:>9.2f} {r2:>9.2f}{flag}")

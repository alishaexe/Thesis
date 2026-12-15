"""
make_all_plots.py
=================
Makes every figure for the chapter in one go, from the .npy files that
run_all.py / Allinone.py already saved. No physics is recomputed.

For each source it runs Compare_Plots.py (decomposition plots + LISA and PTA
total-spectrum plots, for each running template that exists), then runs
shape_statistic.py (the two S(k) figures) and nfps.py (weights + scalar spectra).

Usage (from the folder containing these scripts):

    python make_all_plots.py              # everything
    python make_all_plots.py --only USR   # just one source's Compare_Plots figures

Figures are saved to PLOT_DIR in fnl_config.py, exactly as before.
Output from each step goes to logs/plots_<name>.log.
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "logs")

# Same list as run_all.py. Templates listed in "skip" are not plotted for that
# source (power-law running is not used for USR).
SOURCES = [
    ("Mono", None, []),
    ("lognormal", None, []),
    ("Gaussian", None, []),
    ("PL", None, []),
    ("BPL", None, []),
    ("DBPL", dict(Ar=5e-4, kl=1, kh=10, nl=2, nm=0, nh=-3), []),
    ("DBPL", dict(Ar=1e-3, kl=1, kh=10, nl=4, nm=-1, nh=-4), []),
    ("USR", None, ["pl"]),
]


def run(script, name, extra_env=None):
    env = dict(os.environ, MPLBACKEND="Agg")   # save figures, no windows
    env.update(extra_env or {})
    log = os.path.join(LOG_DIR, f"plots_{name}.log")
    print(f"  {name:<28} ... ", end="", flush=True)
    with open(log, "w") as lf:
        proc = subprocess.run([sys.executable, script], cwd=HERE, env=env,
                              stdout=lf, stderr=subprocess.STDOUT)
    ok = proc.returncode == 0
    print("done" if ok else f"FAILED (see {os.path.relpath(log, HERE)})")
    return name, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", help="only these sources' Compare_Plots figures")
    args = ap.parse_args()
    os.makedirs(LOG_DIR, exist_ok=True)

    results = []
    print("Decomposition and total-spectrum plots (Compare_Plots.py):")
    for source, dbpl, skip in SOURCES:
        if args.only and source not in args.only:
            continue
        name = source if dbpl is None else f"DBPL_nl{dbpl['nl']}_nm{dbpl['nm']}_nh{dbpl['nh']}"
        env = {"FNL_PSFORM": source, "FNL_SKIP_FORMS": ",".join(skip)}
        if dbpl is not None:
            env["FNL_DBPL"] = json.dumps(dbpl)
        results.append(run("Compare_Plots.py", name, env))

    if not args.only:
        print("Shape statistic and scalar spectra:")
        results.append(run("shape_statistic.py", "shape_statistic"))
        results.append(run("nfps.py", "scalar_spectra_and_weights"))

    failed = [n for n, ok in results if not ok]
    print("\nAll plots made." if not failed else "\nFailed: " + ", ".join(failed))


if __name__ == "__main__":
    main()

"""
run_all.py
==========
Runs Allinone.py for every (source, running template) combination, one after
another, without you having to edit Allinone.py by hand between runs.

It does NOT modify Allinone.py. For each run it makes a temporary copy with
psform / nfform (and, if needed, the DBPL parameters) set, runs that copy,
then deletes it. Plots are switched off (no windows pop up and block).

Usage (from the folder containing Allinone.py and fnl_config.py):

    python run_all.py                 # all runs listed in RUNS below
    python run_all.py --quick         # fast test: N_K = 30, saved to datafiles/quick/
    python run_all.py --only Gaussian # just one source (both templates)
    python run_all.py --forms tanh    # just one template (all sources)

Each run's printed output goes to logs/<source>_<template>.log, and a summary
is printed at the end. If one run fails, the others still go ahead.
"""

import argparse
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ALLINONE = os.path.join(HERE, "Allinone.py")
LOG_DIR = os.path.join(HERE, "logs")

# ---------------------------------------------------------------------
# What to run. Edit these lists if you want to skip something.
# DBPL appears twice, once per parameter set (they save to different files).
# Set "pl" for USR to False if you decide to drop power-law running for USR.
# ---------------------------------------------------------------------
SOURCES = [
    ("Mono", None),
    ("lognormal", None),
    ("Gaussian", None),
    ("PL", None),
    ("BPL", None),
    ("DBPL", dict(Ar=5e-4, kl=1, kh=10, nl=2, nm=0, nh=-3)),
    ("DBPL", dict(Ar=1e-3, kl=1, kh=10, nl=4, nm=-1, nh=-4)),
    ("USR", None),
]
FORMS = ["pl", "tanh"]
RUN_USR_WITH_PL = False


def make_script(source, form, dbpl_params, quick):
    """Return the text of Allinone.py with this run's settings swapped in."""
    with open(ALLINONE) as f:
        text = f.read()

    text, n1 = re.subn(r'^psform\s*=.*$', f'psform = "{source}"', text, count=1, flags=re.M)
    text, n2 = re.subn(r'^nfform\s*=.*$', f'nfform = "{form}"', text, count=1, flags=re.M)
    if n1 != 1 or n2 != 1:
        raise RuntimeError("Couldn't find the 'psform = ...' / 'nfform = ...' lines in Allinone.py")

    # Overrides applied straight after fnl_config is imported
    overrides = []
    if dbpl_params is not None:
        overrides.append(f'cfg.PS_PARAMS["DBPL"] = {dbpl_params!r}')
    if quick:
        overrides.append('cfg.N_K = 30')
        overrides.append('cfg.N_K_BY_SOURCE = {}')
        overrides.append('cfg.DATA_DIR = cfg.DATA_DIR + "/quick"')
        overrides.append('import os; os.makedirs(cfg.DATA_DIR, exist_ok=True)')
    if overrides:
        block = "import fnl_config as cfg\n" + "\n".join(overrides) + "\n"
        text, n3 = re.subn(r'^import fnl_config as cfg\s*$', block, text, count=1, flags=re.M)
        if n3 != 1:
            raise RuntimeError("Couldn't find 'import fnl_config as cfg' in Allinone.py")
    return text


def describe(source, form, dbpl_params):
    if dbpl_params is not None:
        return f"{source}_nl{dbpl_params['nl']}_nm{dbpl_params['nm']}_nh{dbpl_params['nh']}_{form}"
    return f"{source}_{form}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="N_K=30, saved to datafiles/quick/")
    ap.add_argument("--only", nargs="+", help="only these sources, e.g. --only Gaussian PL")
    ap.add_argument("--forms", nargs="+", choices=["pl", "tanh", "log"], help="only these templates")
    args = ap.parse_args()

    forms = args.forms or FORMS
    runs = []
    for source, dbpl in SOURCES:
        if args.only and source not in args.only:
            continue
        for form in forms:
            if source == "USR" and form == "pl" and not RUN_USR_WITH_PL:
                continue
            runs.append((source, form, dbpl))

    os.makedirs(LOG_DIR, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg")   # no plot windows

    print(f"{len(runs)} runs{' (QUICK mode)' if args.quick else ''}:")
    for r in runs:
        print("  ", describe(*r))
    print()

    results = []
    t_all = time.time()
    for i, (source, form, dbpl) in enumerate(runs, 1):
        name = describe(source, form, dbpl)
        tmp = os.path.join(HERE, f"_tmp_run_{name}.py")
        log = os.path.join(LOG_DIR, f"{name}{'_quick' if args.quick else ''}.log")
        print(f"[{i}/{len(runs)}] {name} ... ", end="", flush=True)
        t0 = time.time()
        try:
            with open(tmp, "w") as f:
                f.write(make_script(source, form, dbpl, args.quick))
            with open(log, "w") as lf:
                proc = subprocess.run([sys.executable, "-u", tmp], cwd=HERE, env=env,
                                      stdout=lf, stderr=subprocess.STDOUT)
            ok = proc.returncode == 0
        except Exception as e:
            ok = False
            with open(log, "a") as lf:
                lf.write(f"\nrun_all.py error: {e}\n")
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        mins = (time.time() - t0) / 60
        print(f"{'done' if ok else 'FAILED (see ' + os.path.relpath(log, HERE) + ')'}  [{mins:.1f} min]")
        results.append((name, ok, mins))

    print(f"\nFinished in {(time.time() - t_all) / 60:.1f} min")
    failed = [n for n, ok, _ in results if not ok]
    if failed:
        print("Failed runs:", ", ".join(failed))
    else:
        print("All runs succeeded.")
    print("Next: python check_hierarchy.py" + (" --quick" if args.quick else ""))


if __name__ == "__main__":
    main()

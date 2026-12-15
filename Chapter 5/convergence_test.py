"""
convergence_test.py
===================
Checks that the QMC results are numerically converged, for the thesis'
numerical-method section. It does NOT modify Allinone.py: for each test it makes
a temporary copy with the settings changed, runs it, and saves the results in
datafiles/convergence/<source>/<variant>/.

Variants (all compared against "base"):
  base        your normal settings (seed 42, samples as in Allinone.py, t <= 100 / 500)
  seed7       same, different Sobol scrambling seed      -> size of QMC scatter
              (the angular integrals use a fixed evenly spaced grid, so only the
               main Sobol points change)
  seed123     same, another seed                         -> size of QMC scatter
  quarter     4x fewer samples                           -> is the answer still changing?
  tmax2       upper limit of the a(=t) integrals doubled -> is the cutoff large enough?

To keep it quick it uses a coarse k-grid (N_K = 40); that is fine for comparing.

Usage:
    python convergence_test.py                      # run lognormal and Mono, power-law running
    python convergence_test.py --sources Gaussian   # other sources
    python convergence_test.py --plot               # just make the comparison plots/numbers
                                                    #   from runs already done

Output: plots/convergence_<source>.pdf and a printed table of the largest relative
difference from "base" for each order, over the range where that order is
>= 1% of its peak.
"""

import argparse
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fnl_config as cfg  # noqa: E402

N_K_TEST = 40
LABELS = {"seed7": "different seed (7)", "seed123": "different seed (123)",
          "quarter": "4x fewer samples", "tmax2": r"doubled $a_{\max}$"}
VARIANTS = {
    "base":    dict(seed=42,  dexp=0,  tmax_scale=1),
    "seed7":   dict(seed=7,   dexp=0,  tmax_scale=1),
    "seed123": dict(seed=123, dexp=0,  tmax_scale=1),
    "quarter": dict(seed=42,  dexp=-2, tmax_scale=1),
    "tmax2":   dict(seed=42,  dexp=0,  tmax_scale=2),
}


def out_dir(source, variant):
    return os.path.join(cfg.DATA_DIR, "convergence", source, variant)


def make_script(source, form, seed, dexp, tmax_scale, data_dir):
    with open(os.path.join(HERE, "Allinone.py")) as f:
        text = f.read()

    def subn(pattern, repl, min_count=1, flags=re.M):
        nonlocal text
        text, n = re.subn(pattern, repl, text, flags=flags)
        if n < min_count:
            raise RuntimeError(f"Couldn't find {pattern!r} in Allinone.py")
        return n

    subn(r'^psform\s*=.*$', f'psform = "{source}"')
    subn(r'^nfform\s*=.*$', f'nfform = "{form}"')
    # Sobol seeds (the main samplers and the angle samplers)
    subn(r'seed\s*=\s*42', f'seed={seed}', min_count=2)
    # number of samples, e.g. num_samples=2**20 -> 2**(20+dexp)
    subn(r'num_samples\s*=\s*2\*\*(\d+)',
         lambda m: f'num_samples=2**{int(m.group(1)) + dexp}', min_count=2)
    # upper limits of the t (= a) integrals inside u_bounds lists
    if tmax_scale != 1:
        def scale_bounds(m):
            nums = [x.strip() for x in m.group(2).split(",")]
            nums = [str(int(float(x) * tmax_scale)) if float(x) > 1 else x for x in nums]
            return m.group(1) + ", ".join(nums) + "]"
        subn(r'^(u_bounds\s*=\s*\[)([^\]]*)\]', scale_bounds, min_count=2)

    overrides = "\n".join([
        "import fnl_config as cfg",
        f"cfg.N_K = {N_K_TEST}",
        "cfg.N_K_BY_SOURCE = {}",
        f"cfg.DATA_DIR = {data_dir!r}",
        "import os; os.makedirs(cfg.DATA_DIR, exist_ok=True)",
    ]) + "\n"
    subn(r'^import fnl_config as cfg\s*$', overrides)
    return text


def run(sources, form):
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg")
    jobs = [(s, v) for s in sources for v in VARIANTS]
    print(f"{len(jobs)} convergence runs (N_K = {N_K_TEST}, {form} running):")
    for i, (s, v) in enumerate(jobs, 1):
        d = out_dir(s, v)
        tmp = os.path.join(HERE, f"_tmp_conv_{s}_{v}.py")
        log = os.path.join(HERE, "logs", f"convergence_{s}_{v}.log")
        print(f"[{i}/{len(jobs)}] {s} {v} ... ", end="", flush=True)
        t0 = time.time()
        try:
            with open(tmp, "w") as f:
                f.write(make_script(s, form, data_dir=d, **VARIANTS[v]))
            with open(log, "w") as lf:
                ok = subprocess.run([sys.executable, "-u", tmp], cwd=HERE, env=env,
                                    stdout=lf, stderr=subprocess.STDOUT).returncode == 0
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        print(f"{'done' if ok else 'FAILED (see ' + os.path.relpath(log, HERE) + ')'}"
              f"  [{(time.time() - t0) / 60:.1f} min]")


def load(source, variant, form):
    old = cfg.DATA_DIR
    cfg.DATA_DIR = out_dir(source, variant)
    try:
        path = cfg.data_path(sca_dep=True, nfform=form, psform=source)
        return np.load(path) if os.path.exists(path) else None
    finally:
        cfg.DATA_DIR = old


def compare(sources, form):
    import matplotlib.pyplot as plt
    names = ["total", "O0", "O1", "O2"]
    for s in sources:
        base = load(s, "base", form)
        if base is None:
            print(f"{s}: no 'base' run found - run the tests first")
            continue
        k = base[:, 0]
        # "peak region": where the Gaussian term is at least 1% of its maximum
        o0 = np.abs(base[:, 2])
        peak_region = o0 > 1e-2 * np.nanmax(o0)
        print(f"\n{s} ({form} running): largest |relative difference| from base")
        print(f"  [peak region: k/k* = {k[peak_region].min():.2g} - {k[peak_region].max():.2g}]"
              f"   [full: each term >= 1% of its own peak]")
        print(f"{'variant':<9}" + "".join(f"{n:>8}" for n in names) + "   |" +
              "".join(f"{n:>8}" for n in names))
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
        for v in VARIANTS:
            d = load(s, v, form)
            if d is None:
                continue
            row_peak, row_full = [], []
            with np.errstate(divide="ignore", invalid="ignore"):
                for col in range(1, 5):
                    b, x = base[:, col], d[:, col]
                    keep = np.abs(b) > 1e-2 * np.nanmax(np.abs(b))
                    for region, row in ((keep & peak_region, row_peak), (keep, row_full)):
                        rel = np.abs(x[region] / b[region] - 1)
                        rel = rel[np.isfinite(rel)]
                        row.append(np.max(rel) if rel.size else np.nan)
            print(f"{v:<9}" + "".join(f"{r:>8.3f}" for r in row_peak) + "   |" +
                  "".join(f"{r:>8.3f}" for r in row_full))
            if v == "base":
                continue
            for ax, col in zip(axes, (2, 3, 4)):
                b = base[:, col]
                keep = np.abs(b) > 1e-2 * np.nanmax(np.abs(b))
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(keep, d[:, col] / b, np.nan)
                ax.semilogx(k, ratio, label=LABELS[v], lw=1.6)
        titles = (r"Gaussian term $\Omega^{(0)}_{\rm GW}$",
                  r"$\mathcal{O}(\bar f_{\rm NL}^2)$ term $\Omega^{(1)}_{\rm GW}$",
                  r"$\mathcal{O}(\bar f_{\rm NL}^4)$ term $\Omega^{(2)}_{\rm GW}$")
        kp = k[peak_region]
        for ax, title in zip(axes, titles):
            ax.axvspan(kp.min(), kp.max(), color="0.9", zorder=0,
                       label="peak region" if ax is axes[0] else None)
            ax.axhline(1, color="k", lw=0.8, ls="--")
            ax.set_title(title, fontsize=11)
            ax.set_xlabel(r"$k/k_\star$")
            ax.grid(which="both", ls="--", lw=0.4)
        axes[0].set_ylabel("ratio to reference calculation")
        axes[0].legend(fontsize=8)
        plt.tight_layout()
        out = os.path.join(cfg.PLOT_DIR, f"convergence_{s}.pdf")
        plt.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"saved: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["lognormal", "Mono"])
    ap.add_argument("--form", default="pl", choices=["pl", "tanh"])
    ap.add_argument("--plot", action="store_true", help="only compare existing runs")
    args = ap.parse_args()
    if not args.plot:
        run(args.sources, args.form)
    compare(args.sources, args.form)

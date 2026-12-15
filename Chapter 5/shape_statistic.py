"""
shape_statistic.py
===================
Computes and plots the normalized shape statistic

    S(k) = [Omega_GW^run(k)   / Omega_GW^const(k)]
         / [Omega_GW^run(k_pk)/ Omega_GW^const(k_pk)]

for three source templates (Mono = narrow finite-width, lognormal, DBPL =
multi-slope) and both running forms (pl = power-law running, tanh =
pivot-matched tanh running), as one figure with 3 panels.

WHY THIS DOESN'T NEED THE REDSHIFT FACTOR
-------------------------------------------
S(k) is a ratio Omega^run(k)/Omega^const(k) evaluated at the SAME k (hence
the same present-day frequency f=k*fstar, hence the same redshift factor
R(f)) for both curves. R(f) multiplies both the numerator and denominator
identically and cancels exactly. So S(k) is computed directly from the raw
Omega_GW,c(k) files Allinone.py saves - no fstar, no cosmo_redshift needed.
This is also a nice property to note in the paper: S(k) is manifestly
independent of the detector-band redshift correction, consistent with its
role as a pure shape diagnostic.

k_pk IS the peak of Omega_GW,c^const(k) (the raw, unredshifted "ns" curve),
per your instruction - same reasoning: since R(f) cancels in S(k) itself,
there's no reason to redshift-correct just to locate k_pk either.

Requires: for EACH of the three templates below, Allinone.py must already
have been run for BOTH nfform="pl" and nfform="tanh" (so both the
sca_dep and non_sca_dep .npy files exist for each). This script does not
run any new physics - it only loads and combines what's already saved.
"""

import numpy as np
import matplotlib.pyplot as plt

import fnl_config as cfg

# FIGURE 1: the three source templates originally requested - (i) narrow
# finite-width, (ii) log-normal, (iii) multi-slope.
TEMPLATES_1 = [
    ("Mono", "Narrow (Mono)"),
    ("lognormal", "Log-normal"),
    ("DBPL", "Multi-slope (DBPL)"),
]

# FIGURE 2: the remaining templates. There are 4 left (Gaussian, PL, BPL,
# USR) for 3 panels - USR is left out here since it's the most physically
# distinct of the set (Ultra-Slow-Roll-based rather than a phenomenological
# power-law shape); swap it in for one of these three if you'd rather.
TEMPLATES_2 = [
    ("Gaussian", "Gaussian bump"),
    ("PL", "Power law + cutoff"),
    ("BPL", "Broken power law"),
]

NFFORMS = [("pl", "Power-law running", "tab:blue"),
           ("tanh", "Tanh running", "tab:orange")]


def load_curve(sca_dep, nfform, psform):
    """Raw (unredshifted) k and Omega_GW,c columns from Allinone.py's save."""
    data = np.load(cfg.data_path(sca_dep=sca_dep, nfform=nfform, psform=psform))
    return data[:, 0], data[:, 1]


def compute_S(psform, nfform):
    """
    Returns (k, S) for one (psform, nfform) combination.
    k_pk is located on the const (non_sca_dep) curve for this nfform - the
    "ns" physics doesn't actually depend on nfform, but the file is tagged
    by nfform since that's how Allinone.py saves it, so we just load the
    matching one for consistency.
    """
    k_run, omega_run = load_curve(sca_dep=True, nfform=nfform, psform=psform)
    k_const, omega_const = load_curve(sca_dep=False, nfform=nfform, psform=psform)

    if not np.array_equal(k_run, k_const):
        raise ValueError(
            f"k-grids differ between sca_dep and non_sca_dep runs for "
            f"psform={psform!r}, nfform={nfform!r} - were they run with "
            f"different k_range/N_K settings? Can't safely divide."
        )
    k = k_run

    valid = np.isfinite(omega_run) & np.isfinite(omega_const) & (omega_run > 0) & (omega_const > 0)
    if not valid.any():
        raise ValueError(f"No valid (positive, finite) overlap for psform={psform!r}, nfform={nfform!r}")

    # Ignore the far tails, where both spectra are tiny / numerical noise and
    # their ratio is meaningless (this caused the huge spikes at large k).
    TAIL_CUT = 1e-3   # keep points where Omega_const > 0.1% of its peak value
    valid &= omega_const > TAIL_CUT * np.nanmax(omega_const[valid])

    ratio = np.full_like(k, np.nan)
    ratio[valid] = omega_run[valid] / omega_const[valid]

    const_for_peak = np.where(np.isfinite(omega_const) & (omega_const > 0), omega_const, -np.inf)
    k_pk_idx = int(np.argmax(const_for_peak))
    if not np.isfinite(ratio[k_pk_idx]):
        raise ValueError(
            f"psform={psform!r}, nfform={nfform!r}: the const-curve peak at "
            f"k={k[k_pk_idx]:.4g} doesn't have a valid run-curve value there "
            f"to normalize against - check that point isn't masked in the "
            f"running case."
        )

    S = ratio / ratio[k_pk_idx]
    return k, S, k[k_pk_idx]


# ---------------------------------------------------------------------
def make_shape_figure(templates, output_name):
    """Builds one figure with len(templates) panels and saves it."""
    fig, axes = plt.subplots(1, len(templates), figsize=(5 * len(templates), 5), sharey=False)
    if len(templates) == 1:
        axes = [axes]  # keep the zip below uniform for a 1-panel figure

    for ax, (psform, label) in zip(axes, templates):
        all_S = []
        for nfform, nf_label, color in NFFORMS:
            k, S, k_pk = compute_S(psform, nfform)
            ax.semilogx(k, S, color=color, linewidth=2, label=nf_label)
            ax.axvline(k_pk, color=color, linestyle=':', linewidth=1, alpha=0.5)
            all_S.append(S[np.isfinite(S) & (S > 0)])
        all_S = np.concatenate(all_S)
        # log y-axis only where S spans a large range; otherwise linear is clearer
        if all_S.size and all_S.max() / all_S.min() > 20:
            ax.set_yscale('log')

        ax.axhline(1.0, color='black', linestyle='--', linewidth=1, label=r'$\mathcal{S}=1$ (amplitude-only)')
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel(r'$\mathbf{k/k_\star}$', fontsize=16, fontweight="bold")
        ax.grid(which='both', linestyle='--', linewidth=0.4)
        ax.tick_params(axis='x', labelsize=14)
        for tick in ax.get_xticklabels():
            tick.set_fontweight('bold')
        for tick in ax.get_yticklabels():
            tick.set_fontweight('bold')    
        
    axes[0].set_ylabel(r'$\mathbf{\mathcal{S}(k)}$', fontsize=18)
    axes[0].legend(fontsize=12)
    plt.tight_layout()

    outpath = f"{cfg.PLOT_DIR}/{output_name}.pdf"
    plt.savefig(outpath, bbox_inches='tight')
    print(f"saved: {outpath}")
    plt.show()


make_shape_figure(TEMPLATES_1, "shape_statistic_1")
make_shape_figure(TEMPLATES_2, "shape_statistic_2")

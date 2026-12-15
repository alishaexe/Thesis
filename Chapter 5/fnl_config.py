"""
fnl_config.py
=============
Single source of truth for every parameter and file path shared by
nfps.py, Allinone.py and Compare_Plots.py.

WHY THIS FILE EXISTS
---------------------
Previously each script kept its own copy of psform, Ar, sigma, alpha, beta,
kl/kh/nl/nm/nh, fnl, n_f, k_star, and the log-vs-tanh running form (selected
by commenting/uncommenting a line inside nf_func). Changing one parameter
meant hunting through three files and it was easy for them to drift out of
sync (e.g. nfps.py plotting a spectrum with different parameters than the
one Allinone.py actually integrated).

Now: edit the block below ONCE, then run nfps.py -> Allinone.py ->
Compare_Plots.py in that order. All three import this module and cannot
disagree with each other.

To switch the running template you no longer comment/uncomment code in
nf_func: just set NFFORM below. Both nfps.py and Allinone.py read it.
"""

import numpy as np
import matplotlib
matplotlib.rcParams["savefig.dpi"] = 300   # sharp PNGs for the thesis
# =====================================================================
# 1. WHAT TO RUN
# =====================================================================
# psform and nfform are now set directly at the top of Allinone.py -
# that's the file you actually run, so that's the one place you touch
# per run. The values below are only a FALLBACK: recall_psform() (see
# section 5b) uses PSFORM if Allinone.py hasn't been run yet, and NFFORM
# is unused unless you reference it yourself somewhere.

# Scalar power-spectrum template. One of:
# "lognormal", "Gaussian", "PL", "BPL", "DBPL", "USR", "Mono"
PSFORM = "Mono"

# Scale-dependent fNL ("running") template. One of: "pl", "tanh"
# ("log" = old leading-log form, kept only to reproduce old runs)
NFFORM = "pl"

# =====================================================================
# 2. NON-GAUSSIANITY / KERNEL PARAMETERS (shared by every template)
# =====================================================================
FNL = 3          # \bar{f}_NL, the reference quadratic coefficient
N_F = 0.8         # n_f, the running exponent in fPL / ftanh
K_STAR = 1.0      # pivot scale, in units of 1e14 Mpc^-1

# Display names for the running templates (used in plot labels/titles only;
# file names still use the short keys "pl", "tanh", "log").
NF_NAMES = {"pl": "PL running", "tanh": "tanh running", "log": "log running (old)"}

# =====================================================================
# 3. k-GRID
# =====================================================================
N_K = 300
N_K_BY_SOURCE = {"Mono": 300, "lognormal": 300, "Gaussian": 300,
                 "PL": 300, "BPL": 300, "DBPL": 300, "USR": 300}

def get_n_k(psform=None):
    psform = psform or PSFORM
    return N_K_BY_SOURCE.get(psform, N_K)
# (kinit, kfin) exponents for k_vals = logspace(kinit, kfin, N_K).
# USR needs a narrower / different window than everything else.
K_RANGE = {
    "USR": (-4, 4),
    "default": (-4, 4),
}


def get_k_range(psform=None):
    psform = psform or PSFORM
    return K_RANGE.get(psform, K_RANGE["default"])


# =====================================================================
# 4. PER-TEMPLATE SCALAR POWER SPECTRUM PARAMETERS
# =====================================================================
# NOTE ON AMPLITUDES: these Ar / As values set where each spectrum's peak
# lands in Omega_GW,0 once the redshift factor (see cosmo_redshift.py) is
# included. After that factor was added the old Ar values are no longer
# guaranteed to land inside the LISA/ET (or PTA) sensitivity windows -
# see `tune_amplitude.py` for a quick way to re-tune each Ar/As by hand.
PS_PARAMS = {
    "lognormal": dict(Ar=1e-3, sigma=0.8),
    "Gaussian":  dict(Ar=1e-3, sigma=0.8),
    "PL":        dict(Ar=5e-4, alpha=1),
    "BPL":       dict(Ar=1e-3, alpha=1, beta=5),
    # "DBPL":      dict(Ar=1e-3, kl=1, kh=10, nl=4, nm=-1, nh=-4),
    "DBPL":      dict(Ar=5e-4, kl=1, kh=10, nl=2, nm=0, nh=-3),
    "USR":       dict(As=1e-11, Pi0=1e3, n_f=0.8),
    "Mono":      dict(Ar=1e-3),
}


def get_ps_params(psform=None):
    psform = psform or PSFORM
    return dict(PS_PARAMS[psform])  # copy so callers can't mutate the shared dict


# =====================================================================
# 5. FILE LOCATIONS
# =====================================================================
# Edit ONCE here instead of in every script. Change to wherever you keep
# the project on this machine.
BASE_DIR = "/Users/alisha/Documents/FNL2"
DATA_DIR = f"{BASE_DIR}/datafiles"
PLOT_DIR = f"{BASE_DIR}/plots"

# Static reference/sensitivity-curve data (PLS, LISA, ET, DECIGO, LIGO,
# NANOGrav, SKA, IPTA, MuAres, Theia...) used only by the detector-curve
# plotting helpers in Compare_Plots.py. These live outside the FNL project
# folder and don't change per-run, so they get their own small lookup
# table here instead of ~10 separate hardcoded strings inside
# Compare_Plots.py.
LISA_ET_DIR = "/Users/alisha/Documents/LISA_ET/Datafiles/PLS"
VEC_DM_DIR = "/Users/alisha/Documents/Vec_DM/datafiles"

EXTERNAL_DATA = {
    "PLS_combined": f"{LISA_ET_DIR}/PLS_combined.npy",
    "PLS_lisa": f"{LISA_ET_DIR}/PLS_lisa.npy",
    "PLS_ET": f"{LISA_ET_DIR}/PLS_ET.npy",
    "decigo_PLS": f"{DATA_DIR}/decigo_PLS.npy",
    "nanograv_PTA": f"{VEC_DM_DIR}/sensitivity_curves_NG15yr_fullPTA.txt",
    "SKA": f"{VEC_DM_DIR}/strain_SKA.dat",
    "IPTA": f"{VEC_DM_DIR}/strain_IPTA.dat",
    "LIGOVIRGO_design": f"{DATA_DIR}/LIGOVIRGOdesignsensitivity.csv",
    "LIGO_sensitivity": f"{DATA_DIR}/LIGOsensitivity.csv",
    "MuARES": f"{DATA_DIR}/MuARES.csv",
    "Theia": f"{DATA_DIR}/Theia.csv",
}


def ext(name):
    """Path to a static detector/sensitivity-curve reference file."""
    return EXTERNAL_DATA[name]


# =====================================================================
# 5b. "WHAT DID I LAST RUN" BRIDGE
# =====================================================================
# psform is now set directly at the top of Allinone.py (the file you
# actually hit "run" on), not here. So that Compare_Plots.py doesn't
# need psform typed into it a second time - and can't silently drift
# out of sync with whatever Allinone.py actually computed -
# Allinone.py calls remember_psform() right after it picks its psform,
# and Compare_Plots.py calls recall_psform() to pick it back up.
import json

_STATE_FILE = f"{BASE_DIR}/.fnl_last_run.json"


def remember_psform(psform):
    """Call this from Allinone.py right after you set `psform` there."""
    try:
        with open(_STATE_FILE, "w") as f:
            json.dump({"psform": psform}, f)
    except OSError:
        pass  # e.g. BASE_DIR doesn't exist yet - non-fatal, just means
              # Compare_Plots.py will fall back to PSFORM below instead


def recall_psform():
    """
    What psform did Allinone.py last actually run? Used by
    Compare_Plots.py. Falls back to the PSFORM constant above if
    Allinone.py hasn't been run yet (or the state file isn't reachable),
    so Compare_Plots.py never hard-fails just because this is missing.
    """
    try:
        with open(_STATE_FILE) as f:
            return json.load(f)["psform"]
    except (OSError, KeyError, ValueError):
        return PSFORM

# Frequency pivots used when converting k -> f in Compare_Plots.py.
# (Legacy manual per-template overrides - unrelated to the physical
# k -> f mapping in cosmo_redshift.py, this is just "where do I want
# k=1 to sit on the x-axis for this particular figure".)
FSTAR = {
    "lisa": {"default": 0.001, "Mono": 0.01, "BPL": 0.003, "DBPL": 0.001},
    "pta":  {"default": 3e-9, "Mono": 4e-9, "BPL": 5e-9, "DBPL": 3e-9, "PL": 5e-9, "USR": 1e-10},
}


def get_fstar(band, psform=None):
    psform = psform or PSFORM
    d = FSTAR[band]
    return d.get(psform, d["default"])


def tag(psform=None):
    """
    Build the filename tag used for every .npy file for a given psform,
    e.g. "PL_alpha1", "BPL_alpha0.75_beta5", "DBPL_nl4_nm-1_nh-4".
    Centralised so file names can never drift between scripts - previously
    this string was rebuilt by hand (with an if/elif ladder) in both
    Allinone.py and Compare_Plots.py, and it was easy to update the
    parameter but forget to update the string, silently loading stale data.
    """
    psform = psform or PSFORM
    p = get_ps_params(psform)
    if psform == "PL":
        return f"PL_alpha{p['alpha']}"
    if psform == "BPL":
        return f"BPL_alpha{p['alpha']}_beta{p['beta']}"
    if psform == "DBPL":
        return f"DBPL_nl{p['nl']}_nm{p['nm']}_nh{p['nh']}"
    return psform


def data_path(sca_dep, nfform=None, psform=None):
    """
    sca_dep : True  -> the scale-dependent-fNL run (Omega_GW with running)
              False -> the nf=const comparison run (Omega_GW scale-indep)
    """
    nfform = nfform or NFFORM
    kind = "sca_dep" if sca_dep else "non_sca_dep"
    return f"{DATA_DIR}/OmegaGW_mask_{kind}_{nfform}_{tag(psform)}.npy"


def plot_path(name, det, nfform=None, psform=None):
    nfform = nfform or NFFORM
    return f"{PLOT_DIR}/{name}_{tag(psform)}_{det}_{nfform}.png"

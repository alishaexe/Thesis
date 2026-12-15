# Data files for Chapter 5

Two kinds of file: detector sensitivity curves that `Compare_Plots.py` draws behind the total
spectra, and the Ω_GW runs that `Allinone.py` writes and every plotting script reads. The scripts do
not read from this folder: the curves come from the paths in `fnl_config.EXTERNAL_DATA`
(`fnl_config.py` lines 121–133) and the runs from `fnl_config.DATA_DIR`. Until the paths are
changed (ISSUES.md, B10), copy the files to those locations or edit `fnl_config.py` locally.

## Detector curves (`fnl_config.EXTERNAL_DATA`)

The formats below are what the code expects; they were read off the code, not checked against the
files, which are not in the project folder.

| Key | File | What the code expects | Plotted as | Path in `fnl_config.py` |
|---|---|---|---|---|
| `PLS_combined` | `PLS_combined.npy` | columns (f in Hz, Ω), plotted as is. Combined LISA+ET PLS curve, listed in Chapter 2's `data/README.md`. | "LISA-ET syn", orange dashed (LISA-band figures) | `/Users/alisha/Documents/LISA_ET/Datafiles/PLS/PLS_combined.npy` |
| `PLS_lisa` | `PLS_lisa.npy` | (f, Ω); rows with f < 0.1 Hz are kept | "LISA", green | `/Users/alisha/Documents/LISA_ET/Datafiles/PLS/PLS_lisa.npy` |
| `PLS_ET` | `PLS_ET.npy` | (f, Ω); rows with f > 1 Hz are kept | "ET", lime green | `/Users/alisha/Documents/LISA_ET/Datafiles/PLS/PLS_ET.npy` |
| `decigo_PLS` | `decigo_PLS.npy` | (f, Ω), plotted as is | "DECIGO", blue | `/Users/alisha/Documents/FNL2/datafiles/decigo_PLS.npy` |
| `LIGOVIRGO_design` | `LIGOVIRGOdesignsensitivity.csv` | comma-separated (f, Ω), no header; rows with Ω < 10⁻⁵ kept; **not** divided by h² | "aLIGO", green | `/Users/alisha/Documents/FNL2/datafiles/LIGOVIRGOdesignsensitivity.csv` |
| `LIGO_sensitivity` | `LIGOsensitivity.csv` | comma-separated (f, h²Ω); divided by 0.68²; area above it shaded grey | "LIGO", black | `/Users/alisha/Documents/FNL2/datafiles/LIGOsensitivity.csv` |
| `MuARES` | `MuARES.csv` | comma-separated (f, h²Ω); divided by 0.68²; first and last values overwritten with 8×10⁻⁶ so the curve stays below BBN | "μAres", light blue | `/Users/alisha/Documents/FNL2/datafiles/MuARES.csv` |
| `Theia` | `Theia.csv` | comma-separated (f, Ω); rows with Ω < 10⁻⁵ kept; not divided by h² | "Theia", blue (PTA-band figures) | `/Users/alisha/Documents/FNL2/datafiles/Theia.csv` |
| `nanograv_PTA` | `sensitivity_curves_NG15yr_fullPTA.txt` | comma-separated, one header row; column 3 is Ω (computed with H₀ = 67.4 km/s/Mpc) | "Nanograv", indigo | `/Users/alisha/Documents/Vec_DM/datafiles/sensitivity_curves_NG15yr_fullPTA.txt` |
| `SKA` | `strain_SKA.dat` | 10 header rows; columns log₁₀ f, log₁₀ h²Ω; divided by 0.68² | "SKA", medium orchid | `/Users/alisha/Documents/Vec_DM/datafiles/strain_SKA.dat` |
| `IPTA` | `strain_IPTA.dat` | same format as `strain_SKA.dat`, divided by 0.68² | "IPTA", blue violet | `/Users/alisha/Documents/Vec_DM/datafiles/strain_IPTA.dat` |

The LISA-band figures (Figs. 5.2, 5.5, 5.7, 5.10, 5.13, 5.16, 5.19, 5.21) use ET, LISA, LISA-ET,
DECIGO, μAres, LIGO and aLIGO, plus a BBN band drawn by the code. The PTA-band figure (Fig. 5.3)
uses Theia, NANOGrav, SKA and IPTA, plus BBN. The decomposition figures, S(k) and the scalar
spectra use no detector curves.

The NANOGrav, SKA and IPTA files are the same ones used in Chapters 3 and 4.

## Ω_GW runs written by `Allinone.py`

Each run saves two arrays to `DATA_DIR` (`fnl_config.data_path`), one with the running weight
(`sca_dep`) and one with f = 1 (`non_sca_dep`). Each is an array of shape (300, 5) with columns

    k/k⋆,  Ω_total = Ω⁽⁰⁾ + Ω⁽¹⁾ + Ω⁽²⁾,  Ω⁽⁰⁾,  Ω⁽¹⁾,  Ω⁽²⁾

all as the raw radiation-era Ω_GW,c (no redshift factor), with signs kept (despite the "mask" in the
name, nothing is masked; ISSUES B7). Next to each is a `*_settings.json` with the source,
template, f̄_NL, n_f, grid, parameters and precision used.

| File | Source | Read by |
|---|---|---|
| `OmegaGW_mask_sca_dep_pl_Mono.npy`, `OmegaGW_mask_non_sca_dep_pl_Mono.npy` | narrow, PL running | `Compare_Plots.py`, `check_hierarchy.py`, `shape_statistic.py` |
| `OmegaGW_mask_sca_dep_tanh_Mono.npy`, `OmegaGW_mask_non_sca_dep_tanh_Mono.npy` | narrow, tanh running | same |
| `OmegaGW_mask_sca_dep_pl_lognormal.npy`, `OmegaGW_mask_non_sca_dep_pl_lognormal.npy` | log-normal, PL | same |
| `OmegaGW_mask_sca_dep_tanh_lognormal.npy`, `OmegaGW_mask_non_sca_dep_tanh_lognormal.npy` | log-normal, tanh | same |
| `OmegaGW_mask_sca_dep_pl_Gaussian.npy`, `OmegaGW_mask_non_sca_dep_pl_Gaussian.npy` | Gaussian bump, PL | same |
| `OmegaGW_mask_sca_dep_tanh_Gaussian.npy`, `OmegaGW_mask_non_sca_dep_tanh_Gaussian.npy` | Gaussian bump, tanh | same |
| `OmegaGW_mask_sca_dep_pl_PL_alpha1.npy`, `OmegaGW_mask_non_sca_dep_pl_PL_alpha1.npy` | PL with cutoff, PL | same |
| `OmegaGW_mask_sca_dep_tanh_PL_alpha1.npy`, `OmegaGW_mask_non_sca_dep_tanh_PL_alpha1.npy` | PL with cutoff, tanh | same |
| `OmegaGW_mask_sca_dep_pl_BPL_alpha1_beta5.npy`, `OmegaGW_mask_non_sca_dep_pl_BPL_alpha1_beta5.npy` | BPL, PL | same |
| `OmegaGW_mask_sca_dep_tanh_BPL_alpha1_beta5.npy`, `OmegaGW_mask_non_sca_dep_tanh_BPL_alpha1_beta5.npy` | BPL, tanh | same |
| `OmegaGW_mask_sca_dep_pl_DBPL_nl2_nm0_nh-3.npy`, `OmegaGW_mask_non_sca_dep_pl_DBPL_nl2_nm0_nh-3.npy` | DBPL (2, 0, −3), PL | same |
| `OmegaGW_mask_sca_dep_tanh_DBPL_nl2_nm0_nh-3.npy`, `OmegaGW_mask_non_sca_dep_tanh_DBPL_nl2_nm0_nh-3.npy` | DBPL (2, 0, −3), tanh | same |
| `OmegaGW_mask_sca_dep_pl_DBPL_nl4_nm-1_nh-4.npy`, `OmegaGW_mask_non_sca_dep_pl_DBPL_nl4_nm-1_nh-4.npy` | DBPL (4, −1, −4), PL | `Compare_Plots.py`, `check_hierarchy.py` |
| `OmegaGW_mask_sca_dep_tanh_DBPL_nl4_nm-1_nh-4.npy`, `OmegaGW_mask_non_sca_dep_tanh_DBPL_nl4_nm-1_nh-4.npy` | DBPL (4, −1, −4), tanh | same |
| `OmegaGW_mask_sca_dep_tanh_USR.npy`, `OmegaGW_mask_non_sca_dep_tanh_USR.npy` | USR, tanh only (PL running is not applied to USR) | `Compare_Plots.py`, `check_hierarchy.py` |

`shape_statistic.py` reads only the Mono, lognormal, Gaussian, PL, BPL and DBPL (2, 0, −3) runs
(the DBPL set it uses is whichever is the default in `fnl_config.PS_PARAMS`).

The `non_sca_dep` arrays for `pl` and `tanh` are the same calculation (f = 1 and the same Sobol
seed), saved twice because each run of `Allinone.py` makes both.

Other folders written under `DATA_DIR`:

- `quick/`: the same files from `python run_all.py --quick` (N_K = 30), read by
  `check_hierarchy.py --quick`.
- `convergence/<source>/<variant>/`: the `convergence_test.py` runs (N_K = 40), for variants
  `base`, `seed7`, `seed123`, `quarter`, `tmax2`; by default for `lognormal` and `Mono` with PL
  running.

Whether to put the Ω_GW arrays in the repository is up to you: they take hours to regenerate, and
each is small (300 × 5 numbers), so including the 30 `.npy` files and their `_settings.json` would
let anyone remake every figure with `make_all_plots.py` without JAX.

## Sources

- `PLS_combined.npy`, `PLS_lisa.npy`, `PLS_ET.npy`: from the Chapter 2 sensitivity-curve work
  (`PLS_combined.npy` is listed in Chapter 2's `data/README.md`; the single-detector files are not,
  so confirm which script made them).
- `strain_SKA.dat`, `strain_IPTA.dat`: K. Schmitz, *New sensitivity curves for
  gravitational-wave signals from cosmological phase transitions*, JHEP 01 (2021) 097,
  [arXiv:2002.04615](https://arxiv.org/abs/2002.04615).
- `sensitivity_curves_NG15yr_fullPTA.txt`: NANOGrav 15-year data set (Agazie et al. 2023).
- `decigo_PLS.npy`, `LIGOVIRGOdesignsensitivity.csv`, `LIGOsensitivity.csv`, `MuARES.csv`,
  `Theia.csv`: source not recorded in the code. Add the reference for each before making the
  repository public.

Before making the repository public, check that the external curves can be redistributed;
otherwise link to them instead of including them.

## Outputs written by the scripts

| File | Written by, into |
|---|---|
| `OmegaGW_mask_*.npy`, `*_settings.json` | `Allinone.py`, `DATA_DIR` |
| `FNL_<tag>_lisaet_<nf>.png`, `OmegGW_<tag>_lisaet_<nf>.png`, `OmegGW_<tag>_pta_<nf>.png` | `Compare_Plots.py`, `PLOT_DIR` |
| `shape_statistic_1.pdf`, `shape_statistic_2.pdf` | `shape_statistic.py`, `PLOT_DIR` |
| `PS_<source>.png`, `PS_DBPL_nl2_nm0_nh-3.png`, `nf_vs_k.png` | `nfps.py`, `PLOT_DIR` |
| `convergence_<source>.pdf` | `convergence_test.py`, `PLOT_DIR` |
| `sobol_vs_random.pdf`, `sobol_vs_random.png` | `sobol_vs_random.py`, current working directory |
| `.fnl_last_run.json` | `Allinone.py`, `BASE_DIR` |

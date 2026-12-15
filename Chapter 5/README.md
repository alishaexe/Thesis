# Chapter 5: Scale-Dependent Non-Gaussianity in Scalar-Induced Gravitational Waves

Code for Chapter 5 of the thesis: the scalar-induced GW spectrum Ω_GW = Ω⁽⁰⁾ + Ω⁽¹⁾ + Ω⁽²⁾ up to
O(f̄_NL⁴) (eqs. 5.9–5.14) for seven scalar sources (eqs. 5.30–5.37), with constant f̄_NL and with
the power-law and tanh running templates (eqs. 5.17 and 5.19), evaluated by quasi-Monte Carlo
integration in JAX (Sec. 5.5). It also makes the perturbativity table (Table 5.1), the shape
statistic S(k) (eq. 5.23, Figs. 5.22–5.23) and the convergence tests (Figs. 5.25–5.26, Table 5.2).

The chapter is based on arXiv:2608.24883, but the numbers here supersede the paper's (see
"Relation to Ref. [116]" in Sec. 5.1): exact power-law running, the corrected weight on the d₁₂
leg of eq. (5.11), f̄_NL = 3, and logarithmic sampling with a midpoint angular grid.

The scripts are kept exactly as they were used for the thesis, byte for byte. Known problems are
logged in [ISSUES.md](ISSUES.md) and will be addressed after the viva.

## Layout

```
ch5/
├── README.md
├── ISSUES.md
├── requirements.txt
├── fnl_config.py          # shared parameters, file paths and file-name rules; imported by every script below
├── Allinone.py            # the QMC calculation of Ω⁽⁰⁾, Ω⁽¹⁾, Ω⁽²⁾ for one source and one running template
├── run_all.py             # runs Allinone.py for every source and template (Table 5.1 and all Ω_GW figures)
├── check_hierarchy.py     # |Ω⁽¹⁾/Ω⁽⁰⁾| and |Ω⁽²⁾/Ω⁽¹⁾| at the peak; Table 5.1
├── make_all_plots.py      # runs Compare_Plots.py for each source, then shape_statistic.py and nfps.py
├── Compare_Plots.py       # decomposition and total-spectrum figures; Figs. 5.1–5.7, 5.9, 5.10, 5.12, 5.13, 5.15, 5.16, 5.18–5.21
├── shape_statistic.py     # S(k) of eq. (5.23); Figs. 5.22 and 5.23
├── nfps.py                # scalar power spectra P(k); Figs. 5.8, 5.11, 5.14, 5.17 (and the f²(k) weights, not in the thesis)
├── convergence_test.py    # seed, N/4 and 2a_max tests; Figs. 5.25, 5.26 and Table 5.2
├── sobol_vs_random.py     # pseudo-random vs Sobol points; Fig. 5.24
└── data/                  # see data/README.md
    │   # detector curves read by Compare_Plots.py (paths set in fnl_config.EXTERNAL_DATA)
    ├── PLS_combined.npy                       # LISA+ET combined PLS (Chapter 2)
    ├── PLS_lisa.npy                           # LISA PLS
    ├── PLS_ET.npy                             # ET PLS
    ├── decigo_PLS.npy                         # DECIGO PLS
    ├── LIGOVIRGOdesignsensitivity.csv         # aLIGO/Virgo design sensitivity
    ├── LIGOsensitivity.csv                    # LIGO sensitivity
    ├── MuARES.csv                             # μAres
    ├── Theia.csv                              # Theia
    ├── sensitivity_curves_NG15yr_fullPTA.txt  # NANOGrav 15-yr (as in Chapters 3 and 4)
    ├── strain_SKA.dat                         # SKA PLIS (Schmitz, arXiv 2002.04615)
    ├── strain_IPTA.dat                        # IPTA PLIS (Schmitz, arXiv 2002.04615)
    │   # written by Allinone.py: columns (k/k⋆, Ω_total, Ω⁽⁰⁾, Ω⁽¹⁾, Ω⁽²⁾), each with a matching *_settings.json
    ├── OmegaGW_mask_sca_dep_pl_Mono.npy
    ├── OmegaGW_mask_non_sca_dep_pl_Mono.npy
    ├── OmegaGW_mask_sca_dep_tanh_Mono.npy
    ├── OmegaGW_mask_non_sca_dep_tanh_Mono.npy
    ├── OmegaGW_mask_sca_dep_pl_lognormal.npy
    ├── OmegaGW_mask_non_sca_dep_pl_lognormal.npy
    ├── OmegaGW_mask_sca_dep_tanh_lognormal.npy
    ├── OmegaGW_mask_non_sca_dep_tanh_lognormal.npy
    ├── OmegaGW_mask_sca_dep_pl_Gaussian.npy
    ├── OmegaGW_mask_non_sca_dep_pl_Gaussian.npy
    ├── OmegaGW_mask_sca_dep_tanh_Gaussian.npy
    ├── OmegaGW_mask_non_sca_dep_tanh_Gaussian.npy
    ├── OmegaGW_mask_sca_dep_pl_PL_alpha1.npy
    ├── OmegaGW_mask_non_sca_dep_pl_PL_alpha1.npy
    ├── OmegaGW_mask_sca_dep_tanh_PL_alpha1.npy
    ├── OmegaGW_mask_non_sca_dep_tanh_PL_alpha1.npy
    ├── OmegaGW_mask_sca_dep_pl_BPL_alpha1_beta5.npy
    ├── OmegaGW_mask_non_sca_dep_pl_BPL_alpha1_beta5.npy
    ├── OmegaGW_mask_sca_dep_tanh_BPL_alpha1_beta5.npy
    ├── OmegaGW_mask_non_sca_dep_tanh_BPL_alpha1_beta5.npy
    ├── OmegaGW_mask_sca_dep_pl_DBPL_nl2_nm0_nh-3.npy
    ├── OmegaGW_mask_non_sca_dep_pl_DBPL_nl2_nm0_nh-3.npy
    ├── OmegaGW_mask_sca_dep_tanh_DBPL_nl2_nm0_nh-3.npy
    ├── OmegaGW_mask_non_sca_dep_tanh_DBPL_nl2_nm0_nh-3.npy
    ├── OmegaGW_mask_sca_dep_pl_DBPL_nl4_nm-1_nh-4.npy
    ├── OmegaGW_mask_non_sca_dep_pl_DBPL_nl4_nm-1_nh-4.npy
    ├── OmegaGW_mask_sca_dep_tanh_DBPL_nl4_nm-1_nh-4.npy
    ├── OmegaGW_mask_non_sca_dep_tanh_DBPL_nl4_nm-1_nh-4.npy
    ├── OmegaGW_mask_sca_dep_tanh_USR.npy      # USR: tanh running only
    └── OmegaGW_mask_non_sca_dep_tanh_USR.npy
```

### Why the scripts are all in one folder

Unlike Chapters 2–4, the scripts are not split into subfolders, and they should stay together:

- every script does `import fnl_config as cfg`, so `fnl_config.py` must sit next to them;
- `run_all.py` and `convergence_test.py` read `Allinone.py` from their own folder
  (`os.path.join(HERE, "Allinone.py")`), write an edited temporary copy there and run it;
- `make_all_plots.py` runs `Compare_Plots.py`, `shape_statistic.py` and `nfps.py` by file name with
  the working directory set to its own folder.

Moving any of them into a subfolder would break these links, and fixing that would mean editing
code, so the flat layout is kept.

There is no `legacy/` folder: `Allinone.py` still contains the old leading-log running
(`nfform = "log"`) as an option, kept only to reproduce the paper's runs.

## How the stages fit together

All parameters (f̄_NL = 3, n_f = 0.8, k⋆ = 1, the per-source amplitudes and shapes, the k grid, the
f⋆ values that place k⋆ in the LISA or PTA band, and all file paths) live in `fnl_config.py`. Only
`psform` and `nfform` are set at the top of `Allinone.py` (lines 28–29), and `run_all.py`
overrides those for each run without editing the file.

1. **`run_all.py`** (or `Allinone.py` by hand, one source and template at a time). For each source
   and running template, `Allinone.py` computes Ω⁽⁰⁾, Ω⁽¹⁾, Ω⁽²⁾ on 300 log-spaced values of k/k⋆
   from 10⁻⁴ to 10⁴, first with the running weight (`sca_dep`) and then with f = 1
   (`non_sca_dep`), and saves both to `DATA_DIR` as `OmegaGW_mask_*.npy` plus a `_settings.json`.
   Sampling: scrambled Sobol, seed 42, N = 2¹⁸ (Ω⁽⁰⁾) and 2²⁰ (Ω⁽¹⁾, Ω⁽²⁾), a uniform in ln a up to
   a_max = 500 (Ω⁽⁰⁾) or 100 (Ω⁽¹⁾, Ω⁽²⁾), angles on a 64-point (or 8 × 8) midpoint grid.
   `run_all.py` runs 15 combinations: seven sources (DBPL twice, once per parameter set) × {pl,
   tanh}, minus PL running for USR. Logs go to `logs/`. `python run_all.py --quick` does a fast
   test with N_K = 30, saved to `DATA_DIR/quick/`. These are long runs (JAX; overnight on a laptop
   according to the comment at `Allinone.py` line 11).
2. **`check_hierarchy.py`** reads every saved run and prints |Ω⁽¹⁾/Ω⁽⁰⁾| and |Ω⁽²⁾/Ω⁽¹⁾| at the
   peak of the total spectrum, flagging values above 1. This is Table 5.1. No physics is rerun.
3. **`make_all_plots.py`** makes the figures from the saved runs. For each source it runs
   `Compare_Plots.py` (with the source passed in through environment variables), then runs
   `shape_statistic.py` and `nfps.py`. Output from each step goes to `logs/plots_<name>.log`.
4. **`convergence_test.py`** (independent of steps 2–3) reruns `Allinone.py` with a coarse grid
   (N_K = 40) for the reference settings and four variants (seeds 7 and 123, 4× fewer samples,
   doubled a_max), saves them to `DATA_DIR/convergence/<source>/<variant>/`, then plots the ratios
   and prints the table of largest relative changes. Defaults: log-normal and narrow sources,
   power-law running. `--plot` only redoes the comparison from runs already made.
5. **`sobol_vs_random.py`** is standalone and needs no data.

`nfps.py` reads only `fnl_config.py` and can be run at any point.

## Run order

```
python run_all.py              # 1. all Ω_GW runs  (or: python run_all.py --quick  to test first)
python check_hierarchy.py      # 2. Table 5.1
python make_all_plots.py       # 3. Figs. 5.1–5.23 (Compare_Plots → shape_statistic → nfps)
python convergence_test.py     # 4. Figs. 5.25–5.26 and Table 5.2
python sobol_vs_random.py      # 5. Fig. 5.24
```

Before running, set `BASE_DIR`, `LISA_ET_DIR` and `VEC_DM_DIR` in `fnl_config.py` (lines 108–119)
to your own folders and create `DATA_DIR` and `PLOT_DIR`; the scripts save into them but do not
create them (except the `quick/` and `convergence/` subfolders). See ISSUES.md, B10.

Each script can also be run cell by cell (the `# %%` markers work in Spyder and VS Code).

## What each script produces in the thesis

`<tag>` is the source tag from `fnl_config.tag()`: `Mono`, `lognormal`, `Gaussian`, `PL_alpha1`,
`BPL_alpha1_beta5`, `DBPL_nl2_nm0_nh-3`, `DBPL_nl4_nm-1_nh-4`, `USR`. `<nf>` is `pl` or `tanh`; in
two-panel figures the left panel is `pl` and the right panel `tanh`. All figures are saved in
`PLOT_DIR`.

| Thesis item | Script | Output file |
|---|---|---|
| Fig. 5.1, narrow source, decomposition | `Compare_Plots.py` (cells at lines 650, 710) | `FNL_Mono_lisaet_<nf>.png` |
| Fig. 5.2, narrow source, total vs LISA-band detectors | `Compare_Plots.py` (lines 454, 546) | `OmegGW_Mono_lisaet_<nf>.png` |
| Fig. 5.3, narrow source, total vs PTA-band detectors | `Compare_Plots.py` (lines 501, 591) | `OmegGW_Mono_pta_<nf>.png` |
| Fig. 5.4, log-normal, decomposition | `Compare_Plots.py` | `FNL_lognormal_lisaet_<nf>.png` |
| Fig. 5.5, log-normal, total | `Compare_Plots.py` | `OmegGW_lognormal_lisaet_<nf>.png` |
| Fig. 5.6, USR, decomposition (tanh only) | `Compare_Plots.py` | `FNL_USR_lisaet_tanh.png` |
| Fig. 5.7, USR, total (tanh only) | `Compare_Plots.py` | `OmegGW_USR_lisaet_tanh.png` |
| Fig. 5.8, Gaussian bump P(k) | `nfps.py` (loop at line 318) | `PS_Gaussian.png` |
| Fig. 5.9, Gaussian bump, decomposition | `Compare_Plots.py` | `FNL_Gaussian_lisaet_<nf>.png` |
| Fig. 5.10, Gaussian bump, total | `Compare_Plots.py` | `OmegGW_Gaussian_lisaet_<nf>.png` |
| Fig. 5.11, PL with cutoff P(k) | `nfps.py` | `PS_PL.png` |
| Fig. 5.12, PL with cutoff, decomposition | `Compare_Plots.py` | `FNL_PL_alpha1_lisaet_<nf>.png` |
| Fig. 5.13, PL with cutoff, total | `Compare_Plots.py` | `OmegGW_PL_alpha1_lisaet_<nf>.png` |
| Fig. 5.14, BPL P(k) | `nfps.py` | `PS_BPL.png` |
| Fig. 5.15, BPL, decomposition | `Compare_Plots.py` | `FNL_BPL_alpha1_beta5_lisaet_<nf>.png` |
| Fig. 5.16, BPL, total | `Compare_Plots.py` | `OmegGW_BPL_alpha1_beta5_lisaet_<nf>.png` |
| Fig. 5.17 left, DBPL (2, 0, −3) P(k) | `nfps.py` (cell at line 341) | `PS_DBPL_nl2_nm0_nh-3.png` |
| Fig. 5.17 right, DBPL (4, −1, −4) P(k) | `nfps.py` with the DBPL entry of `fnl_config.PS_PARAMS` switched to the commented-out (4, −1, −4) set (ISSUES B4) | `PS_DBPL_nl4_nm-1_nh-4.png` |
| Fig. 5.18, DBPL (2, 0, −3), decomposition | `Compare_Plots.py` | `FNL_DBPL_nl2_nm0_nh-3_lisaet_<nf>.png` |
| Fig. 5.19, DBPL (2, 0, −3), total | `Compare_Plots.py` | `OmegGW_DBPL_nl2_nm0_nh-3_lisaet_<nf>.png` |
| Fig. 5.20, DBPL (4, −1, −4), decomposition | `Compare_Plots.py` | `FNL_DBPL_nl4_nm-1_nh-4_lisaet_<nf>.png` |
| Fig. 5.21, DBPL (4, −1, −4), total | `Compare_Plots.py` | `OmegGW_DBPL_nl4_nm-1_nh-4_lisaet_<nf>.png` |
| Fig. 5.22, S(k): narrow, log-normal, DBPL (2, 0, −3) | `shape_statistic.py` | `shape_statistic_1.pdf` |
| Fig. 5.23, S(k): Gaussian, PL with cutoff, BPL | `shape_statistic.py` | `shape_statistic_2.pdf` |
| Fig. 5.24, pseudo-random vs Sobol points | `sobol_vs_random.py` | `sobol_vs_random.pdf` (and `.png`), in the working directory |
| Fig. 5.25, convergence, log-normal | `convergence_test.py` | `convergence_lognormal.pdf` |
| Fig. 5.26, convergence, narrow source | `convergence_test.py` | `convergence_Mono.pdf` |
| Table 5.1, ratios of successive orders | `check_hierarchy.py` | printed to the terminal |
| Table 5.2, largest relative changes | `convergence_test.py` | printed to the terminal (left half of the table, "peak region") |
| Validation Ω⁽⁰⁾_GW,c/A² = 0.82225 (Sec. 5.5) | probably read off the plateau of the USR run of `Allinone.py`; there is no separate script for it | none |

`Compare_Plots.py` also writes `OmegGW_<tag>_pta_<nf>.png` for every source; only the narrow
source's are in the thesis (Fig. 5.3). `nfps.py` also writes `nf_vs_k.png` (f²_PL and f²_tanh)
and `PS_lognormal.png`, `PS_USR.png`, `PS_Mono.png`, `PS_DBPL.png`, which are not in the thesis.
`Allinone.py` shows quick-look plots but does not save them (save lines commented out).

## Parameters (Secs. 5.3–5.5)

| Quantity | Value in the code | Where | In the text |
|---|---|---|---|
| f̄_NL | 3 | `fnl_config.FNL` | 3 (Sec. 5.4, Table 5.1) |
| n_f | 0.8 | `fnl_config.N_F`, and `PS_PARAMS["USR"]["n_f"]` | 0.8 |
| k⋆ | 1 (units of 10¹⁴ Mpc⁻¹) | `fnl_config.K_STAR` | k⋆ |
| k grid | 300 points, 10⁻⁴ to 10⁴ | `N_K`, `K_RANGE` | same (Sec. 5.5) |
| Narrow source | A_R = 10⁻³, σ_δ = 0.2 | `PS_PARAMS["Mono"]`, `ddg` in `Allinone.py` line 88 | eq. (5.30) |
| Log-normal | A_r = 10⁻³, σ = 0.8 | `PS_PARAMS["lognormal"]` | eq. (5.31) |
| USR | A_s = 10⁻¹¹, Π₀ = 1000 | `PS_PARAMS["USR"]` | eqs. (5.32–5.33) |
| Gaussian bump | A_r = 10⁻³, σ = 0.8 | `PS_PARAMS["Gaussian"]` | eq. (5.34) |
| PL with cutoff | A_r = 5×10⁻⁴, α = 1 | `PS_PARAMS["PL"]` | eq. (5.35) |
| BPL | A_r = 10⁻³, α = 1, β = 5 | `PS_PARAMS["BPL"]` | eq. (5.36) |
| DBPL | A_r = 5×10⁻⁴, (2, 0, −3) and A_r = 10⁻³, (4, −1, −4); k_l = 1, k_h = 10 | `run_all.py` lines 44–45 | eq. (5.37) |
| QMC samples | 2¹⁸ (Ω⁽⁰⁾), 2²⁰ (Ω⁽¹⁾, Ω⁽²⁾), seed 42 | `Allinone.py` lines 330, 419, 521 | same (Sec. 5.5) |
| a_max | 500 (Ω⁽⁰⁾), 100 (Ω⁽¹⁾, Ω⁽²⁾) | `u_bounds` in `Allinone.py` | same |
| Angular grid | 64 points; 8 × 8 | `Allinone.py` lines 309–312 | same |
| Redshift factor | 2.9×10⁻⁵ | `Compare_Plots.py` line 22 | eq. (5.28) (ISSUES A2, A3) |
| f⋆ (LISA band) | 10⁻² Hz narrow, 3×10⁻³ Hz BPL, 10⁻³ Hz otherwise | `fnl_config.FSTAR` | 10⁻² Hz (Fig. 5.1), 10⁻³ Hz (Figs. 5.4, 5.6, Sec. 5.4.5) |
| f⋆ (PTA band) | 4×10⁻⁹ Hz narrow | `fnl_config.FSTAR` | not stated (Fig. 5.3) |
| h for SKA, IPTA, LIGO, μAres | 0.68 | `Compare_Plots.py` line 273 | 0.67 (Sec. 5.4) (ISSUES A1) |
| Precision | float32 (`USE_X64 = False`) | `Allinone.py` line 12 | not stated (ISSUES A6) |

## Requirements

Python 3 with:

- `numpy`
- `scipy` (1.10 or later: `Compare_Plots.py` imports `make_smoothing_spline`)
- `matplotlib`
- `jax` (CPU is enough; only `Allinone.py` and the scripts that run it)
- `matplotlib-label-lines` (imported as `labellines` by `Allinone.py` and `Compare_Plots.py`; not
  actually used, but the import must succeed)

Install with `pip install -r requirements.txt`.

## Data files

See [data/README.md](data/README.md). The detector curves are read from the paths in
`fnl_config.EXTERNAL_DATA`, not from `data/`; the Ω_GW runs are written to and read from
`fnl_config.DATA_DIR`.

## Files referenced but not included

- `cosmo_redshift.py`: mentioned in comments in `fnl_config.py` (lines 82, 180), `Allinone.py`
  (line 837), `shape_statistic.py` (line 19) and a commented-out import in `Compare_Plots.py`
  (line 8). Nothing imports it, so the scripts run without it; the redshift factor actually used is
  the constant 2.9×10⁻⁵ in `Compare_Plots.py`.
- `tune_amplitude.py`: mentioned in a comment in `fnl_config.py` (line 85). Not needed to run
  anything.

Either add them to the repository or remove the references (ISSUES.md, B6).

## Files the scripts create in this folder

`run_all.py`, `convergence_test.py` and `make_all_plots.py` write a `logs/` folder here, and the
first two write temporary `_tmp_run_*.py` / `_tmp_conv_*.py` files that are deleted after each
run. `Allinone.py` writes `.fnl_last_run.json` in `BASE_DIR`. None of these belong in the
repository; add `logs/` and `_tmp_*.py` to `.gitignore`.

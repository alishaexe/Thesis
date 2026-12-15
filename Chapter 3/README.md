# Chapter 3: Gravitational Waves and Vector Dark Matter

Code for Chapter 3 of the thesis: the numerical transfer function of the longitudinal vector
mode in radiation domination, its comparison with the new analytical transfer functions
(Sec. 3.2.3), and the comparison of the induced GW spectrum with PTA, SKA, PIXIE and CMB
sensitivities for the three benchmark cases (Sec. 3.4).

The scripts are kept exactly as they were used for the thesis. Known problems are logged in
[ISSUES.md](ISSUES.md) and will be addressed after the viva.

## Layout

```
ch3/
├── README.md
├── ISSUES.md
├── requirements.txt
├── data/                          # input data files (see data/README.md)
│   ├── ps2.npy                    # numerical spectrum x⋆²|T|² (written by transfer_plot.py)
│   ├── PS.npy                     # earlier version of ps2.npy
│   ├── jaxOmeg.npy                # numerical Ω_GW profile; column 0 is the x⋆ grid
│   ├── sensitivity_curves_NG15yr_fullPTA.txt   # NANOGrav 15-yr sensitivity curve
│   ├── strain_SKA.dat             # SKA PLIS curve (Schmitz, arXiv 2002.04615)
│   └── strain_IPTA.dat            # IPTA PLIS curve (Schmitz, arXiv 2002.04615)
├── transfer_function/
│   ├── transfer_plot.py           # solves the ODE (3.21), writes ps2.npy; Figs. 3.1 (left), 3.2
│   └── CompareTransfer.py         # loads ps2.npy; Fig. 3.1 (left and right)
├── gw_spectrum/
│   ├── JaxIntegration.py          # integrates eq. (3.62)/(3.64) for Ω_GW, writes jaxOmeg; Fig. 3.3
│   └── OmegGW_NoComps.py          # fit (3.65) for Cases 1–3 over detector curves; Figs. 3.4–3.6
└── legacy/
    └── Integration.py             # early NumPy version of the Ω_GW integral (3.62)/(3.64)
```

## How the stages fit together

1. **`transfer_function/transfer_plot.py`** is the computation. It integrates eq. (3.21)
   from y_in = 10⁻³ to y_fin = 55 for 500 values of x⋆ between 10⁻³ and 500, and saves
   x⋆²|T(y_fin)|² to `datafiles/ps2.npy`. This takes about 7 minutes. The rest of the
   script plots the result against the fitting function (3.23) and compares single
   transfer functions T(y) with the analytical approximation.
2. **`transfer_function/CompareTransfer.py`** only makes plots. It loads `ps2.npy` and
   compares it with the fitting function (3.23) and with the analytical transfer
   functions of Sec. 3.2.3. It is quick to re-run.
3. **`gw_spectrum/JaxIntegration.py`** computes the GW energy density. It uses the
   analytical transfer functions of Sec. 3.2.3 (it does not need stage 1's output), does the
   time integral (3.58) with the trapezoid rule, and sums eq. (3.62) over a grid in t and s
   with JAX `vmap`. The result (x⋆, Ω_GW) is what `jaxOmeg.npy` holds; the save line is
   commented out and points to `jaxOmeg3.npy`. The later cells reload `jaxOmeg.npy`, compare
   it with the Ω_GW data table (the "Numerical" curve, halved), and fit the broken power law
   (3.65), which makes Fig. 3.3.
4. **`gw_spectrum/OmegGW_NoComps.py`** only makes plots. It uses the x⋆ grid
   from `jaxOmeg.npy` and the fit (3.65), rescales it for each case (σ₀ and f⋆), and plots it
   over the detector sensitivity curves.

`legacy/Integration.py` is an earlier NumPy version of `JaxIntegration.py` (Riemann sums,
x⋆ from 0.2 to 300). It does not run top to bottom as it stands (ISSUES.md, C1) and is kept
as a record only.

## What each script produces in the thesis

| Thesis item | Script | Output file (as named in the script) |
|---|---|---|
| Fig. 3.1 left, numerical x⋆²\|T\|² vs fitting function (3.23) | `transfer_function/transfer_plot.py` (cell at line 80), also `CompareTransfer.py` (line 41) | `Plots/numeric_fitfunc.png` (save line commented out) |
| Fig. 3.1 right, numerical vs analytical spectrum | `transfer_function/CompareTransfer.py` (line 117) | `numeric_analytic.png` (commented out) |
| Fig. 3.2 left, T(y) for x⋆ = 20.3 | `transfer_function/transfer_plot.py` (line 224) | `Tfunc1.png` (commented out) |
| Fig. 3.2 right, T(y) for x⋆ = 0.01 | `transfer_function/transfer_plot.py` (line 246) | `Tfunc2.png` (commented out) |
| Fig. 3.3, Ω_GW profile and fit (3.65) | `gw_spectrum/JaxIntegration.py` (cell at line 364; earlier version: `legacy/Integration.py`) | `Plots/analytical fit.png` (commented out) |
| `jaxOmeg.npy` (Ω_GW on an x⋆ grid) | `gw_spectrum/JaxIntegration.py` (line 236) | `jaxOmeg3.npy` (commented out) |
| Fig. 3.4, Case 1 (f⋆ = 1.5e-10 Hz) vs NANOGrav, SKA, IPTA | `gw_spectrum/OmegGW_NoComps.py` (line 115) | `plots/OverlayOmegGW_skanano1.png` (commented out) |
| Fig. 3.5, Case 2 (f⋆ = 1.5e-13 Hz) vs NANOGrav, SKA, IPTA, superPIXIE | `gw_spectrum/OmegGW_NoComps.py` (line 204) | `plots/OverlayOmegGW_skanano2.png` (commented out) |
| Fig. 3.6, Case 3 (f⋆ = 1e-18 Hz) vs CMB | `gw_spectrum/OmegGW_NoComps.py` (line 289) | `plots/OverlayOmegGW_skanano3.png` (commented out) |

The other cells in `transfer_plot.py` (x⋆ = 1.5 and 20, the GT approximation at x⋆ = 0.1,
the "Marco" comparison) are checks that do not appear in the thesis.

## Benchmark cases (Sec. 3.4)

| Case | f⋆ (Hz) | σ₀ in the code | σ₀ in the text | Compared with |
|---|---|---|---|---|
| 1 | 1.5e-10 | 1.6e7 | 1.4e7 (eq. 3.73) | NANOGrav, SKA, IPTA |
| 2 | 1.5e-13 | 1.4e10 | 1.4e10 (eq. 3.75) | NANOGrav, SKA, IPTA, superPIXIE |
| 3 | 1e-18 | 1.6e6 | not given | CMB |

All cases take H_I/M_Pl = 10⁻⁶ (the `(1e-6)**4` in `yfact`) and h = 0.68. See ISSUES.md for
the Case 1 σ₀ and the value of h.

## Requirements

Python 3 with:

- `numpy`
- `scipy`
- `matplotlib`
- `matplotlib-label-lines` (imported as `labellines`; only for `OmegGW_NoComps.py`)
- `jax` (only for `JaxIntegration.py`)
- `joblib` (only for `legacy/Integration.py`)

`legacy/Integration.py` also imports `scipy.misc.derivative`, `quadrature` and `romberg`,
which were removed from SciPy (1.12 and 1.15), so it needs an older SciPy to import at all.

Install with `pip install -r requirements.txt`.

## Data files

See [data/README.md](data/README.md) for what each file is, where it comes from and which
script reads it.

| Needed by | Files |
|---|---|
| `transfer_plot.py` | none (it writes `ps2.npy`) |
| `CompareTransfer.py` | `PS.npy`, `ps2.npy` |
| `JaxIntegration.py` | `jaxOmeg.npy` (read back after the computation; the Ω_GW data table is in the script) |
| `OmegGW_NoComps.py` | `jaxOmeg.npy`, `sensitivity_curves_NG15yr_fullPTA.txt`, `strain_SKA.dat`, `strain_IPTA.dat` |

The scripts still read from hard-coded paths, some relative to a `datafiles/` folder and some
absolute paths on the author's machine, not from `data/`. To run them, copy the files to those
paths or edit the paths locally. This is logged in ISSUES.md.

## Running

Each script is standalone and can be run with `python <script>.py` or cell by cell (the `#%%`
markers work in Spyder and VS Code). Run times:

- `transfer_plot.py`: about 7 minutes for the ODE solve (500 Radau integrations), then a few
  seconds of plotting.
- `JaxIntegration.py`: minutes for the integral (the script notes about 8 minutes with 7000
  points per time integral and 200 x⋆ values); the settings in the file are 101 x⋆ values and
  a 16 × 16 (t, s) grid.
- `CompareTransfer.py`, `OmegGW_NoComps.py`: seconds.

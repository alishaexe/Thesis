# Chapter 4: Gravitational Waves from Inflationary Magnetogenesis

Code for Chapter 4 of the thesis: the scale profile Π(κ) of the magnetic field spectrum and its
spectral index n_B (eqs. 4.42–4.46), and the gravitational wave background it induces
(eqs. 4.82–4.83), compared with LISA and pulsar timing sensitivities (Sec. 4.3).

The scripts are kept exactly as they were used for the thesis, byte for byte. Known problems are
logged in [ISSUES.md](ISSUES.md) and will be addressed after the viva.

## Layout

```
ch4/
├── README.md
├── ISSUES.md
├── requirements.txt
├── data/                     # input data files (see data/README.md)
├── magnetic_spectrum/
│   ├── plotmag1.py           # Π(κ) and n_B(κ) for Π₀ = 10⁶; Fig. 4.1 (left and right)
│   └── PLfit.py              # power-law fit to the growth of Π(κ); check of n_B ≈ 4.75, no thesis figure
└── gw_spectrum/
    ├── plotOGW.py            # Ω_GW(f/f⋆) from eq. (4.82) with the tangent fit; Fig. 4.2
    └── plotOGWv3.py          # the same Ω_GW placed at f⋆ = 0.1 Hz and 5e-8 Hz over detector curves; Fig. 4.3
```

There is no `legacy/` folder for this chapter. `plotOGWv3.py` is a later version of `plotOGW.py`,
but both make figures in the thesis (Fig. 4.2 and Fig. 4.3 respectively), so both are kept as
current code.

## How the stages fit together

1. **`magnetic_spectrum/plotmag1.py`** builds Π(κ) of eq. (4.43) symbolically with SymPy, sets
   Π₀ = 10⁶, plots it on a log-log axis, then differentiates log Π to get n_B(κ) = κ d log Π/dκ
   (eq. 4.46) and plots it for 0.1 < κ < 3. Runs in seconds.
2. **`magnetic_spectrum/PLfit.py`** evaluates the same Π(κ) (Π₀ = 10⁶) on 10⁶ points, fits
   A κ^B between κ = 10⁻² and 1, and draws a hand-placed line 5×10¹⁰ κ^4.76 over
   0.4 < κ < 5. It supports the statement that the growth reaches n_B ≈ 4.75, but none of its
   plots is in the thesis (the save line for `fittedPL.png` is commented out).
3. **`gw_spectrum/plotOGW.py`** computes Ω_GW from eq. (4.82): a triple loop over 300 values of
   f/f⋆ from 10⁻³ to 200 and a 100 × 75 grid in (t, s), with Π₀ = 7×10⁷, x⋆ = 10⁻⁴,
   Π(κ) set to 0 for κ ≥ 50, and the overall prefactor fixed by hand. It then fits a line in
   log-log space for 1.5×10⁻³ < f/f⋆ < 3×10⁻² (the "Tangent ∝ f^8.64" in Fig. 4.2). The plain
   Python loop takes a few minutes.
4. **`gw_spectrum/plotOGWv3.py`** repeats the same calculation (same grids and Π₀, prefactor
   2×10⁻⁴⁸ instead of 2.7×10⁻⁴⁸, see ISSUES.md A2) without the tangent, and plots it at
   f⋆ = 0.1 Hz against the LISA nominal and BPLS curves, and at f⋆ = 5×10⁻⁸ Hz against
   NANOGrav, SKA and IPTA. Also a few minutes.

The two `gw_spectrum` scripts are independent: each recomputes Ω_GW; neither saves it to a file.

## What each script produces in the thesis

Line numbers are as shown in an editor (see the note on line endings below).

| Thesis item | Script | Output file (as named in the script) |
|---|---|---|
| Fig. 4.1 left, Π(κ) for Π₀ = 10⁶ | `magnetic_spectrum/plotmag1.py` (cell at line 32) | `~/Documents/Magnetogenesis/Plots/plotpik.pdf` |
| Fig. 4.1 right, n_B(κ) for 0.1 < κ < 3 | `magnetic_spectrum/plotmag1.py` (cell at line 61) | `~/Documents/Magnetogenesis/Plots/plotnb.pdf` |
| Fig. 4.2, Ω_GW(f/f⋆) with tangent ∝ f^8.64 | `gw_spectrum/plotOGW.py` (cell at line 112) | `~/Documents/Magnetogenesis/Plots/plotOGW1.pdf` |
| Fig. 4.3 left, f⋆ = 0.1 Hz vs LISA nominal and LISA BPLS | `gw_spectrum/plotOGWv3.py` (cell at line 194) | `/Users/alisha/Documents/Magnetogenesis/Plots/plotOGW12.png` |
| Fig. 4.3 right, f⋆ = 5×10⁻⁸ Hz vs NANOGrav, SKA, IPTA | `gw_spectrum/plotOGWv3.py` (cell at line 265) | `/Users/alisha/Documents/Magnetogenesis/Plots/plotOGW13.png` |
| n_B^max ≈ 4.75 (text and Fig. 4.1 caption) | `magnetic_spectrum/PLfit.py` (check only) and `plotmag1.py` | `fittedPL.png` (commented out) |

## Parameters (Sec. 4.2–4.3)

| Quantity | Value in the code | Where | In the text |
|---|---|---|---|
| Π₀ for Π(κ), n_B | 10⁶ | `plotmag1.py`, `PLfit.py` | 10⁶ (Fig. 4.1 caption) |
| Π₀ for Ω_GW | 7×10⁷ | `plotOGW.py`, `plotOGWv3.py` | 7×10⁷ (Sec. 4.3) |
| x⋆ = τ_R/τ₁ | 10⁻⁴ (the `1e-4` in `f5`) | both `gw_spectrum` scripts | 10⁻⁴ |
| UV cut | Π(κ) = 0 for κ ≥ 50 | both `gw_spectrum` scripts | κ > 50 |
| Prefactor [...] of eq. (4.82) | 2.7×10⁻⁴⁸ (Fig. 4.2), 2×10⁻⁴⁸ (Fig. 4.3) | `plotOGW.py` line 93, `plotOGWv3.py` line 125 | ≃ 2×10⁻⁴⁸ |
| f⋆ | 0.1 Hz and 5×10⁻⁸ Hz | `plotOGWv3.py` lines 197, 265 | same (Fig. 4.3 caption) |
| h for SKA/IPTA | 0.68 | `plotOGWv3.py` line 239 | not stated; Chapter 2 uses 0.67 |

`HI = 1e-6`, `h0 = 0.67` and `ORD` are defined in both `gw_spectrum` scripts but not used.

## Requirements

Python 3 with:

- `numpy`
- `scipy`
- `matplotlib`
- `sympy` (only for `plotmag1.py`)
- `matplotlib-label-lines` (imported as `labellines`; only for `plotOGWv3.py`)

Install with `pip install -r requirements.txt`.

## Data files

See [data/README.md](data/README.md). Only `plotOGWv3.py` reads data files: two LISA curves made
in Chapter 2 and the three PTA/SKA curves also used in Chapter 3. The scripts read them from
absolute paths on the author's machine, not from `data/`.

## Running

Each script is standalone and can be run with `python <script>.py` or cell by cell (the `#%%`
markers work in Spyder and VS Code). The `magnetic_spectrum` scripts take seconds; the
`gw_spectrum` scripts take a few minutes each for the Ω_GW loop.

`plotmag1.py` and `plotOGW.py` create `~/Documents/Magnetogenesis/Plots` if it does not exist
and save their figures there.

### Note on line endings

`plotmag1.py` and `plotOGWv3.py` use old Mac line endings (CR only), while `PLfit.py` and
`plotOGW.py` use Unix line endings (LF). Python reads both, and editors such as Spyder and VS Code
display them normally, but GitHub and `git diff` may show the CR-only files as a single line.
They have been left as they are (ISSUES.md, B1).

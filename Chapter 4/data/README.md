# Data files for Chapter 4

Only `gw_spectrum/plotOGWv3.py` (Fig. 4.3) reads data files. None of them is new to this chapter:
the LISA curves were made in Chapter 2 and the PTA/SKA curves are the ones used in Chapter 3.
The files themselves are not in this folder yet; copy them in from the Chapter 2 and Chapter 3
data, or link to those folders.

## Files

| File | What it is | Plotted as | Path in the script |
|---|---|---|---|
| `BPLS_lisa.npy` | LISA-only broken power-law integrated sensitivity (BPLS) curve, columns (f in Hz, Ω). Made from the cluster output `lisa.txt` (h²Ω) divided by 0.67², by the commented-out block at the end of Chapter 2's `benchmark_spectra/PhaseTransitions.py` (line 265). The script keeps rows with Ω < 10⁻⁵. | "LISA BPLS", green, Fig. 4.3 left | `/Users/alisha/Documents/LISA_ET/Datafiles/BPLS/BPLS_lisa.npy` |
| `lisanom.npy` | LISA nominal sensitivity as Ω(f), columns (f in Hz, Ω), from `Ohms(f)` in Chapter 2's `benchmark_spectra/PhaseTransitions.py` (save line 143, commented out). | "LISA nominal", black dashed, Fig. 4.3 left | `/Users/alisha/Documents/LISA_ET/Datafiles/lisanom.npy` |
| `sensitivity_curves_NG15yr_fullPTA.txt` | NANOGrav 15-year sensitivity curve, comma-separated with one header row; columns f (Hz), h_c, S_eff, Ω_GW (computed with H₀ = 67.4 km/s/Mpc). Column 3 is plotted as it is. | "NANOGrav", indigo, Fig. 4.3 right | `/Users/alisha/Documents/Vec_DM/datafiles/sensitivity_curves_NG15yr_fullPTA.txt` |
| `strain_SKA.dat` | SKA power-law integrated sensitivity curve, 10 header rows; columns log₁₀ f (Hz), log₁₀ h²Ω. The script divides by 0.68² to get Ω. | "SKA", black, Fig. 4.3 right | `/Users/alisha/Documents/Vec_DM/datafiles/strain_SKA.dat` |
| `strain_IPTA.dat` | IPTA power-law integrated sensitivity curve, same format as `strain_SKA.dat`, also divided by 0.68². | "IPTA", red, Fig. 4.3 right | `/Users/alisha/Documents/Vec_DM/datafiles/strain_IPTA.dat` |

Chapter 2's `data/README.md` does not list `BPLS_lisa.npy` or `lisanom.npy` (Chapter 2 plots the
combined LISA+ET curve, `BPLS.npy`), so these two need adding to the Chapter 2 data or keeping here.

The scripts still read from the paths in the last column, not from this folder. Until the paths
are updated (ISSUES.md, B2), copy the files to those locations or edit the paths locally.

## Sources

- `BPLS_lisa.npy`, `lisanom.npy`: computed for this thesis (Chapter 2). The Fig. 4.3 caption cites
  refs. [2, 3] for them.
- `strain_SKA.dat`, `strain_IPTA.dat`: K. Schmitz, *New sensitivity curves for
  gravitational-wave signals from cosmological phase transitions*, JHEP 01 (2021) 097,
  [arXiv:2002.04615](https://arxiv.org/abs/2002.04615) (ref. [1] in the thesis).
- `sensitivity_curves_NG15yr_fullPTA.txt`: NANOGrav 15-year data set (Agazie et al. 2023). Add the
  exact citation and download link before making the repository public.

Before making the repository public, check that the NANOGrav and Schmitz files can be
redistributed; otherwise link to them instead of including them.

## Files not needed

`plotmag1.py`, `PLfit.py` and `plotOGW.py` read no data files. Ω_GW is recomputed by each
`gw_spectrum` script and never saved.

## Outputs written by the scripts

| File | Written by |
|---|---|
| `plotpik.pdf`, `plotnb.pdf` | `plotmag1.py`, into `~/Documents/Magnetogenesis/Plots/` |
| `plotOGW1.pdf` | `plotOGW.py`, into `~/Documents/Magnetogenesis/Plots/` |
| `plotOGW12.png`, `plotOGW13.png` | `plotOGWv3.py`, into `/Users/alisha/Documents/Magnetogenesis/Plots/` |
| `fittedPL.png` | `PLfit.py` (save lines commented out) |

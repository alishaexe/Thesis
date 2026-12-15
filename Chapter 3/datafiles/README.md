# Data files for Chapter 3

## Files in this folder

| File | What it is | Used by | Path in the script |
|---|---|---|---|
| `ps2.npy` | Numerical longitudinal mode spectrum x⋆²\|T(y_fin = 55)\|² on 500 log-spaced x⋆ values from 10⁻³ to 500. Plotted in Fig. 3.1. | written by `transfer_plot.py`; read by `CompareTransfer.py` | `datafiles/ps2.npy` (written, relative); `/Users/alisha/Documents/Vec_DM/datafiles/ps2.npy` (read) |
| `PS.npy` | Earlier version of the same array. `CompareTransfer.py` loads it but immediately replaces it with `ps2.npy`. | `CompareTransfer.py` (loaded, not used); `transfer_plot.py` (commented out) | `/Users/alisha/Documents/Vec_DM/datafiles/PS.npy` |
| `jaxOmeg.npy` | Numerical Ω_GW profile from eq. (3.64), divided by σ₀²H_I⁴/M_Pl⁴; column 0 is x⋆ = f/f⋆, column 1 is Ω_GW. Computed by `JaxIntegration.py` (its save line now writes `jaxOmeg3.npy` and is commented out). `JaxIntegration.py` plots it in Fig. 3.3; `OmegGW_NoComps.py` only uses column 0, as the x⋆ grid for the fit (3.65). | `JaxIntegration.py`, `OmegGW_NoComps.py` | `/Users/alisha/Documents/Vec_DM/datafiles/jaxOmeg.npy` (`JaxIntegration.py`); `datafiles/jaxOmeg.npy` (`OmegGW_NoComps.py`) |
| `sensitivity_curves_NG15yr_fullPTA.txt` | NANOGrav 15-year sensitivity curve, comma-separated with one header row; columns f (Hz), h_c, S_eff, Ω_GW (computed with H₀ = 67.4 km/s/Mpc). Plotted in Figs. 3.4 and 3.5. | `OmegGW_NoComps.py` | `/Users/alisha/Documents/Vec_DM/datafiles/sensitivity_curves_NG15yr_fullPTA.txt` |
| `strain_SKA.dat` | SKA power-law integrated sensitivity curve, 10 header rows; columns log₁₀ f (Hz), log₁₀ h²Ω. Plotted in Figs. 3.4 and 3.5. | `OmegGW_NoComps.py` | `/Users/alisha/Documents/Vec_DM/datafiles/strain_SKA.dat` |
| `strain_IPTA.dat` | IPTA power-law integrated sensitivity curve, same format as `strain_SKA.dat`. Plotted in Figs. 3.4 and 3.5. | `OmegGW_NoComps.py` | `/Users/alisha/Documents/Vec_DM/datafiles/strain_IPTA.dat` |

The scripts still read from the paths in the last column, not from this folder. Until the paths
are updated (ISSUES.md, B1), copy the files to those locations or edit the paths locally.

## Sources

- `strain_SKA.dat`, `strain_IPTA.dat`: K. Schmitz, *New sensitivity curves for
  gravitational-wave signals from cosmological phase transitions*, JHEP 01 (2021) 097,
  [arXiv:2002.04615](https://arxiv.org/abs/2002.04615) (ref. [1] in the thesis). The curves
  are distributed with the paper's data release on Zenodo.
- `sensitivity_curves_NG15yr_fullPTA.txt`: NANOGrav 15-year data set, sensitivity curves
  released with the 15-year gravitational-wave background papers (Agazie et al. 2023). Add the
  exact citation and download link before making the repository public.
- `ps2.npy`, `PS.npy`, `jaxOmeg.npy`: computed for this thesis.
- The Ω_GW data table typed into `JaxIntegration.py` and `OmegGW_NoComps.py` (x⋆ from 0.2 to
  1300) is from a collaborator's (Gianmassimo's) calculation. It is the "Numerical" curve in
  Fig. 3.3. Record where it came from (for example a Mathematica notebook) before publishing.

Before making the repository public, check the licences of the NANOGrav and Schmitz files
allow redistribution; otherwise link to them instead of including them.

## Not in a file

The superPIXIE (Ω = 10⁻⁹ for 10⁻¹⁵ to 10⁻¹¹ Hz) and CMB (Ω = 10⁻¹⁶ for 10⁻¹⁸ to 10⁻¹⁶ Hz)
regions in Figs. 3.5 and 3.6 are drawn as flat lines inside `OmegGW_NoComps.py`
(`pixie()` and `cmb()`), not loaded from data.

## Outputs written by the scripts

| File | Written by |
|---|---|
| `datafiles/ps2.npy` | `transfer_plot.py` (overwrites any existing copy on every run) |
| `*.png` figures | all three scripts; every `savefig` line is commented out |

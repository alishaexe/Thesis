# Data files for Chapter 2

## Files in this folder

| File | What it is | Used by | Path in the script |
|---|---|---|---|
| `Rtab.dat` | LISA numerical response: columns f (Hz), r1 (auto-correlation), r2 (cross-correlation). Used for the numerical LISA curve in Fig. 2.2. | `Sensitivity_curves.py`; also loaded (but not used) by `BPLSsen.py`, `CosmicStrings.py`, `PhaseTransitions.py`, `Inflation.py` | `Rtab.dat` (working directory) |
| `ciao4.dat` | ET sensitivity table; column 0 is f (Hz), column 3 is the strain ASD used for the numerical ET-D curve in Fig. 2.2. | `Sensitivity_curves.py`; also loaded (but not used) by `BPLSsen.py`, `CosmicStrings.py`, `PhaseTransitions.py`, `Inflation.py` | `ciao4.dat` (working directory) |
| `PLS.npy` | Combined LISA+ET power-law integrated sensitivity (PLS) curve, columns (ln f, ln Ω). Plotted in Fig. 2.4. | `CosmicStrings.py` | `/Users/alisha/Documents/LISA_ET/PLS.npy` |
| `combo.txt` | Combined broken power-law integrated sensitivity (BPLS) curve as computed on the cluster, columns (f, h²Ω). Source of `BPLS.npy`. | `CosmicStrings.py` (loaded, plot line commented out); conversion block at the end of `PhaseTransitions.py` (commented out) | `/Users/alisha/Documents/LISA_ET/combo.txt` |
| `BPLS.npy` | `combo.txt` divided by 0.67², i.e. columns (f, Ω). Plotted in Fig. 2.6. | `PhaseTransitions.py` | `/Users/alisha/Documents/LISA_ET/Datafiles/BPLS/BPLS.npy` |
| `PLS_combined.npy` | Combined PLS curve. | `PhaseTransitions.py` (loaded, plot line commented out) | `/Users/alisha/Documents/LISA_ET/Datafiles/PLS/PLS_combined.npy` |
| `combo-lnls.txt` | Combined log-normal integrated sensitivity (LNS) curve as computed on the cluster, columns (f, h²Ω); the script divides by 0.67². Plotted in Fig. 2.8. | `Inflation.py` | `/Users/alisha/Documents/LISA_ET/Datafiles/LogNS/combo-lnls.txt` |

`combo.txt` and `combo-lnls.txt` were computed by a collaborator on a cluster, running
`BPLSsen.py` (probably) and `LogNormalSensitivityCurves.py`, and output h²Ω.

`SNR.py` and `fisher_all.py` need no data files.

The scripts still read from the paths in the last column, not from this folder. Until the paths
are updated (ISSUES.md, B6), copy the files to those locations or edit the paths locally.

Before making the repository public, check that `Rtab.dat` and `ciao4.dat` can be
redistributed, and cite their original sources here.

## Not included

| File | Why |
|---|---|
| `ftablisa.npy` | Only used by `legacy/BrokenPowerLawSensitivityCurves.py`. |
| `et.txt`, `lisa.txt`, LISA-only and ET-only LNS files | Single-detector cluster outputs; only referenced in commented-out code. |

## Outputs written by the scripts

| File | Written by |
|---|---|
| `LISA_PLS.npy` | `Sensitivity_curves.py` |
| `FtabLISA.npy`, `FtabET.npy`, `Ftabcomb.npy` | `BPLSsen.py` (save lines commented out) |
| `Ftab4.npy`, `Atab4.npy`, `Amin4.npy` | `legacy/BrokenPowerLawSensitivityCurves.py` (working directory) |
| `logns.npy` | `Inflation.py` |
| `FISHER_*.png` | `fisher_all.py` |
| `*.png` figures | the plotting scripts, into `/Users/alisha/Documents/LISA_ET/Sensitivity Curves/` |

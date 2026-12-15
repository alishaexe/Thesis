# Chapter 2: The Synergies of LISA and ET

Code for Chapter 2 of the thesis: nominal and integrated sensitivity curves for LISA and the
Einstein Telescope (ET), the benchmark SGWB spectra (cosmic strings, phase transitions,
inflation), and the SNR and Fisher forecasts for each benchmark.

The scripts are kept exactly as they were used for the thesis. Known problems are logged in
[ISSUES.md](ISSUES.md) and will be addressed after the viva.

## Layout

```
ch2/
├── README.md
├── ISSUES.md
├── requirements.txt
├── data/                       # input data files (see data/README.md)
│   ├── Rtab.dat                # LISA numerical response
│   ├── ciao4.dat               # ET-D sensitivity table
│   ├── PLS.npy                 # combined PLS curve (Fig. 2.4)
│   ├── combo.txt               # combined BPLS curve from the cluster, h²Ω
│   ├── BPLS.npy                # combo.txt in Ω (Fig. 2.6)
│   ├── PLS_combined.npy        # combined PLS curve (loaded by PhaseTransitions.py)
│   └── combo-lnls.txt          # combined LNS curve from the cluster, h²Ω (Fig. 2.8)
├── sensitivity_curves/
│   ├── Sensitivity_curves.py               # nominal LISA + ET curves, PLS curves
│   ├── BPLSsen.py                          # BPL integrated sensitivity (BPLS) curves
│   └── LogNormalSensitivityCurves.py       # log-normal integrated sensitivity (LNS) curves
├── benchmark_spectra/
│   ├── CosmicStrings.py        # CS1, CS2 over nominal + PLS curves
│   ├── PhaseTransitions.py     # PT1, PT2 over nominal + BPLS curves
│   └── Inflation.py            # Inf1, Inf2 over nominal + LNS curves
├── snr_fisher/
│   ├── SNR.py                  # SNR for all six benchmarks (LISA, ET, LISA+ET)
│   └── fisher_all.py           # Fisher forecasts + corner plots for all six benchmarks
└── legacy/
    ├── FisherInflation.py      # earlier Fisher script for Inf1/Inf2, superseded by fisher_all.py
    └── BrokenPowerLawSensitivityCurves.py  # earlier BPLS script, superseded by BPLSsen.py
```

## How the stages fit together

The folders follow the order the work runs in:

1. **`sensitivity_curves/`** computes the nominal and integrated sensitivity curves
   (PLS, BPLS, LNS). These are the slow computations. Their results are saved as `.npy`/`.txt`
   files.
2. **`benchmark_spectra/`** only makes plots. Each script loads a pre-computed curve from
   stage 1 and draws the benchmark spectra over it. They are quick to re-run.
3. **`snr_fisher/`** is independent of stages 1 and 2. It defines its own noise curves and
   spectra and computes SNRs and Fisher forecasts directly.

Keeping the computations separate from the plotting means a figure can be restyled without
recomputing the curves. After the viva, the three `benchmark_spectra/` scripts (which share
most of their code) could be merged into one plotting script, and the noise curves could move
into a shared module so every stage uses the same definitions (see ISSUES.md, A1 to A3).

## What each script produces in the thesis

| Thesis item | Script | Output file (as named in the script) |
|---|---|---|
| Fig. 2.1, LISA response functions A, E, T | not in this folder | — |
| Fig. 2.2, nominal LISA and ET curves (analytic fit vs numerical) | `sensitivity_curves/Sensitivity_curves.py` | `LISAnoms.png`, `ETnoms.png` (save lines commented out) |
| Fig. 2.3, BPL sensitivity curves | `sensitivity_curves/BPLSsen.py` (earlier version: `legacy/BrokenPowerLawSensitivityCurves.py`) | `CombineNomBPLSwold.png`; `FtabET.npy`, `FtabLISA.npy`, `Ftabcomb.npy` (save lines commented out) |
| PLS curves (LISA, ET, combined), used in Fig. 2.4 | `sensitivity_curves/Sensitivity_curves.py` | `LISA_PLS.npy`; `CombineNomPLSwold.png` (commented out) |
| LNS curves (LISA, ET, combined), used in Fig. 2.8 | `sensitivity_curves/LogNormalSensitivityCurves.py` | `CombineNomlogNswold.png` (commented out) |
| Fig. 2.4 and Table 2.1, cosmic strings CS1, CS2 | `benchmark_spectra/CosmicStrings.py` | `CosmicStrings.png` |
| Fig. 2.6 and Table 2.3, phase transitions PT1, PT2 | `benchmark_spectra/PhaseTransitions.py` | `PhaseTransition.png` |
| Fig. 2.8 and Table 2.5, inflation Inf1, Inf2 | `benchmark_spectra/Inflation.py` | `Inflation.png`, `logns.npy` |
| Tables 2.2, 2.4, 2.6 (SNRs) | `snr_fisher/SNR.py` (also printed by `fisher_all.py`) | printed to screen |
| Figs. 2.5, 2.7, 2.9 (Fisher corner plots) | `snr_fisher/fisher_all.py` | `FISHER_{LISA,ET,Comb}_{CS1,CS2,PT1,PT2,LNS1,LNS2}.png` |
| Percentage errors quoted in Sec. 2.4, CS1 lever arm Δ | `snr_fisher/fisher_all.py` | printed to screen |
| Sec. 2.5 (SIGW broken power law, MCMC) and the surrogate appendix | not in this folder | — |

`SNR.py` was re-run on 15 December 2026 and reproduces Tables 2.2, 2.4 and 2.6 to the quoted
precision.

## Benchmark parameters

All scripts use the same benchmark values:

| Scenario | Spectrum | Parameters |
|---|---|---|
| CS1 | power law | Ω⋆ = 4e-13, n_T = −0.1, f⋆ = 0.02 Hz |
| CS2 | broken power law | Ω⋆ = 2.5e-12, n₁ = −0.1, n₂ = −0.5, σ = 3, f⋆ = 2 Hz |
| PT1 | broken power law | Ω⋆ = 1e-10, n₁ = 3, n₂ = −1, σ = 7.2, f⋆ = 0.04 Hz |
| PT2 | broken power law | Ω⋆ = 1e-8, n₁ = 2.4, n₂ = −2.4, σ = 1.2, f⋆ = 0.2 Hz |
| Inf1 | log-normal (ρ in decades) | Ω⋆ = 3e-10, ρ = 0.45, f⋆ = 0.2 Hz |
| Inf2 | log-normal (ρ in decades) | Ω⋆ = 7e-13, ρ = 1.6, f⋆ = 0.25 Hz |

Common settings: h = 0.67, T = 3 years, SNR threshold 5 for integrated sensitivity curves,
LISA light travel time L = 25/3 s, frequency range 10⁻⁵ to 445 Hz.

## Requirements

Python 3 with:

- `numpy`
- `scipy`
- `matplotlib`
- `getdist` (only for `fisher_all.py` and `legacy/FisherInflation.py`)

Install with `pip install -r requirements.txt`.

## Data files

`data/` holds the seven input files the scripts need. See [data/README.md](data/README.md)
for what each one is and which script reads it.

| Needed by | Files |
|---|---|
| `Sensitivity_curves.py`, `BPLSsen.py` | `Rtab.dat`, `ciao4.dat` |
| `CosmicStrings.py` | `Rtab.dat`, `ciao4.dat`, `PLS.npy`, `combo.txt` |
| `PhaseTransitions.py` | `Rtab.dat`, `ciao4.dat`, `BPLS.npy`, `PLS_combined.npy` |
| `Inflation.py` | `Rtab.dat`, `ciao4.dat`, `combo-lnls.txt` |
| `SNR.py`, `fisher_all.py`, `LogNormalSensitivityCurves.py` | none |

The scripts still read from hard-coded paths (mostly absolute paths on the author's machine),
not from `data/`. To run them, copy the files to those paths or edit the paths locally. This
is logged in ISSUES.md.

## Running

Each script is standalone and can be run with `python <script>.py` or cell by cell (the `#%%`
markers work in Spyder and VS Code). Rough run times:

- `SNR.py`: a few minutes.
- `fisher_all.py`: several minutes; draws 10⁶ samples per corner plot.
- `Sensitivity_curves.py`, `LogNormalSensitivityCurves.py`: minutes to tens of minutes.
- `BPLSsen.py`: 75³ ≈ 420,000 SNR integrals for the combined curve, so hours on a laptop;
  this is the version run on the cluster.
- `legacy/BrokenPowerLawSensitivityCurves.py`: the ET and combined grids as configured
  (`itera = 1000`) are far too large to run; see ISSUES.md.

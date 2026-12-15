# Catching Waves and Hanging 10⁻³²: Probing the Early Universe with Gravitational Waves

Code for the PhD thesis *Catching Waves and Hanging 10⁻³²: Probing the Early Universe with
Gravitational Waves* by Alisha Marriott-Best (Department of Physics, Swansea University, 2026).

## Overview

The thesis asks what a stochastic gravitational wave background (SGWB) can tell us about the
early Universe. It looks at how upcoming detectors can work together to measure such a
background, and at three early-Universe mechanisms that could produce one: longitudinal vector
dark matter, inflationary magnetogenesis, and scalar perturbations with scale-dependent
non-Gaussianity. For each, the code computes the predicted GW spectrum and compares it with the
sensitivity of current and planned detectors, from pulsar timing arrays to LISA and the
Einstein Telescope.

The code is organised by thesis chapter. Chapter 1 (Introduction) and the Conclusions have no
code.

## Chapters

| Chapter | Title | Summary | Code |
|---|---|---|---|
| 2 | The Synergies of LISA and ET | How a joint LISA and Einstein Telescope detection improves the signal-to-noise ratio and parameter estimation for broad SGWB spectra from cosmic strings, phase transitions and inflation. | [ch2/README.md](ch2/README.md) |
| 3 | Gravitational Waves and Vector Dark Matter | The GW background induced by the longitudinal mode of vector dark matter produced during inflation, using a new analytical transfer function, compared with PTA, SKA and CMB sensitivities. | [ch3/README.md](ch3/README.md) |
| 4 | GWs produced by inflationary magnetogenesis | The maximal slope of the magnetic field spectrum generated during inflation, and the GW background induced by the amplified field, compared with LISA and PTA sensitivities. | [ch4/README.md](ch4/README.md) |
| 5 | The Impact of Scalar-Dependent non-Gaussianities in Scalar Induced Gravitational Waves | Scalar-induced GWs with scale-dependent non-Gaussianity for seven scalar sources, computed by quasi-Monte Carlo integration in JAX. | [ch5/README.md](ch5/README.md) |

Each chapter's README describes its scripts, which figures and tables in the thesis they
produce, the parameters used, the data files they need, and how long they take to run.

## Repository layout

```
.
├── README.md        # this file
├── ch2/             # Ch. 2: LISA and ET sensitivity curves, benchmark SGWB spectra, SNR and Fisher forecasts
├── ch3/             # Ch. 3: vector dark matter transfer function and induced GW spectrum vs PTA/SKA/CMB
├── ch4/             # Ch. 4: magnetic field spectrum Π(κ), n_B, and the GW background it induces
└── ch5/             # Ch. 5: non-Gaussian scalar-induced GW spectra, shape statistic and convergence tests
```

Each chapter folder has its own `README.md`, `requirements.txt` and `data/` folder (with a
`data/README.md` describing every file and its source).

## Requirements

All code is Python 3. Each chapter has its own `requirements.txt`, so you can install only
what one chapter needs:

```
pip install -r ch2/requirements.txt
```

Across the whole repository the packages used are:

| Package | Used in |
|---|---|
| `numpy`, `matplotlib` | all chapters |
| `scipy` | all chapters (Chapter 5 needs `scipy>=1.10`) |
| `jax` | Chapters 3 and 5 |
| `matplotlib-label-lines` (imported as `labellines`) | Chapters 3, 4 and 5 |
| `getdist` | Chapter 2 (Fisher corner plots) |
| `sympy` | Chapter 4 |
| `joblib` | Chapter 3 (legacy script only) |

To install everything at once:

```
pip install numpy "scipy>=1.10" matplotlib jax matplotlib-label-lines getdist sympy joblib
```

The legacy NumPy integration script in Chapter 3 (`ch3/legacy/Integration.py`) imports SciPy
functions that have since been removed, so it needs an older SciPy than the rest of the code.
See [ch3/README.md](ch3/README.md).

## Data shared across chapters

Some data files are used by more than one chapter. Each chapter keeps its own copy in its
`data/` folder, so every chapter can be run on its own.

- **PTA and SKA/IPTA curves.** The NANOGrav 15-year sensitivity curve
  (`sensitivity_curves_NG15yr_fullPTA.txt`) and the SKA and IPTA power-law integrated
  sensitivity curves (`strain_SKA.dat`, `strain_IPTA.dat`, from Schmitz, arXiv:2002.04615) are
  used in Chapters 3, 4 and 5.
- **LISA curves from Chapter 2.** The LISA sensitivity curves made with the Chapter 2 code are
  reused later: the LISA nominal and LISA BPLS curves (`lisanom.npy`, `BPLS_lisa.npy`) in
  Chapter 4, and the LISA, ET and combined LISA+ET PLS curves (`PLS_lisa.npy`, `PLS_ET.npy`,
  `PLS_combined.npy`) in Chapter 5.

Each chapter's `data/README.md` says where every file comes from and which script reads it.

## File paths

The scripts are kept exactly as they were run for the thesis, and they still read and write
using absolute paths on the author's machine (and some paths relative to a local
`datafiles/` folder), not the `data/` folders in this repository. To run a script now, either
copy the data files to the paths it expects or edit the paths locally. Chapter 5 keeps all its
paths in one place, `ch5/fnl_config.py`. The paths will be cleaned up after the viva.

## Citation

_To be added._

## Licence

_To be added._

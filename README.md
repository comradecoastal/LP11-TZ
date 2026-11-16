# Fiber LP Mode Analyzer

A Python tool for weakly guided LP mode analysis of axially symmetric optical fibers with arbitrary radial refractive-index profiles.

## Features

- Scalar LP mode eigenvalues and normalized radial fields.
- Automatic angular-order search with cutoff validation.
- Single wavelengths or wavelength sweeps.
- Arbitrary two-column `r,n` CSV inputs with irregular sample spacing.
- Linear interpolation by default, or explicit piecewise-constant interpolation.
- Numba-accelerated radial propagation and SciPy root refinement.
- Mode summary CSV, radial field CSV, radial plots, transverse field/intensity/phase plots, and dispersion plots.
- Importable Python API and a `fiber-modes` command-line interface.

## Assumptions

The tool uses the weakly guided scalar LP approximation. The final CSV index is the uniform exterior cladding index. The requested `max_radius` must lie beyond the last profile radius, and field plotting uses that radius. API lengths are in metres; the CSV loader and CLI accept explicit units.

For `l=0` there is one orientation (`LP0m`). For `l>0`, each reported family represents the two orthogonal `cos(lφ)` and `sin(lφ)` orientations and has degeneracy 2.

The RIP must represent the cladding correctly at its last sample. If the last sample is still part of a graded region, append a cladding sample before running the analysis.

## Setup

The local environment is already populated with NumPy, SciPy, Matplotlib, and Numba. With network access available:

```bash
source .venv/bin/activate
python -m pip install -e .
```

Without network access this environment can run the package directly from the repository:

```bash
./fiber-modes analyze examples/steps.csv \
  --radius-unit um --wavelength 1.55e-6 --max-radius 100
```

## CLI

The example profile uses micrometres:

```bash
fiber-modes analyze examples/step_index.csv \
  --radius-unit um \
  --wavelength 1.55e-6 \
  --wavelength-unit m \
  --max-radius 100 \
  --output fiber_modes_output
```

Repeat `--wavelength` to sweep wavelengths:

```bash
fiber-modes analyze examples/step_index.csv --radius-unit um \
  --wavelength 1.45e-6 --wavelength 1.55e-6 --wavelength 1.65e-6 \
  --wavelength-unit m --max-radius 100 --output sweep_output
```

Use `--json` for machine-readable results. A profile can be interpreted as a staircase with `--interpolation piecewise_constant`.

## CSV format

The input is a two-column CSV with radius first and refractive index second:

```csv
r,n
0.0,1.4500
4.1,1.4500
4.2,1.4440
```

A textual header is optional. Blank lines and lines beginning with `#` are ignored. Radii must be non-negative, finite, and strictly increasing.

## Python API

```python
from fiber_modes import FiberParameters, RadialProfile, SolverOptions, analyze
import numpy as np

radius = np.array([0.0, 4.1e-6, 4.2e-6])
index = np.array([1.45, 1.45, 1.444])
profile = RadialProfile(radius, index)

parameters = FiberParameters(
    wavelengths=(1.45e-6, 1.55e-6, 1.65e-6),
    max_radius=100e-6,
)

analysis = analyze(profile, parameters, options=SolverOptions())
for mode in analysis.modes:
    print(mode.wavelength, mode.label, mode.effective_index,
          mode.confinement_fraction, mode.degeneracy)
```

Use `load_profile(path, radius_unit="um")` for file input. Use `plot_mode(mode)` and `plot_radial_profile(profile, mode)` to create individual figures.

## Validation

Run the local regression suite without installing additional test dependencies:

```bash
python -m unittest discover -s tests -v
```

The tests cover step-index analytic cutoffs, automatic mode-family termination, irregular RIP inputs, graded-profile convergence, wavelength sweeps, plotting, and CSV parsing.

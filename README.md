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
- Transition-width profile generation and LP11 radial RMS metric.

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

Solver grid controls are available in both the Python API and CLI:

```bash
fiber-modes analyze examples/step_index.csv --radius-unit um \
  --wavelength 1.064e-6 --max-radius 300 \
  --samples-per-feature 64 --min-samples 512 --max-samples 16384 \
  --field-points 2000 --output /tmp/fiber-check
```

For the transition-width sweep, the command generates profiles and then
reports the complete mode set, LP11 metric, and numerical failures:

```bash
fiber-modes lp11-sweep \
  --wavelength 1064 --wavelength-unit nm \
  --core-index 1.450 --cladding-index 1.444 \
  --core-radius-um 4.1 --profile-end-um 10 \
  --max-radius-um 300 --rip-nodes 4 \
  --field-points 2000 --scan-points 240 \
  --output /tmp/lp11-sweep
```

The outputs are `profiles.csv`, `modes.csv`, `metrics.csv`, `failures.csv`,
the generated profile/field CSVs, and three plots. A profile without LP11
or without a completed mode search is reported in `failures.csv`; no metric is
invented for it.

For an LP11 radial field, the first interior extremum is the annular maximum.
The saved profile should be inspected when the maximum lies near a grid edge.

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

The sweep helpers are also importable:

```python
from fiber_modes import (
    FiberParameters,
    SolverOptions,
    analyze,
    build_width_sweep,
    measure_lp11,
)

profiles = build_width_sweep(
    [0.0, 0.05, 0.40],
    core_radius=4.1e-6,
    core_index=1.450,
    cladding_index=1.444,
    profile_end_radius=10e-6,
)
for width, profile in profiles:
    result = analyze(
        profile,
        FiberParameters((1064e-9,), 300e-6),
        options=SolverOptions(field_points=2000),
    )
    if result.modes:
        print(width, result.search_complete, measure_lp11(result, 4.1e-6))
```

Numeric grid parameters such as `--field-points`, `--samples-per-feature`, and
`--max-samples` control the solver and the saved field. RIP node count is a
separate profile-resolution control. The comparison script accepts explicit
radius and grid settings. Use `--radius-compare`, `--field-grid`,
`--integration-grid`, or `--rip-grid` for one-variable checks. Use
`--radius-grid` only for an explicit cross product:

```bash
PYTHONPATH=. .venv/bin/python scripts/analyze_lp11_sweep.py \
  --widths 0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4 \
  --max-radius-um 300,500 \
  --field-points 2000,20000 \
  --samples-per-feature 64,128 \
  --max-samples 512,1024 \
  --output runs/main
```

The script keeps radius, field-grid, integration-grid, and RIP-node comparisons
separate. `--radius-grid` requests the explicit field, integration-grid, RIP-node,
and radius cross product for custom experiments; experiments in the card use
the dedicated `--radius-compare`, `--field-grid`, `--integration-grid`, and
`--rip-grid` modes. Each comparison records the actual integration-grid length.
The script does not declare a scientific result automatically; its `report.md`
is a diagnostic table for the experiment report. `comparison_status.csv`
separates comparisons that meet the 1% radius or 0.1% grid threshold from
cross products that were not used as acceptance checks. The recorded radius
check requires the 300 and 500 um pair; other sets need the explicit
`--allow-non-300-base-radius` switch and are exploratory. A non-empty output
directory is rejected so an earlier run cannot be overwritten.

`field_points` is allocated between the core-resolved region and the retained
evanescent tail. The first 70% of internal nodes are uniform from 0.1% of the
RIP endpoint to 60% of that endpoint, and the remaining 30% use logarithmic
spacing up to five RIP endpoints or the computational radius, whichever is
smaller. The requested
computational radius remains one sentinel node. The saved field therefore has
`field_points` or `field_points + 1` nodes.

The 12 base profiles can be generated without a solver run:

```bash
PYTHONPATH=. .venv/bin/python scripts/analyze_lp11_sweep.py \
  --profiles-only --output runs/profiles
```

The finite search for a working point contains six wavelengths at cladding
index 1.444 plus the three other cladding indices at 1064 nm, for nine unique
candidates. The apply script validates the recorded base commit and exact
target checksums, rejects unexpected untracked files, copies the exact staged
result, runs the regression suite, and restores targets if installation fails.
It keeps a backup of replaced targets:

```bash
scripts/apply_code_work_v2.sh --check /path/to/Test1116
scripts/apply_code_work_v2.sh /path/to/Test1116
```

The full series writes the recorded CSV schemas, three figures, source hashes,
environment versions, configuration, and `reproducibility/acceptance.csv`.
The working-point search writes `planning/working-point/search.csv` and
`planning/working-point/selection.csv`.

`normalized_rms_radius` computes
`sqrt(integral(r^3 |field|^2 dr) / integral(r |field|^2 dr)) / Rc`.
`measure_lp11` additionally records the complete mode labels and whether the
guided set is exactly `LP01` and `LP11`. It also records the radial interval
between the 5% and 95% enclosed-intensity points and the peak radius.

## Validation

Run the local regression suite without installing additional test dependencies:

```bash
python -m unittest discover -s tests -v
```

The tests cover step-index analytic cutoffs, automatic mode-family termination,
irregular RIP inputs, graded-profile convergence, transition generation,
the radial RMS formula, wavelength sweeps, plotting, CSV parsing, and profile
round trips.

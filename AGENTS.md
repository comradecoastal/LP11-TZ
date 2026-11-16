# Repository Guidelines

## Project Structure & Module Organization

`fiber_modes/` contains the Python package. Data models live in `models.py`, CSV I/O in `io.py`, solver logic in `solver.py`, workflow orchestration in `analysis.py`, plotting in `plotting.py`, and the CLI in `cli.py`. Tests are in `tests/test_fiber_modes.py`. Example RIP inputs are under `examples/`; generated analysis artifacts should go to `fiber_modes_output/` or another output directory.

Use SI units throughout the Python API. The final RIP sample is the exterior cladding index, and `max_radius` must extend beyond it.

## Build, Test, and Development Commands

The project uses the existing `.venv` environment:

```bash
./.venv/bin/python -m unittest discover -s tests -v
./fiber-modes analyze examples/steps.csv --radius-unit um \
  --wavelength 1.55e-6 --max-radius 100 --output /tmp/fiber-check
./.venv/bin/python -m compileall -q fiber_modes tests
```

The first command runs the full regression suite. The second exercises the CLI and writes CSV/plots. The third checks Python syntax. With network access, `python -m pip install -e .` installs the package and `fiber-modes` entry point.

## Coding Style & Naming Conventions

Follow PEP 8 with four-space indentation. Use `snake_case` for functions, variables, and modules; `PascalCase` for classes and dataclasses; `UPPER_CASE` for constants. Keep public APIs typed and document numerical assumptions in docstrings. No formatter or linter is configured, so match surrounding code and avoid unrelated rewrites.

Keep NumPy vectorization in numerical paths and Numba loops simple; benchmark solver changes before altering grid or tolerance defaults.

## Testing Guidelines

Use the standard `unittest` framework; `pytest` is not required. Name tests `test_<behavior>` and add analytic step-index, irregular-RIP, cutoff, and output regressions when behavior changes. Run the complete suite before committing. No coverage threshold is configured, but solver validity and CLI output paths must remain covered.

## Commit & Pull Request Guidelines

This repository has no commit history, so no message convention is established. Use concise imperative subjects, for example `Add graded-profile regression test`.

Pull requests should explain the numerical or API impact, list verification commands, and link related issues. Include before/after examples or plots for field, solver, or CLI output changes.

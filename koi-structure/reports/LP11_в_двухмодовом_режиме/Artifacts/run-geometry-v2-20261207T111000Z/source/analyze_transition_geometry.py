#!/usr/bin/env python3
"""Compare symmetric and one-sided linear transitions at fixed width."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/test1116-matplotlib")
import matplotlib.pyplot as plt
import numpy as np

from fiber_modes import (
    FiberParameters,
    ModeAnalysis,
    RadialProfile,
    SolverOptions,
    analyze,
    failure_codes_for,
    measure_lp11,
    transition_profile,
    write_profile,
)
from fiber_modes.io import _atomic_write_csv


GEOMETRIES = ("sym", "fixed_outer", "fixed_inner")
WIDTHS = (0.10, 0.20, 0.40)
RADII_UM = (300.0, 500.0)
BOUNDARY_TOLERANCE = 1e-4
GRID_TOLERANCE = 0.001
RADIUS_TOLERANCE = 0.01
PAST_RHO = 0.9463043164785837
PAST_RHO_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Config:
    radius_um: float
    field_points: int
    samples_per_feature: int
    min_samples: int
    max_samples: int
    rip_nodes: int
    scan_points: int = 240

    @property
    def field_grid_requested(self) -> int:
        return self.field_points

    @property
    def integration_requested(self) -> tuple[int, int, int]:
        return self.samples_per_feature, self.min_samples, self.max_samples


@dataclass
class Point:
    geometry: str
    width_over_core: float
    config: Config
    profile: RadialProfile
    analysis: ModeAnalysis
    metrics: object | None
    error: str

    @property
    def config_id(self) -> str:
        width = f"{self.width_over_core:.2f}".replace(".", "p")
        return (
            f"{self.geometry}-w{width}-r{self.config.radius_um:g}-"
            f"f{self.config.field_points}-s{self.config.samples_per_feature}-"
            f"m{self.config.max_samples}-n{self.config.rip_nodes}"
        )

    @property
    def transition_edges_m(self) -> tuple[float, float]:
        core = 4.1e-6
        width = self.width_over_core * core
        if self.geometry == "sym":
            return core - width / 2.0, core + width / 2.0
        if self.geometry == "fixed_outer":
            return core - width, core
        return core, core + width


@dataclass(frozen=True)
class Arguments:
    output: Path
    wavelength_nm: float
    core_index: float
    cladding_index: float
    core_radius_um: float
    profile_end_um: float
    field_points: int
    field_control: int
    integration_features: tuple[int, int]
    integration_min_samples: int
    integration_max_samples: tuple[int, int]
    radii_um: tuple[float, ...]
    base_rip_nodes: int
    control_rip_nodes: tuple[int, ...]
    scan_points: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wavelength-nm", type=float, default=1064.0)
    parser.add_argument("--core-index", type=float, default=1.450)
    parser.add_argument("--cladding-index", type=float, default=1.444)
    parser.add_argument("--core-radius-um", type=float, default=4.1)
    parser.add_argument("--profile-end-um", type=float, default=10.0)
    parser.add_argument("--field-points", type=int, default=64000)
    parser.add_argument("--field-control", type=int, default=32000)
    parser.add_argument("--integration-features", type=_pair_int, default=(64, 128))
    parser.add_argument("--integration-min-samples", type=int, default=512)
    parser.add_argument(
        "--integration-max-samples", type=_pair_int, default=(16384, 32768)
    )
    parser.add_argument("--radii-um", type=_numbers, default=(300.0, 500.0))
    parser.add_argument("--base-rip-nodes", type=int, default=4)
    parser.add_argument(
        "--control-rip-nodes", type=_integers, default=(4, 9, 17, 33, 65)
    )
    parser.add_argument("--scan-points", type=int, default=240)
    return parser


def _numbers(value: str) -> tuple[float, ...]:
    try:
        result = tuple(float(part) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("numbers must be non-empty and distinct")
    return result


def _integers(value: str) -> tuple[int, ...]:
    numbers = _numbers(value)
    if any(number < 2 or not number.is_integer() for number in numbers):
        raise argparse.ArgumentTypeError("integers must be at least 2")
    return tuple(int(number) for number in numbers)


def _pair_int(value: str) -> tuple[int, int]:
    numbers = _integers(value)
    if len(numbers) != 2:
        raise argparse.ArgumentTypeError("expected exactly two integers")
    return numbers


def _validate_args(args: Arguments) -> None:
    if args.field_points <= 0 or args.field_control <= 0:
        raise ValueError("field grids must be positive")
    if args.field_points == args.field_control:
        raise ValueError("base and control field grids must differ")
    if args.integration_features == args.integration_max_samples:
        raise ValueError("integration feature and maximum settings are separate")
    if len(args.integration_features) != 2 or len(args.integration_max_samples) != 2:
        raise ValueError("exactly two integration configurations are required")
    if tuple(sorted(args.radii_um)) != (300.0, 500.0):
        raise ValueError("the protocol requires radii 300 and 500 um")
    if args.base_rip_nodes not in args.control_rip_nodes:
        raise ValueError("base RIP nodes must be included in the control set")
    if 65 not in args.control_rip_nodes:
        raise ValueError("RIP control requires 65 nodes")


def _prepare_output(output: Path) -> None:
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"output path {output} is not a directory")
    output.mkdir(parents=True, exist_ok=True)
    entries = list(output.iterdir())
    if entries:
        names = ", ".join(path.name for path in entries[:5])
        raise FileExistsError(f"output directory is not empty: {names}")


def _base_config(args: Arguments) -> Config:
    return Config(
        radius_um=300.0,
        field_points=args.field_points,
        samples_per_feature=args.integration_features[0],
        min_samples=args.integration_min_samples,
        max_samples=args.integration_max_samples[0],
        rip_nodes=args.base_rip_nodes,
        scan_points=args.scan_points,
    )


def _configs(args: Arguments) -> dict[str, Config]:
    base = _base_config(args)
    configs = {"base": base}
    configs["field"] = Config(
        base.radius_um,
        args.field_control,
        base.samples_per_feature,
        base.min_samples,
        base.max_samples,
        base.rip_nodes,
        base.scan_points,
    )
    configs["integration"] = Config(
        base.radius_um,
        base.field_points,
        args.integration_features[1],
        base.min_samples,
        args.integration_max_samples[1],
        base.rip_nodes,
        base.scan_points,
    )
    for nodes in args.control_rip_nodes:
        configs[f"rip_{nodes}"] = Config(
            base.radius_um,
            base.field_points,
            base.samples_per_feature,
            base.min_samples,
            base.max_samples,
            nodes,
            base.scan_points,
        )
    configs["radius"] = Config(
        500.0,
        base.field_points,
        base.samples_per_feature,
        base.min_samples,
        base.max_samples,
        base.rip_nodes,
        base.scan_points,
    )
    return configs


def _run_point(
    geometry: str,
    width: float,
    config: Config,
    args: Arguments,
) -> Point:
    profile = transition_profile(
        width,
        geometry=geometry,
        core_radius=args.core_radius_um * 1e-6,
        core_index=args.core_index,
        cladding_index=args.cladding_index,
        transition_nodes=config.rip_nodes,
        profile_end_radius=args.profile_end_um * 1e-6,
    )
    parameters = FiberParameters(
        wavelengths=(args.wavelength_nm * 1e-9,),
        max_radius=config.radius_um * 1e-6,
        cladding_index=args.cladding_index,
    )
    options = SolverOptions(
        samples_per_feature=config.samples_per_feature,
        min_samples=config.min_samples,
        max_samples=config.max_samples,
        scan_points=config.scan_points,
        field_points=config.field_points,
    )
    try:
        analysis = analyze(profile, parameters, options=options)
    except (ValueError, RuntimeError) as exc:
        return Point(
            geometry,
            width,
            config,
            profile,
            ModeAnalysis(
                profile=profile,
                parameters=parameters,
                results=[],
                search_complete=False,
                warnings=[str(exc)],
                failure_codes=["PROFILE_INVALID"],
                options=options,
            ),
            None,
            str(exc),
        )
    try:
        metrics = measure_lp11(analysis, args.core_radius_um * 1e-6)
    except (ValueError, RuntimeError) as exc:
        return Point(geometry, width, config, profile, analysis, None, str(exc))
    return Point(geometry, width, config, profile, analysis, metrics, "")


def _boundary_fraction(point: Point) -> float:
    mode = next(item for item in point.analysis.modes if item.label == "LP11")
    return float(
        np.abs(mode.radial_field[-1])
        / max(float(np.max(np.abs(mode.radial_field))), np.finfo(float).tiny)
    )


def _field_file(point: Point) -> str:
    return f"field_{point.config_id}.csv"


def _save_point(point: Point, output: Path) -> None:
    profiles = output / "profiles"
    fields = output / "fields"
    profiles.mkdir(exist_ok=True)
    fields.mkdir(exist_ok=True)
    write_profile(
        profiles / f"profile_{point.config_id}.csv",
        point.profile,
        radius_unit="um",
        metadata={
            "geometry": point.geometry,
            "width_over_core": point.width_over_core,
            "core_radius_um": 4.1,
            "core_index": 1.450,
            "cladding_index": 1.444,
            "transition_nodes": point.config.rip_nodes,
        },
        overwrite=False,
    )
    mode = next(
        (item for item in point.analysis.modes if item.label == "LP11"), None
    )
    if mode is not None:
        _atomic_write_csv(
            fields / _field_file(point),
            ["radius_m", "field"],
            zip(mode.radial_radius, mode.radial_field),
        )


def _metric_row(point: Point) -> list[object]:
    metrics = point.metrics
    labels = "|".join(
        sorted({mode.label for mode in point.analysis.modes})
    )
    return [
        point.config_id,
        point.geometry,
        point.width_over_core,
        point.transition_edges_m[0] * 1e6,
        point.transition_edges_m[1] * 1e6,
        point.config.radius_um,
        point.config.field_points,
        point.analysis.field_grid_points,
        point.analysis.integration_grid_points,
        point.config.samples_per_feature,
        point.config.min_samples,
        point.config.max_samples,
        point.config.rip_nodes,
        _field_file(point) if metrics is not None else "",
        metrics.rho if metrics is not None else "",
        metrics.rmax_over_rc if metrics is not None else "",
        metrics.width_5_95_over_rc if metrics is not None else "",
        metrics.effective_index if metrics is not None else "",
        metrics.confinement_fraction if metrics is not None else "",
        labels,
        bool(metrics is not None and metrics.exactly_two_mode),
        point.analysis.search_complete,
        "|".join(point.analysis.warnings),
        "|".join(failure_codes_for(point.analysis, metric_available=metrics is not None)),
        point.error,
        _boundary_fraction(point) if metrics is not None else "",
    ]


def _mode_rows(point: Point) -> list[list[object]]:
    return [
        [
            point.config_id,
            point.geometry,
            point.width_over_core,
            mode.label,
            mode.angular_order,
            mode.radial_order,
            mode.effective_index,
            mode.confinement_fraction,
            "|".join(point.analysis.warnings),
        ]
        for mode in point.analysis.modes
    ]


def _config_row(point: Point, args: Arguments) -> list[object]:
    return [
        point.config_id,
        point.geometry,
        point.width_over_core,
        args.wavelength_nm,
        args.core_index,
        args.cladding_index,
        args.core_radius_um,
        args.profile_end_um,
        point.config.radius_um,
        point.config.field_points,
        point.analysis.field_grid_points,
        point.config.samples_per_feature,
        point.config.min_samples,
        point.config.max_samples,
        point.analysis.integration_grid_points,
        point.config.rip_nodes,
        point.config.scan_points,
    ]


def _comparison_rows(
    base: dict[tuple[str, float], Point],
    controls: dict[str, dict[tuple[str, float], Point]],
    args: Arguments,
) -> list[list[object]]:
    rows = []
    for (geometry, width), point in base.items():
        base_rho = point.metrics.rho if point.metrics is not None else math.nan
        candidates = (
            ("field_points", controls["field"][(geometry, width)],
             point.config.field_points, args.field_control),
            ("integration", controls["integration"][(geometry, width)],
             f"{point.config.samples_per_feature},{point.config.max_samples}",
             f"{args.integration_features[1]},{args.integration_max_samples[1]}"),
            ("rip_nodes", controls["rip_65"][(geometry, width)],
             point.config.rip_nodes, max(args.control_rip_nodes)),
        )
        for changed, candidate, base_value, candidate_value in candidates:
            candidate_rho = (
                candidate.metrics.rho if candidate.metrics is not None else math.nan
            )
            difference = abs(candidate_rho - base_rho)
            within = bool(
                candidate.metrics is not None
                and point.metrics is not None
                and math.isfinite(difference)
                and difference <= GRID_TOLERANCE
            )
            rows.append([
                candidate.config_id,
                point.config_id,
                geometry,
                width,
                changed,
                base_value,
                candidate_value,
                point.analysis.field_grid_points,
                candidate.analysis.field_grid_points,
                point.analysis.integration_grid_points,
                candidate.analysis.integration_grid_points,
                base_rho,
                candidate_rho,
                difference,
                within,
            ])
    return rows


def _rip_rows(
    base: dict[tuple[str, float], Point],
    controls: dict[str, dict[tuple[str, float], Point]],
) -> list[list[object]]:
    rows = []
    for (geometry, width), point in base.items():
        for nodes in (9, 17, 33, 65):
            candidate = controls[f"rip_{nodes}"][(geometry, width)]
            base_rho = point.metrics.rho if point.metrics is not None else math.nan
            candidate_rho = (
                candidate.metrics.rho if candidate.metrics is not None else math.nan
            )
            difference = abs(candidate_rho - base_rho)
            rows.append([
                candidate.config_id,
                geometry,
                width,
                point.config.rip_nodes,
                nodes,
                base_rho,
                candidate_rho,
                difference,
                bool(math.isfinite(difference) and difference <= GRID_TOLERANCE),
            ])
    return rows


def _relative_difference(first: float, second: float) -> float:
    return abs(second - first) / abs(first)


def _radius_rows(
    base: dict[tuple[str, float], Point],
    controls: dict[str, dict[tuple[str, float], Point]],
) -> list[list[object]]:
    rows = []
    for key, point in base.items():
        candidate = controls["radius"][key]
        if point.metrics is None or candidate.metrics is None:
            rho_relative = math.inf
            neff_relative = math.inf
            rho_300 = rho_500 = neff_300 = neff_500 = math.nan
        else:
            rho_300 = point.metrics.rho
            rho_500 = candidate.metrics.rho
            neff_300 = point.metrics.effective_index
            neff_500 = candidate.metrics.effective_index
            rho_relative = _relative_difference(rho_300, rho_500)
            neff_relative = _relative_difference(neff_300, neff_500)
        boundary_300 = _boundary_fraction(point)
        boundary_500 = _boundary_fraction(candidate)
        rho_ok = rho_relative <= RADIUS_TOLERANCE
        neff_ok = neff_relative <= RADIUS_TOLERANCE
        boundary_300_ok = boundary_300 <= BOUNDARY_TOLERANCE
        boundary_500_ok = boundary_500 <= BOUNDARY_TOLERANCE
        rows.append([
            candidate.config_id,
            rho_300,
            rho_500,
            rho_relative,
            neff_300,
            neff_500,
            neff_relative,
            boundary_300,
            boundary_500,
            rho_ok,
            neff_ok,
            boundary_300_ok,
            boundary_500_ok,
            bool(rho_ok and neff_ok and boundary_300_ok and boundary_500_ok),
        ])
    return rows


def _analysis(
    base: dict[tuple[str, float], Point],
    grid_rows,
    rip_rows,
    radius_rows,
) -> dict[str, object]:
    checks = {
        "profile_count": len(base) == 9,
        "all_exact_two_mode": all(
            point.metrics is not None
            and point.metrics.exactly_two_mode
            and {mode.label for mode in point.analysis.modes} == {"LP01", "LP11"}
            for point in base.values()
        ),
        "all_grid_checks": all(row[-1] for row in grid_rows),
        "rip_range_check": all(
            row[-1] for row in rip_rows if row[4] == 65
        ),
        "all_radius_checks": all(row[-1] for row in radius_rows),
    }
    sym_w020 = base[("sym", 0.20)].metrics
    baseline_rho = sym_w020.rho if sym_w020 is not None else math.nan
    checks["baseline_rho"] = bool(
        math.isfinite(baseline_rho)
        and abs(baseline_rho - PAST_RHO) <= PAST_RHO_TOLERANCE
    )
    rho_by_point = {
        (geometry, width): (
            base[(geometry, width)].metrics.rho
            if base[(geometry, width)].metrics is not None
            else math.nan
        )
        for geometry in GEOMETRIES
        for width in WIDTHS
    }
    deltas = {
        geometry: rho_by_point[(geometry, 0.40)] - rho_by_point[(geometry, 0.10)]
        for geometry in GEOMETRIES
    }
    contrast_sym_outer = deltas["sym"] - deltas["fixed_outer"]
    contrast_inner_sym = deltas["fixed_inner"] - deltas["sym"]
    finite_deltas = [value for value in deltas.values() if math.isfinite(value)]
    spread = (
        max(finite_deltas) - min(finite_deltas)
        if len(finite_deltas) == len(GEOMETRIES)
        else math.nan
    )
    if not all(checks.values()):
        outcome = "не определено"
    elif contrast_sym_outer > 0.003 and contrast_inner_sym > 0.003:
        outcome = "поддерживается вклад положения внешней границы; эквивалентно линейному упорядочению"
    elif spread <= 0.0005 and max(finite_deltas) > 0.0005:
        outcome = "поддерживается вклад ширины перехода"
    else:
        outcome = "открытый/смешанный результат"
    return {
        "checks": checks,
        "baseline_rho": baseline_rho,
        "baseline_error": abs(baseline_rho - PAST_RHO),
        "deltas": deltas,
        "contrast_sym_minus_fixed_outer": contrast_sym_outer,
        "contrast_fixed_inner_minus_sym": contrast_inner_sym,
        "spread": spread,
        "outcome": outcome,
    }


def _plot_rho(base: dict[tuple[str, float], Point], output: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=180)
    for geometry in GEOMETRIES:
        points = sorted(
            (point for point in base.values() if point.geometry == geometry),
            key=lambda point: point.width_over_core,
        )
        ax.plot(
            [point.width_over_core for point in points],
            [
                point.metrics.rho if point.metrics is not None else math.nan
                for point in points
            ],
            marker="o",
            label=geometry,
        )
    ax.set_xlabel("full transition width / core radius")
    ax.set_ylabel("normalized LP11 RMS radius, rho")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = output / "rho_by_geometry.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_fields(base: dict[tuple[str, float], Point], output: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=180)
    plotted = 0
    for geometry in GEOMETRIES:
        point = base[(geometry, 0.20)]
        mode = next(
            (item for item in point.analysis.modes if item.label == "LP11"), None
        )
        if mode is None:
            continue
        mask = mode.radial_radius <= 8e-6
        field = mode.radial_field[mask]
        field = field / np.max(np.abs(field))
        ax.plot(mode.radial_radius[mask] * 1e6, field, label=geometry)
        plotted += 1
    ax.set_xlabel("radius (um)")
    ax.set_ylabel("normalized LP11 radial field")
    ax.set_xlim(0.0, 8.0)
    ax.grid(alpha=0.25)
    if plotted:
        ax.legend()
    fig.tight_layout()
    path = output / "fields_w020.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_environment(output: Path, args: Arguments) -> None:
    versions = [
        ["python", platform.python_version(), sys.executable],
        ["numpy", np.__version__, importlib.metadata.distribution("numpy").locate_file("")],
        ["scipy", importlib.metadata.version("scipy"), importlib.metadata.distribution("scipy").locate_file("")],
        ["matplotlib", matplotlib.__version__, importlib.metadata.distribution("matplotlib").locate_file("")],
    ]
    _atomic_write_csv(
        output / "environment.csv", ["package", "version", "source"], versions
    )
    sources = [
        "fiber_modes/profiles.py",
        "fiber_modes/__init__.py",
        "tests/test_fiber_modes.py",
        "scripts/analyze_transition_geometry.py",
    ]
    root = Path(__file__).resolve().parents[1]
    _atomic_write_csv(
        output / "sources.csv",
        ["file", "sha256"],
        [[name, _sha256(root / name)] for name in sources],
    )
    _atomic_write_csv(
        output / "parameters.csv",
        ["parameter", "value"],
        [
            ["wavelength_nm", args.wavelength_nm],
            ["core_index", args.core_index],
            ["cladding_index", args.cladding_index],
            ["core_radius_um", args.core_radius_um],
            ["profile_end_um", args.profile_end_um],
            ["widths_over_core", ",".join(map(str, WIDTHS))],
            ["geometries", ",".join(GEOMETRIES)],
            ["radii_um", ",".join(map(str, args.radii_um))],
            ["field_points", args.field_points],
            ["field_control", args.field_control],
            ["integration_features", ",".join(map(str, args.integration_features))],
            ["integration_min_samples", args.integration_min_samples],
            ["integration_max_samples", ",".join(map(str, args.integration_max_samples))],
            ["base_rip_nodes", args.base_rip_nodes],
            ["control_rip_nodes", ",".join(map(str, args.control_rip_nodes))],
            ["past_rho", PAST_RHO],
            ["past_rho_tolerance", PAST_RHO_TOLERANCE],
        ],
    )
    test_log = os.environ.get("TEST_LOG_PATH")
    if test_log and Path(test_log).is_file():
        shutil.copyfile(test_log, output / "unit-tests.log")


def run(args: Arguments) -> int:
    _validate_args(args)
    _prepare_output(args.output)
    configs = _configs(args)
    base: dict[tuple[str, float], Point] = {}
    controls: dict[str, dict[tuple[str, float], Point]] = {
        name: {} for name in configs if name != "base"
    }
    all_base_points = []
    for geometry in GEOMETRIES:
        for width in WIDTHS:
            point = _run_point(geometry, width, configs["base"], args)
            base[(geometry, width)] = point
            all_base_points.append(point)
            _save_point(point, args.output)
    _atomic_write_csv(
        args.output / "metrics.csv",
        [
            "config_id", "geometry", "width_over_core", "r_start_um",
            "r_end_um", "radius_um", "field_points", "field_grid_points",
            "integration_grid_points", "samples_per_feature", "min_samples",
            "max_samples", "rip_nodes", "field_file", "rho", "rmax_over_rc",
            "width_5_95_over_rc", "effective_index", "confinement_fraction",
            "mode_labels", "exactly_two_mode", "search_complete", "warnings",
            "failure_codes", "error", "boundary_fraction",
        ],
        [_metric_row(point) for point in all_base_points],
    )
    _atomic_write_csv(
        args.output / "modes.csv",
        [
            "config_id", "geometry", "width_over_core", "mode",
            "angular_order", "radial_order", "effective_index",
            "confinement_fraction", "warnings",
        ],
        [row for point in all_base_points for row in _mode_rows(point)],
    )
    _atomic_write_csv(
        args.output / "config_used.csv",
        [
            "config_id", "geometry", "width_over_core", "wavelength_nm",
            "core_index", "cladding_index", "core_radius_um", "profile_end_um",
            "radius_um", "field_points", "field_grid_points",
            "samples_per_feature", "min_samples", "max_samples",
            "integration_grid_points", "rip_nodes", "scan_points",
        ],
        [_config_row(point, args) for point in all_base_points],
    )
    for name, config in configs.items():
        if name == "base":
            continue
        for geometry in GEOMETRIES:
            for width in WIDTHS:
                point = _run_point(geometry, width, config, args)
                controls[name][(geometry, width)] = point
                if name in {"field", "integration"}:
                    _save_point(point, args.output)

    grid_rows = _comparison_rows(base, controls, args)
    rip_rows = _rip_rows(base, controls)
    radius_rows = _radius_rows(base, controls)
    _atomic_write_csv(
        args.output / "comparison_grid.csv",
        [
            "config_id", "base_config_id", "geometry", "width_over_core",
            "changed_parameter", "base_value", "candidate_value",
            "field_grid_base", "field_grid_candidate", "integration_grid_base",
            "integration_grid_candidate", "rho_base", "rho_candidate",
            "absolute_difference", "within_threshold",
        ],
        grid_rows,
    )
    _atomic_write_csv(
        args.output / "comparison_rip.csv",
        [
            "config_id", "geometry", "width_over_core", "rip_base",
            "rip_candidate", "rho_base", "rho_candidate",
            "absolute_difference", "within_threshold",
        ],
        rip_rows,
    )
    _atomic_write_csv(
        args.output / "comparison_radius.csv",
        [
            "config_id", "rho_300", "rho_500", "relative_rho_difference",
            "neff_300", "neff_500", "relative_neff_difference",
            "boundary_fraction_300", "boundary_fraction_500",
            "rho_within_threshold", "neff_within_threshold",
            "boundary_300_within_threshold", "boundary_500_within_threshold",
            "within_threshold",
        ],
        radius_rows,
    )
    summary = _analysis(base, grid_rows, rip_rows, radius_rows)
    _atomic_write_csv(
        args.output / "decision.csv",
        ["quantity", "value"],
        [[key, value] for key, value in summary["checks"].items()]
        + [[key, value] for key, value in summary["deltas"].items()]
        + [
            ["contrast_sym_minus_fixed_outer", summary["contrast_sym_minus_fixed_outer"]],
            ["contrast_fixed_inner_minus_sym", summary["contrast_fixed_inner_minus_sym"]],
            ["spread", summary["spread"]],
            ["outcome", summary["outcome"]],
        ],
    )
    _plot_rho(base, args.output)
    _plot_fields(base, args.output)
    _write_environment(args.output, args)
    print(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2))
    return 0 if all(summary["checks"].values()) else 1


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def main(argv: list[str] | None = None) -> int:
    parsed = build_parser().parse_args(argv)
    args = Arguments(
        output=parsed.output,
        wavelength_nm=parsed.wavelength_nm,
        core_index=parsed.core_index,
        cladding_index=parsed.cladding_index,
        core_radius_um=parsed.core_radius_um,
        profile_end_um=parsed.profile_end_um,
        field_points=parsed.field_points,
        field_control=parsed.field_control,
        integration_features=parsed.integration_features,
        integration_min_samples=parsed.integration_min_samples,
        integration_max_samples=parsed.integration_max_samples,
        radii_um=parsed.radii_um,
        base_rip_nodes=parsed.base_rip_nodes,
        control_rip_nodes=parsed.control_rip_nodes,
        scan_points=parsed.scan_points,
    )
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"analyze_transition_geometry: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

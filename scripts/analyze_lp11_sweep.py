#!/usr/bin/env python3
"""Run LP11 transition-width sweeps and one-variable sensitivity checks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fiber_modes import (
    FiberParameters,
    LPMode,
    ModeAnalysis,
    RadialProfile,
    SolverOptions,
    analyze,
    build_width_sweep,
    failure_codes_for,
    measure_lp11,
    read_profile_metadata,
    tail_audit,
    write_profile,
)
from fiber_modes.io import _atomic_write_csv
from fiber_modes.plotting import plot_lp11_sweep
from fiber_modes.solver import _Context, _confinement, _mode_field


SOURCE_FILES = (
    "fiber_modes/__init__.py",
    "fiber_modes/__main__.py",
    "fiber_modes/analysis.py",
    "fiber_modes/cli.py",
    "fiber_modes/io.py",
    "fiber_modes/models.py",
    "fiber_modes/plotting.py",
    "fiber_modes/profiles.py",
    "fiber_modes/solver.py",
    "scripts/analyze_lp11_sweep.py",
    "scripts/find_two_mode_point.py",
    "tests/test_fiber_modes.py",
)


@dataclass(frozen=True)
class RunConfig:
    radius_um: float
    field_points: int
    samples_per_feature: int
    min_samples: int
    max_samples: int
    rip_nodes: int
    scan_points: int = 240
    effective_index_tolerance: float = 1e-9
    max_angular_order: int = 64


@dataclass
class RunRecord:
    width: float
    config: RunConfig
    profile: RadialProfile
    analysis: object
    metrics: object | None
    error: str


@dataclass(frozen=True)
class Comparison:
    kind: str
    width: float
    baseline: RunRecord
    candidate: RunRecord
    step_index: int = 0


@dataclass(frozen=True)
class Point:
    width_over_core: float
    profile: RadialProfile
    analysis: object
    metrics: object


def _numbers(value: str) -> list[float]:
    try:
        result = [float(part) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("values must be non-empty and distinct")
    return result


def _integers(value: str) -> list[int]:
    numbers = _numbers(value)
    if any(number < 2 or not number.is_integer() for number in numbers):
        raise argparse.ArgumentTypeError("integers must be at least 2")
    return [int(number) for number in numbers]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument(
        "--widths",
        type=_numbers,
        default=[0.0, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.325, 0.35, 0.4],
    )
    parser.add_argument("--wavelength-nm", type=float, default=1064.0)
    parser.add_argument("--core-index", type=float, default=1.450)
    parser.add_argument("--cladding-index", type=float, default=1.444)
    parser.add_argument("--core-radius-um", type=float, default=4.1)
    parser.add_argument("--profile-end-um", type=float, default=10.0)
    parser.add_argument(
        "--max-radius-um", type=_numbers, default=[300.0, 500.0]
    )
    parser.add_argument("--rip-nodes", type=_integers, default=[4, 9, 17, 33, 65])
    parser.add_argument("--base-rip-nodes", type=int, default=4)
    parser.add_argument(
        "--field-points",
        type=_integers,
        default=[64000, 1000, 2000, 4000, 8000, 16000, 32000, 64000],
    )
    parser.add_argument(
        "--base-field-points",
        type=int,
        default=64000,
        help="converged field grid used for the reported rho and one-variable checks",
    )
    parser.add_argument("--scan-points", type=int, default=240)
    parser.add_argument("--effective-index-tolerance", type=float, default=1e-9)
    parser.add_argument("--max-angular-order", type=int, default=64)
    parser.add_argument("--min-confined-fraction", type=float, default=0.0)
    parser.add_argument("--boundary-decay-fraction", type=float, default=1e-4)
    parser.add_argument("--samples-per-feature", type=_integers, default=[64, 128])
    parser.add_argument("--min-samples", type=int, default=512)
    parser.add_argument(
        "--max-samples", type=_integers, default=[16384, 32768]
    )
    parser.add_argument("--base-samples-per-feature", type=int, default=64)
    parser.add_argument("--base-max-samples", type=int, default=16384)
    parser.add_argument(
        "--allow-non-300-base-radius",
        action="store_true",
        help="allow an exploratory set of radii other than the recorded 300/500 pair",
    )
    parser.add_argument(
        "--comparison-tolerance",
        type=float,
        default=0.001,
        help="relative rho tolerance for field, integration, and RIP checks",
    )
    parser.add_argument(
        "--radius-tolerance",
        type=float,
        default=0.01,
        help="relative rho and n_eff tolerance for the 300/500 um radius check",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--planning-dir",
        type=Path,
        help="directory containing search.csv and selection.csv from the working-point run",
    )
    parser.add_argument(
        "--test-evidence",
        type=Path,
        help="unittest log proving the regression suite passed before the run",
    )
    parser.add_argument(
        "--profiles-only",
        action="store_true",
        help="write base profiles and parameters without running the solver",
    )
    parser.add_argument(
        "--search-two-mode",
        action="store_true",
        help="evaluate the nine wavelength/cladding working-point candidates",
    )
    parser.add_argument(
        "--radius-compare",
        action="store_true",
        help="evaluate each radius once with fixed field, integration, and RIP settings",
    )
    parser.add_argument(
        "--field-grid",
        action="store_true",
        help="compare field_points with fixed integration and RIP settings",
    )
    parser.add_argument(
        "--integration-grid",
        action="store_true",
        help="compare samples_per_feature and max_samples with fixed field settings",
    )
    parser.add_argument(
        "--rip-grid",
        action="store_true",
        help="cross the requested RIP-node settings",
    )
    parser.add_argument(
        "--small-width-grid",
        action="store_true",
        help="compare field points 250 through 8000 at width 0.05 Rc",
    )
    parser.add_argument(
        "--radius-grid",
        action="store_true",
        help="use an explicit radius/field/integration/RIP cross product",
    )
    parser.add_argument(
        "--wavelengths-nm",
        type=_numbers,
        default=[1000.0, 1020.0, 1040.0, 1064.0, 1080.0, 1100.0],
    )
    parser.add_argument(
        "--cladding-indices",
        type=_numbers,
        default=[1.440, 1.442, 1.444, 1.446],
    )
    parser.add_argument("--width-over-core", type=float, default=0.2)
    return parser


def _load_named_profiles(directory: Path) -> list[tuple[float, RadialProfile]]:
    from fiber_modes import load_profile

    profiles = []
    for path in sorted(directory.glob("*.csv")):
        width_value = read_profile_metadata(path).get("width_over_core")
        try:
            width = float(width_value) if width_value is not None else None
        except ValueError:
            width = None
        if width is None:
            try:
                width = float(path.stem.removeprefix("w_"))
            except ValueError as exc:
                raise ValueError(
                    f"cannot infer width_over_core from profile {path}"
                ) from exc
        profiles.append((width, load_profile(path, radius_unit="um")))
    if not profiles:
        raise ValueError(f"no profile CSV files found in {directory}")
    return profiles


def _base_config(args) -> RunConfig:
    requested_radii = set(args.max_radius_um)
    full_radius_check = {300.0, 500.0}.issubset(requested_radii)
    if not full_radius_check and not args.allow_non_300_base_radius:
        raise ValueError(
            "recorded radius check requires the 300 and 500 um pair; "
            "use --allow-non-300-base-radius for an exploratory run"
        )
    return RunConfig(
        radius_um=300.0,
        field_points=args.base_field_points,
        samples_per_feature=args.base_samples_per_feature,
        min_samples=args.min_samples,
        max_samples=args.base_max_samples,
        rip_nodes=args.base_rip_nodes,
        scan_points=getattr(args, "scan_points", 240),
        effective_index_tolerance=getattr(args, "effective_index_tolerance", 1e-9),
        max_angular_order=getattr(args, "max_angular_order", 64),
    )


def _config_set(args) -> tuple[list[RunConfig], list[RunConfig]]:
    """Return the 12-profile base set and the additional comparisons separately."""
    base = _base_config(args)
    base_set = [base]
    # The converged base is evaluated twice so ``_reuse_field_grid`` can build
    # the final 32000-to-64000 field pair without replacing its source record.
    checks = []
    if getattr(args, "field_grid", False):
        checks.extend(
            _replacement_configs(
                base,
                "field_points",
                dict.fromkeys(
                    value for value in args.field_points if value != base.field_points
                ),
            )
        )
    if getattr(args, "integration_grid", False):
        checks.extend(
            RunConfig(
                base.radius_um,
                base.field_points,
                feature,
                args.min_samples,
                maximum,
                base.rip_nodes,
                base.scan_points,
                base.effective_index_tolerance,
                base.max_angular_order,
            )
            for feature, maximum in zip(args.samples_per_feature, args.max_samples, strict=True)
            if (feature, maximum) != (base.samples_per_feature, base.max_samples)
        )
    if getattr(args, "rip_grid", False):
        checks.extend(
            RunConfig(
                base.radius_um,
                base.field_points,
                base.samples_per_feature,
                base.min_samples,
                base.max_samples,
                nodes,
                base.scan_points,
                base.effective_index_tolerance,
                base.max_angular_order,
            )
            for nodes in args.rip_nodes
            if nodes != base.rip_nodes
        )
    checks.append(base)
    return base_set, checks


def _radius_config(args) -> RunConfig:
    return _replacement_configs(_base_config(args), "radius_um", (500.0,))[0]


def _configs(args) -> list[RunConfig]:
    base = _base_config(args)
    if args.radius_grid:
        return [
            RunConfig(
                radius,
                field,
                feature,
                args.min_samples,
                maximum,
                nodes,
                args.scan_points,
                args.effective_index_tolerance,
                args.max_angular_order,
            )
            for radius in args.max_radius_um
            for field in args.field_points
            for feature, maximum in zip(
                args.samples_per_feature, args.max_samples, strict=True
            )
            for nodes in args.rip_nodes
        ]
    configs = [base]
    if args.radius_compare:
        configs.extend(
            _replacement_configs(
                base,
                "radius_um",
                (value for value in args.max_radius_um if value != base.radius_um),
            )
        )
    if args.field_grid:
        configs.extend(
            _replacement_configs(
                base,
                "field_points",
                (value for value in args.field_points if value != base.field_points),
            )
        )
    if args.integration_grid:
        configs.extend(
            RunConfig(
                base.radius_um,
                base.field_points,
                feature,
                args.min_samples,
                maximum,
                base.rip_nodes,
                base.scan_points,
                base.effective_index_tolerance,
                base.max_angular_order,
            )
            for feature, maximum in zip(
                args.samples_per_feature, args.max_samples, strict=True
            )
            if (feature, maximum)
            != (base.samples_per_feature, base.max_samples)
        )
    if args.rip_grid:
        configs.extend(
            RunConfig(
                base.radius_um,
                base.field_points,
                base.samples_per_feature,
                base.min_samples,
                base.max_samples,
                nodes,
                base.scan_points,
                base.effective_index_tolerance,
                base.max_angular_order,
            )
            for nodes in args.rip_nodes
            if nodes != base.rip_nodes
        )
    unique = []
    for config in configs:
        if config not in unique:
            unique.append(config)
    return unique


def _replacement_configs(base: RunConfig, field: str, values) -> list[RunConfig]:
    """Return only one-variable replacements of the explicit base config."""
    config = base.__dict__
    return [RunConfig(**{**config, field: value}) for value in values]


def _supports_field_reuse(
    base: RunConfig,
    candidate: RunConfig,
) -> bool:
    """Field-only changes can reuse roots when solver settings are identical."""
    return (
        candidate.radius_um == base.radius_um
        and candidate.samples_per_feature == base.samples_per_feature
        and candidate.min_samples == base.min_samples
        and candidate.max_samples == base.max_samples
        and candidate.rip_nodes == base.rip_nodes
        and candidate.field_points != base.field_points
    )


def _run_one(profile: RadialProfile, config: RunConfig, args) -> RunRecord:
    parameters = FiberParameters(
        wavelengths=(args.wavelength_nm * 1e-9,),
        max_radius=config.radius_um * 1e-6,
        cladding_index=args.cladding_index,
        max_angular_order=getattr(args, "max_angular_order", 64),
        min_confined_fraction=getattr(args, "min_confined_fraction", 0.0),
        boundary_decay_fraction=getattr(args, "boundary_decay_fraction", 1e-4),
    )
    options = SolverOptions(
        samples_per_feature=config.samples_per_feature,
        min_samples=config.min_samples,
        max_samples=config.max_samples,
        scan_points=config.scan_points,
        effective_index_tolerance=config.effective_index_tolerance,
        max_angular_order=config.max_angular_order,
        field_points=config.field_points,
    )
    try:
        result = analyze(profile, parameters, options=options)
    except (ValueError, RuntimeError) as exc:
        result = ModeAnalysis(
            profile=profile,
            parameters=parameters,
            results=[],
            search_complete=False,
            warnings=[str(exc)],
            failure_codes=["PROFILE_INVALID"],
            options=options,
        )
        return RunRecord(0.0, config, profile, result, None, str(exc))
    try:
        metrics = measure_lp11(result, args.core_radius_um * 1e-6)
        error = ""
    except (ValueError, RuntimeError) as exc:
        metrics = None
        error = str(exc)
    return RunRecord(0.0, config, profile, result, metrics, error)


def _reuse_field_grid(
    source: RunRecord, config: RunConfig, core_radius: float
) -> RunRecord:
    """Rebuild only the saved LP11 field; eigenvalues stay fixed."""
    from copy import deepcopy

    result = deepcopy(source.analysis)
    from dataclasses import replace

    if source.analysis.options is None:
        raise RuntimeError("base analysis has no solver options")
    options = replace(source.analysis.options, field_points=config.field_points)
    modes = [item for item in result.modes if item.label == "LP11"]
    if len(modes) != 1:
        raise RuntimeError("field-grid reuse requires exactly one LP11 family")
    mode = modes[0]
    edge = config.radius_um * 1e-6
    profile = source.profile
    from fiber_modes.solver import field_from_effective_index

    radius, field, confinement = field_from_effective_index(
        profile,
        effective_index=mode.effective_index,
        angular_order=mode.angular_order,
        wavelength=mode.wavelength,
        max_radius=edge,
        field_points=config.field_points,
    )
    mode.radial_radius = radius
    mode.radial_field = field
    mode.confinement_fraction = confinement
    result.options = options
    try:
        metrics = measure_lp11(result, core_radius)
    except (ValueError, RuntimeError):
        metrics = None
        error = "field-grid LP11 metric is unavailable"
    else:
        error = ""
    return RunRecord(0.0, config, profile, result, metrics, error)


def _run_series(profiles, args) -> list[RunRecord]:
    records = []
    base_set, check_configs = _config_set(args)
    generated = getattr(args, "profiles", None) is None
    base = _base_config(args)
    for width, supplied in profiles:
        width_configs = [*base_set, _radius_config(args)]
        smooth_width = width in {0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4}
        if not smooth_width:
            width_configs = [*base_set, _radius_config(args)]
        else:
            width_configs = [*base_set, _radius_config(args), *check_configs]
            if getattr(args, "small_width_grid", False) and width == 0.05:
                width_configs.extend(
                    _replacement_configs(
                        base, "field_points", (250, 500)
                    )
                )
        base_record = None
        unique_configs = []
        for config in width_configs:
            if config not in unique_configs:
                unique_configs.append(config)
        for config in unique_configs:
            run_profile = supplied
            if generated and config.rip_nodes != base.rip_nodes:
                run_profile = build_width_sweep(
                    [width],
                    core_radius=args.core_radius_um * 1e-6,
                    core_index=args.core_index,
                    cladding_index=args.cladding_index,
                    transition_nodes=config.rip_nodes,
                    profile_end_radius=args.profile_end_um * 1e-6,
                )[0][1]
            if (
                base_record is not None
                and _supports_field_reuse(base, config)
            ):
                record = _reuse_field_grid(
                    base_record, config, args.core_radius_um * 1e-6
                )
            else:
                record = _run_one(run_profile, config, args)
            record.width = width
            records.append(record)
            if config == base:
                base_record = record
        report_record = next(
            (
                record
                for record in records[-len(unique_configs):]
                if record.config == base
            ),
            None,
        )
        if report_record is None:
            raise RuntimeError(f"no report configuration for width {width:g}")
        for config in unique_configs:
            if (
                config.rip_nodes != base.rip_nodes
                and not any(
                    record.config == config
                    for record in records[-len(unique_configs) :]
                )
            ):
                raise RuntimeError(f"missing RIP configuration for width {width:g}")
    return records


def _is_radius_only(base: RunConfig, candidate: RunConfig) -> bool:
    """Whether two configurations differ only in computational radius."""
    return all(
        getattr(base, name) == getattr(candidate, name)
        for name in base.__dataclass_fields__
        if name != "radius_um"
    )


def _relative_change(first, second, attr: str) -> float | None:
    if first is None or second is None:
        return None
    start = getattr(first, attr)
    return abs(getattr(second, attr) - start) / abs(start)


def _relative_difference(first: float | None, second: float | None) -> float | None:
    if first is None or second is None:
        return None
    return abs(second - first) / abs(first)


def _config_id(config: RunConfig) -> str:
    return (
        f"r{config.radius_um:g}-f{config.field_points}-s{config.samples_per_feature}-"
        f"m{config.max_samples}-n{config.rip_nodes}"
    )


def _config_values(args, config: RunConfig) -> list[object]:
    return [
        f"w{config.width:.3f}-{_config_id(config)}" if hasattr(config, "width") else _config_id(config),
        args.wavelength_nm,
        args.core_index,
        args.cladding_index,
        args.core_radius_um,
        config.rip_nodes,
        args.profile_end_um,
        config.radius_um,
        config.field_points,
        config.samples_per_feature,
        config.min_samples,
        config.max_samples,
        config.scan_points,
        config.effective_index_tolerance,
        config.max_angular_order,
        args.min_confined_fraction,
        args.boundary_decay_fraction,
    ]


def _config_id_for(width: float, config: RunConfig) -> str:
    return f"w{width:.3f}-{_config_id(config)}"


def _expected_full_protocol(args) -> bool:
    """The CLI runs the complete contract unless the caller selected a subset."""
    return not any(
        getattr(args, name, False)
        for name in (
            "radius_compare",
            "field_grid",
            "integration_grid",
            "rip_grid",
            "small_width_grid",
            "radius_grid",
        )
    )


def _enable_full_protocol(args) -> None:
    if not any(
        getattr(args, name, False)
        for name in (
            "radius_compare",
            "field_grid",
            "integration_grid",
            "rip_grid",
            "small_width_grid",
            "radius_grid",
        )
    ):
        args.radius_compare = True
        args.field_grid = True
        args.integration_grid = True
        args.rip_grid = True
        args.small_width_grid = True


def _profile_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _transition_edges(width: float, core_radius_um: float) -> tuple[float, float]:
    half = width * core_radius_um / 2.0
    return core_radius_um - half, core_radius_um + half


def _metric_row(record: RunRecord, args) -> list[object]:
    analysis = record.analysis
    metrics = record.metrics
    labels = " | ".join(mode.label for mode in analysis.modes)
    codes = failure_codes_for(analysis, metric_available=metrics is not None)
    return [
        record.width,
        record.config.radius_um,
        _config_id_for(record.width, record.config),
        record.config.field_points,
        record.config.samples_per_feature,
        record.config.min_samples,
        record.config.max_samples,
        record.config.rip_nodes,
        analysis.integration_grid_points,
        analysis.field_grid_points,
        analysis.field_grid_kind,
        analysis.field_internal_nodes,
        analysis.field_tail_nodes,
        labels,
        analysis.search_complete,
        " | ".join(analysis.warnings),
        bool(metrics and metrics.exactly_two_mode),
        None if metrics is None else metrics.rho,
        None if metrics is None else metrics.rmax_over_rc,
        None if metrics is None else metrics.width_5_95_over_rc,
        None if metrics is None else metrics.effective_index,
        None if metrics is None else metrics.confinement_fraction,
        " | ".join(codes),
        record.error,
    ]


def _config_row(record: RunRecord, args) -> list[object]:
    config = record.config
    return [
        _config_id_for(record.width, config),
        args.wavelength_nm,
        args.core_index,
        args.cladding_index,
        args.core_radius_um,
        record.width,
        args.profile_end_um,
        config.radius_um,
        config.field_points,
        config.samples_per_feature,
        config.min_samples,
        config.max_samples,
        config.rip_nodes,
        config.scan_points,
        config.effective_index_tolerance,
        config.max_angular_order,
        args.min_confined_fraction,
        args.boundary_decay_fraction,
    ]


def _mode_rows(records: list[RunRecord]) -> list[list[object]]:
    rows = []
    for record in records:
        warnings = " | ".join(record.analysis.warnings)
        for mode in record.analysis.modes:
            rows.append(
                [
                    _config_id_for(record.width, record.config),
                    record.width,
                    record.config.radius_um,
                    mode.label,
                    mode.angular_order,
                    mode.radial_order,
                    mode.effective_index,
                    mode.confinement_fraction,
                    mode.radial_zero_count,
                    warnings,
                ]
            )
    return rows


def _failure_rows(records: list[RunRecord], args) -> list[list[object]]:
    rows = []
    for record in records:
        codes = failure_codes_for(
            record.analysis, metric_available=record.metrics is not None
        )
        if not codes:
            continue
        config_json = json.dumps(
            {
                "width_over_core": record.width,
                "config_id": _config_id_for(record.width, record.config),
                "radius_um": record.config.radius_um,
                "field_points": record.config.field_points,
                "samples_per_feature": record.config.samples_per_feature,
                "min_samples": record.config.min_samples,
                "max_samples": record.config.max_samples,
                "rip_nodes": record.config.rip_nodes,
                "scan_points": record.config.scan_points,
                "effective_index_tolerance": record.config.effective_index_tolerance,
                "max_angular_order": record.config.max_angular_order,
                "wavelength_nm": args.wavelength_nm,
                "core_index": args.core_index,
                "cladding_index": args.cladding_index,
                "core_radius_um": args.core_radius_um,
                "profile_end_um": args.profile_end_um,
                "min_confined_fraction": args.min_confined_fraction,
                "boundary_decay_fraction": args.boundary_decay_fraction,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        for code in codes:
            rows.append(
                [
                    record.width,
                    record.config.radius_um,
                    "solve" if record.error else "acceptance",
                    code,
                    record.error or " | ".join(record.analysis.warnings),
                    config_json,
                ]
            )
    return rows


def _tail_rows(records: list[RunRecord], args) -> list[list[object]]:
    """Audit each profile/radius on a sequence of dense control grids."""
    rows: list[list[object]] = []
    base = _base_config(args)
    eligible = {base, _radius_config(args)}
    grids = (20000, 40000, 80000, 160000)
    for record in records:
        if record.config not in eligible or record.metrics is None:
            continue
        mode = next(
            (item for item in record.analysis.modes if item.label == "LP11"),
            None,
        )
        if mode is None:
            continue
        _, outer = _transition_edges(record.width, args.core_radius_um)
        series_id = f"w{record.width:.3f}-r{record.config.radius_um:g}-tail"
        previous_rho = None
        convergence_step = None
        for step_index, points in enumerate(grids):
            audit = tail_audit(
                record.profile,
                mode,
                max_radius=record.config.radius_um * 1e-6,
                core_radius=args.core_radius_um * 1e-6,
                transition_outer_radius=outer * 1e-6,
                control_grid_points=points,
            )
            rho_dense = float(audit["rho_dense"])
            consecutive = (
                None
                if previous_rho is None
                else abs(rho_dense - previous_rho) / abs(previous_rho)
            )
            boundary_ok = float(audit["boundary_field_fraction"]) <= 1e-4
            report_vs_dense = float(audit["relative_rho_change"])
            step_passes = bool(
                report_vs_dense <= args.comparison_tolerance
                and (consecutive is None or consecutive <= args.comparison_tolerance)
                and boundary_ok
            )
            if step_passes and convergence_step is None:
                convergence_step = step_index
            state = "within_threshold" if step_passes else "not_within_threshold"
            rows.append(
                [
                    series_id,
                    step_index,
                    record.width,
                    record.config.radius_um,
                    audit["rho_report"],
                    rho_dense,
                    audit["relative_rho_change"],
                    audit["boundary_field_fraction"],
                    audit["tail_rho_contribution"],
                    audit["tail_energy_fraction"],
                    points,
                    audit["audit_n_eff"],
                    convergence_step,
                    consecutive,
                    state,
                ]
            )
            previous_rho = rho_dense
    return rows


def _selected_configs(args) -> list[RunConfig]:
    """Return the run configurations required by the selected checks."""
    return _configs(args)


def _scan_roots_for_test(*args, **kwargs):
    """Compatibility hook retained for the two-empty-order regression test."""
    from fiber_modes.solver import _scan_roots

    return _scan_roots(*args, **kwargs)


def _comparisons(records: list[RunRecord]) -> list[Comparison]:
    grouped: dict[float, list[RunRecord]] = {}
    for record in records:
        grouped.setdefault(record.width, []).append(record)
    comparisons = []
    for width, group in grouped.items():
        if not group:
            continue
        baseline = group[0]
        changes = [
            (name, getattr(record.config, name))
            for record in group[1:]
            for name in baseline.config.__dataclass_fields__
            if getattr(record.config, name) != getattr(baseline.config, name)
        ]
        kinds = sorted({name for name, _ in changes})
        if kinds == ["max_samples", "samples_per_feature"]:
            kind = "integration_grid"
        elif len(kinds) != 1:
            # Keep ambiguous/cross-product comparisons visible instead of
            # assigning them to an unrelated one-variable sensitivity test.
            kind = "cross-product"
        else:
            kind = kinds[0]
        comparisons.extend(
            Comparison(kind, width, baseline, candidate) for candidate in group[1:]
        )
    return comparisons


def _design_comparisons(records: list[RunRecord], args) -> list[Comparison]:
    """Pair consecutive configurations in each independent one-variable series."""
    grouped: dict[float, list[RunRecord]] = {}
    for record in records:
        grouped.setdefault(record.width, []).append(record)
    base = _base_config(args)
    checks = []
    if getattr(args, "radius_compare", False):
        checks.append("radius_um")
    if getattr(args, "field_grid", False):
        checks.append("field_points")
    if getattr(args, "small_width_grid", False):
        checks.append("small_width_field")
    if getattr(args, "integration_grid", False):
        checks.append("integration_grid")
    if getattr(args, "rip_grid", False):
        checks.append("rip_nodes")
    comparisons: list[Comparison] = []
    for width, group in grouped.items():
        for kind in checks:
            if kind == "radius_um":
                series = sorted(group, key=lambda record: record.config.radius_um)
                changed = {"radius_um"}
            elif kind in {"field_points", "small_width_field"}:
                series = sorted(group, key=lambda record: record.config.field_points)
                if kind == "small_width_field":
                    if width != 0.05:
                        continue
                    series = [
                        record
                        for record in series
                        if record.config.field_points in {250, 500, 1000, 2000, 4000, 8000}
                    ]
                else:
                    series = [
                        record
                        for record in series
                        if record.config.field_points in set(args.field_points)
                    ]
                changed = {"field_points"}
            elif kind == "integration_grid":
                series = sorted(
                    group,
                    key=lambda record: (
                        record.config.samples_per_feature,
                        record.config.max_samples,
                    ),
                )
                changed = {"samples_per_feature", "max_samples"}
            else:
                series = sorted(group, key=lambda record: record.config.rip_nodes)
                changed = {"rip_nodes"}
            series = [
                record
                for record in series
                if all(
                    getattr(record.config, name) == getattr(base, name)
                    for name in record.config.__dataclass_fields__
                    if name not in changed
                )
            ]
            unique_series = []
            seen = set()
            for record in series:
                if record.config not in seen:
                    seen.add(record.config)
                    unique_series.append(record)
            for step_index, (previous, current) in enumerate(
                zip(unique_series, unique_series[1:])
            ):
                comparison_kind = (
                    "small_width_field"
                    if kind == "small_width_field"
                    else kind
                )
                comparisons.append(
                    Comparison(comparison_kind, width, previous, current, step_index)
                )
    return comparisons

def _comparison_label(comparison: Comparison) -> str:
    return comparison.kind


def _changes(records: list[RunRecord], args=None) -> list[list]:
    comparisons = (
        _comparisons(records) if args is None else _design_comparisons(records, args)
    )
    rows = []
    for comparison in comparisons:
        baseline = comparison.baseline
        candidate = comparison.candidate
        rows.append(
            [
                _comparison_label(comparison),
                comparison.width,
                baseline.config,
                candidate.config,
                baseline.metrics.rho if baseline.metrics else None,
                candidate.metrics.rho if candidate.metrics else None,
                _relative_change(baseline.metrics, candidate.metrics, "rho"),
                _relative_change(
                    baseline.metrics, candidate.metrics, "effective_index"
                ),
                baseline.analysis.integration_grid_points,
                candidate.analysis.integration_grid_points,
                bool(
                    baseline.metrics
                    and candidate.metrics
                    and baseline.metrics.exactly_two_mode
                    and candidate.metrics.exactly_two_mode
                    and baseline.analysis.search_complete
                    and candidate.analysis.search_complete
                    and not baseline.analysis.warnings
                    and not candidate.analysis.warnings
                ),
                baseline.metrics.effective_index if baseline.metrics else None,
                candidate.metrics.effective_index if candidate.metrics else None,
            ]
        )
    return rows


def _comparison_rows(records: list[RunRecord], args) -> list[list[object]]:
    rows = []
    for comparison in _design_comparisons(records, args):
        baseline = comparison.baseline
        candidate = comparison.candidate
        metrics_available = baseline.metrics is not None and candidate.metrics is not None
        both = bool(metrics_available and baseline.metrics.exactly_two_mode and candidate.metrics.exactly_two_mode)
        relative_rho = _relative_difference(
            None if baseline.metrics is None else baseline.metrics.rho,
            None if candidate.metrics is None else candidate.metrics.rho,
        )
        relative_neff = _relative_difference(
            None if baseline.metrics is None else baseline.metrics.effective_index,
            None if candidate.metrics is None else candidate.metrics.effective_index,
        )
        if comparison.kind == "integration_grid":
            baseline_value = (
                f"{baseline.config.samples_per_feature}|{baseline.config.min_samples}|"
                f"{baseline.config.max_samples}"
            )
            candidate_value = (
                f"{candidate.config.samples_per_feature}|{candidate.config.min_samples}|"
                f"{candidate.config.max_samples}"
            )
        elif comparison.kind == "radius_um":
            baseline_value = baseline.config.radius_um
            candidate_value = candidate.config.radius_um
        elif comparison.kind in {"field_points", "small_width_field"}:
            baseline_value = baseline.config.field_points
            candidate_value = candidate.config.field_points
        else:
            baseline_value = baseline.config.rip_nodes
            candidate_value = candidate.config.rip_nodes
        threshold = (
            args.radius_tolerance
            if comparison.kind == "radius_um"
            else args.comparison_tolerance
        )
        if not both:
            state = "not_evaluated"
        elif relative_rho is None:
            state = "not_evaluated"
        elif (
            comparison.kind == "radius_um"
            and relative_neff is not None
            and relative_neff > threshold
        ):
            state = "above_threshold"
        elif relative_rho <= threshold:
            state = "within_threshold"
        else:
            state = "above_threshold"
        label = _comparison_label(comparison)
        series_id = f"w{comparison.width:.3f}-{comparison.kind}"
        step_index = comparison.step_index
        rows.append(
            [
                label,
                series_id,
                step_index,
                comparison.width,
                _config_id_for(comparison.width, baseline.config),
                _config_id_for(comparison.width, candidate.config),
                "samples_per_feature|min_samples|max_samples"
                if comparison.kind == "integration_grid"
                else (
                    "field_points"
                    if comparison.kind == "small_width_field"
                    else comparison.kind
                ),
                baseline_value,
                candidate_value,
                both,
                None if baseline.metrics is None else baseline.metrics.rho,
                None if candidate.metrics is None else candidate.metrics.rho,
                relative_rho,
                None if baseline.metrics is None else baseline.metrics.effective_index,
                None if candidate.metrics is None else candidate.metrics.effective_index,
                relative_neff,
                baseline.analysis.integration_grid_points,
                candidate.analysis.integration_grid_points,
                baseline.config.field_points,
                candidate.config.field_points,
                baseline.config.rip_nodes,
                candidate.config.rip_nodes,
                threshold,
                relative_rho,
                step_index,
                state,
            ]
        )
    return rows


def _summary(records: list[RunRecord]) -> tuple[str, str]:
    exactly_two = all(
        record.metrics is not None
        and record.metrics.exactly_two_mode
        and record.analysis.search_complete
        and not record.analysis.warnings
        for record in records
    )
    reasons = []
    seen_reasons = set()
    for record in records:
        reason = None
        if record.metrics is None:
            reason = f"w={record.width:g}: {record.error}"
        elif not record.metrics.exactly_two_mode:
            reason = f"w={record.width:g}: modes={','.join(record.metrics.mode_labels)}"
        elif not record.analysis.search_complete or record.analysis.warnings:
            reason = f"w={record.width:g}: incomplete search or warning"
        if reason is not None and reason not in seen_reasons:
            reasons.append(reason)
            seen_reasons.add(reason)
    return (
        "complete two-mode metrics for every planned profile"
        if exactly_two
        else "diagnostic only; no scientific outcome can be assigned",
        "; ".join(reasons),
    )


def _write_report(output: Path, records: list[RunRecord], changes) -> None:
    status, reason = _summary(records)
    grid_values = sorted({record.analysis.integration_grid_points for record in records})
    report = [
        "# LP11 transition-width diagnostic",
        "",
        "The metric is the intensity-weighted radial RMS radius divided by the core radius.",
        "",
        f"Status: {status}.",
        f"Integration-grid lengths evaluated: {', '.join(map(str, grid_values))}.",
    ]
    if reason:
        report.extend(["", f"Reasons: {reason}."])
    report.extend(
        [
            "",
            "The table uses the exact three-part condition: exactly LP01 and LP11, "
            "a completed search, and no warnings. The diagnostic-only column is "
            "true for every other case.",
        ]
    )
    report.extend(
        [
            "",
            "| width/Rc | radius um | field points | samples/feature | max samples | RIP nodes | integration points | modes | exact two-mode | diagnostic only | rho | n_eff | error |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for record in records:
        config = record.config
        metrics = record.metrics
        report.append(
            f"| {record.width:g} | {config.radius_um:g} | {config.field_points} | "
            f"{config.samples_per_feature} | {config.max_samples} | {config.rip_nodes} | "
            f"{record.analysis.integration_grid_points} | "
            f"{' \\| '.join(metrics.mode_labels) if metrics else ''} | "
            f"{metrics.exactly_two_mode if metrics else False} | "
            f"{not (metrics and metrics.exactly_two_mode)} | "
            f"{metrics.rho if metrics else ''} | "
            f"{metrics.effective_index if metrics else ''} | {record.error} |"
        )
    report.extend(
        [
            "",
            "## Paired comparisons",
            "",
            "| comparison | width/Rc | baseline | candidate | rho baseline | rho candidate | relative rho change | relative n_eff change | integration points baseline | integration points candidate | both admissible two-mode | n_eff baseline | n_eff candidate |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in changes:
        report.append("| " + " | ".join(str(item) for item in row) + " |")
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def _comparison_report(output: Path, changes, args) -> None:
    """Write testable thresholds separately from exploratory cross products."""
    kinds = {row[0] for row in changes}
    thresholds = {
        "radius_um": args.radius_tolerance,
        "field_points": args.comparison_tolerance,
        "integration_grid": args.comparison_tolerance,
        "rip_nodes": args.comparison_tolerance,
    }
    rows = []
    for row in changes:
        kind = row[0]
        threshold = thresholds.get(kind)
        relative_rho = row[6]
        relative_neff = row[7]
        admissible = bool(row[10])
        if threshold is None:
            state = "diagnostic cross-product"
        elif not admissible:
            state = "not evaluated: incomplete or non-two-mode input"
        elif relative_rho is None:
            state = "not evaluated: missing number"
        elif kind == "radius_um" and (
            relative_neff is None or relative_neff > threshold
        ):
            state = "above threshold"
        elif relative_rho <= threshold:
            state = "within threshold"
        else:
            state = "above threshold"
        rows.append([*row, threshold, state])
    _atomic_write_csv(
        output / "comparison_status.csv",
        [
            "comparison",
            "width_over_core",
            "baseline",
            "candidate",
            "rho_baseline",
            "rho_candidate",
            "relative_rho_change",
            "relative_n_eff_change",
            "integration_points_baseline",
            "integration_points_candidate",
            "both_admissible_two_mode",
            "n_eff_baseline",
            "n_eff_candidate",
            "threshold",
            "state",
        ],
        rows,
    )


def _validate_existing_output(output: Path) -> None:
    """Never overwrite an earlier numerical run with a new configuration."""
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"output path {output} exists and is not a directory")
    _prepare_output_directory(output)


def _prepare_output_directory(output: Path) -> None:
    """Create a fresh run directory or accept a directory containing only .git."""
    if not output.exists():
        output.mkdir(parents=True)
        return
    entries = list(output.iterdir())
    if not entries:
        return
    if entries == [output / ".git"]:
        raise ValueError(f"output path {output} is a Git checkout; choose a child directory")
    pending = sorted(path.name for path in entries)
    raise FileExistsError(
        f"output directory {output} is not empty; choose a new directory "
        f"(existing entries: {', '.join(pending[:5])})"
    )


def _write_contract_tables(records: list[RunRecord], args) -> tuple[list[list[object]], list[list[object]]]:
    metrics_rows = [_metric_row(record, args) for record in records]
    _atomic_write_csv(
        args.output / "metrics.csv",
        [
            "width_over_core", "radius_um", "config_id", "field_points",
            "samples_per_feature", "min_samples", "max_samples", "rip_nodes",
            "integration_grid_points", "field_grid_points", "field_grid_kind",
            "field_internal_nodes", "field_tail_nodes", "mode_labels",
            "search_complete", "mode_warnings", "exactly_two_mode", "rho",
            "rmax_over_rc", "width_5_95_over_rc", "effective_index",
            "confinement_fraction", "failure_codes", "error",
        ],
        metrics_rows,
    )
    expected_integration = {
        (
            record.width,
            _config_id_for(record.width, record.config),
        ): record.analysis.integration_grid_points
        for record in records
    }
    if len(expected_integration) != len(records):
        raise RuntimeError("integration measurements are not one-to-one with records")
    _atomic_write_csv(
        args.output / "config_used.csv",
        [
            "config_id", "wavelength_nm", "core_index", "cladding_index",
            "core_radius_um", "width_over_core", "profile_end_um", "radius_um",
            "field_points", "samples_per_feature", "min_samples", "max_samples",
            "rip_nodes", "scan_points", "effective_index_tolerance",
            "max_angular_order", "min_confined_fraction",
            "boundary_decay_fraction",
        ],
        [_config_row(record, args) for record in records],
    )
    _atomic_write_csv(
        args.output / "modes.csv",
        [
            "config_id", "width_over_core", "radius_um", "mode",
            "angular_order", "radial_order", "effective_index",
            "confinement_fraction", "radial_zero_count", "warnings",
        ],
        _mode_rows(records),
    )
    _atomic_write_csv(
        args.output / "failures.csv",
        ["width_over_core", "radius_um", "stage", "failure_code", "reason", "config_json"],
        _failure_rows(records, args),
    )
    comparisons = _comparison_rows(records, args)
    _atomic_write_csv(
        args.output / "comparisons.csv",
        [
            "comparison", "series_id", "step_index", "width_over_core",
            "config_id_baseline", "config_id_candidate", "parameter",
            "baseline_value", "candidate_value", "both_exactly_two_mode",
            "rho_baseline", "rho_candidate", "relative_rho_change",
            "n_eff_baseline", "n_eff_candidate", "relative_n_eff_change",
            "integration_points_baseline", "integration_points_candidate",
            "field_points_baseline", "field_points_candidate",
            "rip_nodes_baseline", "rip_nodes_candidate", "threshold",
            "consecutive_change", "convergence_step", "state",
        ],
        comparisons,
    )
    tail_rows = _tail_rows(records, args)
    _atomic_write_csv(
        args.output / "tail_audit.csv",
        [
            "series_id", "step_index", "width_over_core", "radius_um",
            "rho_report", "rho_dense", "relative_rho_change",
            "boundary_field_fraction", "tail_rho_contribution",
            "tail_energy_fraction", "control_grid_points", "audit_n_eff",
            "convergence_step", "consecutive_change", "state",
        ],
        tail_rows,
    )
    if _expected_full_protocol(args) or (
        getattr(args, "radius_compare", False)
        and getattr(args, "field_grid", False)
        and getattr(args, "integration_grid", False)
        and getattr(args, "rip_grid", False)
        and getattr(args, "small_width_grid", False)
    ):
        if len(records) != 114:
            raise RuntimeError(f"full protocol requires 114 metric rows, found {len(records)}")
        if len(comparisons) != 105:
            raise RuntimeError(f"full protocol requires 105 comparisons, found {len(comparisons)}")
        if len(tail_rows) != 96:
            raise RuntimeError(f"full protocol requires 96 tail-audit rows, found {len(tail_rows)}")
    return metrics_rows, comparisons


def _write_profile_only(records: list[RunRecord], args) -> int:
    """Write unique 300 um base profiles and their invariant metadata."""
    rows = []
    seen = set()
    profiles_dir = args.output / "profiles"
    for record in records:
        if record.config != _base_config(args) or record.width in seen:
            continue
        seen.add(record.width)
        profile = record.profile
        filename = f"w_{record.width:.3f}.csv"
        write_profile(
            profiles_dir / filename,
            profile,
            radius_unit="um",
            metadata={
                "width_over_core": record.width,
                "core_radius_um": args.core_radius_um,
                "core_index": args.core_index,
                "cladding_index": args.cladding_index,
                "profile_end_um": args.profile_end_um,
                "transition_nodes": record.config.rip_nodes,
            },
            overwrite=False,
        )
        inner, outer = _transition_edges(record.width, args.core_radius_um)
        rows.append(
            [
                record.width,
                args.core_radius_um,
                args.core_index,
                args.cladding_index,
                args.profile_end_um,
                profile.interpolation,
                record.config.rip_nodes,
                profile.radius.size,
                inner,
                outer,
                filename,
                _profile_sha256(profiles_dir / filename),
            ]
        )
    _atomic_write_csv(
        args.output / "profiles.csv",
        [
            "width_over_core",
            "core_radius_um",
            "core_index",
            "cladding_index",
            "profile_end_um",
            "interpolation",
            "rip_nodes",
            "profile_samples",
            "inner_edge_um",
            "outer_edge_um",
            "file",
            "sha256",
        ],
        rows,
    )
    if len(rows) != len({record.width for record in records}):
        raise RuntimeError("profile summary is incomplete")
    metadata = [
        ["wavelength_nm", args.wavelength_nm],
        ["core_index", args.core_index],
        ["cladding_index", args.cladding_index],
        ["core_radius_um", args.core_radius_um],
        ["profile_end_um", args.profile_end_um],
        ["base_rip_nodes", args.base_rip_nodes],
        ["interpolation_by_width", "0:piecewise_constant; >0:linear"],
    ]
    _atomic_write_csv(
        args.output / "parameters.csv",
        ["parameter", "value"],
        metadata,
    )
    return 0


def _source_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _source_hashes(required: bool = False) -> dict[str, str]:
    root = _source_root()
    hashes = {
        path: _profile_sha256(root / path)
        for path in SOURCE_FILES
        if (root / path).is_file()
    }
    if required:
        missing = [path for path in SOURCE_FILES if path not in hashes]
        if missing:
            raise RuntimeError(f"source files are missing: {', '.join(missing)}")
    return hashes


def _write_reproducibility(output: Path, args, records: list[RunRecord]) -> None:
    """Write code revision, environment, configuration, and source hashes."""
    target = output / "reproducibility"
    target.mkdir(exist_ok=True)
    root = _source_root()
    import importlib.metadata as metadata
    import numba
    import numpy
    import scipy
    import matplotlib

    code_revision = ["path", str(root), "python", sys.executable]
    try:
        from fiber_modes import __file__ as package_file
    except ImportError:
        package_file = "unavailable"
    try:
        import subprocess

        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
    code_revision.extend(
        ["commit", commit, "fiber_modes.__file__", str(package_file)]
    )
    (target / "code-revision.txt").write_text(
        "\n".join(code_revision) + "\n", encoding="utf-8"
    )
    versions = [
        ["package", "version", "source"],
        ["python", platform.python_version(), sys.executable],
        ["numpy", numpy.__version__, metadata.distribution("numpy").locate_file("")],
        ["scipy", scipy.__version__, metadata.distribution("scipy").locate_file("")],
        [
            "matplotlib",
            matplotlib.__version__,
            metadata.distribution("matplotlib").locate_file(""),
        ],
        ["numba", numba.__version__, metadata.distribution("numba").locate_file("")],
    ]
    _atomic_write_csv(target / "environment.csv", versions[0], versions[1:])
    hashes = _source_hashes(required=True)
    _atomic_write_csv(
        target / "sha256-before-main.csv",
        ["file", "sha256"],
        [[path, digest] for path, digest in hashes.items()],
    )
    _atomic_write_csv(
        target / "config_used.csv",
        ["parameter", "value"],
        [
            ["command_argv", " ".join(sys.argv)],
            ["cwd", str(Path.cwd())],
            ["wavelength_nm", args.wavelength_nm],
            ["core_index", args.core_index],
            ["cladding_index", args.cladding_index],
            ["core_radius_um", args.core_radius_um],
            ["profile_end_um", args.profile_end_um],
            ["widths", ",".join(map(str, args.widths))],
            ["max_radius_um", ",".join(map(str, args.max_radius_um))],
            ["field_points", ",".join(map(str, args.field_points))],
            ["samples_per_feature", ",".join(map(str, args.samples_per_feature))],
            ["min_samples", args.min_samples],
            ["max_samples", ",".join(map(str, args.max_samples))],
            ["rip_nodes", ",".join(map(str, args.rip_nodes))],
            ["scan_points", args.scan_points],
            ["effective_index_tolerance", args.effective_index_tolerance],
            ["max_angular_order", args.max_angular_order],
            ["min_confined_fraction", args.min_confined_fraction],
            ["boundary_decay_fraction", args.boundary_decay_fraction],
            ["metric_count", len(records)],
        ],
    )
    after = _source_hashes(required=True)
    _atomic_write_csv(
        target / "sha256-after-main.csv",
        ["file", "before", "after", "matches"],
        [
            [path, digest, after.get(path, ""), after.get(path) == digest]
            for path, digest in hashes.items()
        ],
    )


def _copy_run_evidence(output: Path, args) -> None:
    """Place the selected planning point and test log beside the run artifacts."""
    planning_source = getattr(args, "planning_dir", None)
    if planning_source is not None:
        planning_source = Path(planning_source)
        for name in ("search.csv", "selection.csv", "point.md"):
            source = planning_source / name
            if not source.is_file():
                raise FileNotFoundError(f"planning evidence is missing: {source}")
        target = output / "planning" / "working-point"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("search.csv", "selection.csv", "point.md"):
            shutil.copy2(planning_source / name, target / name)
    test_log = getattr(args, "test_evidence", None)
    if test_log is not None and Path(test_log).is_file():
        shutil.copy2(Path(test_log), output / "unit-tests.log")


def _canonical_location_ok(root: Path, output: Path) -> bool:
    """The recorded protocol requires code and artifacts below Test1116."""
    required = Path("/home/coastal/Projects/Test1116")
    return root.resolve() == required.resolve() and required.resolve() in output.resolve().parents


def _validate_contract_tables(output: Path, args) -> None:
    """Reject incomplete full-protocol output and inconsistent key fields."""
    expected_headers = {
        "profiles.csv": [
            "width_over_core", "core_radius_um", "core_index",
            "cladding_index", "profile_end_um", "interpolation", "rip_nodes",
            "profile_samples", "inner_edge_um", "outer_edge_um", "file",
            "sha256",
        ],
        "metrics.csv": [
            "width_over_core", "radius_um", "config_id", "field_points",
            "samples_per_feature", "min_samples", "max_samples", "rip_nodes",
            "integration_grid_points", "field_grid_points", "field_grid_kind",
            "field_internal_nodes", "field_tail_nodes", "mode_labels",
            "search_complete", "mode_warnings", "exactly_two_mode", "rho",
            "rmax_over_rc", "width_5_95_over_rc", "effective_index",
            "confinement_fraction", "failure_codes", "error",
        ],
        "tail_audit.csv": [
            "series_id", "step_index", "width_over_core", "radius_um",
            "rho_report", "rho_dense", "relative_rho_change",
            "boundary_field_fraction", "tail_rho_contribution",
            "tail_energy_fraction", "control_grid_points", "audit_n_eff",
            "convergence_step", "consecutive_change", "state",
        ],
        "comparisons.csv": [
            "comparison", "series_id", "step_index", "width_over_core",
            "config_id_baseline", "config_id_candidate", "parameter",
            "baseline_value", "candidate_value", "both_exactly_two_mode",
            "rho_baseline", "rho_candidate", "relative_rho_change",
            "n_eff_baseline", "n_eff_candidate", "relative_n_eff_change",
            "integration_points_baseline", "integration_points_candidate",
            "field_points_baseline", "field_points_candidate",
            "rip_nodes_baseline", "rip_nodes_candidate", "threshold",
            "consecutive_change", "convergence_step", "state",
        ],
    }
    for filename, header in expected_headers.items():
        path = output / filename
        with path.open(newline="", encoding="utf-8") as handle:
            actual = next(csv.reader(handle), [])
        if actual != header:
            raise RuntimeError(f"{filename}: schema differs from the recorded contract")

    with (output / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        metric_rows = list(csv.DictReader(handle))
    for row in metric_rows:
        if row["field_grid_kind"] not in {"uniform", "sentinel"}:
            raise RuntimeError("metrics.csv: invalid field_grid_kind")
        points = int(row["field_grid_points"])
        if points not in {int(row["field_points"]), int(row["field_points"]) + 1}:
            raise RuntimeError("metrics.csv: invalid saved field length")
        if points != int(row["field_internal_nodes"]) + int(row["field_tail_nodes"]):
            raise RuntimeError("metrics.csv: saved field node counts are inconsistent")
    profile_ids = {
        (
            row["width_over_core"],
            row["radius_um"],
            row["config_id"],
        )
        for row in metric_rows
    }
    with (output / "config_used.csv").open(newline="", encoding="utf-8") as handle:
        config_rows = list(csv.DictReader(handle))
    config_ids = {row["config_id"] for row in config_rows}
    if any(config_id not in config_ids for _, _, config_id in profile_ids):
        raise RuntimeError("metrics.csv and config_used.csv do not share config_id")
    with (output / "modes.csv").open(newline="", encoding="utf-8") as handle:
        mode_rows = list(csv.DictReader(handle))
    if not mode_rows or any(row.get("config_id") not in config_ids for row in mode_rows):
        raise RuntimeError("modes.csv and config_used.csv do not share config_id")

    with (output / "comparisons.csv").open(newline="", encoding="utf-8") as handle:
        comparison_rows = list(csv.DictReader(handle))
    with (output / "tail_audit.csv").open(newline="", encoding="utf-8") as handle:
        tail_rows = list(csv.DictReader(handle))
    if _expected_full_protocol(args):
        expected_kinds = {
            "radius_um": (12, 12),
            "field_points": (8, 48),
            "small_width_field": (1, 5),
            "integration_grid": (8, 8),
            "rip_nodes": (8, 32),
        }
        for kind, (series_count, pair_count) in expected_kinds.items():
            matching = [row for row in comparison_rows if row["comparison"] == kind]
            if len(matching) != pair_count:
                raise RuntimeError(
                    f"comparisons.csv: expected {pair_count} {kind} rows, found {len(matching)}"
                )
            if len({row["series_id"] for row in matching}) != series_count:
                raise RuntimeError(f"comparisons.csv: expected {series_count} {kind} series")
        expected_comparisons = sum(pair for _, pair in expected_kinds.values())
        if len(comparison_rows) != expected_comparisons:
            raise RuntimeError(
                f"comparisons.csv: expected {expected_comparisons} rows, found {len(comparison_rows)}"
            )
        if len({row["series_id"] for row in tail_rows}) != 24:
            raise RuntimeError("tail_audit.csv: expected 24 profile/radius series")
        for series_id in {row["series_id"] for row in tail_rows}:
            steps = [row for row in tail_rows if row["series_id"] == series_id]
            if {int(row["step_index"]) for row in steps} != set(range(4)):
                raise RuntimeError(f"tail_audit.csv: invalid steps in {series_id}")
            if any(row["state"] != "within_threshold" for row in steps):
                raise RuntimeError(
                    f"tail_audit.csv: {series_id} is not convergent at every step"
                )


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _same_number(value: str | None, expected: float) -> bool:
    if value is None:
        return False
    try:
        return math.isclose(float(value), float(expected), rel_tol=0.0, abs_tol=1e-12)
    except ValueError:
        return False


def _acceptance_rows(args) -> tuple[list[list[str]], Path | str]:
    """Build the acceptance matrix from artifacts and explicit run evidence."""
    root = _source_root()
    run_root = args.output
    test_command = "python -m unittest discover -s tests -v"
    test_evidence = getattr(args, "test_evidence", None)
    test_log = None
    test_passed = False
    if test_evidence is not None:
        candidate = Path(test_evidence)
        if candidate.is_file():
            content = candidate.read_text(encoding="utf-8", errors="replace")
            test_log = candidate
            test_passed = (
                "Ran " in content
                and " tests" in content
                and "OK" in content
                and "FAILED" not in content
            )

    def existing(relative: str) -> Path | None:
        path = run_root / relative
        return path if path.is_file() else None

    def require(relative: str) -> bool:
        return existing(relative) is not None

    def rows(relative: str) -> list[dict[str, str]]:
        path = existing(relative)
        return _csv_rows(path) if path is not None else []

    def result(passed: bool, evidence: str) -> str:
        return f"PASS: {evidence}" if passed else f"FAIL: {evidence}"

    hashes = rows("reproducibility/sha256-after-main.csv")
    hash_ok = bool(hashes) and all(
        row.get("matches", "").lower() == "true" for row in hashes
    )
    source_path = existing("reproducibility/code-revision.txt")
    revision_content = (
        source_path.read_text(encoding="utf-8").splitlines()
        if source_path is not None
        else []
    )
    current_commit = "unavailable"
    try:
        import subprocess

        current_commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        current_commit = "unavailable"
    canonical_location_ok = _canonical_location_ok(root, run_root)
    revision_ok = bool(
        canonical_location_ok
        and
        len(revision_content) >= 8
        and revision_content[0] == "path"
        and revision_content[1] == str(root)
        and revision_content[2] == "python"
        and revision_content[4:6] == ["commit", current_commit]
        and revision_content[6] == "fiber_modes.__file__"
        and revision_content[7].startswith(str(root) + "/")
    )
    metrics = rows("metrics.csv")
    profiles = rows("profiles.csv")
    comparisons = rows("comparisons.csv")
    tail = rows("tail_audit.csv")
    mode_rows = rows("modes.csv")
    config_ids = {row.get("config_id") for row in rows("config_used.csv")}
    planning_root = getattr(args, "planning_dir", None)
    planning_root = (
        Path(planning_root)
        if planning_root is not None
        else run_root / "planning" / "working-point"
    )

    def planning_rows(name: str) -> list[dict[str, str]]:
        path = planning_root / name
        return _csv_rows(path) if path.is_file() else []

    search = planning_rows("search.csv")
    selection = planning_rows("selection.csv")
    selected = bool(
        selection
        and selection[0].get("state") == "found"
        and _same_number(selection[0].get("selected_wavelength_nm"), args.wavelength_nm)
        and _same_number(selection[0].get("selected_cladding_index"), args.cladding_index)
    )
    main_points = [
        row
        for row in metrics
        if row.get("radius_um") == "300.0"
        and row.get("field_points") == str(args.base_field_points)
        and row.get("samples_per_feature") == "64"
        and row.get("max_samples") == "16384"
        and row.get("rip_nodes") == "4"
    ]
    main_widths = {row.get("width_over_core") for row in main_points}
    expected_widths = {
        "0.0", "0.05", "0.075", "0.1", "0.125", "0.15", "0.2",
        "0.25", "0.3", "0.325", "0.35", "0.4",
    }
    main_ok = bool(main_points) and main_widths == expected_widths and all(
        row.get("exactly_two_mode", "").lower() == "true"
        and row.get("search_complete", "").lower() == "true"
        and not row.get("failure_codes", "").strip()
        for row in main_points
    )
    smooth_widths = {
        "0.05", "0.1", "0.15", "0.2", "0.25", "0.3", "0.35", "0.4"
    }
    smooth_points = [
        row for row in main_points if row.get("width_over_core") in smooth_widths
    ]
    graded_ok = len(smooth_points) == 8 and all(
        row.get("exactly_two_mode", "").lower() == "true"
        for row in smooth_points
    )
    core_set_ok = all(
        row.get("mode_labels") == "LP01 | LP11"
        for row in main_points
    )
    radius_pairs = [row for row in comparisons if row.get("comparison") == "radius_um"]
    field_pairs = [row for row in comparisons if row.get("comparison") == "field_points"]
    small_pairs = [row for row in comparisons if row.get("comparison") == "small_width_field"]
    integration_pairs = [row for row in comparisons if row.get("comparison") == "integration_grid"]
    rip_pairs = [row for row in comparisons if row.get("comparison") == "rip_nodes"]
    threshold_states = lambda table: all(
        row.get("both_exactly_two_mode", "").lower() == "true"
        and row.get("state") == "within_threshold"
        for row in table
    )
    field_pairs_present = (
        len(field_pairs) == 48
        and {row.get("width_over_core") for row in field_pairs} == smooth_widths
        and all(
            row.get("baseline_value") != row.get("candidate_value")
            for row in field_pairs
        )
    )
    field_pairs_ok = field_pairs_present and threshold_states(field_pairs)
    integration_pairs_ok = (
        len(integration_pairs) == 8
        and {row.get("width_over_core") for row in integration_pairs} == smooth_widths
        and all(
            row.get("baseline_value") != row.get("candidate_value")
            for row in integration_pairs
        )
        and threshold_states(integration_pairs)
    )
    rip_pairs_ok = (
        len(rip_pairs) == 32
        and {row.get("width_over_core") for row in rip_pairs} == smooth_widths
        and all(
            row.get("baseline_value") != row.get("candidate_value")
            for row in rip_pairs
        )
        and threshold_states(rip_pairs)
    )
    small_pairs_present = (
        len(small_pairs) == 5
        and {row.get("width_over_core") for row in small_pairs} == {"0.05"}
        and [row.get("baseline_value") for row in small_pairs]
        == ["250", "500", "1000", "2000", "4000"]
        and [row.get("candidate_value") for row in small_pairs]
        == ["500", "1000", "2000", "4000", "8000"]
        and all(
            row.get("both_exactly_two_mode", "").lower() == "true"
            for row in small_pairs
        )
    )
    small_pairs_ok = small_pairs_present and threshold_states(small_pairs)
    radius_pairs_ok = len(radius_pairs) == 12 and threshold_states(radius_pairs)
    pairs_ok = (
        radius_pairs_ok
        and field_pairs_ok
        and integration_pairs_ok
        and rip_pairs_ok
        and small_pairs_ok
    )
    integration_lengths_ok = all(
        row.get("integration_points_baseline")
        != row.get("integration_points_candidate")
        for row in integration_pairs
    ) and bool(integration_pairs)
    tail_series: dict[str, list[dict[str, str]]] = {}
    for row in tail:
        tail_series.setdefault(row.get("series_id", ""), []).append(row)
    tail_ok = (
        len(tail) == 96
        and len(tail_series) == 24
        and all(
            steps
            and {row.get("step_index") for row in steps} == {"0", "1", "2", "3"}
            and all(row.get("state") == "within_threshold" for row in steps)
            for steps in tail_series.values()
        )
    )
    profiles_ok = len(profiles) == 12 and len(
        {row.get("sha256") for row in profiles}
    ) == 12
    profile_parameters_ok = profiles_ok and all(
        row.get("core_radius_um") == "4.1"
        and row.get("core_index") == "1.45"
        and row.get("cladding_index") == "1.444"
        and row.get("profile_end_um") == "10.0"
        and row.get("rip_nodes") == "4"
        for row in profiles
    )
    # An empty diagnostic table is valid when every planned profile is admissible.
    failures_path = run_root / "failures.csv"
    failures_ok = failures_path.is_file() and main_ok
    modes_linked = bool(mode_rows) and all(
        row.get("config_id") in config_ids for row in mode_rows
    )
    evidence_ok = require("unit-tests.log") and require(
        "planning/working-point/search.csv"
    ) and require("planning/working-point/selection.csv")
    plots = [
        run_root / name
        for name in ("rho_vs_width.png", "lp11_fields.png", "lp11_profile_panels.png")
    ]
    plots_ok = all(path.is_file() and path.stat().st_size > 0 for path in plots)
    preliminary_checks = {
        1: (revision_ok, "reproducibility/code-revision.txt"),
        2: (hash_ok, "reproducibility/sha256-after-main.csv"),
        3: (require("reproducibility/config_used.csv"), "reproducibility/config_used.csv"),
        4: (test_passed, f"{test_command}; {test_evidence or 'missing test log'}"),
        5: (graded_ok, "metrics.csv: eight smooth two-mode profiles"),
        6: (test_passed, f"{test_command}; {test_evidence or 'missing test log'}"),
        7: (main_ok and core_set_ok, "metrics.csv: saved exact-two-mode predicate"),
        8: (test_passed and failures_path is not None, f"{test_command}; failures.csv"),
        9: (test_passed and all(int(row.get("field_grid_points", "0")) >= 2 for row in metrics), f"{test_command}; metrics.csv"),
        10: (len(search) == 9, "planning/working-point/search.csv: nine candidates"),
        11: (selected, "planning/working-point/selection.csv: 1064 nm, 1.444"),
        12: (profile_parameters_ok, "profiles.csv: 12 recorded profiles"),
        13: (profile_parameters_ok, "profiles.csv: 12 unique SHA-256 values"),
        14: (test_passed, f"{test_command}; analytic metric test"),
        15: (tail_ok, "tail_audit.csv: 24 convergent boundary series"),
        16: (radius_pairs_ok, "comparisons.csv: 12 radius pairs"),
        17: (field_pairs_ok and integration_pairs_ok and rip_pairs_ok, "comparisons.csv: three separate grid series"),
        18: (integration_lengths_ok, "comparisons.csv: distinct actual integration lengths"),
        19: (small_pairs_ok, "comparisons.csv: five small-width transitions"),
        20: (
            canonical_location_ok
            and
            require("metrics.csv")
            and require("profiles.csv")
            and evidence_ok,
            "metrics.csv, profiles.csv, unit-tests.log, and planning evidence",
        ),
        21: (
            bool(metrics)
            and all(len(row) == 24 for row in metrics)
            and modes_linked,
            "metrics.csv schema and modes.csv config_id linkage",
        ),
        22: (
            len(profiles) == 12
            and len(metrics) == 114
            and len(tail) == 96
            and len(comparisons) == 105
            and all(
                len(steps) == 4
                for steps in tail_series.values()
            ),
            "contract row counts and complete four-step tail audit",
        ),
        23: (failures_ok, "failures.csv present with valid main results"),
        24: (plots_ok, "three nonempty figures"),
        25: (test_passed, f"{test_command}; nonempty-output refusal test"),
        26: (test_passed, f"{test_command}; {test_evidence or 'missing test log'}"),
        27: (
            main_ok and pairs_ok and tail_ok and radius_pairs_ok,
            "full series: 12 radius pairs at 1% and 93 grid pairs at 0.1%",
        ),
    }
    checks = dict(preliminary_checks)
    checks[28] = (
        all(passed for passed, _ in preliminary_checks.values()),
        "acceptance matrix itself",
    )
    test_reference = test_log if test_log is not None else "REGRESSION_TEST_LOG_MISSING"
    return [
        [str(requirement), evidence, test_command, result(passed, evidence)]
        for requirement, (passed, evidence) in checks.items()
    ], test_reference


def _two_mode_search(args) -> int:
    """Search the finite wavelength/cladding grid without hiding a miss."""
    def scalar(name: str) -> float | int:
        value = getattr(args, name)
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError(f"{name} must contain one value for search")
            return value[0]
        return value

    radius_um = float(scalar("max_radius_um"))
    transition_nodes = int(scalar("rip_nodes"))
    field_points = int(scalar("field_points"))
    samples_per_feature = int(scalar("samples_per_feature"))
    max_samples = int(scalar("max_samples"))
    # The 1064 nm pair is the fixed priority point. Other candidates remain
    # recorded diagnostics and cannot displace it in the ordered registry.
    candidates = [(1.444, 1064.0)] + [
        (cladding, wavelength)
        for cladding in (1.444,)
        for wavelength in (1000.0, 1020.0, 1040.0, 1080.0, 1100.0)
    ] + [
        (cladding, 1064.0)
        for cladding in (1.440, 1.442)
    ] + [
        (1.446, 1064.0)
    ]
    candidates = list(dict.fromkeys(candidates))
    expected = {
        (1.444, wavelength)
        for wavelength in (1000.0, 1020.0, 1040.0, 1064.0, 1080.0, 1100.0)
    } | {
        (1.440, 1064.0),
        (1.442, 1064.0),
        (1.446, 1064.0),
    }
    if set(candidates) != expected:
        raise ValueError(
            "working-point search requires the nine recorded cross-axis candidates"
        )
    rows = []
    selected = None
    for cladding, wavelength in candidates:
        profile_results = []
        for width in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
            _, profile = build_width_sweep(
                [width],
                core_radius=args.core_radius_um * 1e-6,
                core_index=args.core_index,
                cladding_index=cladding,
                transition_nodes=transition_nodes,
                profile_end_radius=args.profile_end_um * 1e-6,
            )[0]
            result = analyze(
                profile,
                FiberParameters(
                    (wavelength * 1e-9,),
                    radius_um * 1e-6,
                    cladding_index=cladding,
                    max_angular_order=args.max_angular_order,
                    min_confined_fraction=args.min_confined_fraction,
                    boundary_decay_fraction=args.boundary_decay_fraction,
                ),
                options=SolverOptions(
                    samples_per_feature=samples_per_feature,
                    min_samples=args.min_samples,
                    max_samples=max_samples,
                    scan_points=args.scan_points,
                    effective_index_tolerance=args.effective_index_tolerance,
                    max_angular_order=args.max_angular_order,
                    field_points=field_points,
                ),
            )
            try:
                metrics = measure_lp11(result, args.core_radius_um * 1e-6)
            except (ValueError, RuntimeError):
                metrics = None
            profile_results.append((width, result, metrics))
        labels = {
            mode.label
            for _, result, _ in profile_results
            for mode in result.modes
        }
        warnings = [
            warning for _, result, _ in profile_results for warning in result.warnings
        ]
        codes = [
            code
            for _, result, metric in profile_results
            for code in failure_codes_for(result, metric_available=metric is not None)
        ]
        admissible = bool(
            profile_results
            and all(
                metrics is not None
                and metrics.exactly_two_mode
                and result.search_complete
                and not result.warnings
                for _, result, metrics in profile_results
            )
            and not warnings
        )
        state = "found" if admissible else "not_found"
        rows.append(
            [
                wavelength,
                cladding,
                " | ".join(sorted(labels)),
                all(result.search_complete for _, result, _ in profile_results),
                " | ".join(dict.fromkeys(warnings)),
                admissible,
                " | ".join(dict.fromkeys(codes)),
                state,
            ]
        )
        if admissible and selected is None:
            selected = (wavelength, cladding)
    _atomic_write_csv(
        args.output / "search.csv",
        [
            "wavelength_nm", "cladding_index", "modes", "search_complete",
            "warnings", "exactly_two_mode", "failure_codes", "state",
        ],
        rows,
    )
    _atomic_write_csv(
        args.output / "selection.csv",
        [
            "selected_wavelength_nm", "selected_cladding_index",
            "selected_config_id", "candidates_checked", "state",
        ],
        [
            [
                None if selected is None else selected[0],
                None if selected is None else selected[1],
                (
                    None
                    if selected is None
                    else f"w{args.width_over_core:g}-{selected[0]:g}nm-{selected[1]:g}"
                ),
                len(rows),
                "found" if selected else "not_found",
            ]
        ],
    )
    selected_text = f"{selected[0]:g} nm, cladding {selected[1]:g}" if selected else "not found"
    (args.output / "point.md").write_text(
        "# Two-mode point search\n\n"
        f"Selected point: {selected_text}.\n\n"
        "A point is selected only when the guided set is exactly LP01 and LP11, "
        "the search is complete, and no solver warning is present. The 1064 nm "
        "pair is checked first and has priority in this fixed candidate list.\n",
        encoding="utf-8",
    )
    return 0 if selected else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    acceptance_rows = []
    if args.search_two_mode and args.profiles_only:
        print(
            "analyze_lp11_sweep: error: --search-two-mode and --profiles-only "
            "are mutually exclusive",
            file=sys.stderr,
        )
        return 2
    if len(args.samples_per_feature) != len(args.max_samples):
        print(
            "analyze_lp11_sweep: error: sampling lists must have equal length",
            file=sys.stderr,
        )
        return 2
    try:
        _prepare_output_directory(args.output)
        args.search_two_mode = getattr(args, "search_two_mode", False)
        args.profiles_only = getattr(args, "profiles_only", False)
        args.radius_grid = getattr(args, "radius_grid", False)
        args.radius_compare = getattr(args, "radius_compare", False)
        args.field_grid = getattr(args, "field_grid", False)
        args.integration_grid = getattr(args, "integration_grid", False)
        args.rip_grid = getattr(args, "rip_grid", False)
        args.small_width_grid = getattr(args, "small_width_grid", False)
        if args.search_two_mode:
            return _two_mode_search(args)
        profiles = (
            _load_named_profiles(args.profiles)
            if args.profiles
            else build_width_sweep(
                args.widths,
                core_radius=args.core_radius_um * 1e-6,
                core_index=args.core_index,
                cladding_index=args.cladding_index,
                transition_nodes=args.base_rip_nodes,
                profile_end_radius=args.profile_end_um * 1e-6,
            )
        )
        if args.profiles_only:
            records = [
                RunRecord(
                    width,
                    _base_config(args),
                    profile,
                    analysis=None,
                    metrics=None,
                    error="",
                )
                for width, profile in profiles
            ]
            _write_profile_only(records, args)
            return 0
        profiles_dir = args.output / "profiles"
        fields_dir = args.output / "fields"
        profiles_dir.mkdir()
        fields_dir.mkdir()
        _enable_full_protocol(args)
        records = _run_series(profiles, args)
        changes = _changes(records, args)
        _, comparison_rows = _write_contract_tables(records, args)
        plot_points = []
        seen_plot_widths = set()
        for record in records:
            if (
                record.metrics is None
                or record.config != _base_config(args)
                or record.width in seen_plot_widths
            ):
                continue
            seen_plot_widths.add(record.width)
            plot_points.append(
                Point(
                    record.width,
                    record.profile,
                    record.analysis,
                    record.metrics,
                )
            )
            mode = next(
                item for item in record.analysis.modes if item.label == "LP11"
            )
            _atomic_write_csv(
                fields_dir
                / (
                    f"w_{record.width:.3f}_r{record.config.radius_um:g}_"
                    f"f{record.config.field_points}_"
                    f"s{record.config.samples_per_feature}_"
                    f"m{record.config.max_samples}_n{record.config.rip_nodes}.csv"
                ),
                ["radius_m", "field"],
                zip(mode.radial_radius, mode.radial_field),
            )
        if plot_points:
            plot_lp11_sweep(plot_points, args.output)
        _write_report(args.output, records, changes)
        _comparison_report(args.output, changes, args)
        _write_profile_only(records, args)
        _validate_contract_tables(args.output, args)
        _write_reproducibility(args.output, args, records)
        _copy_run_evidence(args.output, args)
        acceptance_dir = args.output / "reproducibility"
        acceptance_rows, test_reference = _acceptance_rows(args)
        test_requirements = {"4", "6", "8", "9", "14", "25", "26"}
        protocol_command = " ".join([Path(sys.argv[0]).name, *sys.argv[1:]])
        for row in acceptance_rows:
            if row[0] in test_requirements:
                row[2] = str(test_reference)
            elif row[0] in {"27", "28"}:
                row[2] = protocol_command
        _atomic_write_csv(
            acceptance_dir / "acceptance.csv",
            ["requirement_id", "test_or_artifact", "command", "result"],
            acceptance_rows,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"analyze_lp11_sweep: error: {exc}", file=sys.stderr)
        return 2
    print(f"outputs written to {args.output}", file=sys.stderr)
    failed = any(
        row[3].startswith("FAIL")
        for row in acceptance_rows
        if row[0] != "28"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

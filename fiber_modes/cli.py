"""Command-line interface for the LP mode analyzer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .analysis import analyze
from .io import load_profile, write_radial_fields, write_summary
from .models import FiberParameters, SolverOptions
from .plotting import plot_dispersion, plot_mode, plot_radial_profile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fiber-modes",
        description="Calculate weakly guided LP modes for an axially symmetric fiber.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("analyze", help="analyze a two-column refractive-index CSV")
    run.add_argument("profile", type=Path, help="CSV with radius and refractive-index columns")
    run.add_argument(
        "--wavelength",
        action="append",
        required=True,
        type=float,
        help="vacuum wavelength; repeat for a sweep",
    )
    run.add_argument(
        "--wavelength-unit", default="m", help="m, mm, um, µm, or nm (default: m)"
    )
    run.add_argument("--radius-unit", default="m", help="CSV radius unit (default: m)")
    run.add_argument(
        "--max-radius",
        required=True,
        type=float,
        help="field reporting/computational radius in the radius unit",
    )
    run.add_argument(
        "--cladding-index", type=float, default=None, help="override the final CSV index"
    )
    run.add_argument("--allow-cladding-override", action="store_true")
    run.add_argument("--interpolation", choices=("linear", "piecewise_constant"), default="linear")
    run.add_argument("--max-angular-order", type=int, default=None)
    run.add_argument("--min-confined-fraction", type=float, default=0.0)
    run.add_argument("--boundary-decay-fraction", type=float, default=1e-4)
    run.add_argument("--scan-points", type=int, default=240)
    run.add_argument("--samples-per-feature", type=int, default=64)
    run.add_argument("--min-samples", type=int, default=512)
    run.add_argument("--max-samples", type=int, default=16384)
    run.add_argument("--field-points", type=int, default=800)
    run.add_argument("--effective-index-tolerance", type=float, default=1e-9)
    run.add_argument("--output", type=Path, default=Path("fiber_modes_output"))
    run.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--json", action="store_true", help="print machine-readable JSON summary")

    sweep = subparsers.add_parser(
        "lp11-sweep",
        help="build a transition-width sweep and report LP11 metrics",
    )
    sweep.add_argument(
        "--widths",
        default="0,0.05,0.075,0.1,0.125,0.15,0.2,0.25,0.3,0.325,0.35,0.4",
        help="comma-separated full transition widths divided by core radius",
    )
    sweep.add_argument("--wavelength", type=float, default=1064.0)
    sweep.add_argument("--wavelength-unit", default="nm")
    sweep.add_argument("--core-index", type=float, default=1.450)
    sweep.add_argument("--cladding-index", type=float, default=1.444)
    sweep.add_argument("--core-radius-um", type=float, default=4.1)
    sweep.add_argument("--profile-end-um", type=float, default=10.0)
    sweep.add_argument("--max-radius-um", type=float, default=300.0)
    sweep.add_argument("--max-angular-order", type=int, default=64)
    sweep.add_argument("--min-confined-fraction", type=float, default=0.0)
    sweep.add_argument("--boundary-decay-fraction", type=float, default=1e-4)
    sweep.add_argument("--rip-nodes", type=int, default=4)
    sweep.add_argument("--field-points", type=int, default=2000)
    sweep.add_argument("--scan-points", type=int, default=240)
    sweep.add_argument("--samples-per-feature", type=int, default=64)
    sweep.add_argument("--min-samples", type=int, default=512)
    sweep.add_argument("--max-samples", type=int, default=16384)
    sweep.add_argument("--effective-index-tolerance", type=float, default=1e-9)
    sweep.add_argument("--output", type=Path, default=Path("lp11_sweep_output"))
    sweep.add_argument("--json", action="store_true", help="print machine-readable JSON summary")
    return parser


def _unit_scale(unit: str) -> float:
    scales = {"m": 1.0, "mm": 1e-3, "um": 1e-6, "µm": 1e-6, "nm": 1e-9}
    try:
        return scales[unit.lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported unit {unit!r}") from exc


def _print_table(analysis) -> None:
    header = f"{'wavelength(nm)':>14} {'mode':>8} {'l':>3} {'m':>3} {'n_eff':>14} {'confinement':>13} {'degeneracy':>11}"
    print(header)
    print("-" * len(header))
    rows = []
    for mode in analysis.modes:
        rows.append(
            f"{mode.wavelength * 1e9:14.5f} {mode.label:>8} {mode.angular_order:3d} "
            f"{mode.radial_order:3d} {mode.effective_index:14.9f} "
            f"{mode.confinement_fraction:13.6f} {mode.degeneracy:11d}"
        )
    print("\n".join(rows))


def _parse_numbers(value: str, *, label: str) -> list[float]:
    try:
        numbers = [float(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"{label} must be a comma-separated list of numbers") from exc
    if not numbers:
        raise ValueError(f"{label} must contain at least one number")
    if len(numbers) != len(set(numbers)):
        raise ValueError(f"{label} must not contain duplicates")
    return numbers


def _run_sweep(args) -> int:
    from .analysis import analyze_lp11_sweep
    from .io import _atomic_write_csv, write_profile
    from .plotting import plot_lp11_sweep
    from .profiles import build_width_sweep

    wavelength_scale = _unit_scale(args.wavelength_unit)
    widths = _parse_numbers(args.widths, label="widths")
    profiles = build_width_sweep(
        widths,
        core_radius=args.core_radius_um * 1e-6,
        core_index=args.core_index,
        cladding_index=args.cladding_index,
        transition_nodes=args.rip_nodes,
        profile_end_radius=args.profile_end_um * 1e-6,
    )
    options = SolverOptions(
        samples_per_feature=args.samples_per_feature,
        min_samples=args.min_samples,
        max_samples=args.max_samples,
        scan_points=args.scan_points,
        field_points=args.field_points,
        effective_index_tolerance=args.effective_index_tolerance,
        max_angular_order=args.max_angular_order,
    )
    parameters = {
        "wavelength_nm": args.wavelength * wavelength_scale * 1e9,
        "core_index": args.core_index,
        "cladding_index": args.cladding_index,
        "core_radius_um": args.core_radius_um,
        "profile_end_um": args.profile_end_um,
        "max_radius_um": args.max_radius_um,
        "rip_nodes": args.rip_nodes,
        "field_points": args.field_points,
        "scan_points": args.scan_points,
        "samples_per_feature": args.samples_per_feature,
        "min_samples": args.min_samples,
        "max_samples": args.max_samples,
        "effective_index_tolerance": args.effective_index_tolerance,
        "max_angular_order": args.max_angular_order,
        "min_confined_fraction": args.min_confined_fraction,
        "boundary_decay_fraction": args.boundary_decay_fraction,
    }
    points = analyze_lp11_sweep(
        profiles,
        args.wavelength * wavelength_scale,
        core_radius=args.core_radius_um * 1e-6,
        max_radius=args.max_radius_um * 1e-6,
        cladding_index=args.cladding_index,
        max_angular_order=args.max_angular_order,
        min_confined_fraction=args.min_confined_fraction,
        boundary_decay_fraction=args.boundary_decay_fraction,
        options=options,
    )
    output = args.output
    profiles_dir = output / "profiles"
    fields_dir = output / "fields"
    output.mkdir(parents=True, exist_ok=True)
    profiles_dir.mkdir(parents=True, exist_ok=True)
    fields_dir.mkdir(parents=True, exist_ok=True)
    profile_summary_rows = []

    metrics_rows = []
    mode_rows = []
    mode_status_rows = []
    failure_rows = []
    for point in points:
        name = f"w_{point.width_over_core:.3f}"
        profile_path = profiles_dir / f"{name}.csv"
        write_profile(
            profile_path,
            point.profile,
            radius_unit="um",
            metadata={
                "width_over_core": point.width_over_core,
                "core_radius_um": args.core_radius_um,
                "core_index": args.core_index,
                "cladding_index": args.cladding_index,
                "profile_end_um": args.profile_end_um,
                "transition_nodes": args.rip_nodes,
            },
            overwrite=False,
        )
        labels = sorted({mode.label for mode in point.analysis.modes})
        profile_summary_rows.append(
            [
                point.width_over_core,
                args.core_radius_um,
                args.core_index,
                args.cladding_index,
                point.profile.interpolation,
                args.rip_nodes,
                profile_path.name,
            ]
        )
        exactly_two = bool(
            point.metrics is not None
            and point.metrics.exactly_two_mode
            and point.analysis.search_complete
            and not point.analysis.warnings
        )
        mode_status_rows.append(
            [
                point.width_over_core,
                len(point.analysis.modes),
                point.profile.interpolation,
                " | ".join(labels),
                point.analysis.search_complete,
                exactly_two,
                " | ".join(point.analysis.warnings),
            ]
        )
        if not point.analysis.modes:
            failure_rows.append(
                [
                    point.width_over_core,
                    "no guided modes" + (
                        f": {' | '.join(point.analysis.warnings)}"
                        if point.analysis.warnings
                        else ""
                    ),
                ]
            )
        for mode in point.analysis.modes:
            mode_rows.append(
                [
                    point.width_over_core,
                    mode.label,
                    mode.angular_order,
                    mode.radial_order,
                    mode.effective_index,
                    mode.confinement_fraction,
                    mode.radial_zero_count,
                    " | ".join(point.analysis.warnings),
                ]
            )
        if point.metrics is None:
            if point.analysis.modes:
                failure_rows.append([point.width_over_core, point.error])
            metrics_rows.append(
                [
                    point.width_over_core,
                    "",
                    "",
                    "",
                    "",
                    "",
                    " | ".join(labels),
                    False,
                    point.error,
                ]
            )
            continue
        field_path = fields_dir / f"{name}_LP11.csv"
        mode = next(item for item in point.analysis.modes if item.label == "LP11")
        _atomic_write_csv(
            field_path,
            ["radius_m", "field"],
            zip(mode.radial_radius, mode.radial_field),
        )
        metrics_rows.append(
            [
                point.width_over_core,
                point.metrics.rho,
                point.metrics.rmax_over_rc,
                point.metrics.width_5_95_over_rc,
                point.metrics.effective_index,
                point.metrics.confinement_fraction,
                " | ".join(point.metrics.mode_labels),
                point.metrics.exactly_two_mode,
                (
                    ""
                    if point.metrics.exactly_two_mode
                    else "diagnostic only: guided set is not exactly LP01 and LP11"
                ),
            ]
        )

    _atomic_write_csv(
        output / "profiles.csv",
        [
            "width_over_core",
            "core_radius_um",
            "core_index",
            "cladding_index",
            "interpolation",
            "rip_nodes",
            "file",
        ],
        profile_summary_rows,
    )
    _atomic_write_csv(
        output / "mode_status.csv",
        [
            "width_over_core",
            "modes_count",
            "interpolation",
            "modes",
            "search_complete",
            "exact_two_mode",
            "warnings",
        ],
        mode_status_rows,
    )
    _atomic_write_csv(
        output / "parameters.csv",
        ["parameter", "value"],
        [[key, value] for key, value in parameters.items()],
    )
    _atomic_write_csv(
        output / "modes.csv",
        [
            "width_over_core",
            "mode",
            "l",
            "m",
            "effective_index",
            "confinement_fraction",
            "radial_zeros",
            "warnings",
        ],
        mode_rows,
    )
    _atomic_write_csv(
        output / "failures.csv",
        ["width_over_core", "reason"],
        failure_rows,
    )
    _atomic_write_csv(
        output / "metrics.csv",
        [
            "width_over_core",
            "rho",
            "rmax_over_rc",
            "width_5_95_over_rc",
            "effective_index",
            "confinement_fraction",
            "mode_labels",
            "exactly_two_mode",
            "error",
        ],
        metrics_rows,
    )
    plot_lp11_sweep(points, output)
    payload = {
        "wavelength_m": args.wavelength * wavelength_scale,
        "profiles": [
            {
                "width_over_core": point.width_over_core,
                "modes": [mode.label for mode in point.analysis.modes],
                "search_complete": point.analysis.search_complete,
                "warnings": point.analysis.warnings,
                "rho": None if point.metrics is None else point.metrics.rho,
                "error": point.error,
            }
            for point in points
        ],
        "outputs": {
            "profiles": str(output / "profiles.csv"),
            "mode_status": str(output / "mode_status.csv"),
            "modes": str(output / "modes.csv"),
            "metrics": str(output / "metrics.csv"),
            "failures": str(output / "failures.csv"),
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for point in points:
            if point.metrics is None:
                print(f"w={point.width_over_core:g}: no metric ({point.error})")
            else:
                print(
                    f"w={point.width_over_core:g}: rho={point.metrics.rho:.9g}, "
                    f"modes={','.join(point.metrics.mode_labels)}, "
                    f"exact_two_mode={point.metrics.exactly_two_mode}"
                )
    print(f"outputs written to {output}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "lp11-sweep":
            return _run_sweep(args)
        radius_scale = _unit_scale(args.radius_unit)
        wavelength_scale = _unit_scale(args.wavelength_unit)
        profile = load_profile(
            args.profile,
            radius_unit=args.radius_unit,
            interpolation=args.interpolation,
        )
        parameters = FiberParameters(
            wavelengths=tuple(value * wavelength_scale for value in args.wavelength),
            max_radius=args.max_radius * radius_scale,
            cladding_index=args.cladding_index,
            allow_cladding_override=args.allow_cladding_override,
            max_angular_order=args.max_angular_order,
            min_confined_fraction=args.min_confined_fraction,
            boundary_decay_fraction=args.boundary_decay_fraction,
        )
        options = SolverOptions(
            samples_per_feature=args.samples_per_feature,
            min_samples=args.min_samples,
            max_samples=args.max_samples,
            scan_points=args.scan_points,
            field_points=args.field_points,
            effective_index_tolerance=args.effective_index_tolerance,
        )
        analysis = analyze(profile, parameters, options=options)
    except (OSError, ValueError, TypeError) as exc:
        print(f"fiber-modes: error: {exc}", file=sys.stderr)
        return 2

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_summary(output / "modes.csv", analysis)
    field_paths = write_radial_fields(output / "radial", analysis)
    if args.plot:
        for mode in analysis.modes:
            stem = f"wavelength_{mode.wavelength:.6g}m_{mode.label}"
            plot_radial_profile(profile, mode, ax=None).figure.savefig(
                output / f"{stem}_radial.png", dpi=160
            )
            plot_mode(mode, output / f"{stem}_transverse.png")
        if len(analysis.results) > 1:
            plot_dispersion(analysis, output / "dispersion.png")

    if args.json:
        payload = {
            "search_complete": analysis.search_complete,
            "warnings": analysis.warnings,
            "wavelengths": [
                {
                    "wavelength_m": result.wavelength,
                    "searched_max_order": result.searched_max_order,
                    "warnings": result.warnings,
                    "modes": [
                        {
                            "label": mode.label,
                            "l": mode.angular_order,
                            "m": mode.radial_order,
                            "effective_index": mode.effective_index,
                            "beta_per_m": mode.beta,
                            "confinement_fraction": mode.confinement_fraction,
                            "decay_length_m": mode.decay_length,
                            "radial_zeros": mode.radial_zero_count,
                            "degeneracy": mode.degeneracy,
                        }
                        for mode in result.modes
                    ],
                }
                for result in analysis.results
            ],
            "outputs": {
                "summary": str(output / "modes.csv"),
                "mode_status": str(output / "mode_status.csv"),
                "radial_fields": [str(path) for path in field_paths],
            },
        }
        print(json.dumps(payload, indent=2))
    else:
        _print_table(analysis)
        for warning in analysis.warnings:
            print(f"warning: {warning}", file=sys.stderr)
    print(f"outputs written to {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

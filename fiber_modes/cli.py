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
    run.add_argument("--wavelength", action="append", required=True, type=float, help="vacuum wavelength; repeat for a sweep")
    run.add_argument("--wavelength-unit", default="m", help="m, mm, um, µm, or nm (default: m)")
    run.add_argument("--radius-unit", default="m", help="CSV radius unit (default: m)")
    run.add_argument("--max-radius", required=True, type=float, help="field reporting/computational radius in the radius unit")
    run.add_argument("--cladding-index", type=float, default=None, help="override the final CSV index")
    run.add_argument("--allow-cladding-override", action="store_true")
    run.add_argument("--interpolation", choices=("linear", "piecewise_constant"), default="linear")
    run.add_argument("--max-angular-order", type=int, default=None)
    run.add_argument("--min-confined-fraction", type=float, default=0.0)
    run.add_argument("--boundary-decay-fraction", type=float, default=1e-4)
    run.add_argument("--scan-points", type=int, default=240)
    run.add_argument("--field-points", type=int, default=800)
    run.add_argument("--effective-index-tolerance", type=float, default=1e-9)
    run.add_argument("--output", type=Path, default=Path("fiber_modes_output"))
    run.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--json", action="store_true", help="print machine-readable JSON summary")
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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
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

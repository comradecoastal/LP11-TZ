"""CSV input and atomic result export."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from .models import Interpolation, ModeAnalysis, RadialProfile

_UNIT_TO_METRE = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "nm": 1e-9,
}


def radius_unit_scale(unit: str) -> float:
    try:
        return _UNIT_TO_METRE[unit.strip().lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported radius unit {unit!r}; use m, mm, um, µm, or nm") from exc


def load_profile(
    path: str | os.PathLike[str],
    *,
    radius_unit: str = "m",
    interpolation: Interpolation | None = None,
) -> RadialProfile:
    """Load two numeric columns from CSV as radius and refractive index.

    Metadata comments written by :func:`write_profile` preserve the
    interpolation mode. An explicit ``interpolation`` argument overrides it.
    """
    metadata = read_profile_metadata(path)
    if interpolation is None:
        interpolation = metadata.get("interpolation", "linear")
    if interpolation not in ("linear", "piecewise_constant"):
        raise ValueError("interpolation must be 'linear' or 'piecewise_constant'")
    scale = radius_unit_scale(radius_unit)
    radii: list[float] = []
    indices: list[float] = []
    source = Path(path)
    header_state = "unknown"
    try:
        with source.open("r", newline="", encoding="utf-8-sig") as handle:
            for line_number, raw in enumerate(handle, start=1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                row = next(csv.reader([line]))
                if len(row) != 2:
                    raise ValueError(f"{source}:{line_number}: expected exactly two columns")
                try:
                    radius, index = float(row[0]), float(row[1])
                except ValueError:
                    if header_state == "unknown":
                        normalized = [cell.strip().lower() for cell in row]
                        if normalized != ["r", "n"]:
                            raise ValueError(
                                f"{source}:{line_number}: header must be r,n"
                            ) from None
                        header_state = "present"
                        continue
                    raise ValueError(
                        f"{source}:{line_number}: radius and index must be numbers"
                    ) from None
                if header_state == "unknown":
                    header_state = "absent"
                if radii and radius <= radii[-1]:
                    raise ValueError(
                        f"{source}:{line_number}: radii must be strictly increasing"
                    )
                radii.append(radius)
                indices.append(index)
    except OSError as exc:
        raise OSError(f"cannot read profile {source}: {exc}") from exc
    if not radii:
        raise ValueError(f"{source}: no numeric profile rows found")
    radius_array = np.asarray(radii, dtype=float)
    return RadialProfile(
        radius=radius_array * scale,
        index=np.asarray(indices, dtype=float),
        interpolation=interpolation,
    )


def write_summary(path: str | os.PathLike[str], analysis: ModeAnalysis) -> None:
    """Write a tidy mode summary CSV atomically."""
    fields = [
        "wavelength_m",
        "mode",
        "l",
        "m",
        "effective_index",
        "beta_per_m",
        "confinement_fraction",
        "decay_length_m",
        "degeneracy",
        "radial_zeros",
    ]
    rows = []
    for mode in analysis.modes:
        rows.append(
            [
                mode.wavelength,
                mode.label,
                mode.angular_order,
                mode.radial_order,
                mode.effective_index,
                mode.beta,
                mode.confinement_fraction,
                mode.decay_length,
                mode.degeneracy,
                mode.radial_zero_count,
            ]
        )
    _atomic_write_csv(path, fields, rows)
    _atomic_write_csv(
        Path(path).with_name("mode_status.csv"),
        ["status", "mode_complete", "warnings"],
        [
            [
                "complete"
                if analysis.search_complete and analysis.modes
                else "incomplete",
                analysis.search_complete,
                " | ".join(analysis.warnings),
            ]
        ],
    )


def write_radial_fields(directory: str | os.PathLike[str], analysis: ModeAnalysis) -> list[Path]:
    """Write one radius/field CSV per mode and return the paths."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode in analysis.modes:
        path = target / f"wavelength_{mode.wavelength:.6g}m_{mode.label}_radial.csv"
        rows = zip(mode.radial_radius, mode.radial_field)
        _atomic_write_csv(path, ["radius_m", "field"], rows)
        paths.append(path)
    return paths


def write_profile(
    path: str | os.PathLike[str],
    profile: RadialProfile,
    *,
    radius_unit: str = "m",
    metadata: dict[str, str | float | int] | None = None,
    overwrite: bool = True,
) -> None:
    """Write radius/index CSV with an explicit interpolation metadata header."""
    scale = radius_unit_scale(radius_unit)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    metadata = dict(metadata or {})
    metadata.setdefault("interpolation", profile.interpolation)
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["# metadata"])
            for key in sorted(metadata):
                writer.writerow([f"# {key}", metadata[key]])
            writer.writerow(["r", "n"])
            writer.writerows(zip(profile.radius / scale, profile.index))
        if not overwrite and target.exists():
            raise FileExistsError(f"refusing to overwrite existing profile {target}")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_profile_metadata(path: str | os.PathLike[str]) -> dict[str, str]:
    """Read leading ``# key,value`` metadata lines without changing profile data."""
    values: dict[str, str] = {}
    source = Path(path)
    with source.open("r", newline="", encoding="utf-8-sig") as handle:
        for raw in handle:
            if not raw.startswith("#"):
                break
            key, separator, value = raw[1:].partition(",")
            if separator and key.strip() != "metadata":
                values[key.strip()] = value.strip()
    return values


def _atomic_write_csv(path: str | os.PathLike[str], fields: list[str], rows) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(fields)
            writer.writerows(rows)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()

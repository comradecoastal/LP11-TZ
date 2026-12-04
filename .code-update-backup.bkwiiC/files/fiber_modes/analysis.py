"""High-level wavelength and LP11 sweep analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .models import (
    FiberParameters,
    LPMode,
    ModeAnalysis,
    RadialProfile,
    SolverOptions,
    WavelengthAnalysis,
)
from .solver import _solve_impl


def analyze(
    profile: RadialProfile,
    parameters: FiberParameters,
    *,
    options: SolverOptions | None = None,
) -> ModeAnalysis:
    """Analyze all requested wavelengths and package the mode results."""
    options = options or SolverOptions()
    results = []
    all_warnings: list[str] = []
    complete = True
    for wavelength in parameters.wavelengths:
        modes, searched_max, wavelength_complete, solver_warnings = _solve_impl(
            profile, parameters, options, wavelength
        )
        warnings = list(solver_warnings)
        all_warnings.extend(solver_warnings)
        if not wavelength_complete:
            warning = (
                f"at {wavelength:g} m the angular search reached its safety cap "
                f"({searched_max}); the mode set may be incomplete"
            )
            warnings.append(warning)
            all_warnings.append(warning)
        results.append(
            WavelengthAnalysis(
                wavelength=wavelength,
                modes=modes,
                warnings=warnings,
                searched_max_order=searched_max,
                complete=wavelength_complete,
            )
        )
        complete = complete and wavelength_complete
    return ModeAnalysis(
        profile=profile,
        parameters=parameters,
        results=results,
        search_complete=complete,
        warnings=all_warnings,
        options=options,
    )


def analyze_wavelengths(
    profile: RadialProfile,
    wavelengths,
    max_radius: float,
    *,
    cladding_index: float | None = None,
    options: SolverOptions | None = None,
    **kwargs,
) -> ModeAnalysis:
    """Convenience wrapper for a wavelength sweep."""
    parameters = FiberParameters(
        wavelengths=wavelengths,
        max_radius=max_radius,
        cladding_index=cladding_index,
        **kwargs,
    )
    return analyze(profile, parameters, options=options)


def normalized_rms_radius(radius, field, core_radius: float) -> tuple[float, float]:
    """Return intensity RMS radius divided by ``core_radius`` and its peak radius.

    The radial field specifies its own power measure: the azimuthal integral
    contributes ``2*pi*r`` for every LP family, so the common factor cancels.
    Numerical integration uses the trapezoidal rule on the saved field grid.
    """
    radius, field = _validated_radius_field(radius, field)
    if not math.isfinite(core_radius) or core_radius <= 0:
        raise ValueError("core_radius must be positive and finite")
    rho = intensity_rms_radius(radius, field) / core_radius
    intensity = np.abs(field) ** 2
    maximum_radius = float(radius[int(np.argmax(intensity))])
    return rho, maximum_radius / core_radius


def intensity_rms_radius(radius, field) -> float:
    """Return the intensity-weighted RMS radial scale without normalization."""
    radius, field = _validated_radius_field(radius, field)
    weight = np.abs(field) ** 2 * radius
    denominator = float(np.trapezoid(weight, radius))
    numerator = float(np.trapezoid(weight * radius**2, radius))
    if radius.size == 2:
        # One trapezoid collapses a constant annulus to its midpoint. Use the
        # exact integral for this single interval.
        left, right = radius[0], radius[1]
        denominator = (right**2 - left**2) / 2.0
        numerator = (right**4 - left**4) / 4.0
    if (
        not math.isfinite(denominator)
        or denominator <= 0
        or not math.isfinite(numerator)
        or numerator < 0
    ):
        raise ValueError("field has invalid radial moments")
    rms = math.sqrt(numerator / denominator)
    if not math.isfinite(rms) or rms <= 0:
        raise ValueError("field radial RMS is not positive and finite")
    return rms


def _validated_radius_field(radius, field) -> tuple[np.ndarray, np.ndarray]:
    radius = np.asarray(radius, dtype=float)
    field = np.asarray(field, dtype=float)
    if radius.ndim != 1 or field.ndim != 1 or radius.size != field.size:
        raise ValueError("radius and field must be one-dimensional arrays of equal length")
    if radius.size < 2:
        raise ValueError("radius and field require at least two samples")
    if not np.all(np.isfinite(radius)) or np.any(radius < 0):
        raise ValueError("radius values must be finite and non-negative")
    if np.any(np.diff(radius) <= 0):
        raise ValueError("radius values must be strictly increasing")
    if not np.all(np.isfinite(field)):
        raise ValueError("field values must be finite")
    return radius, field


def find_lp11_mode(analysis: ModeAnalysis) -> LPMode | None:
    """Return the LP11 family if exactly one was found at the requested wavelength."""
    if len(analysis.results) != 1:
        raise ValueError("LP11 lookup expects exactly one analyzed wavelength")
    candidates = [
        mode
        for mode in analysis.results[0].modes
        if mode.angular_order == 1 and mode.radial_order == 1
    ]
    if len(candidates) > 1:
        raise ValueError("analysis contains more than one LP11 mode family")
    return candidates[0] if candidates else None


def exact_two_mode(analysis: ModeAnalysis) -> bool:
    """Whether the physically guided set is exactly the two LP families."""
    if len(analysis.results) != 1:
        raise ValueError("two-mode check expects exactly one analyzed wavelength")
    result = analysis.results[0]
    labels = {mode.label for mode in result.modes}
    return (
        analysis.search_complete
        and result.complete
        and not result.warnings
        and labels == {"LP01", "LP11"}
    )


@dataclass(frozen=True)
class LP11Metrics:
    rho: float
    rmax_over_rc: float
    width_5_95_over_rc: float
    effective_index: float
    confinement_fraction: float
    mode_labels: tuple[str, ...]
    exactly_two_mode: bool


def measure_lp11(analysis: ModeAnalysis, core_radius: float) -> LP11Metrics:
    """Measure LP11 and preserve the full mode-composition condition."""
    mode = find_lp11_mode(analysis)
    if mode is None:
        raise ValueError("LP11 field was not found")
    rho, rmax_over_rc = normalized_rms_radius(
        mode.radial_radius, mode.radial_field, core_radius
    )
    width = percentile_width(mode.radial_radius, mode.radial_field) / core_radius
    if not all(math.isfinite(value) for value in (rho, rmax_over_rc, width)):
        raise ValueError("LP11 metric is not finite")
    if not math.isfinite(mode.effective_index) or not math.isfinite(
        mode.confinement_fraction
    ):
        raise ValueError("LP11 diagnostic values are not finite")
    labels = tuple(sorted({item.label for item in analysis.results[0].modes}))
    return LP11Metrics(
        rho=rho,
        rmax_over_rc=rmax_over_rc,
        width_5_95_over_rc=width,
        effective_index=mode.effective_index,
        confinement_fraction=mode.confinement_fraction,
        mode_labels=labels,
        exactly_two_mode=exact_two_mode(analysis),
    )


def percentile_width(
    radius,
    field,
    lower_fraction: float = 0.05,
    upper_fraction: float = 0.95,
) -> float:
    """Radial width between specified fractions of enclosed intensity."""
    if not 0 < lower_fraction < upper_fraction < 1:
        raise ValueError("radial width fractions must satisfy 0 < lower < upper < 1")
    radius, field = _validated_radius_field(radius, field)
    radial_power = np.abs(field) ** 2 * radius
    cumulative = np.concatenate(
        (
            [0.0],
            np.cumsum(0.5 * (radial_power[1:] + radial_power[:-1]) * np.diff(radius)),
        )
    )
    total = float(cumulative[-1])
    if not math.isfinite(total) or total <= 0:
        raise ValueError("field has zero or non-finite enclosed intensity")
    cumulative /= total

    def crossing(fraction: float) -> float:
        index = int(np.searchsorted(cumulative, fraction))
        if index <= 0:
            return float(radius[0])
        left_value = cumulative[index - 1]
        right_value = cumulative[index]
        if right_value == left_value:
            return float(radius[index])
        weight = (fraction - left_value) / (right_value - left_value)
        return float(radius[index - 1] + weight * (radius[index] - radius[index - 1]))

    width = crossing(upper_fraction) - crossing(lower_fraction)
    if not math.isfinite(width) or width <= 0:
        raise ValueError("field radial width is not positive and finite")
    return width


@dataclass
class SweepPoint:
    width_over_core: float
    profile: RadialProfile
    analysis: ModeAnalysis
    metrics: LP11Metrics | None
    error: str | None = None


def analyze_lp11_sweep(
    profiles: list[tuple[float, RadialProfile]],
    wavelength: float,
    *,
    core_radius: float,
    max_radius: float,
    cladding_index: float | None = None,
    options: SolverOptions | None = None,
) -> list[SweepPoint]:
    """Analyze a width sweep, retaining per-profile mode and metric failures."""
    if not profiles:
        raise ValueError("at least one profile is required")
    options = options or SolverOptions()
    results = []
    seen_widths = set()
    for width, profile in profiles:
        if not math.isfinite(width) or width < 0:
            raise ValueError("widths must be finite and non-negative")
        if width in seen_widths:
            raise ValueError(f"duplicate profile width {width:g}")
        seen_widths.add(width)
        parameters = FiberParameters(
            wavelengths=(wavelength,),
            max_radius=max_radius,
            cladding_index=cladding_index,
        )
        analysis = analyze(profile, parameters, options=options)
        try:
            metrics = measure_lp11(analysis, core_radius)
        except (ValueError, RuntimeError) as exc:
            metrics = None
            error = str(exc)
        else:
            error = None
        results.append(
            SweepPoint(
                width_over_core=float(width),
                profile=profile,
                analysis=analysis,
                metrics=metrics,
                error=error,
            )
        )
    return results

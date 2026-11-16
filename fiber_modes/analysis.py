"""High-level wavelength analysis."""

from __future__ import annotations

from .models import (
    FiberParameters,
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

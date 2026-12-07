"""Public data structures and input validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Interpolation = Literal["linear", "piecewise_constant"]

FAILURE_CODES = (
    "NO_GUIDED_ROOT",
    "SEARCH_INCOMPLETE",
    "PADDING_OMITTED",
    "CONFINEMENT_FILTERED",
    "FIELD_CONSTRUCTION_FAILED",
    "METRIC_UNAVAILABLE",
    "MODE_SET_MISMATCH",
    "SOLVER_WARNING",
    "PROFILE_INVALID",
)


@dataclass(frozen=True)
class RadialProfile:
    """A radial refractive-index profile in SI units.

    ``radius`` must be strictly increasing and measured in metres. The final
    sample is used as the uniform exterior cladding index.
    """

    radius: np.ndarray
    index: np.ndarray
    interpolation: Interpolation = "linear"

    def __post_init__(self) -> None:
        radius = np.asarray(self.radius, dtype=float)
        index = np.asarray(self.index, dtype=float)
        if radius.ndim != 1 or index.ndim != 1 or radius.size != index.size:
            raise ValueError("radius and index must be one-dimensional arrays of equal length")
        if radius.size < 2:
            raise ValueError("a profile requires at least two samples")
        if not np.all(np.isfinite(radius)) or not np.all(np.isfinite(index)):
            raise ValueError("profile values must be finite")
        if np.any(radius < 0):
            raise ValueError("profile radii must be non-negative")
        if np.any(np.diff(radius) <= 0):
            raise ValueError("profile radii must be strictly increasing with no duplicates")
        if np.any(index <= 0):
            raise ValueError("refractive indices must be positive")
        if self.interpolation not in ("linear", "piecewise_constant"):
            raise ValueError("interpolation must be 'linear' or 'piecewise_constant'")
        radius = radius.copy()
        index = index.copy()
        radius.setflags(write=False)
        index.setflags(write=False)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "index", index)

    @property
    def max_radius(self) -> float:
        return float(self.radius[-1])

    @property
    def cladding_index(self) -> float:
        return float(self.index[-1])

    @property
    def max_index(self) -> float:
        return float(np.max(self.index))

    def evaluate(self, radius: np.ndarray) -> np.ndarray:
        """Interpolate the profile, holding the last index beyond its endpoint."""
        radius = np.asarray(radius, dtype=float)
        if self.interpolation == "piecewise_constant":
            positions = np.searchsorted(self.radius, radius, side="right") - 1
            positions = np.clip(positions, 0, self.radius.size - 1)
            return self.index[positions]
        return np.interp(radius, self.radius, self.index, left=self.index[0], right=self.index[-1])


@dataclass(frozen=True)
class FiberParameters:
    """Global analysis configuration. All lengths are in metres.

    ``max_radius`` is the physical extent at which fields are reported. It must
    lie beyond the profile endpoint. ``cladding_index`` is checked against the
    profile's last sample; set ``allow_cladding_override=True`` to use an
    explicit exterior index instead.
    """

    wavelengths: tuple[float, ...] | np.ndarray
    max_radius: float
    cladding_index: float | None = None
    allow_cladding_override: bool = False
    max_angular_order: int | None = None
    min_confined_fraction: float = 0.0
    boundary_decay_fraction: float = 1e-4
    cutoff_index_margin: float = 1e-9

    def __post_init__(self) -> None:
        wavelengths = np.asarray(self.wavelengths, dtype=float)
        if wavelengths.ndim == 0:
            wavelengths = wavelengths.reshape(1)
        if wavelengths.ndim != 1 or wavelengths.size == 0:
            raise ValueError("at least one wavelength is required")
        if not np.all(np.isfinite(wavelengths)) or np.any(wavelengths <= 0):
            raise ValueError("wavelengths must be positive finite values")
        if not np.isfinite(self.max_radius) or self.max_radius <= 0:
            raise ValueError("max_radius must be positive and finite")
        if self.cladding_index is not None and (
            not np.isfinite(self.cladding_index) or self.cladding_index < 1.0
        ):
            raise ValueError("cladding_index must be finite and at least 1.0")
        if self.max_angular_order is not None and self.max_angular_order < 0:
            raise ValueError("max_angular_order must be non-negative")
        if not 0 <= self.min_confined_fraction <= 1:
            raise ValueError("min_confined_fraction must lie in [0, 1]")
        if not 0 < self.boundary_decay_fraction < 1:
            raise ValueError("boundary_decay_fraction must lie in (0, 1)")
        if not 0 < self.cutoff_index_margin < 1:
            raise ValueError("cutoff_index_margin must lie in (0, 1)")
        wavelengths = np.unique(wavelengths)
        wavelengths.setflags(write=False)
        object.__setattr__(self, "wavelengths", tuple(float(x) for x in wavelengths))

    def resolve_cladding_index(self, profile: RadialProfile) -> float:
        if self.max_radius <= profile.max_radius:
            raise ValueError("max_radius must exceed the last profile radius")
        if self.cladding_index is None:
            return profile.cladding_index
        if not self.allow_cladding_override and not np.isclose(
            self.cladding_index, profile.cladding_index, rtol=1e-10, atol=1e-12
        ):
            raise ValueError(
                "cladding_index differs from the final profile sample; "
                "set allow_cladding_override=True to override it"
            )
        return float(self.cladding_index)


@dataclass(frozen=True)
class SolverOptions:
    """Numerical controls for profile interpolation and eigenvalue searches."""

    samples_per_feature: int = 64
    min_samples: int = 512
    max_samples: int = 16384
    effective_index_tolerance: float = 1e-9
    scan_points: int = 240
    max_angular_order: int = 64
    field_points: int = 800

    def __post_init__(self) -> None:
        for name in ("samples_per_feature", "min_samples", "max_samples", "scan_points", "field_points"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 2:
                raise ValueError(f"{name} must be an integer at least 2")
        if self.max_samples < self.min_samples:
            raise ValueError("max_samples must be at least min_samples")
        if self.effective_index_tolerance <= 0 or not np.isfinite(
            self.effective_index_tolerance
        ):
            raise ValueError("effective_index_tolerance must be positive and finite")
        if self.max_angular_order < 0:
            raise ValueError("max_angular_order must be non-negative")


@dataclass
class LPMode:
    """One scalar LP mode family and its sampled radial field."""

    angular_order: int
    radial_order: int
    effective_index: float
    wavelength: float
    beta: float
    propagation_index: float
    confinement_fraction: float
    decay_length: float
    degeneracy: int
    radial_radius: np.ndarray = field(repr=False)
    radial_field: np.ndarray = field(repr=False)
    radial_zero_count: int = field(init=False)
    label: str = field(init=False)

    def __post_init__(self) -> None:
        self.radial_zero_count = count_radial_zeros(
            self.radial_radius, self.radial_field, self.angular_order
        )
        self.label = f"LP{self.angular_order}{self.radial_order}"


@dataclass
class WavelengthAnalysis:
    wavelength: float
    modes: list[LPMode]
    warnings: list[str] = field(default_factory=list)
    searched_max_order: int = 0
    complete: bool = True


@dataclass
class ModeAnalysis:
    profile: RadialProfile
    parameters: FiberParameters
    results: list[WavelengthAnalysis]
    search_complete: bool
    warnings: list[str] = field(default_factory=list)
    failure_codes: list[str] = field(default_factory=list)
    metric_available: bool = True
    options: SolverOptions | None = field(default=None, repr=False)

    @property
    def modes(self) -> list[LPMode]:
        return [mode for result in self.results for mode in result.modes]

    @property
    def integration_grid_points(self) -> int:
        """Number of radius samples used by the solver for this profile."""
        from .solver import _grid

        return int(_grid(self.profile, self.options or SolverOptions()).size)

    @property
    def field_grid_points(self) -> int:
        """Number of samples in the saved LP11 field, or zero if it is absent."""
        modes = [mode for mode in self.modes if mode.label == "LP11"]
        return len(modes[0].radial_radius) if len(modes) == 1 else 0

    @property
    def field_grid_kind(self) -> str:
        """Whether the saved LP11 field has an explicit outer sentinel node."""
        points = self.field_grid_points
        if not points:
            return ""
        requested = self.options.field_points if self.options is not None else 0
        if points == requested:
            return "uniform"
        if points == requested + 1:
            return "sentinel"
        raise ValueError(
            f"saved LP11 field has {points} nodes; expected {requested} or "
            f"{requested + 1}"
        )

    @property
    def field_internal_nodes(self) -> int:
        points = self.field_grid_points
        return points - 1 if self.field_grid_kind == "sentinel" else points

    @property
    def field_tail_nodes(self) -> int:
        return 1 if self.field_grid_kind == "sentinel" else 0

    @property
    def admissible_two_mode(self) -> bool:
        """Single stored acceptance predicate used by every report and gate."""
        if len(self.results) != 1:
            return False
        result = self.results[0]
        labels = {mode.label for mode in result.modes}
        lp11 = [mode for mode in result.modes if mode.label == "LP11"]
        if not lp11:
            return False
        radius = np.asarray(lp11[0].radial_radius, dtype=float)
        field = np.asarray(lp11[0].radial_field, dtype=float)
        return bool(
            labels == {"LP01", "LP11"}
            and self.search_complete
            and result.complete
            and not result.warnings
            and not self.warnings
            and not self.failure_codes
            and self.metric_available
            and len(lp11) == 1
            and radius.ndim == 1
            and field.ndim == 1
            and radius.size == field.size
            and radius.size >= 2
            and np.all(np.isfinite(radius))
            and np.all(np.isfinite(field))
            and np.any(field != 0)
        )


def count_radial_zeros(radius: np.ndarray, field: np.ndarray, angular_order: int = 0) -> int:
    """Count field sign changes excluding the mandatory origin behavior."""
    values = np.asarray(field, dtype=float)
    finite = np.abs(values) > np.finfo(float).eps * max(1.0, np.max(np.abs(values)))
    values = values[finite]
    if values.size < 2:
        return 0
    # For l>0 the first interior crossing is a physical radial node; for l=0
    # a centered field normally starts at a nonzero maximum.
    return int(np.count_nonzero(values[:-1] * values[1:] < 0))

"""Numerical solver for scalar, weakly guided LP modes.

The solver uses the standard weakly guided scalar LP approximation.  For fixed
azimuthal order ``l`` it propagates the regular origin solution through the
radial index profile and matches its logarithmic derivative to a decaying
``K_l`` tail.  A sign-change scan followed by SciPy root refinement locates
the guided eigenvalues.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.special import jv, jvp, kv, kvp

from .models import FiberParameters, LPMode, RadialProfile, SolverOptions


@dataclass(frozen=True)
class _Context:
    profile: RadialProfile
    wavelength: float
    k0: float
    n_clad: float


@njit(cache=False)
def _linear_lookup(
    radius: np.ndarray, values: np.ndarray, query: np.ndarray
) -> np.ndarray:
    result = np.empty(query.size, dtype=np.float64)
    segment = 0
    last = radius.size - 1
    for i in range(query.size):
        x = query[i]
        if x <= radius[0]:
            result[i] = values[0]
            continue
        if x >= radius[last]:
            result[i] = values[last]
            continue
        while segment + 1 < last and radius[segment + 1] < x:
            segment += 1
        width = radius[segment + 1] - radius[segment]
        fraction = (x - radius[segment]) / width if width > 0 else 0.0
        result[i] = values[segment] + fraction * (
            values[segment + 1] - values[segment]
        )
    return result


@njit(cache=False)
def _constant_lookup(
    radius: np.ndarray, values: np.ndarray, query: np.ndarray
) -> np.ndarray:
    result = np.empty(query.size, dtype=np.float64)
    segment = 0
    last = radius.size - 1
    for i in range(query.size):
        x = query[i]
        while segment + 1 < last and radius[segment + 1] <= x:
            segment += 1
        result[i] = values[segment]
    return result


@njit(cache=False)
def _propagate_log_radius(
    log_radius: np.ndarray,
    sampled_index: np.ndarray,
    k0_squared: float,
    beta_squared: float,
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the radial field in ``x=log(r)`` with fixed-step RK4.

    The state is ``(R, dR/dx)`` and the radial equation becomes
    ``R_xx = [l^2 - r^2 (k0^2 n^2 - beta^2)] R``.
    """
    size = log_radius.size
    field = np.empty(size, dtype=np.float64)
    slope = np.empty(size, dtype=np.float64)
    x0 = log_radius[0]
    field[0] = np.exp(order * x0) if order else 1.0
    slope[0] = order * field[0]
    for i in range(size - 1):
        h = log_radius[i + 1] - log_radius[i]
        x_mid = log_radius[i] + 0.5 * h
        r_mid = np.exp(x_mid)
        n_mid = 0.5 * (sampled_index[i] + sampled_index[i + 1])

        r0 = np.exp(log_radius[i])
        coeff0 = order * order - r0 * r0 * (
            k0_squared * sampled_index[i] * sampled_index[i] - beta_squared
        )
        k1r = slope[i]
        k1s = coeff0 * field[i]

        y2 = field[i] + 0.5 * h * k1r
        s2 = slope[i] + 0.5 * h * k1s
        coeff_mid = order * order - r_mid * r_mid * (
            k0_squared * n_mid * n_mid - beta_squared
        )
        k2r = s2
        k2s = coeff_mid * y2

        y3 = field[i] + 0.5 * h * k2r
        s3 = slope[i] + 0.5 * h * k2s
        k3r = s3
        k3s = coeff_mid * y3

        r1 = np.exp(log_radius[i + 1])
        coeff1 = order * order - r1 * r1 * (
            k0_squared * sampled_index[i + 1] * sampled_index[i + 1]
            - beta_squared
        )
        y4 = field[i] + h * k3r
        s4 = slope[i] + h * k3s
        k4r = s4
        k4s = coeff1 * y4

        field[i + 1] = field[i] + h * (k1r + 2.0 * k2r + 2.0 * k3r + k4r) / 6.0
        slope[i + 1] = slope[i] + h * (k1s + 2.0 * k2s + 2.0 * k3s + k4s) / 6.0
        scale = abs(field[i + 1]) + abs(slope[i + 1])
        if not np.isfinite(scale) or scale > 1e200:
            return np.full(size, np.nan), np.full(size, np.nan)
    return field, slope


def _interpolate(profile: RadialProfile, radius: np.ndarray) -> np.ndarray:
    query = np.ascontiguousarray(radius, dtype=np.float64)
    if profile.interpolation == "piecewise_constant":
        return _constant_lookup(profile.radius, profile.index, query)
    return _linear_lookup(profile.radius, profile.index, query)


def _grid(profile: RadialProfile, options: SolverOptions) -> np.ndarray:
    """Build a profile-aware logarithmic integration grid."""
    edge = profile.max_radius
    count = int(
        np.clip(
            options.samples_per_feature * max(profile.radius.size, 16),
            options.min_samples,
            options.max_samples,
        )
    )
    inner = np.geomspace(max(edge * 1e-7, np.finfo(float).tiny), edge, count)
    # Include every profile knot exactly. This is important for both linear
    # and piecewise-constant interpretation of irregularly spaced samples.
    points = np.unique(np.concatenate((inner, profile.radius)))
    return points[points > 0]


def _profile_state(
    neff: float,
    order: int,
    context: _Context,
    radius: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = np.ascontiguousarray(radius, dtype=np.float64)
    sampled_index = _interpolate(context.profile, radius)
    log_radius = np.log(radius)
    field, slope = _propagate_log_radius(
        log_radius,
        sampled_index,
        context.k0 * context.k0,
        (context.k0 * neff) ** 2,
        order,
    )
    return radius, field, slope


def _decay(neff: float, context: _Context) -> float:
    q = (context.k0 * neff) ** 2 - (context.k0 * context.n_clad) ** 2
    return math.sqrt(max(0.0, q))


def _tail_log_derivative(order: int, decay: float, radius: float) -> float:
    """Return ``d log(K_l(decay*r))/dr``."""
    argument = decay * radius
    if argument <= 1e-10:
        return order / radius if order else 0.0
    denominator = kv(order, argument)
    if denominator == 0 or not math.isfinite(denominator):
        return math.nan
    return decay * kvp(order, argument) / denominator


def _shooting_residual(
    neff: float,
    order: int,
    context: _Context,
    grid: np.ndarray,
) -> float:
    """Dimensionless mismatch between core and evanescent-cladding slopes."""
    try:
        radius, field, slope = _profile_state(neff, order, context, grid)
    except (FloatingPointError, ValueError, OverflowError):
        return math.nan
    edge = radius[-1]
    value = float(field[-1])
    derivative = float(slope[-1])
    if value == 0 or not math.isfinite(value) or not math.isfinite(derivative):
        return math.nan
    decay = _decay(neff, context)
    if decay <= 0:
        return math.nan
    core_log_derivative = derivative / (value * edge)
    tail_log_derivative = _tail_log_derivative(order, decay, edge)
    if not math.isfinite(tail_log_derivative):
        return math.nan
    scale = max(1.0, abs(core_log_derivative), abs(tail_log_derivative))
    # Multiplying by the profile radius gives a root tolerance with an
    # effective-index interpretation rather than a field-scale interpretation.
    return float((core_log_derivative - tail_log_derivative) / scale * edge)


def _inward_shooting_residual(
    neff: float,
    order: int,
    context: _Context,
    grid: np.ndarray,
) -> float:
    """Match a decaying exterior tail to a regular solution at the origin."""
    sampled_index = _interpolate(context.profile, grid)
    decay = _decay(neff, context)
    if decay <= 0:
        return math.nan
    edge = float(grid[-1])
    argument = decay * edge
    try:
        tail_field = float(kv(order, argument))
        tail_slope = edge * decay * float(kvp(order, argument))
    except (FloatingPointError, OverflowError, ValueError):
        return math.nan
    if not math.isfinite(tail_field) or not math.isfinite(tail_slope):
        return math.nan
    if tail_field == 0 and tail_slope == 0:
        return math.nan

    log_radius = np.log(grid)
    field = tail_field
    slope = tail_slope
    scale = max(abs(field), abs(slope), 1e-300)
    field /= scale
    slope /= scale
    beta_squared = (context.k0 * neff) ** 2
    k0_squared = context.k0 * context.k0
    for i in range(log_radius.size - 2, -1, -1):
        h = log_radius[i] - log_radius[i + 1]
        radius_mid = math.exp(log_radius[i + 1] + 0.5 * h)
        index_mid = 0.5 * (sampled_index[i] + sampled_index[i + 1])

        radius = math.exp(log_radius[i + 1])
        coeff0 = order * order - radius * radius * (
            k0_squared * sampled_index[i + 1] ** 2 - beta_squared
        )
        k1r = slope
        k1s = coeff0 * field

        y2 = field + 0.5 * h * k1r
        s2 = slope + 0.5 * h * k1s
        coeff_mid = order * order - radius_mid * radius_mid * (
            k0_squared * index_mid * index_mid - beta_squared
        )
        k2r = s2
        k2s = coeff_mid * y2

        y3 = field + 0.5 * h * k2r
        s3 = slope + 0.5 * h * k2s
        k3r = s3
        k3s = coeff_mid * y3

        radius = math.exp(log_radius[i])
        coeff1 = order * order - radius * radius * (
            k0_squared * sampled_index[i] ** 2 - beta_squared
        )
        y4 = field + h * k3r
        s4 = slope + h * k3s
        k4r = s4
        k4s = coeff1 * y4

        field += h * (k1r + 2.0 * k2r + 2.0 * k3r + k4r) / 6.0
        slope += h * (k1s + 2.0 * k2s + 2.0 * k3s + k4s) / 6.0
        scale = max(abs(field), abs(slope))
        if not math.isfinite(scale) or scale == 0:
            return math.nan
        field /= scale
        slope /= scale

    origin_radius = math.exp(log_radius[0])
    return (slope - order * field / origin_radius) / max(
        abs(field), abs(slope), 1e-300
    )


def _analytic_step_data(profile: RadialProfile) -> tuple[float, float, float] | None:
    """Return core radius and indices for a single-step profile."""
    core = float(profile.index[0])
    if not np.allclose(profile.index[:-1], core, rtol=0.0, atol=1e-13):
        return None
    if np.isclose(profile.index[-1], core, rtol=0.0, atol=1e-13):
        return None
    return float(profile.radius[-2]), core, float(profile.index[-1])


def _analytic_residual(
    neff: float,
    order: int,
    k0: float,
    core_radius: float,
    n_core: float,
    n_clad: float,
) -> float:
    """Standard scalar LP characteristic equation, safely cross-multiplied."""
    u = core_radius * math.sqrt(max((k0 * n_core) ** 2 - (k0 * neff) ** 2, 0.0))
    w = core_radius * math.sqrt(max((k0 * neff) ** 2 - (k0 * n_clad) ** 2, 0.0))
    if u == 0 or w == 0:
        return math.nan
    return float(
        u * jvp(order, u) * kv(order, w)
        - w * kvp(order, w) * jv(order, u)
    )


def _scan_roots(
    order: int,
    lower: float,
    upper: float,
    residual,
    scan_points: int,
    tolerance: float,
) -> list[float]:
    if not upper > lower:
        return []
    epsilon = max(1e-13, 1e-10 * (upper - lower))
    scan = np.linspace(lower + epsilon, upper - epsilon, scan_points)
    values = np.array([residual(value, order) for value in scan])
    roots: list[float] = []
    for i in range(scan.size - 1):
        left, right = values[i], values[i + 1]
        if not np.isfinite(left) or not np.isfinite(right):
            continue
        if left == 0.0:
            candidate = float(scan[i])
        elif left * right < 0:
            try:
                candidate = float(
                    brentq(
                        lambda value: residual(value, order),
                        scan[i],
                        scan[i + 1],
                        xtol=max(tolerance * 0.1, 1e-15),
                        rtol=1e-12,
                        maxiter=100,
                    )
                )
            except (ValueError, RuntimeError):
                continue
        else:
            continue
        if not roots or abs(candidate - roots[-1]) > tolerance:
            roots.append(candidate)
    return roots


def _mode_field(
    neff: float,
    order: int,
    context: _Context,
    radius: np.ndarray,
) -> np.ndarray:
    """Construct the normalized radial field on the requested radius grid."""
    edge = context.profile.max_radius
    radius = np.ascontiguousarray(radius, dtype=np.float64)
    inside = radius <= edge
    core_radius = radius[inside]
    if core_radius.size < 2:
        raise ValueError("field grid has fewer than two samples inside the profile")
    _, core, _ = _profile_state(neff, order, context, core_radius)
    if not np.all(np.isfinite(core)):
        raise RuntimeError("radial field propagation failed")
    boundary = float(core[-1])
    decay = _decay(neff, context)
    if boundary == 0 or decay <= 0:
        raise RuntimeError("mode does not have a finite decaying tail")
    tail_at_edge = kv(order, decay * edge)
    if tail_at_edge == 0 or not math.isfinite(tail_at_edge):
        raise RuntimeError("cladding tail normalization failed")

    result = np.empty_like(radius)
    result[inside] = core
    outside = ~inside
    if np.any(outside):
        result[outside] = boundary * kv(order, decay * radius[outside]) / tail_at_edge
    peak = float(np.max(np.abs(result)))
    if not math.isfinite(peak) or peak == 0:
        raise RuntimeError("radial field is numerically zero")
    return result / peak


def report_radius_grid(
    max_radius: float,
    field_points: int,
    *,
    profile_end_radius: float | None = None,
) -> np.ndarray:
    """Return the canonical saved-field grid for one computational radius.

    The dense field stays near the profile and the requested outer radius is
    retained as one sentinel node. Keeping this construction in one function
    prevents a field-grid comparison from silently changing the field model.
    """
    profile_edge = max_radius if profile_end_radius is None else profile_end_radius
    # LP11 carries a sharp radial structure near the core, while its retained
    # evanescent tail extends well beyond the profile. Allocate most samples to
    # the core region and concentrate the remainder on the outer decay range.
    field_start = max(profile_edge * 1e-5, np.finfo(float).tiny)
    split = max(field_start, profile_edge * 0.6)
    field_end = max(split, min(max_radius, profile_edge * 5.0))
    core_points = max(2, round((field_points - 1) * 0.7))
    tail_points = field_points - core_points
    inner_core = np.linspace(field_start, split, core_points, endpoint=False)
    if tail_points > 0 and field_end > split:
        inner_tail = np.geomspace(split, field_end, tail_points)
        inner = np.unique(np.concatenate((inner_core, inner_tail)))
    else:
        inner = np.linspace(field_start, field_end, field_points)
    if field_end < max_radius:
        return np.unique(np.concatenate((inner, [max_radius])))
    return inner


def field_from_effective_index(
    profile: RadialProfile,
    *,
    effective_index: float,
    angular_order: int,
    wavelength: float,
    max_radius: float,
    field_points: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build LP11 and confinement on the canonical saved-field grid."""
    radius = report_radius_grid(
        max_radius,
        field_points,
        profile_end_radius=profile.max_radius,
    )
    context = _Context(
        profile,
        float(wavelength),
        2 * math.pi / float(wavelength),
        profile.cladding_index,
    )
    field = _mode_field(
        float(effective_index),
        angular_order,
        context,
        radius,
    )
    confinement = _confinement(field, radius, profile.max_radius)
    return radius, field, confinement


def _confinement(field: np.ndarray, radius: np.ndarray, edge: float) -> float:
    weight = field * field * radius
    total = float(np.trapezoid(weight, radius))
    if not math.isfinite(total) or total <= 0:
        return math.nan
    inside = radius <= edge
    core = float(np.trapezoid(weight[inside], radius[inside]))
    return core / total


def _field_zero_count(radius: np.ndarray, field: np.ndarray) -> int:
    """Count interior sign changes, excluding near-zero numerical tails."""
    peak = max(float(np.max(np.abs(field))), np.finfo(float).tiny)
    significant = np.abs(field) >= 1e-6 * peak
    if np.count_nonzero(significant) < 2:
        return 0
    indices = np.flatnonzero(significant)
    start, stop = int(indices[0]), int(indices[-1]) + 1
    values = field[start:stop]
    return int(np.count_nonzero(values[:-1] * values[1:] < 0))


def _sort_modes(modes: list[LPMode]) -> list[LPMode]:
    """Sort by decreasing n_eff, then by numeric LP family order."""
    def key(mode: LPMode):
        return (-mode.effective_index, mode.angular_order, mode.radial_order)

    return sorted(modes, key=key)


def _solve_impl(
    profile: RadialProfile,
    parameters: FiberParameters,
    options: SolverOptions,
    wavelength: float,
) -> tuple[list[LPMode], int, bool, list[str]]:
    """Solve one wavelength and report the order-search completeness."""
    max_radius = float(parameters.max_radius)
    if max_radius <= profile.max_radius:
        raise ValueError("max_radius must exceed the profile endpoint")
    n_clad = parameters.resolve_cladding_index(profile)
    n_max = profile.max_index
    if n_max <= n_clad:
        return [], 0, False, ["the profile has no index above its exterior cladding"]

    context = _Context(profile, float(wavelength), 2 * math.pi / float(wavelength), n_clad)
    grid = _grid(profile, options)
    # Start the retained field tightly around the profile. Integrating the
    # vanishing exterior tail out to hundreds of micrometres introduces no
    # useful radial resolution; it only varies the physical sample spacing
    # when field_points is held fixed across max_radius comparisons.
    report_radius = report_radius_grid(
        max_radius,
        options.field_points,
        profile_end_radius=profile.max_radius,
    )
    diagnostic_radius = np.unique(np.concatenate((grid, report_radius)))
    step = _analytic_step_data(profile)
    if step is not None and not np.isclose(
        step[2], n_clad, rtol=0.0, atol=1e-13
    ):
        step = None

    explicit_limit = parameters.max_angular_order is not None
    order_limit = (
        parameters.max_angular_order
        if explicit_limit
        else options.max_angular_order
    )
    all_modes: list[LPMode] = []
    searched_max = 0
    complete = False
    empty_orders_seen = 0
    consecutive_empty_orders = 0
    response_warnings: list[str] = []
    omitted_for_padding = 0
    omitted_at_cutoff = 0
    omitted_for_confinement = 0
    any_physically_guided = False

    for order in range(order_limit + 1):
        searched_max = order
        roots: list[float]
        if step is not None:
            core_radius, n_core, _ = step
            roots = _scan_roots(
                order,
                n_clad,
                n_core,
                lambda value, angular_order: _analytic_residual(
                    value,
                    angular_order,
                    context.k0,
                    core_radius,
                    n_core,
                    n_clad,
                ),
                options.scan_points,
                options.effective_index_tolerance,
            )
        else:
            roots = _scan_roots(
                order,
                n_clad,
                n_max,
                lambda value, angular_order: _inward_shooting_residual(
                    value, angular_order, context, grid
                ),
                options.scan_points,
                options.effective_index_tolerance,
            )

        family: list[LPMode] = []
        guided_in_family = False
        physically_guided_in_family = False
        for root in roots:
            if not n_clad < root < n_max:
                continue
            if root - n_clad <= parameters.cutoff_index_margin:
                # Root scans can return a numerical root on the lower cutoff
                # boundary. Such a candidate has no physical guidance margin:
                # its decay length is many orders above the computational
                # radius and cannot be accepted as a higher guided mode.
                continue
            decay = _decay(root, context)
            if decay <= 0:
                continue
            guided_in_family = True
            any_physically_guided = True
            padding = max_radius - profile.max_radius
            if math.exp(-decay * padding) > parameters.boundary_decay_fraction:
                omitted_for_padding += 1
                continue
            physically_guided_in_family = True
            try:
                diagnostic_field = _mode_field(
                    root, order, context, diagnostic_radius
                )
                confinement = _confinement(
                    diagnostic_field, diagnostic_radius, profile.max_radius
                )
                field = _mode_field(root, order, context, report_radius)
            except (RuntimeError, ValueError, FloatingPointError, OverflowError):
                continue
            if not math.isfinite(confinement) or confinement <= 0:
                continue
            # `min_confined_fraction` is a reporting filter selected by the
            # user. The default accepts all physically evanescent modes.
            if confinement < parameters.min_confined_fraction:
                omitted_for_confinement += 1
                continue
            family.append(
                LPMode(
                    angular_order=order,
                    radial_order=1,
                    effective_index=float(root),
                    wavelength=float(wavelength),
                    beta=context.k0 * float(root),
                    propagation_index=float(root),
                    confinement_fraction=float(confinement),
                    decay_length=1.0 / decay,
                    degeneracy=1 if order == 0 else 2,
                    radial_radius=report_radius.copy(),
                    radial_field=field,
                )
            )
        if not roots:
            empty_orders_seen += 1
        family.sort(key=lambda mode: mode.effective_index, reverse=True)
        for radial_order, mode in enumerate(family, start=1):
            mode.radial_order = radial_order
            mode.label = f"LP{order}{radial_order}"
            all_modes.append(mode)

        # A single empty order is not sufficient evidence: smooth profiles can
        # produce a numerically empty intermediate order. Search completeness
        # depends on the last guided root, including roots omitted later by a
        # reporting filter, rather than on accepted output modes alone.
        if guided_in_family:
            consecutive_empty_orders = 0
        else:
            consecutive_empty_orders += 1
        if any_physically_guided and consecutive_empty_orders >= 2:
            complete = True
            break

    all_modes = _sort_modes(all_modes)
    if omitted_for_padding:
        response_warnings.append(
            f"{omitted_for_padding} guided mode candidate(s) were omitted because "
            "the requested max_radius does not leave enough room for evanescent decay"
        )
    if omitted_for_confinement:
        response_warnings.append(
            f"{omitted_for_confinement} guided mode candidate(s) were omitted by "
            "the requested minimum confinement fraction"
        )
    if not all_modes and not omitted_for_confinement:
        # An advertised complete search must not hide a failed root scan. A
        # profile above the exterior cladding is expected to guide at least
        # the fundamental family; acceptance filters are tracked separately.
        complete = False
        response_warnings.append(
            "no physically guided LP roots were found; the angular search is "
            "incomplete or the profile is below cutoff"
        )
    if not all_modes:
        response_warnings.append("no guided LP modes satisfy the current acceptance filters")
    return all_modes, searched_max, complete, response_warnings


def solve_lp_modes(
    profile: RadialProfile,
    parameters: FiberParameters,
    *,
    options: SolverOptions | None = None,
    wavelength: float | None = None,
) -> list[LPMode]:
    """Solve all guided LP mode families for one wavelength."""
    options = options or SolverOptions()
    if wavelength is None:
        wavelength = float(parameters.wavelengths[0])
    modes, _, _, _ = _solve_impl(profile, parameters, options, float(wavelength))
    return modes

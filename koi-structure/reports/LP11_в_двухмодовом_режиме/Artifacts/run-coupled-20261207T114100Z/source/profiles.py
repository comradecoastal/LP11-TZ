"""Deterministic radially symmetric refractive-index profile generation."""

from __future__ import annotations

import math

from typing import Literal

import numpy as np

from .models import RadialProfile

TransitionGeometry = Literal["sym", "fixed_outer", "fixed_inner"]


def transition_profile(
    width_over_core: float,
    *,
    geometry: TransitionGeometry,
    core_radius: float,
    core_index: float,
    cladding_index: float,
    transition_nodes: int = 4,
    profile_end_radius: float,
) -> RadialProfile:
    """Build a linear core-to-cladding transition with a selected geometry.

    ``width_over_core`` is the full transition width divided by
    ``core_radius``. The transition boundaries in metres are:

    * ``sym``: ``[Rc - w/2, Rc + w/2]``;
    * ``fixed_outer``: ``[Rc - w, Rc]``;
    * ``fixed_inner``: ``[Rc, Rc + w]``.

    The transition contains ``transition_nodes`` uniformly spaced linear
    nodes including both boundaries. Constant core and exterior-cladding
    endpoints are retained. A zero width produces an explicit piecewise-
    constant step at the nominal core radius for every geometry.
    """
    if geometry not in ("sym", "fixed_outer", "fixed_inner"):
        raise ValueError(
            "geometry must be 'sym', 'fixed_outer', or 'fixed_inner'"
        )
    for name, value in (
        ("width_over_core", width_over_core),
        ("core_radius", core_radius),
        ("core_index", core_index),
        ("cladding_index", cladding_index),
        ("profile_end_radius", profile_end_radius),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if width_over_core < 0:
        raise ValueError("width_over_core must be non-negative")
    if core_radius <= 0 or profile_end_radius <= core_radius:
        raise ValueError("profile_end_radius must exceed a positive core_radius")
    if core_index <= cladding_index:
        raise ValueError("core_index must exceed cladding_index")
    if not isinstance(transition_nodes, int) or transition_nodes < 2:
        raise ValueError("transition_nodes must be an integer at least 2")

    width = width_over_core * core_radius
    if width == 0:
        inner_edge = core_radius
        outer_edge = core_radius
    elif geometry == "sym":
        inner_edge = core_radius - width / 2.0
        outer_edge = core_radius + width / 2.0
    elif geometry == "fixed_outer":
        inner_edge = core_radius - width
        outer_edge = core_radius
    else:
        inner_edge = core_radius
        outer_edge = core_radius + width
    if inner_edge <= 0:
        raise ValueError("transition extends to or beyond the fiber axis")
    if outer_edge >= profile_end_radius:
        raise ValueError("transition must end before profile_end_radius")

    if width == 0:
        radius = np.array([0.0, core_radius, profile_end_radius], dtype=float)
        index = np.array([core_index, core_index, cladding_index], dtype=float)
        return RadialProfile(radius, index, "piecewise_constant")

    inner_radius = np.array([0.0, inner_edge], dtype=float)
    inner_index = np.full(inner_radius.size, core_index)
    transition_radius = np.linspace(inner_edge, outer_edge, transition_nodes)
    transition_index = np.linspace(core_index, cladding_index, transition_nodes)
    outer_radius = np.array([outer_edge, profile_end_radius], dtype=float)
    outer_index = np.full(outer_radius.size, cladding_index)
    radius = np.concatenate((inner_radius[:-1], transition_radius, outer_radius[1:]))
    index = np.concatenate((inner_index[:-1], transition_index, outer_index[1:]))
    return RadialProfile(radius, index)


def graded_profile(
    width_over_core: float,
    *,
    core_radius: float,
    core_index: float,
    cladding_index: float,
    transition_nodes: int = 4,
    profile_end_radius: float,
) -> RadialProfile:
    """Build a core-to-cladding transition centred on ``core_radius``.

    The transition's full width is ``width_over_core * core_radius`` and is
    split equally inside and outside the nominal core boundary. Each side uses
    a node at the edge and at the profile-boundary side; intermediate nodes are
    uniformly spaced. A zero width produces a piecewise-constant step with the
    same nominal boundary.
    """
    return transition_profile(
        width_over_core,
        geometry="sym",
        core_radius=core_radius,
        core_index=core_index,
        cladding_index=cladding_index,
        transition_nodes=transition_nodes,
        profile_end_radius=profile_end_radius,
    )


def build_width_sweep(
    widths: list[float] | tuple[float, ...],
    *,
    core_radius: float,
    core_index: float,
    cladding_index: float,
    transition_nodes: int = 4,
    profile_end_radius: float,
) -> list[tuple[float, RadialProfile]]:
    """Build one profile per distinct non-negative transition width."""
    if not widths:
        raise ValueError("at least one transition width is required")
    if len(set(widths)) != len(widths):
        raise ValueError("transition widths must be distinct")
    return [
        (
            float(width),
            graded_profile(
                width,
                core_radius=core_radius,
                core_index=core_index,
                cladding_index=cladding_index,
                transition_nodes=transition_nodes,
                profile_end_radius=profile_end_radius,
            ),
        )
        for width in widths
    ]

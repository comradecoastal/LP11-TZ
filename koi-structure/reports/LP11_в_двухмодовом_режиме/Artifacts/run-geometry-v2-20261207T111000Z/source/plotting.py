"""Matplotlib visualization for LP modes."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import matplotlib

# The managed local environment may not provide a writable Matplotlib config
# directory. Choose a per-process temporary cache before pyplot is imported.
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="fiber-modes-mpl-"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .models import LPMode, RadialProfile


def plot_radial_profile(profile: RadialProfile, mode: LPMode, ax=None):
    """Plot normalized radial field and the RIP on the same radius scale."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    radius = mode.radial_radius
    ax.plot(radius * 1e6, mode.radial_field, label=f"{mode.label} field")
    ax.set_xlabel("radius (µm)")
    ax.set_ylabel("normalized field")
    ax.set_title(f"{mode.label} at λ={mode.wavelength * 1e9:.3g} nm")
    ax.grid(alpha=0.25)
    twin = ax.twinx()
    rip_r = np.linspace(profile.radius[0], profile.max_radius, 500)
    twin.plot(rip_r * 1e6, profile.evaluate(rip_r), color="tab:orange", alpha=0.65, label="n(r)")
    twin.set_ylabel("refractive index")
    lines = ax.get_lines() + twin.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="best")
    return ax


def plot_mode(
    mode: LPMode,
    output: str | Path | None = None,
    *,
    angular_orientation: str = "cos",
    grid_points: int = 241,
):
    """Plot transverse field, intensity, and phase for one LP family."""
    if angular_orientation not in ("cos", "sin"):
        raise ValueError("angular_orientation must be 'cos' or 'sin'")
    coordinates = np.linspace(-mode.radial_radius[-1], mode.radial_radius[-1], grid_points)
    x, y = np.meshgrid(coordinates, coordinates)
    rr = np.hypot(x, y)
    aa = np.arctan2(y, x)
    radial = np.interp(rr, mode.radial_radius, mode.radial_field, right=0.0)
    angular = (
        np.cos(mode.angular_order * aa)
        if angular_orientation == "cos"
        else np.sin(mode.angular_order * aa)
    )
    complex_field = radial * angular
    intensity = radial**2 * angular**2
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    pcm0 = axes[0].pcolormesh(
        x * 1e6, y * 1e6, complex_field, shading="auto", cmap="RdBu_r"
    )
    fig.colorbar(pcm0, ax=axes[0], shrink=0.8)
    axes[0].set_title("field Re(E)")
    pcm1 = axes[1].pcolormesh(x * 1e6, y * 1e6, intensity, shading="auto")
    fig.colorbar(pcm1, ax=axes[1], shrink=0.8)
    axes[1].set_title("normalized intensity")
    phase = np.angle(complex_field)
    pcm2 = axes[2].pcolormesh(x * 1e6, y * 1e6, phase, shading="auto", cmap="twilight")
    fig.colorbar(pcm2, ax=axes[2], shrink=0.8)
    axes[2].set_title("phase")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
    fig.suptitle(f"{mode.label}, n_eff={mode.effective_index:.8f}")
    if output is not None:
        fig.savefig(output, dpi=160)
        plt.close(fig)
    return fig


def plot_dispersion(analysis, output: str | Path | None = None):
    """Plot effective index versus wavelength for every mode label."""
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=160)
    def label_key(label: str):
        match = re.fullmatch(r"LP(\d+)(\d+)", label)
        if match is None:
            return (float("inf"), float("inf"))
        return int(match.group(1)), int(match.group(2))

    labels = sorted({mode.label for mode in analysis.modes}, key=label_key)
    for label in labels:
        points = [
            (mode.wavelength, mode.effective_index)
            for mode in analysis.modes
            if mode.label == label
        ]
        if points:
            points.sort()
            x, y = zip(*points)
            ax.plot(np.asarray(x) * 1e9, y, marker="o", label=label)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("effective index")
    ax.grid(alpha=0.25)
    if labels:
        ax.legend()
    ax.set_title("LP mode dispersion")
    if output is not None:
        fig.savefig(output, dpi=160)
        plt.close(fig)
    return fig


def plot_lp11_sweep(points, output_directory: str | Path) -> list[Path]:
    """Save LP11 width dependence, overlaid fields, and RIP/field panels."""
    from pathlib import Path

    target = Path(output_directory)
    target.mkdir(parents=True, exist_ok=True)
    usable = [
        point
        for point in points
        if point.metrics is not None and point.metrics.exactly_two_mode
    ]
    widths = [point.width_over_core for point in usable]
    rho = [point.metrics.rho for point in usable]

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=160)
    main = [
        point
        for point in usable
        if point.width_over_core in {0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4}
    ]
    supplemental = [point for point in usable if point.width_over_core in {0.075, 0.125, 0.325}]
    other = [point for point in usable if point not in main and point not in supplemental]
    if other:
        ax.plot(
            [point.width_over_core for point in other],
            [point.metrics.rho for point in other],
            color="0.5",
            marker=".",
            label="other",
        )
    if main:
        ax.plot(
            [point.width_over_core for point in main],
            [point.metrics.rho for point in main],
            color="tab:blue",
            marker="o",
            label="main",
        )
    if supplemental:
        ax.scatter(
            [point.width_over_core for point in supplemental],
            [point.metrics.rho for point in supplemental],
            color="tab:orange",
            marker="s",
            label="supplemental",
        )
    control = [point for point in usable if point.width_over_core == 0.0]
    if control:
        ax.scatter(
            [point.width_over_core for point in control],
            [point.metrics.rho for point in control],
            color="black",
            marker="D",
            zorder=4,
            label="step control",
        )
    ax.set_xlabel("transition width / core radius")
    ax.set_ylabel("normalized intensity RMS radius, rho")
    ax.grid(alpha=0.25)
    if usable:
        ax.legend()
    dependence_path = target / "rho_vs_width.png"
    fig.savefig(dependence_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    for point in usable:
        mode = next(item for item in point.analysis.modes if item.label == "LP11")
        ax.plot(
            mode.radial_radius * 1e6,
            mode.radial_field,
            label=f"w/Rc={point.width_over_core:g}",
        )
    ax.set_xlabel("radius (µm)")
    ax.set_ylabel("normalized LP11 field")
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small", ncol=2)
    overlay_path = target / "lp11_fields.png"
    fig.savefig(overlay_path, dpi=160)
    plt.close(fig)

    admissible = [point for point in points if point.metrics.exactly_two_mode]
    count = len(admissible)
    columns = 3
    rows = max(1, (count + columns - 1) // columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(12, 3.1 * rows),
        dpi=160,
        squeeze=False,
    )
    for ax, point in zip(axes.flat, admissible):
        radius_um = point.profile.radius * 1e6
        ax.plot(radius_um, point.profile.index, color="tab:orange", label="RIP")
        ax.set_xlabel("radius (µm)")
        ax.set_ylabel("refractive index", color="tab:orange")
        mode = next(
            (item for item in point.analysis.modes if item.label == "LP11"), None
        )
        if mode is not None:
            field_ax = ax.twinx()
            field_ax.plot(
                mode.radial_radius * 1e6,
                mode.radial_field,
                color="tab:blue",
            )
            field_ax.set_ylabel("normalized LP11 field", color="tab:blue")
        ax.set_title(f"w/Rc={point.width_over_core:g}")
        ax.grid(alpha=0.2)
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    panels_path = target / "lp11_profile_panels.png"
    fig.tight_layout()
    fig.savefig(panels_path, dpi=160)
    plt.close(fig)
    return [dependence_path, overlay_path, panels_path]

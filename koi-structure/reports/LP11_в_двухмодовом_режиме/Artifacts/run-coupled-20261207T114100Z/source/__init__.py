"""Weakly guided LP-mode analysis for axially symmetric optical fibers."""

import os
import tempfile

# Matplotlib is optional until plotting is requested. Configure a writable
# cache before any plotting import occurs in restricted environments.
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="fiber-modes-mpl-"))

from .analysis import (
    LP11Metrics,
    ModeAnalysis,
    SweepPoint,
    analyze,
    analyze_lp11_sweep,
    analyze_wavelengths,
    exact_two_mode,
    failure_codes_for,
    find_lp11_mode,
    intensity_rms_radius,
    measure_lp11,
    mark_metric_unavailable,
    normalized_rms_radius,
    percentile_width,
    tail_audit,
)
from .io import load_profile, read_profile_metadata, write_profile
from .models import FAILURE_CODES, FiberParameters, LPMode, ModeAnalysis, RadialProfile, SolverOptions
from .plotting import plot_lp11_sweep, plot_mode, plot_radial_profile
from .profiles import build_width_sweep, graded_profile, transition_profile
from .solver import report_radius_grid, solve_lp_modes

__all__ = [
    "FiberParameters",
    "FAILURE_CODES",
    "LPMode",
    "LP11Metrics",
    "ModeAnalysis",
    "RadialProfile",
    "SolverOptions",
    "SweepPoint",
    "analyze",
    "analyze_lp11_sweep",
    "analyze_wavelengths",
    "build_width_sweep",
    "exact_two_mode",
    "failure_codes_for",
    "find_lp11_mode",
    "intensity_rms_radius",
    "graded_profile",
    "load_profile",
    "measure_lp11",
    "mark_metric_unavailable",
    "normalized_rms_radius",
    "percentile_width",
    "plot_lp11_sweep",
    "plot_mode",
    "plot_radial_profile",
    "read_profile_metadata",
    "report_radius_grid",
    "tail_audit",
    "transition_profile",
    "solve_lp_modes",
    "write_profile",
]

__version__ = "0.1.0"

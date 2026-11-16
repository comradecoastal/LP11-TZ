"""Weakly guided LP-mode analysis for axially symmetric optical fibers."""

import os
import tempfile

# Matplotlib is optional until plotting is requested. Configure a writable
# cache before any plotting import occurs in restricted environments.
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="fiber-modes-mpl-"))

from .analysis import ModeAnalysis, analyze, analyze_wavelengths
from .io import load_profile
from .models import FiberParameters, LPMode, RadialProfile, SolverOptions
from .plotting import plot_mode, plot_radial_profile
from .solver import solve_lp_modes

__all__ = [
    "FiberParameters",
    "LPMode",
    "ModeAnalysis",
    "RadialProfile",
    "SolverOptions",
    "analyze",
    "analyze_wavelengths",
    "load_profile",
    "plot_mode",
    "plot_radial_profile",
    "solve_lp_modes",
]

__version__ = "0.1.0"

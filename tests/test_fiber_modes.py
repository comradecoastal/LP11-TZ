"""Regression tests for the LP mode analyzer; runnable with unittest."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fiber_modes import (
    FiberParameters,
    RadialProfile,
    SolverOptions,
    analyze,
    load_profile,
    plot_mode,
    plot_radial_profile,
    solve_lp_modes,
)


def step_profile(v_number: float, wavelength: float = 1.55e-6, radius: float = 4.1e-6):
    k0 = 2 * np.pi / wavelength
    n_clad = 1.444
    n_core = np.sqrt((v_number / (k0 * radius)) ** 2 + n_clad**2)
    return RadialProfile(
        radius=np.array([radius, radius * 1.00001]),
        index=np.array([n_core, n_clad]),
    )


class ProfileTests(unittest.TestCase):
    def test_csv_header_and_units(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.csv"
            path.write_text("r,n\n0,1.45\n4.1,1.45\n4.2,1.444\n", encoding="utf-8")
            profile = load_profile(path, radius_unit="um")
        self.assertAlmostEqual(profile.radius[-1], 4.2e-6)
        self.assertEqual(profile.cladding_index, 1.444)

    def test_csv_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("0,1.45\n1,1.45\n1,1.444\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_profile(path, radius_unit="um")

    def test_profile_validation(self):
        with self.assertRaises(ValueError):
            RadialProfile(np.array([0, 1e-6]), np.array([0.0, 1.44]))
        with self.assertRaises(ValueError):
            RadialProfile(np.array([1e-6, 1e-6]), np.array([1.45, 1.444]))


class AnalyticSolverTests(unittest.TestCase):
    def solve(self, v_number, max_order=4, field_points=300, scan_points=1500):
        profile = step_profile(v_number)
        parameters = FiberParameters(
            wavelengths=(1.55e-6,),
            max_radius=400e-6,
            max_angular_order=max_order,
        )
        options = SolverOptions(scan_points=scan_points, field_points=field_points)
        return solve_lp_modes(profile, parameters, options=options)

    def test_single_mode_below_cutoff(self):
        modes = self.solve(2.19)
        self.assertEqual([mode.label for mode in modes], ["LP01"])
        self.assertTrue(1.444 < modes[0].effective_index < 1.45)

    def test_lp11_above_cutoff(self):
        modes = self.solve(2.5)
        self.assertEqual([mode.angular_order for mode in modes], [0, 1])
        self.assertEqual(modes[1].degeneracy, 2)

    def test_multimode_v4(self):
        modes = self.solve(4.0)
        self.assertEqual(
            {mode.label for mode in modes}, {"LP01", "LP11", "LP21", "LP02"}
        )
        self.assertTrue(
            all(np.isfinite(mode.effective_index) for mode in modes)
        )

    def test_automatic_search_completes(self):
        profile = step_profile(4.0)
        parameters = FiberParameters((1.55e-6,), 400e-6)
        result = analyze(
            profile,
            parameters,
            options=SolverOptions(scan_points=1000, field_points=240),
        )
        self.assertTrue(result.search_complete)
        self.assertGreater(result.results[0].searched_max_order, 0)

    def test_short_max_radius_reports_omitted_guided_modes(self):
        profile = step_profile(4.0)
        parameters = FiberParameters(
            (1.55e-6,), 15e-6, max_angular_order=3
        )
        result = analyze(
            profile,
            parameters,
            options=SolverOptions(scan_points=1000, field_points=200),
        )
        self.assertTrue(result.warnings)
        self.assertLess(len(result.modes), 4)

    def test_confinement_filter_does_not_create_false_completeness(self):
        profile = step_profile(4.0)
        parameters = FiberParameters(
            (1.55e-6,),
            400e-6,
            min_confined_fraction=0.99,
        )
        result = analyze(
            profile,
            parameters,
            options=SolverOptions(scan_points=1000, field_points=200),
        )
        self.assertTrue(result.search_complete)
        self.assertEqual(result.modes, [])
        self.assertTrue(any("confinement" in warning for warning in result.warnings))


class ArbitraryProfileTests(unittest.TestCase):
    def test_graded_profile_is_grid_stable(self):
        radius = np.linspace(0, 8e-6, 101)
        profile = RadialProfile(radius, 1.45 - 0.006 * radius / 8e-6)
        parameters = FiberParameters(
            (1.55e-6,), 200e-6, max_angular_order=1
        )
        coarse = solve_lp_modes(
            profile,
            parameters,
            options=SolverOptions(
                min_samples=512, max_samples=512, scan_points=80, field_points=200
            ),
        )
        fine = solve_lp_modes(
            profile,
            parameters,
            options=SolverOptions(
                min_samples=2048, max_samples=2048, scan_points=80, field_points=200
            ),
        )
        self.assertEqual([mode.label for mode in coarse], ["LP01", "LP02"])
        self.assertLess(abs(coarse[0].effective_index - fine[0].effective_index), 1e-6)

    def test_irregular_step_and_constant_interpolation(self):
        radius = np.array([0, 1e-6, 2e-6, 3e-6, 5e-6, 8e-6])
        index = np.array([1.45, 1.449, 1.446, 1.45, 1.4445, 1.444])
        profile = RadialProfile(radius, index, "piecewise_constant")
        parameters = FiberParameters((1.55e-6,), 100e-6, max_angular_order=2)
        modes = solve_lp_modes(
            profile,
            parameters,
            options=SolverOptions(scan_points=80, field_points=200),
        )
        self.assertGreater(len(modes), 0)
        self.assertTrue(all(1.444 < mode.effective_index < 1.45 for mode in modes))

    def test_wavelength_sweep_and_plotting(self):
        profile = step_profile(2.19)
        parameters = FiberParameters((1.5e-6, 1.6e-6), 200e-6, max_angular_order=1)
        result = analyze(
            profile,
            parameters,
            options=SolverOptions(scan_points=400, field_points=150),
        )
        self.assertEqual(len(result.results), 2)
        self.assertTrue(result.modes)
        with tempfile.TemporaryDirectory() as directory:
            radial = Path(directory) / "radial.png"
            transverse = Path(directory) / "transverse.png"
            plot_radial_profile(profile, result.modes[0]).figure.savefig(radial)
            plot_mode(result.modes[0], transverse, grid_points=51)
            self.assertGreater(radial.stat().st_size, 1000)
            self.assertGreater(transverse.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()

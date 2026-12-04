"""Regression tests for the LP mode analyzer; runnable with unittest."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fiber_modes import (
    FiberParameters,
    RadialProfile,
    SolverOptions,
    analyze,
    build_width_sweep,
    graded_profile,
    intensity_rms_radius,
    load_profile,
    measure_lp11,
    normalized_rms_radius,
    percentile_width,
    plot_mode,
    plot_radial_profile,
    solve_lp_modes,
    write_profile,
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

    def test_graded_profile_has_centred_transition_and_fixed_endpoints(self):
        profile = graded_profile(
            0.20,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        self.assertEqual(profile.interpolation, "linear")
        transition = (profile.radius >= 3.69e-6) & (profile.radius <= 4.51e-6)
        self.assertEqual(np.count_nonzero(transition), 4)
        self.assertAlmostEqual(profile.index[transition][0], 1.450)
        self.assertAlmostEqual(profile.index[transition][-1], 1.444)
        self.assertAlmostEqual(profile.index[-1], 1.444)

    def test_zero_width_is_an_explicit_step(self):
        profile = graded_profile(
            0.0,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            profile_end_radius=10e-6,
        )
        self.assertEqual(profile.interpolation, "piecewise_constant")
        self.assertAlmostEqual(profile.index[1], 1.450)
        self.assertAlmostEqual(profile.index[-1], 1.444)

    def test_step_profile_includes_exterior_cladding_sample(self):
        profile = graded_profile(
            0.0,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            profile_end_radius=10e-6,
        )
        self.assertAlmostEqual(profile.radius[-2], 4.1e-6)
        self.assertAlmostEqual(profile.radius[-1], 10e-6)

    def test_width_sweep_rejects_duplicates(self):
        with self.assertRaises(ValueError):
            build_width_sweep(
                [0.05, 0.05],
                core_radius=4.1e-6,
                core_index=1.450,
                cladding_index=1.444,
                profile_end_radius=10e-6,
            )

    def test_width_sweep_keeps_extreme_indices_and_core_radius(self):
        profiles = build_width_sweep(
            [0.0, 0.05, 0.40],
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            profile_end_radius=10e-6,
        )
        self.assertEqual([width for width, _ in profiles], [0.0, 0.05, 0.40])
        for _, profile in profiles:
            self.assertAlmostEqual(profile.index[0], 1.450)
            self.assertAlmostEqual(profile.index[-1], 1.444)


class LP11MetricTests(unittest.TestCase):
    def test_uniform_annulus_has_analytic_rms_radius(self):
        radius = np.linspace(1.0e-6, 3.0e-6, 20001)
        field = np.ones_like(radius)
        rho, peak = normalized_rms_radius(radius, field, core_radius=2.0e-6)
        expected = np.sqrt((3.0e-6**2 + 1.0e-6**2) / 2) / 2.0e-6
        self.assertAlmostEqual(rho, expected, places=5)
        self.assertAlmostEqual(peak, 0.5, places=6)

    def test_metric_rejects_nonfinite_field(self):
        radius = np.array([0.0, 1e-6, 2e-6])
        field = np.array([0.0, np.nan, 0.0])
        with self.assertRaises(ValueError):
            normalized_rms_radius(radius, field, core_radius=1e-6)

    def test_measure_lp11_records_width_and_exact_mode_set(self):
        result = analyze(
            step_profile(2.5),
            FiberParameters((1.55e-6,), 400e-6),
            options=SolverOptions(scan_points=1500, field_points=300),
        )
        metrics = measure_lp11(result, core_radius=4.1e-6)
        self.assertGreater(metrics.rho, 0)
        self.assertGreater(metrics.width_5_95_over_rc, 0)
        self.assertTrue(metrics.exactly_two_mode)
        self.assertEqual(metrics.mode_labels, ("LP01", "LP11"))

    def test_unscaled_rms_matches_normalized_metric(self):
        radius = np.linspace(0.0, 4e-6, 5000)
        field = np.exp(-(radius / 1.4e-6) ** 2)
        rms = intensity_rms_radius(radius, field)
        rho, _ = normalized_rms_radius(radius, field, core_radius=2e-6)
        self.assertAlmostEqual(rho, rms / 2e-6)

    def test_uniform_annulus_5_95_width(self):
        radius = np.linspace(1.0e-6, 3.0e-6, 20001)
        field = np.ones_like(radius)
        width = percentile_width(radius, field)
        inner = math.sqrt(1.0e-12 + 0.05 * (9.0e-12 - 1.0e-12))
        outer = math.sqrt(1.0e-12 + 0.95 * (9.0e-12 - 1.0e-12))
        self.assertAlmostEqual(width, outer - inner, places=10)

    def test_zero_intensity_outside_cladding_is_not_a_second_peak(self):
        radius = np.array([0.0, 1e-6, 2e-6, 3e-6])
        field = np.array([0.0, 1.0, 0.0, 0.0])
        self.assertGreater(normalized_rms_radius(radius, field, 2e-6)[0], 0)

    def test_profile_round_trip(self):
        profile = graded_profile(
            0.10,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            profile_end_radius=10e-6,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.csv"
            write_profile(path, profile, radius_unit="um")
            loaded = load_profile(path, radius_unit="um")
        np.testing.assert_allclose(loaded.radius, profile.radius)
        np.testing.assert_allclose(loaded.index, profile.index)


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

    def test_stored_metadata_marks_two_mode_result(self):
        profile = step_profile(2.5)
        parameters = FiberParameters((1.55e-6,), 400e-6)
        result = analyze(
            profile,
            parameters,
            options=SolverOptions(scan_points=1500, field_points=300),
        )
        self.assertTrue(result.search_complete)
        self.assertEqual(result.results[0].warnings, [])
        self.assertEqual({mode.label for mode in result.modes}, {"LP01", "LP11"})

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

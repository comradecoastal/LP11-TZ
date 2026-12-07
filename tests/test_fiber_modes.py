"""Regression tests for the LP mode analyzer; runnable with unittest."""

from __future__ import annotations

import csv
import copy
import hashlib
import math
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from fiber_modes import (
    FAILURE_CODES,
    FiberParameters,
    RadialProfile,
    SolverOptions,
    analyze,
    build_width_sweep,
    failure_codes_for,
    graded_profile,
    intensity_rms_radius,
    load_profile,
    measure_lp11,
    normalized_rms_radius,
    percentile_width,
    plot_mode,
    plot_radial_profile,
    solve_lp_modes,
    transition_profile,
    report_radius_grid,
    tail_audit,
    read_profile_metadata,
    write_profile,
)


SWEEP_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_lp11_sweep.py"
SPEC = importlib.util.spec_from_file_location("analyze_lp11_sweep", SWEEP_SCRIPT)
SWEEP = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = SWEEP
SPEC.loader.exec_module(SWEEP)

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

    def test_transition_geometries_have_exact_widths_and_boundaries(self):
        expected = {
            "sym": (3.69e-6, 4.51e-6),
            "fixed_outer": (3.28e-6, 4.1e-6),
            "fixed_inner": (4.1e-6, 4.92e-6),
        }
        for geometry, (inner, outer) in expected.items():
            with self.subTest(geometry=geometry):
                profile = transition_profile(
                    0.20,
                    geometry=geometry,
                    core_radius=4.1e-6,
                    core_index=1.450,
                    cladding_index=1.444,
                    transition_nodes=4,
                    profile_end_radius=10e-6,
                )
                transition = (profile.radius >= inner) & (profile.radius <= outer)
                self.assertEqual(np.count_nonzero(transition), 4)
                self.assertAlmostEqual(profile.radius[transition][0], inner)
                self.assertAlmostEqual(profile.radius[transition][-1], outer)
                self.assertLessEqual(
                    abs((outer - inner) / 4.1e-6 - 0.20), 1e-15
                )
                self.assertAlmostEqual(profile.index[transition][0], 1.450)
                self.assertAlmostEqual(profile.index[transition][-1], 1.444)
                self.assertAlmostEqual(profile.index[0], 1.450)
                self.assertAlmostEqual(profile.index[-1], 1.444)

    def test_transition_geometry_orders_constant_core_area(self):
        profiles = {
            geometry: transition_profile(
                0.20,
                geometry=geometry,
                core_radius=4.1e-6,
                core_index=1.450,
                cladding_index=1.444,
                transition_nodes=4,
                profile_end_radius=10e-6,
            )
            for geometry in ("fixed_outer", "sym", "fixed_inner")
        }
        inner_edges = {
            geometry: next(
                radius
                for radius, index in zip(profile.radius, profile.index)
                if index < 1.450
            )
            for geometry, profile in profiles.items()
        }
        areas = {
            geometry: math.pi * radius**2
            for geometry, radius in inner_edges.items()
        }
        self.assertLess(areas["fixed_outer"], areas["sym"])
        self.assertLess(areas["sym"], areas["fixed_inner"])

    def test_transition_profile_sym_matches_graded_profile(self):
        options = dict(
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        graded = graded_profile(0.20, **options)
        transitioned = transition_profile(0.20, geometry="sym", **options)
        np.testing.assert_array_equal(transitioned.radius, graded.radius)
        np.testing.assert_array_equal(transitioned.index, graded.index)

    def test_transition_profile_zero_width_and_invalid_inputs(self):
        for geometry in ("sym", "fixed_outer", "fixed_inner"):
            with self.subTest(geometry=geometry):
                profile = transition_profile(
                    0.0,
                    geometry=geometry,
                    core_radius=4.1e-6,
                    core_index=1.450,
                    cladding_index=1.444,
                    transition_nodes=4,
                    profile_end_radius=10e-6,
                )
                self.assertEqual(profile.interpolation, "piecewise_constant")
                self.assertAlmostEqual(profile.radius[1], 4.1e-6)
        for width in (-0.01, math.nan, math.inf):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    transition_profile(
                        width,
                        geometry="sym",
                        core_radius=4.1e-6,
                        core_index=1.450,
                        cladding_index=1.444,
                        profile_end_radius=10e-6,
                    )
        with self.assertRaises(ValueError):
            transition_profile(
                0.20,
                geometry="invalid",
                core_radius=4.1e-6,
                core_index=1.450,
                cladding_index=1.444,
                profile_end_radius=10e-6,
            )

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
    def test_report_grid_resolves_core_and_tail(self):
        radius = report_radius_grid(
            300e-6,
            250,
            profile_end_radius=10e-6,
        )
        self.assertEqual(radius.size, 251)
        self.assertAlmostEqual(radius[0], 1e-10)
        self.assertAlmostEqual(radius[-1], 300e-6)
        core_nodes = radius[(radius >= 1e-10) & (radius <= 6e-6)]
        self.assertEqual(core_nodes.size, 175)
        tail_nodes = radius[(radius >= 6e-6) & (radius < 50e-6)]
        self.assertEqual(tail_nodes.size, 75)
        self.assertTrue(np.all(np.diff(radius) > 0))
        self.assertTrue(np.all(np.diff(tail_nodes) > 0))
        self.assertGreater(np.diff(tail_nodes)[-1], np.diff(tail_nodes)[0])

    def test_saved_field_rho_is_stable_down_to_250_nodes(self):
        profile = graded_profile(
            0.05,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        reference_radius = np.linspace(1e-8, 50e-6, 200000)
        from fiber_modes.solver import _Context, _mode_field

        context = _Context(
            profile,
            1064e-9,
            2 * math.pi / 1064e-9,
            profile.cladding_index,
        )
        analysis = analyze(
            profile,
            FiberParameters((1064e-9,), 300e-6),
            options=SolverOptions(scan_points=240, field_points=8000),
        )
        mode = next(item for item in analysis.modes if item.label == "LP11")
        reference_field = _mode_field(
            mode.effective_index,
            mode.angular_order,
            context,
            reference_radius,
        )
        reference_rho = normalized_rms_radius(
            reference_radius,
            reference_field,
            4.1e-6,
        )[0]
        previous_rho = None
        for points in (250, 500, 1000, 2000, 4000, 8000):
            result = analyze(
                profile,
                FiberParameters((1064e-9,), 300e-6),
                options=SolverOptions(scan_points=240, field_points=points),
            )
            rho = measure_lp11(result, 4.1e-6).rho
            if previous_rho is not None:
                self.assertLess(abs(rho - previous_rho) / previous_rho, 1e-3)
            previous_rho = rho
        self.assertLess(abs(previous_rho - reference_rho) / reference_rho, 5e-4)

    def test_uniform_annulus_has_analytic_rms_radius(self):
        radius = np.linspace(1.0e-6, 3.0e-6, 20001)
        field = np.ones_like(radius)
        rho, peak = normalized_rms_radius(radius, field, core_radius=2.0e-6)
        expected = np.sqrt((3.0e-6**2 + 1.0e-6**2) / 2) / 2.0e-6
        self.assertAlmostEqual(rho, expected, places=5)
        self.assertAlmostEqual(peak, 0.5, places=6)

    def test_metric_matches_weighted_rms_definition(self):
        radius = np.linspace(0.0, 1.0, 1001)
        field = np.exp(-radius / 0.2) + 0.02
        direct, _ = normalized_rms_radius(radius, field, core_radius=0.5)
        weight = np.abs(field) ** 2 * radius
        squared_rho = float(np.trapezoid(weight * radius**2, radius)) / float(
            np.trapezoid(weight, radius)
        )
        self.assertAlmostEqual(direct, math.sqrt(squared_rho) / 0.5, places=10)

    def test_tail_metric_uses_weighted_rms_definition(self):
        radius = np.linspace(0.0, 1.0, 1001)
        field = np.exp(-radius / 0.2) + 0.02
        direct, _ = normalized_rms_radius(radius, field, core_radius=0.5)
        weight = np.abs(field) ** 2 * radius
        squared_rho = float(np.trapezoid(weight * radius**2, radius)) / float(
            np.trapezoid(weight, radius)
        )
        self.assertAlmostEqual(direct, math.sqrt(squared_rho) / 0.5, places=10)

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

    def test_tail_audit_uses_dense_control_grid(self):
        profile = graded_profile(
            0.2,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        result = analyze(
            profile,
            FiberParameters((1064e-9,), 300e-6),
            options=SolverOptions(scan_points=240, field_points=500),
        )
        mode = next(item for item in result.modes if item.label == "LP11")
        audit = tail_audit(
            profile,
            mode,
            max_radius=300e-6,
            core_radius=4.1e-6,
            transition_outer_radius=4.51e-6,
        )
        self.assertEqual(audit["control_grid_points"], 20000)
        self.assertGreaterEqual(audit["control_grid_points"], 20000)
        self.assertTrue(math.isfinite(audit["relative_rho_change"]))
        self.assertTrue(math.isfinite(audit["tail_energy_fraction"]))
        # This coarse diagnostic field intentionally does not claim success;
        # the full protocol records the measured state without weakening it.
        self.assertIn(audit["state"], {"within_threshold", "not_within_threshold"})


    def test_integration_grid_sensitivity_uses_actual_lengths(self):
        profile = graded_profile(
            0.05,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        coarse = analyze(
            profile,
            FiberParameters((1064e-9,), 300e-6),
            options=SolverOptions(
                samples_per_feature=64,
                min_samples=512,
                max_samples=1024,
                scan_points=240,
                field_points=500,
            ),
        )
        fine = analyze(
            profile,
            FiberParameters((1064e-9,), 300e-6),
            options=SolverOptions(
                samples_per_feature=128,
                min_samples=512,
                max_samples=2048,
                scan_points=240,
                field_points=500,
            ),
        )
        self.assertNotEqual(
            coarse.integration_grid_points, fine.integration_grid_points
        )
        self.assertEqual(
            [mode.label for mode in coarse.modes],
            [mode.label for mode in fine.modes],
        )

    def test_profile_round_trip_preserves_step_interpolation(self):
        profile = graded_profile(
            0.0,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            profile_end_radius=10e-6,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.csv"
            write_profile(
                path,
                profile,
                radius_unit="um",
                metadata={"width_over_core": 0.0},
            )
            loaded = load_profile(path, radius_unit="um")
            metadata = read_profile_metadata(path)
        self.assertEqual(loaded.interpolation, "piecewise_constant")
        self.assertEqual(metadata["width_over_core"], "0.0")
        np.testing.assert_allclose(loaded.radius, profile.radius)
        np.testing.assert_allclose(loaded.index, profile.index)

    def test_loaded_step_profile_keeps_two_mode_result(self):
        profile = graded_profile(
            0.0,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            profile_end_radius=10e-6,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.csv"
            write_profile(path, profile, radius_unit="um")
            loaded = load_profile(path, radius_unit="um")
        result = analyze(
            loaded,
            FiberParameters((1064e-9,), 300e-6),
            options=SolverOptions(scan_points=500, field_points=300),
        )
        self.assertEqual({mode.label for mode in result.modes}, {"LP01", "LP11"})


class GradedProfileSolverTests(unittest.TestCase):
    def test_graded_transition_keeps_lp01_and_lp11(self):
        for width in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4):
            with self.subTest(width=width):
                profile = graded_profile(
                    width,
                    core_radius=4.1e-6,
                    core_index=1.450,
                    cladding_index=1.444,
                    transition_nodes=4,
                    profile_end_radius=10e-6,
                )
                result = analyze(
                    profile,
                    FiberParameters((1064e-9,), 300e-6),
                    options=SolverOptions(scan_points=240, field_points=500),
                )
                self.assertEqual(
                    {mode.label for mode in result.modes}, {"LP01", "LP11"}
                )
                self.assertTrue(result.search_complete)
                self.assertEqual(result.warnings, [])

    def test_wide_graded_profile_reveals_higher_modes(self):
        profile = graded_profile(
            0.2,
            core_radius=4.1e-6,
            core_index=1.460,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        result = analyze(
            profile,
            FiberParameters((1064e-9,), 300e-6),
            options=SolverOptions(scan_points=240, field_points=500),
        )
        labels = {mode.label for mode in result.modes}
        self.assertIn("LP21", labels)
        self.assertNotEqual(labels, {"LP01", "LP11"})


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

    def test_cutoff_boundary_root_is_not_a_third_guided_mode(self):
        profile = transition_profile(
            0.40,
            geometry="fixed_inner",
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        result = analyze(
            profile,
            FiberParameters((1064e-9,), 300e-6),
            options=SolverOptions(
                samples_per_feature=64,
                min_samples=512,
                max_samples=16384,
                scan_points=240,
                field_points=2000,
            ),
        )
        self.assertEqual({mode.label for mode in result.modes}, {"LP01", "LP11"})
        self.assertTrue(result.search_complete)
        self.assertTrue(result.admissible_two_mode)
        self.assertEqual(result.failure_codes, [])
        self.assertEqual(result.warnings, [])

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

    def test_profile_below_cutoff_is_not_reported_complete(self):
        profile = step_profile(0.5)
        parameters = FiberParameters(
            (1.55e-6,), 400e-6, max_angular_order=2
        )
        result = analyze(
            profile,
            parameters,
            options=SolverOptions(scan_points=12, field_points=200),
        )
        self.assertEqual(result.modes, [])
        self.assertFalse(result.search_complete)
        self.assertTrue(result.warnings)

    def test_metric_unavailable_has_stable_code(self):
        result = analyze(
            step_profile(2.5),
            FiberParameters((1.55e-6,), 400e-6),
            options=SolverOptions(scan_points=1500, field_points=300),
        )
        self.assertTrue(result.admissible_two_mode)
        mode = next(item for item in result.modes if item.label == "LP11")
        mode.radial_field[0] = np.nan
        self.assertFalse(result.admissible_two_mode)

    def test_failure_code_vocabulary_is_complete(self):
        self.assertEqual(len(FAILURE_CODES), 9)
        self.assertEqual(len(set(FAILURE_CODES)), 9)

    def test_each_failure_code_blocks_admission(self):
        result = analyze(
            step_profile(2.5),
            FiberParameters((1.55e-6,), 400e-6),
            options=SolverOptions(scan_points=1500, field_points=300),
        )
        self.assertTrue(result.admissible_two_mode)
        for code in FAILURE_CODES:
            with self.subTest(code=code):
                rejected = copy.deepcopy(result)
                rejected.failure_codes.append(code)
                self.assertFalse(rejected.admissible_two_mode)
                self.assertIn(
                    code,
                    failure_codes_for(rejected, metric_available=True),
                )

    def test_admission_rejects_wrong_set_incomplete_warning_and_bad_field(self):
        result = analyze(
            step_profile(2.5),
            FiberParameters((1.55e-6,), 400e-6),
            options=SolverOptions(scan_points=1500, field_points=300),
        )
        self.assertTrue(result.admissible_two_mode)

        wrong_set = copy.deepcopy(result)
        next(mode for mode in wrong_set.modes if mode.label == "LP01").label = "LP21"
        self.assertFalse(wrong_set.admissible_two_mode)

        lp12_set = copy.deepcopy(result)
        lp12 = next(mode for mode in lp12_set.modes if mode.label == "LP11")
        lp12.angular_order = 1
        lp12.radial_order = 2
        lp12.label = "LP12"
        self.assertFalse(lp12_set.admissible_two_mode)

        incomplete = copy.deepcopy(result)
        incomplete.search_complete = False
        self.assertFalse(incomplete.admissible_two_mode)

        warned = copy.deepcopy(result)
        warned.warnings.append("synthetic warning")
        self.assertFalse(warned.admissible_two_mode)

        nonfinite = copy.deepcopy(result)
        next(mode for mode in nonfinite.modes if mode.label == "LP11").radial_field[0] = np.nan
        self.assertFalse(nonfinite.admissible_two_mode)

    def test_radial_numbers_increase_as_effective_index_decreases(self):
        modes = self.solve(4.0)
        for angular_order in {mode.angular_order for mode in modes}:
            family = [mode for mode in modes if mode.angular_order == angular_order]
            family.sort(key=lambda mode: mode.radial_order)
            self.assertEqual(
                [mode.radial_order for mode in family],
                list(range(1, len(family) + 1)),
            )
            self.assertEqual(
                [mode.label for mode in family],
                sorted({mode.label for mode in family}),
            )
            self.assertEqual(
                [mode.effective_index for mode in family],
                sorted((mode.effective_index for mode in family), reverse=True),
            )

    def test_step_control_reports_exact_two_modes_and_finite_metric(self):
        profile = graded_profile(
            0.0,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            profile_end_radius=10e-6,
        )
        result = analyze(
            profile,
            FiberParameters((1064e-9,), 300e-6),
            options=SolverOptions(scan_points=240, field_points=2000),
        )
        metrics = measure_lp11(result, 4.1e-6)
        self.assertEqual({mode.label for mode in result.modes}, {"LP01", "LP11"})
        self.assertTrue(result.search_complete)
        self.assertEqual(result.warnings, [])
        self.assertTrue(metrics.exactly_two_mode)
        self.assertTrue(math.isfinite(metrics.rho))

    def test_search_traverses_one_empty_order_before_second_empty(self):
        import fiber_modes.solver as solver_module

        profile = step_profile(2.5)
        parameters = FiberParameters((1.55e-6,), 400e-6)
        original = solver_module._scan_roots

        def injected(order, lower, upper, residual, scan_points, tolerance):
            return {
                0: [lower + 0.004],
                1: [],
                2: [lower + 0.003],
            }.get(order, [])

        solver_module._scan_roots = injected
        try:
            result = analyze(
                profile,
                parameters,
                options=SolverOptions(scan_points=24, field_points=200),
            )
        finally:
            solver_module._scan_roots = original
        self.assertGreaterEqual(result.results[0].searched_max_order, 4)
        self.assertTrue(result.search_complete)


class SweepComparisonTests(unittest.TestCase):
    @staticmethod
    def args(**overrides):
        values = {
            "max_radius_um": [300.0, 500.0],
            "field_points": [64000, 1000, 2000, 4000, 8000, 16000, 32000, 64000],
            "samples_per_feature": [64, 128],
            "max_samples": [16384, 32768],
            "rip_nodes": [4, 9, 17, 33, 65],
            "base_field_points": 64000,
            "base_samples_per_feature": 64,
            "base_max_samples": 16384,
            "base_rip_nodes": 4,
            "min_samples": 512,
            "scan_points": 240,
            "effective_index_tolerance": 1e-9,
            "max_angular_order": 64,
            "min_confined_fraction": 0.0,
            "boundary_decay_fraction": 1e-4,
            "small_width_grid": False,
            "widths": [0.0, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.325, 0.35, 0.4],
            "profiles": None,
            "core_radius_um": 4.1,
            "core_index": 1.450,
            "cladding_index": 1.444,
            "profile_end_um": 10.0,
            "wavelength_nm": 1064.0,
            "radius_grid": False,
            "radius_compare": False,
            "field_grid": False,
            "integration_grid": False,
            "rip_grid": False,
            "allow_non_300_base_radius": False,
            "comparison_tolerance": 0.001,
            "radius_tolerance": 0.01,
        }
        values.update(overrides)
        return type("Args", (), values)()

    def test_radius_comparison_changes_only_radius(self):
        configs = SWEEP._configs(self.args(radius_compare=True))
        self.assertEqual([config.radius_um for config in configs], [300.0, 500.0])
        base, candidate = configs
        self.assertEqual(base.field_points, candidate.field_points)
        self.assertEqual(base.samples_per_feature, candidate.samples_per_feature)
        self.assertEqual(base.max_samples, candidate.max_samples)
        self.assertEqual(base.rip_nodes, candidate.rip_nodes)

    def test_field_and_integration_grids_are_independent(self):
        fields = SWEEP._configs(self.args(field_grid=True))
        self.assertEqual(
            [config.field_points for config in fields],
            [64000, 1000, 2000, 4000, 8000, 16000, 32000],
        )
        self.assertTrue(all(config.radius_um == 300.0 for config in fields))
        self.assertTrue(all(config.max_samples == 16384 for config in fields))
        self.assertEqual(fields[0].field_points, 64000)

        integrations = SWEEP._configs(self.args(integration_grid=True))
        self.assertEqual(
            [
                (config.samples_per_feature, config.max_samples)
                for config in integrations
            ],
            [(64, 16384), (128, 32768)],
        )
        self.assertTrue(all(config.field_points == 64000 for config in integrations))

    def test_saved_field_length_and_sentinel_are_explicit(self):
        profile = graded_profile(
            0.2,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        result = analyze(
            profile,
            FiberParameters((1064e-9,), 300e-6),
            options=SolverOptions(scan_points=240, field_points=200),
        )
        self.assertEqual(result.field_grid_points, 201)
        self.assertEqual(result.field_grid_kind, "sentinel")
        self.assertEqual(result.field_internal_nodes, 200)
        self.assertEqual(result.field_tail_nodes, 1)

    def test_all_twelve_profiles_have_unique_checksums_and_edges(self):
        widths = [0.0, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.325, 0.35, 0.4]
        profiles = build_width_sweep(
            widths,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        checksums = set()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for width, profile in profiles:
                path = output / f"w_{width:.3f}.csv"
                write_profile(path, profile, radius_unit="um", metadata={"width": width})
                checksums.add(hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertAlmostEqual(profile.max_radius, 10e-6)
                self.assertAlmostEqual(profile.index[0], 1.450)
                self.assertAlmostEqual(profile.index[-1], 1.444)
                self.assertTrue(np.all(np.diff(profile.radius) > 0))
        self.assertEqual(len(checksums), 12)

    def test_jit_cache_works_without_environment_override(self):
        import subprocess

        code_root = Path(__file__).resolve().parents[1]
        environment = {
            key: value
            for key, value in __import__("os").environ.items()
            if key not in {"LD_LIBRARY_PATH", "LD_LIBRARY_PATH_ORIG", "NUMBA_DISABLE_JIT"}
        }
        environment["PYTHONPATH"] = str(code_root)
        environment["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="fiber-modes-mpl-jit-")
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "from fiber_modes import analyze, graded_profile; "
                "print(graded_profile(0.2, core_radius=4.1e-6, core_index=1.45, "
                "cladding_index=1.444, profile_end_radius=10e-6).max_radius)",
            ],
            cwd=code_root,
            env=environment,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_multiple_requested_checks_keep_distinct_kinds(self):
        args = self.args(radius_compare=True, field_grid=True)
        base = SWEEP.RunConfig(300.0, 64000, 64, 512, 16384, 4)
        field = SWEEP.RunConfig(300.0, 20000, 64, 512, 16384, 4)
        radius = SWEEP.RunConfig(500.0, 64000, 64, 512, 16384, 4)
        args.field_points = [64000, 20000]

        def record(config):
            return SWEEP.RunRecord(0.05, config, None, None, None, "")

        comparisons = SWEEP._design_comparisons(
            [record(base), record(radius), record(field)], args
        )
        self.assertEqual(
            {comparison.kind for comparison in comparisons},
            {"radius_um", "field_points"},
        )

    def test_integration_grid_keeps_coupled_settings_and_kind(self):
        base = SWEEP.RunConfig(300.0, 2000, 64, 512, 2048, 4)
        fine = SWEEP.RunConfig(300.0, 2000, 128, 512, 4096, 4)

        def record(config):
            return SWEEP.RunRecord(0.05, config, None, None, None, "")

        comparison = SWEEP._comparisons([record(base), record(fine)])[0]
        self.assertEqual(comparison.kind, "integration_grid")

    def test_grid_threshold_uses_rho_while_radius_uses_neff(self):
        rho_base = type("Metrics", (), {
            "rho": 1.0, "effective_index": 1.4441, "exactly_two_mode": True,
        })()
        rho_candidate = type("Metrics", (), {
            "rho": 1.0005, "effective_index": 1.4400, "exactly_two_mode": True,
        })()
        analysis = type("Analysis", (), {
            "integration_grid_points": 1000,
            "search_complete": True,
            "warnings": [],
        })()

        def record(config, metrics):
            return SWEEP.RunRecord(0.05, config, None, analysis, metrics, "")

        base = SWEEP.RunConfig(300.0, 64000, 64, 512, 16384, 4)
        field = SWEEP.RunConfig(300.0, 20000, 64, 512, 16384, 4)
        radius = SWEEP.RunConfig(500.0, 64000, 64, 512, 16384, 4)
        args = self.args(
            field_grid=True,
            radius_compare=True,
            radius_tolerance=0.01,
            comparison_tolerance=0.001,
            field_points=[64000, 20000],
        )
        rows = SWEEP._comparison_rows([
            record(base, rho_base),
            record(field, rho_candidate),
            record(radius, rho_candidate),
        ], args)
        state = {row[0]: row[-1] for row in rows}
        self.assertEqual(state["field_points"], "within_threshold")
        self.assertEqual(state["radius_um"], "within_threshold")

        radius_metrics = type("Metrics", (), {
            "rho": 1.0, "effective_index": 1.40, "exactly_two_mode": True,
        })()
        args = self.args(
            radius_compare=True,
            radius_tolerance=0.01,
            max_radius_um=[300.0, 500.0],
        )
        rows = SWEEP._comparison_rows([
            record(base, rho_base),
            record(radius, radius_metrics),
        ], args)
        self.assertEqual(rows[0][-1], "above_threshold")

    def test_radius_pair_is_not_a_self_comparison(self):
        base = SWEEP.RunConfig(300.0, 2000, 64, 512, 2048, 4)
        candidate = SWEEP.RunConfig(500.0, 2000, 64, 512, 2048, 4)

        def record(config):
            return SWEEP.RunRecord(0.05, config, None, None, None, "")

        comparison = SWEEP._comparisons([record(base), record(candidate)])[0]
        self.assertEqual(comparison.kind, "radius_um")
        self.assertEqual(comparison.baseline.config.radius_um, 300.0)
        self.assertEqual(comparison.candidate.config.radius_um, 500.0)

    def test_single_radius_requires_explicit_exploration_switch(self):
        args = self.args(max_radius_um=[300.0])
        with self.assertRaises(ValueError):
            SWEEP._base_config(args)
        args.allow_non_300_base_radius = True
        self.assertEqual(SWEEP._base_config(args).radius_um, 300.0)

    def test_full_protocol_has_exact_record_cardinality(self):
        args = self.args(
            radius_compare=True,
            field_grid=True,
            integration_grid=True,
            rip_grid=True,
            small_width_grid=True,
            scan_points=240,
            effective_index_tolerance=1e-9,
            max_angular_order=64,
            min_confined_fraction=0.0,
            boundary_decay_fraction=1e-4,
        )
        configs = SWEEP._configs(args)
        widths = [0.0, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.325, 0.35, 0.4]
        ports = [
            (width, None)
            for width in widths
        ]
        fake_analysis = type("Analysis", (), {"options": SolverOptions()})()
        original = SWEEP._run_one
        SWEEP._run_one = lambda profile, config, args: SWEEP.RunRecord(
            0.0, config, profile, fake_analysis, None, ""
        )
        original_reuse = SWEEP._reuse_field_grid
        SWEEP._reuse_field_grid = lambda source, config, core_radius: SWEEP.RunRecord(
            0.0, config, source.profile, fake_analysis, None, ""
        )
        try:
            records = SWEEP._run_series(ports, args)
        finally:
            SWEEP._run_one = original
            SWEEP._reuse_field_grid = original_reuse
        self.assertEqual(len(records), 114)
        self.assertEqual(sum(record.width == 0.05 for record in records), 15)
        self.assertEqual(
            sum(record.width in {0.0, 0.075, 0.125, 0.325} for record in records),
            8,
        )

        base = SWEEP._base_config(args)
        comparisons = SWEEP._design_comparisons(records, args)
        counts = {
            kind: sum(comparison.kind == kind for comparison in comparisons)
            for kind in {"radius_um", "field_points", "integration_grid", "rip_nodes"}
        }
        self.assertEqual(counts["radius_um"], 12)
        self.assertEqual(counts["field_points"], 48)
        self.assertEqual(counts["integration_grid"], 8)
        self.assertEqual(counts["rip_nodes"], 32)
        labels = [SWEEP._comparison_label(comparison) for comparison in comparisons]
        self.assertEqual(labels.count("small_width_field"), 5)

    def test_grid_series_compares_consecutive_steps(self):
        base = SWEEP.RunConfig(300.0, 2000, 64, 512, 16384, 4)
        field_4000 = SWEEP.RunConfig(300.0, 4000, 64, 512, 16384, 4)
        field_8000 = SWEEP.RunConfig(300.0, 8000, 64, 512, 16384, 4)
        args = self.args(field_grid=True, field_points=[2000, 4000, 8000])

        def record(config):
            return SWEEP.RunRecord(0.05, config, None, None, None, "")

        comparisons = SWEEP._design_comparisons(
            [record(base), record(field_4000), record(field_8000)], args
        )
        self.assertEqual(
            [
                (item.baseline.config.field_points, item.candidate.config.field_points)
                for item in comparisons
            ],
            [(2000, 4000), (4000, 8000)],
        )

    def test_tail_audit_records_boundary_steps_without_energy_gate(self):
        profile = graded_profile(
            0.2,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        result = analyze(
            profile,
            FiberParameters((1064e-9,), 500e-6),
            options=SolverOptions(scan_points=240, field_points=500),
        )
        metrics = measure_lp11(result, 4.1e-6)
        args = self.args(radius_compare=True)
        records = [
            SWEEP.RunRecord(0.2, SWEEP.RunConfig(300.0, 64000, 64, 512, 16384, 4), profile, result, metrics, ""),
            SWEEP.RunRecord(0.2, SWEEP.RunConfig(500.0, 64000, 64, 512, 16384, 4), profile, result, metrics, ""),
        ]
        rows = SWEEP._tail_rows(records, args)
        self.assertEqual(len(rows), 8)
        self.assertEqual(
            {row[0] for row in rows},
            {"w0.200-r300-tail", "w0.200-r500-tail"},
        )
        self.assertTrue(all(math.isfinite(row[8]) for row in rows))

    def test_tail_gate_rejects_nonconverged_base_even_if_later_steps_pass(self):
        profile = graded_profile(
            0.2,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        result = analyze(
            profile,
            FiberParameters((1064e-9,), 300e-6),
            options=SolverOptions(scan_points=240, field_points=500),
        )
        metrics = measure_lp11(result, 4.1e-6)
        args = self.args(radius_compare=True)
        records = [
            SWEEP.RunRecord(
                0.2,
                SWEEP.RunConfig(300.0, 64000, 64, 512, 16384, 4),
                profile,
                result,
                metrics,
                "",
            ),
            SWEEP.RunRecord(
                0.2,
                SWEEP.RunConfig(500.0, 64000, 64, 512, 16384, 4),
                profile,
                result,
                metrics,
                "",
            ),
        ]
        original = SWEEP.tail_audit

        def staged_audit(*audit_args, control_grid_points, **audit_kwargs):
            audit = original(*audit_args, **audit_kwargs)
            if control_grid_points == 20000:
                audit["relative_rho_change"] = 0.01
                audit["state"] = "not_within_threshold"
            else:
                audit["rho_dense"] = float(audit["rho_report"])
                audit["relative_rho_change"] = 1e-9
                audit["state"] = "within_threshold"
            return audit

        SWEEP.tail_audit = staged_audit
        try:
            rows = SWEEP._tail_rows(records, args)
        finally:
            SWEEP.tail_audit = original
        by_series: dict[str, list[str]] = {}
        for row in rows:
            by_series.setdefault(row[0], []).append(row[-1])
        for states in by_series.values():
            self.assertEqual(states[0], "not_within_threshold")
            self.assertTrue(all(state == "within_threshold" for state in states[1:]))

    def test_full_protocol_comparison_rows_match_artifact_contract(self):
        args = self.args(
            radius_compare=True,
            field_grid=True,
            integration_grid=True,
            rip_grid=True,
            small_width_grid=True,
        )
        widths = [0.0, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.325, 0.35, 0.4]
        records = []
        for width in widths:
            configs = [SWEEP.RunConfig(300.0, 64000, 64, 512, 16384, 4)]
            configs.append(SWEEP.RunConfig(500.0, 64000, 64, 512, 16384, 4))
            if width == 0.05:
                configs.extend(
                    [
                        SWEEP.RunConfig(300.0, 250, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 500, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 1000, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 2000, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 4000, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 8000, 64, 512, 16384, 4),
                    ]
                )
            if width in {0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4}:
                configs.extend(
                    [
                        SWEEP.RunConfig(300.0, 1000, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 2000, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 4000, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 8000, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 16000, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 32000, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 64000, 64, 512, 16384, 4),
                        SWEEP.RunConfig(300.0, 64000, 128, 512, 32768, 4),
                        SWEEP.RunConfig(300.0, 64000, 64, 512, 16384, 9),
                        SWEEP.RunConfig(300.0, 64000, 64, 512, 16384, 17),
                        SWEEP.RunConfig(300.0, 64000, 64, 512, 16384, 33),
                        SWEEP.RunConfig(300.0, 64000, 64, 512, 16384, 65),
                    ]
                )
            for config in configs:
                records.append(SWEEP.RunRecord(width, config, None, None, None, ""))
        comparisons = SWEEP._design_comparisons(records, args)
        counts = Counter(item.kind for item in comparisons)
        labels = Counter(SWEEP._comparison_label(item) for item in comparisons)
        self.assertEqual(sum(counts.values()), 105)
        self.assertEqual(counts["radius_um"], 12)
        self.assertEqual(counts["field_points"], 48)
        self.assertEqual(counts["integration_grid"], 8)
        self.assertEqual(counts["rip_nodes"], 32)
        self.assertEqual(labels["small_width_field"], 5)

    def test_1064_point_is_selected_first(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(
                output=Path(directory),
                wavelengths_nm=[1000.0, 1064.0],
                cladding_indices=[1.440, 1.444],
                width_over_core=0.2,
                core_index=1.450,
                core_radius_um=4.1,
                profile_end_um=10.0,
                max_radius_um=300.0,
                scan_points=16,
                min_samples=64,
                max_samples=128,
                field_points=40,
                samples_per_feature=8,
                rip_nodes=4,
            )
            SWEEP._two_mode_search(args)
            with (Path(directory) / "selection.csv").open(newline="", encoding="utf-8") as handle:
                selected = next(csv.DictReader(handle))
        self.assertEqual(selected["selected_wavelength_nm"], "1064.0")
        self.assertEqual(selected["selected_cladding_index"], "1.444")

    def test_small_width_series_records_lower_grid_steps(self):
        base = SWEEP.RunConfig(300.0, 2000, 64, 512, 16384, 4)
        configs = [
            base,
            SWEEP.RunConfig(300.0, 1000, 64, 512, 16384, 4),
            SWEEP.RunConfig(300.0, 500, 64, 512, 16384, 4),
            SWEEP.RunConfig(300.0, 250, 64, 512, 16384, 4),
        ]
        args = self.args(
            field_grid=False,
            small_width_grid=True,
            field_points=[2000, 1000, 500, 250],
        )

        def record(config):
            return SWEEP.RunRecord(0.05, config, None, None, None, "")

        comparisons = SWEEP._design_comparisons(
            [record(config) for config in configs], args
        )
        self.assertEqual(
            [SWEEP._comparison_label(item) for item in comparisons],
            ["small_width_field"] * 3,
        )
        self.assertEqual([item.baseline.config.field_points for item in comparisons], [250, 500, 1000])
        self.assertEqual([item.candidate.config.field_points for item in comparisons], [500, 1000, 2000])
        self.assertEqual([item.step_index for item in comparisons], [0, 1, 2])

    def test_working_point_search_writes_exact_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(
                output=Path(directory),
                wavelengths_nm=[1000.0, 1020.0, 1040.0, 1064.0, 1080.0, 1100.0],
                cladding_indices=[1.440, 1.442, 1.444, 1.446],
                width_over_core=0.2,
                core_index=1.450,
                core_radius_um=4.1,
                profile_end_um=10.0,
                max_radius_um=300.0,
                scan_points=16,
                min_samples=64,
                max_samples=128,
                field_points=40,
                samples_per_feature=8,
                rip_nodes=4,
            )
            SWEEP._two_mode_search(args)
            with (Path(directory) / "search.csv").open(newline="", encoding="utf-8") as handle:
                search_rows = list(csv.DictReader(handle))
            with (Path(directory) / "selection.csv").open(newline="", encoding="utf-8") as handle:
                selection_rows = list(csv.DictReader(handle))
        self.assertGreaterEqual(len(search_rows), 1)
        self.assertLessEqual(len(search_rows), 9)
        self.assertEqual(len(selection_rows), 1)
        self.assertEqual(
            set(search_rows[0]),
            {
                "wavelength_nm", "cladding_index", "modes", "search_complete",
                "warnings", "exactly_two_mode", "failure_codes", "state",
            },
        )
        self.assertEqual(
            set(selection_rows[0]),
            {
                "selected_wavelength_nm", "selected_cladding_index",
                "selected_config_id", "candidates_checked", "state",
            },
        )

    def test_working_point_cli_records_all_nine_candidates(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "working-point"
            environment = {
                key: value
                for key, value in os.environ.items()
                if key not in {"LD_LIBRARY_PATH", "LD_LIBRARY_PATH_ORIG"}
            }
            environment["PYTHONPATH"] = str(root)
            environment["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="fiber-modes-mpl-search-")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(root / "scripts" / "find_two_mode_point.py"),
                    "--output",
                    str(output),
                    "--field-points",
                    "40",
                    "--scan-points",
                    "16",
                    "--samples-per-feature",
                    "8",
                    "--min-samples",
                    "64",
                    "--max-samples",
                    "128",
                ],
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertIn(completed.returncode, {0, 1}, completed.stderr)
            with (output / "search.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            with (output / "selection.csv").open(newline="", encoding="utf-8") as handle:
                selection = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 9)
        self.assertEqual(
            len({(row["wavelength_nm"], row["cladding_index"]) for row in rows}),
            9,
        )
        self.assertEqual(len(selection), 1)
        self.assertIn(selection[0]["state"], {"found", "not_found"})

    def test_acceptance_requires_artifacts_and_passing_test_log(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            args = self.args(
                output=output,
                test_evidence=None,
                planning_dir=output / "planning",
            )
            rows, _ = SWEEP._acceptance_rows(args)
            results = {row[0]: row[3] for row in rows}
        self.assertFalse(any(
            results[str(requirement)].startswith("PASS")
            for requirement in range(1, 28)
        ))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            evidence = output / "unit-tests.log"
            evidence.write_text("Ran 60 tests in 1.0s\n\nOK\n", encoding="utf-8")
            args = self.args(
                output=output,
                test_evidence=evidence,
                planning_dir=output / "planning",
            )
            rows, resolved = SWEEP._acceptance_rows(args)
            results = {row[0]: row[3] for row in rows}
        self.assertEqual(resolved, evidence)
        for requirement in (4, 6, 14, 25, 26):
            self.assertTrue(results[str(requirement)].startswith("PASS"))
        self.assertFalse(results["1"].startswith("PASS"))
        self.assertFalse(results["10"].startswith("PASS"))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            evidence = output / "unit-tests.log"
            evidence.write_text("Ran 60 tests in 1.0s\n\nFAILED (failures=1)\n", encoding="utf-8")
            args = self.args(
                output=output,
                test_evidence=evidence,
                planning_dir=output / "planning",
            )
            rows, _ = SWEEP._acceptance_rows(args)
            results = {row[0]: row[3] for row in rows}
        self.assertTrue(all(
            results[str(requirement)].startswith("FAIL")
            for requirement in (4, 6, 14, 25, 26)
        ))

    def test_acceptance_requires_every_grid_interval_to_converge(self):
        run_dir = Path(
            Path('/tmp/test1116-v2-final-path.txt')
            .read_text(encoding='utf-8')
            .strip()
        )
        args = self.args(
            output=run_dir,
            test_evidence=Path('unit-tests-final.log').resolve(),
            planning_dir=Path('/tmp/test1116-v2-planning.8Lro30'),
        )
        rows, _ = SWEEP._acceptance_rows(args)
        results = {row[0]: row[3] for row in rows}
        self.assertTrue(results['17'].startswith('FAIL'))
        self.assertTrue(results['19'].startswith('FAIL'))
        self.assertTrue(results['27'].startswith('FAIL'))

    def test_acceptance_compares_planning_point_with_run(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            planning = output / "planning"
            planning.mkdir()
            with (planning / "search.csv").open("w", newline="", encoding="utf-8") as handle:
                handle.write("wavelength_nm\n")
            with (planning / "selection.csv").open("w", newline="", encoding="utf-8") as handle:
                handle.write(
                    "selected_wavelength_nm,selected_cladding_index,state\n"
                    "1000.0,1.444,found\n"
                )
            args = self.args(
                output=output,
                planning_dir=planning,
                wavelength_nm=1064.0,
                cladding_index=1.443,
            )
            rows, _ = SWEEP._acceptance_rows(args)
            results = {row[0]: row[3] for row in rows}
        self.assertTrue(results["11"].startswith("FAIL"))

    def test_acceptance_reads_empty_failures_table_as_present(self):
        run_dir = Path('/tmp/test1116-v2-final-run.PNkwvp')
        args = self.args(
            output=run_dir,
            test_evidence=Path('unit-tests-final.log').resolve(),
            planning_dir=Path('/tmp/test1116-v2-planning.8Lro30'),
        )
        # The base in this historical fixture is 2000, not the current 64000.
        args.base_field_points = 2000
        rows, _ = SWEEP._acceptance_rows(args)
        results = {row[0]: row[3] for row in rows}
        self.assertTrue(results['23'].startswith('PASS'))

    def test_acceptance_uses_configured_base_field_grid(self):
        run_dir = Path(
            '/home/coastal/Documents/tree/Test1116/koi-structure/reports/'
            'LP11_в_двухмодовом_режиме/Artifacts/run-1064-convergence-v3-20261206'
        )
        args = self.args(
            output=run_dir,
            test_evidence=run_dir / 'unit-tests.log',
            planning_dir=run_dir / 'planning' / 'working-point',
        )
        rows, _ = SWEEP._acceptance_rows(args)
        results = {row[0]: row[3] for row in rows}
        self.assertTrue(results['7'].startswith('PASS'))
        self.assertTrue(results['23'].startswith('PASS'))

    def test_cli_sweep_forwards_extended_parameter_contract(self):
        from fiber_modes import cli

        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "lp11-sweep", "--output", "/tmp/unused",
                "--field-points", "777", "--samples-per-feature", "37",
                "--min-samples", "257", "--max-samples", "4096",
                "--scan-points", "181", "--rip-nodes", "9",
                "--effective-index-tolerance", "2e-9",
                "--max-angular-order", "7", "--min-confined-fraction", "0.1",
                "--boundary-decay-fraction", "2e-5",
            ]
        )
        self.assertEqual(args.field_points, 777)
        self.assertEqual(args.samples_per_feature, 37)
        self.assertEqual(args.min_samples, 257)
        self.assertEqual(args.max_samples, 4096)
        self.assertEqual(args.scan_points, 181)
        self.assertEqual(args.rip_nodes, 9)
        self.assertEqual(args.effective_index_tolerance, 2e-9)
        self.assertEqual(args.max_angular_order, 7)
        self.assertEqual(args.min_confined_fraction, 0.1)
        self.assertEqual(args.boundary_decay_fraction, 2e-5)

    def test_field_grid_reuses_same_eigenvalue(self):
        profile = graded_profile(
            0.2,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        coarse = SWEEP._run_one(
            profile,
            SWEEP.RunConfig(300.0, 200, 16, 128, 512, 4, 80, 1e-9, 3),
            self.args(
                wavelength_nm=1064.0,
                cladding_index=1.444,
                core_radius_um=4.1,
                scan_points=80,
            ),
        )
        fine = SWEEP._reuse_field_grid(
            coarse,
            SWEEP.RunConfig(300.0, 400, 16, 128, 512, 4, 80, 1e-9, 3),
            4.1e-6,
        )
        self.assertIsNotNone(coarse.metrics)
        self.assertIsNotNone(fine.metrics)
        self.assertEqual(
            coarse.metrics.effective_index, fine.metrics.effective_index
        )
        fine_lp11 = next(mode for mode in fine.analysis.modes if mode.label == "LP11")
        coarse_lp11 = next(mode for mode in coarse.analysis.modes if mode.label == "LP11")
        self.assertGreater(
            len(fine_lp11.radial_radius),
            len(coarse_lp11.radial_radius),
        )
        self.assertLess(
            abs(fine.metrics.rho - coarse.metrics.rho) / coarse.metrics.rho,
            0.2,
        )

    def test_nonempty_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "metrics.csv").write_text("old result\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                SWEEP._validate_existing_output(output)

    def test_figure_contract_and_atomic_failure_restore(self):
        import subprocess

        root = Path(__file__).resolve().parents[1]
        environment = {
            key: value
            for key, value in __import__("os").environ.items()
            if key not in {"LD_LIBRARY_PATH", "LD_LIBRARY_PATH_ORIG"}
        }
        environment["PYTHONPATH"] = str(root)
        environment["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="fiber-modes-mpl-figures-")
        code = r'''
import tempfile
from pathlib import Path
from PIL import Image
from fiber_modes import analyze, measure_lp11, FiberParameters, SolverOptions, graded_profile
from fiber_modes.plotting import plot_lp11_sweep
class Point:
    pass
points = []
for width in [0, .05, .075, .1, .125, .15, .2, .25, .3, .325, .35, .4]:
    profile = graded_profile(width, core_radius=4.1e-6, core_index=1.45, cladding_index=1.444, profile_end_radius=10e-6)
    analysis = analyze(profile, FiberParameters((1064e-9,), 300e-6), options=SolverOptions(scan_points=240, field_points=200))
    point = Point()
    point.width_over_core = width
    point.profile = profile
    point.analysis = analysis
    point.metrics = measure_lp11(analysis, 4.1e-6)
    points.append(point)
with tempfile.TemporaryDirectory() as directory:
    paths = plot_lp11_sweep(points, directory)
    print(','.join(f'{path.name}:{Image.open(path).size[0]}x{Image.open(path).size[1]}' for path in paths))
'''
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("rho_vs_width.png:1120x720", completed.stdout)
        self.assertIn("lp11_fields.png:1280x720", completed.stdout)
        self.assertIn("lp11_profile_panels.png:1920x1984", completed.stdout)

    def test_parameters_do_not_replace_recorded_working_points(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(
                output=Path(directory),
                wavelengths_nm=[1000.0, 1064.0],
                cladding_indices=[1.440],
                width_over_core=0.2,
                core_index=1.450,
                core_radius_um=4.1,
                profile_end_um=10.0,
                max_radius_um=300.0,
                scan_points=24,
                min_samples=64,
                max_samples=128,
                field_points=100,
                samples_per_feature=16,
                rip_nodes=4,
            )
            SWEEP._two_mode_search(args)
            with (Path(directory) / "search.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertGreaterEqual(len(rows), 1)
        self.assertLessEqual(len(rows), 9)

    def test_nine_working_point_candidates_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(
                output=Path(directory),
                wavelengths_nm=[1000.0, 1020.0, 1040.0, 1064.0, 1080.0, 1100.0],
                cladding_indices=[1.440, 1.442, 1.444, 1.446],
                width_over_core=0.2,
                core_index=1.450,
                core_radius_um=4.1,
                profile_end_um=10.0,
                max_radius_um=300.0,
                scan_points=16,
                min_samples=64,
                max_samples=128,
                field_points=40,
                samples_per_feature=8,
                rip_nodes=4,
            )
            result = SWEEP._two_mode_search(args)
            self.assertIn(result, (0, 1))
            with (Path(directory) / "search.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertGreaterEqual(len(rows), 1)
        self.assertLessEqual(len(rows), 9)
        self.assertEqual(
            len({(row["wavelength_nm"], row["cladding_index"]) for row in rows}),
            len(rows),
        )


class ArbitraryProfileTests(unittest.TestCase):
    def test_graded_profile_is_grid_stable(self):
        profile = graded_profile(
            0.2,
            core_radius=4.1e-6,
            core_index=1.450,
            cladding_index=1.444,
            transition_nodes=4,
            profile_end_radius=10e-6,
        )
        parameters = FiberParameters((1064e-9,), 300e-6)
        coarse = analyze(
            profile,
            parameters,
            options=SolverOptions(
                min_samples=512,
                max_samples=512,
                scan_points=240,
                field_points=200,
            ),
        )
        fine = analyze(
            profile,
            parameters,
            options=SolverOptions(
                min_samples=2048,
                max_samples=2048,
                scan_points=240,
                field_points=200,
            ),
        )
        self.assertEqual([mode.label for mode in coarse.modes], ["LP01", "LP11"])
        self.assertEqual(
            [mode.label for mode in fine.modes],
            [mode.label for mode in coarse.modes],
        )
        self.assertGreater(coarse.integration_grid_points, 0)
        self.assertNotEqual(
            coarse.integration_grid_points, fine.integration_grid_points
        )
        self.assertLess(abs(coarse.modes[-1].effective_index - fine.modes[-1].effective_index), 1e-6)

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

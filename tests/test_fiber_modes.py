"""Regression tests for the LP mode analyzer; runnable with unittest."""

from __future__ import annotations

import csv
import math
import importlib.util
import sys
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
        for width in (0.05, 0.1, 0.2, 0.3, 0.4):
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


class SweepComparisonTests(unittest.TestCase):
    @staticmethod
    def args(**overrides):
        values = {
            "max_radius_um": [300.0, 500.0],
            "field_points": [2000, 20000],
            "samples_per_feature": [64, 128],
            "max_samples": [2048, 4096],
            "rip_nodes": [4, 65],
            "base_field_points": 2000,
            "base_samples_per_feature": 64,
            "base_max_samples": 2048,
            "base_rip_nodes": 4,
            "min_samples": 512,
            "radius_grid": False,
            "radius_compare": False,
            "field_grid": False,
            "integration_grid": False,
            "rip_grid": False,
            "allow_non_300_base_radius": False,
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
        self.assertEqual([config.field_points for config in fields], [2000, 20000])
        self.assertTrue(all(config.radius_um == 300.0 for config in fields))
        self.assertTrue(all(config.max_samples == 2048 for config in fields))

        integrations = SWEEP._configs(self.args(integration_grid=True))
        self.assertEqual(
            [
                (config.samples_per_feature, config.max_samples)
                for config in integrations
            ],
            [(64, 2048), (128, 4096)],
        )
        self.assertTrue(all(config.field_points == 2000 for config in integrations))

    def test_multiple_requested_checks_keep_distinct_kinds(self):
        args = self.args(radius_compare=True, field_grid=True)
        base = SWEEP.RunConfig(300.0, 2000, 64, 512, 2048, 4)
        radius = SWEEP.RunConfig(500.0, 2000, 64, 512, 2048, 4)
        field = SWEEP.RunConfig(300.0, 20000, 64, 512, 2048, 4)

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
            SWEEP.RunConfig(300.0, 200, 16, 128, 512, 4),
            self.args(
                wavelength_nm=1064.0,
                cladding_index=1.444,
                core_radius_um=4.1,
                scan_points=80,
            ),
        )
        fine = SWEEP._reuse_field_grid(coarse, SWEEP.RunConfig(300.0, 400, 16, 128, 512, 4), 4.1e-6)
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

    def test_nonempty_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "metrics.csv").write_text("old result\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                SWEEP._validate_existing_output(output)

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
        self.assertEqual(len(rows), 9)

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
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({(row["wavelength_nm"], row["cladding_index"]) for row in rows}), 9)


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

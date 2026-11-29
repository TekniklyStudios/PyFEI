"""Independent reference checks for the seven analytical browser fixtures."""

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
from streamlit.testing.v1 import AppTest

from compute_protocol import job_fingerprint, make_job, parse_result, solve_job
from pyfea_solver import Temperature, solve
from tet10 import solve_tet10
from validation_presets import VALIDATION_PRESETS, make_validation_preset, validation_comparisons, validation_defaults


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class ValidationPresetTests(unittest.TestCase):
    def test_exact_references_for_both_element_orders(self):
        for order, solve_mesh in (("Tet4", solve), ("Tet10", solve_tet10)):
            for name in VALIDATION_PRESETS:
                if name == "Cantilever beam":
                    continue
                with self.subTest(name=name, order=order):
                    fixture = make_validation_preset(name, order)
                    result = solve_mesh(fixture.mesh, 69_000.0, 0.33, fixture.force_n, environment=fixture.environment)
                    comparisons = validation_comparisons(name, fixture.mesh, result, 69_000.0, 0.33,
                                                        fixture.force_n, fixture.environment)
                    self.assertTrue(comparisons)
                    for point in comparisons:
                        np.testing.assert_allclose(point.actual, point.expected, rtol=1e-6, atol=1e-8)
                    self.assertLess(result.residual_n, 1e-7)

    def test_cantilever_quadratic_mesh_agrees_with_beam_theory(self):
        fixture = make_validation_preset("Cantilever beam", "Tet10", refinement=2)
        result = solve_tet10(fixture.mesh, 69_000.0, 0.33, fixture.force_n)
        comparison, = validation_comparisons("Cantilever beam", fixture.mesh, result, 69_000.0, 0.33,
                                             fixture.force_n, fixture.environment)
        self.assertLess(comparison.actual, 0.0)
        np.testing.assert_allclose(comparison.actual, comparison.expected, rtol=0.12)
        np.testing.assert_allclose(result.reaction_n, [0.0, 0.0, 100.0], atol=1e-7)

    def test_prescribed_constraints_and_exact_face_selection_survive_the_worker(self):
        for name in ("Free thermal expansion", "Pure shear", "Bar under tension"):
            with self.subTest(name=name):
                fixture = make_validation_preset(name, "Tet10")
                job = make_job(fixture.mesh, 69_000.0, 0.33, fixture.force_n, environment=fixture.environment)
                result = parse_result(solve_job(job), job_fingerprint(job), fixture.mesh)
                for check in validation_comparisons(name, fixture.mesh, result, 69_000.0, 0.33,
                                                    fixture.force_n, fixture.environment):
                    np.testing.assert_allclose(check.actual, check.expected, rtol=1e-6, atol=1e-8)
                if name == "Free thermal expansion":
                    np.testing.assert_allclose(result.displacement_mm, 0.00138 * fixture.mesh.nodes, atol=1e-12)
                    np.testing.assert_allclose(result.stress_mpa, 0.0, atol=1e-8)

    def test_insufficient_prescribed_components_explain_rigid_motion(self):
        fixture = make_validation_preset("Bar under tension")
        fixed = tuple(row for row in fixture.mesh.prescribed_dofs if row[1] == 0)
        mesh = replace(fixture.mesh, prescribed_dofs=fixed)
        with self.assertRaisesRegex(ValueError, "rigid-body motion"):
            solve(mesh, 69_000.0, 0.33, fixture.force_n)

    def test_adjusted_axial_force_and_poisson_ratio_change_the_comparison(self):
        name = "Poisson contraction"
        inputs = replace(validation_defaults(name), force_n=240.0, young_mpa=10_000.0, poisson=0.25)
        run = make_validation_preset(name, inputs=inputs)
        result = solve(run.mesh, run.young_mpa, run.poisson, run.force_n, environment=run.environment)
        item, = validation_comparisons(name, run.mesh, result, run.young_mpa, run.poisson,
                                       run.force_n, run.environment)
        expected_strain = -0.25 * 240.0 / (10_000.0 * 100.0)
        self.assertEqual(run.force_n, (240.0, 0.0, 0.0))
        self.assertAlmostEqual(item.expected, expected_strain, places=12)
        self.assertAlmostEqual(item.actual, expected_strain, places=12)

    def test_adjusted_thermal_preset_uses_new_temperatures_and_coefficient(self):
        name = "Fully restrained uniaxial expansion"
        inputs = replace(validation_defaults(name), young_mpa=20_000.0, temperature=Temperature(40.0, 10.0, 50.0))
        run = make_validation_preset(name, "Tet10", inputs=inputs)
        result = solve_tet10(run.mesh, run.young_mpa, run.poisson, run.force_n, environment=run.environment)
        extension, stress = validation_comparisons(name, run.mesh, result, run.young_mpa, run.poisson,
                                                   run.force_n, run.environment)
        self.assertAlmostEqual(extension.actual, 0.0, places=12)
        self.assertAlmostEqual(stress.expected, 30.0, places=10)
        self.assertAlmostEqual(stress.actual, 30.0, places=10)

    def test_adjusted_pure_shear_survives_the_worker_and_changes_both_references(self):
        name = "Pure shear"
        inputs = replace(validation_defaults(name), young_mpa=40_000.0, poisson=0.2, shear_strain=-0.006)
        run = make_validation_preset(name, "Tet10", inputs=inputs)
        job = make_job(run.mesh, run.young_mpa, run.poisson, run.force_n, environment=run.environment)
        result = parse_result(solve_job(job), job_fingerprint(job), run.mesh)
        shear, equivalent = validation_comparisons(name, run.mesh, result, run.young_mpa, run.poisson,
                                                   run.force_n, run.environment)
        self.assertAlmostEqual(shear.expected, -100.0, places=10)
        self.assertAlmostEqual(shear.actual, -100.0, places=10)
        self.assertAlmostEqual(equivalent.expected, 100 * np.sqrt(3.0), places=10)
        self.assertAlmostEqual(equivalent.actual, 100 * np.sqrt(3.0), places=10)

    def test_browser_editing_shear_invalidates_the_previous_result(self):
        page = AppTest.from_file(str(APP), default_timeout=30).run()
        page.radio(key="workflow").set_value("Validation presets").run()
        page.selectbox(key="validation_preset").set_value("Pure shear").run()
        next(button for button in page.button if button.label == "Run analysis").click().run()
        old_setup, _ = page.session_state["accepted_run"]
        page.number_input(key="validation_input:Pure shear:shear").set_value(-0.004).run()
        self.assertFalse(page.exception)
        self.assertFalse(page.table)
        next(button for button in page.button if button.label == "Run analysis").click().run()
        self.assertFalse(page.exception)
        self.assertTrue(page.table)
        new_setup, result = page.session_state["accepted_run"]
        self.assertNotEqual(old_setup.mesh_id, new_setup.mesh_id)
        expected = -0.004 * new_setup.young_mpa / (2.0 * (1.0 + new_setup.poisson))
        self.assertAlmostEqual(result.stress_mpa[:, 3].mean(), expected, places=8)


if __name__ == "__main__":
    unittest.main()

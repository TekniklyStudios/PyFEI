"""Independent reference checks for the seven analytical browser fixtures."""

from dataclasses import replace
import unittest

import numpy as np

from compute_protocol import job_fingerprint, make_job, parse_result, solve_job
from pyfea_solver import solve
from tet10 import solve_tet10
from validation_presets import VALIDATION_PRESETS, make_validation_preset, validation_comparisons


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


if __name__ == "__main__":
    unittest.main()

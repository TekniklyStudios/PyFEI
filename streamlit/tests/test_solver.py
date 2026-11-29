"""Independent checks for the browser's bounded linear-elastic solve."""

import json
import unittest

import numpy as np

from pyfea_solver import load_mesh, make_demo, solve


class SolverTests(unittest.TestCase):
    def test_uniform_axial_traction_matches_an_affine_solution(self):
        mesh = make_demo("Cantilever", refinement=1)
        modulus_mpa = 1000.0
        total_force_n = 288.0
        side_lengths = np.ptp(mesh.nodes, axis=0)
        axial_stress_mpa = total_force_n / (side_lengths[1] * side_lengths[2])
        expected_stress = np.zeros((len(mesh.tetrahedra), 6))
        expected_stress[:, 0] = axial_stress_mpa
        expected_displacement = np.zeros_like(mesh.nodes)
        expected_displacement[:, 0] = mesh.nodes[:, 0] * axial_stress_mpa / modulus_mpa

        # Zero Poisson ratio allows the fully clamped face and the affine axial
        # solution to satisfy the same transverse displacement condition.
        result = solve(mesh, modulus_mpa, 0.0, [total_force_n, 0.0, 0.0])
        np.testing.assert_allclose(result.displacement_mm, expected_displacement, atol=1e-12)
        np.testing.assert_allclose(result.stress_mpa, expected_stress, atol=1e-11)
        np.testing.assert_allclose(result.von_mises_mpa, axial_stress_mpa, atol=1e-11)
        np.testing.assert_allclose(result.reaction_n, [-total_force_n, 0.0, 0.0], atol=1e-10)

    def test_combined_bracket_loading_scales_and_balances(self):
        mesh = make_demo("Bracket", refinement=1)
        force_n = np.array([8.0, 17.0, -100.0])
        first = solve(mesh, 69_000.0, 0.33, force_n)
        second = solve(mesh, 69_000.0, 0.33, 2 * force_n)

        np.testing.assert_allclose(first.displacement_mm[mesh.fixed_nodes], 0.0)
        np.testing.assert_allclose(first.reaction_n + force_n, 0.0, atol=1e-9)
        np.testing.assert_allclose(second.displacement_mm, 2 * first.displacement_mm, atol=1e-12)
        np.testing.assert_allclose(second.stress_mpa, 2 * first.stress_mpa, atol=1e-10)
        self.assertLess(first.residual_n, 1e-9)

    def test_model_ingestion_rejects_degenerate_tetrahedron(self):
        document = {
            "nodes": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
            "tetrahedra": [[0, 1, 2, 3]],
            "fixed_nodes": [0, 1, 2],
            "load_nodes": [0, 1, 3],
        }

        with self.assertRaisesRegex(ValueError, "degenerate"):
            load_mesh(json.dumps(document).encode("utf-8"))

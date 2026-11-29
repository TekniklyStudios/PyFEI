import json
import unittest

import numpy as np

from pyfea_solver import make_demo
from tet10 import (
    MAX_TET10_ELEMENTS,
    _GAUSS_POINTS,
    _linear_geometry,
    _strain_operator,
    _surface_force,
    load_tet10_mesh,
    promote_mesh,
    solve_tet10,
)


def payload_for(mesh):
    return {
        "name": mesh.name,
        "units": "mm",
        "element_type": "Tet10",
        "nodes": mesh.nodes.tolist(),
        "tetrahedra": mesh.tetrahedra.tolist(),
        "fixed_nodes": mesh.fixed_nodes.tolist(),
        "load_nodes": mesh.load_nodes.tolist(),
    }


class Tet10Tests(unittest.TestCase):
    def test_quadratic_field_has_exact_strain(self):
        mesh = promote_mesh(make_demo("Cantilever", 1))
        gradients, _ = _linear_geometry(mesh)
        coordinates = mesh.nodes[mesh.tetrahedra]
        x, y, z = coordinates.transpose(2, 0, 1)
        displacements = np.stack((x * y + z * z, y * z, x * x), axis=2).reshape(-1, 30, 1)
        for point in [*_GAUSS_POINTS, *np.eye(4)]:
            with self.subTest(point=point.tolist()):
                strain = (_strain_operator(point, gradients) @ displacements).squeeze(-1)
                xq, yq, zq = (point @ coordinates[:, :4, :]).T
                expected = np.column_stack((yq, zq, np.zeros_like(xq), xq, yq, 2 * (zq + xq)))
                np.testing.assert_allclose(strain, expected, rtol=1e-12, atol=1e-11)

    def test_affine_solution_and_consistent_traction(self):
        mesh = promote_mesh(make_demo("Cantilever", 2))
        forces = _surface_force(mesh, np.array([288, 0, 0])).reshape(-1, 3)
        np.testing.assert_allclose(forces.sum(axis=0), [288, 0, 0], atol=1e-11)
        np.testing.assert_array_equal(forces[np.unique(mesh.tetrahedra[:, :4])], 0)
        solution = solve_tet10(mesh, 1000, 0, [288, 0, 0])
        np.testing.assert_allclose(solution.displacement_mm[:, 0], mesh.nodes[:, 0] / 1000, atol=1e-11)
        np.testing.assert_allclose(solution.displacement_mm[:, 1:], 0, atol=1e-11)
        np.testing.assert_allclose(solution.stress_mpa, np.tile([1, 0, 0, 0, 0, 0], (len(mesh.tetrahedra), 1)),
                                   atol=1e-11)
        np.testing.assert_allclose(solution.von_mises_mpa, 1, atol=1e-11)
        np.testing.assert_allclose(solution.reaction_n, [-288, 0, 0], atol=1e-8)
        self.assertLess(solution.residual_n, 1e-8)

    def test_bracket_scaling_and_exterior_ownership(self):
        linear_mesh = make_demo("Bracket", 2)
        mesh = promote_mesh(linear_mesh)
        np.testing.assert_array_equal(mesh.boundary_cells, np.repeat(linear_mesh.boundary_cells, 4))
        np.testing.assert_array_equal(np.unique(mesh.fixed_faces), mesh.fixed_nodes)
        np.testing.assert_array_equal(np.unique(mesh.load_faces), mesh.load_nodes)
        applied_force = np.array([15.0, 20.0, -150.0])
        result = solve_tet10(mesh, 69000, 0.33, applied_force)
        doubled = solve_tet10(mesh, 69000, 0.33, 2 * applied_force)
        np.testing.assert_allclose(doubled.displacement_mm, 2 * result.displacement_mm, atol=1e-12)
        np.testing.assert_allclose(doubled.von_mises_mpa, 2 * result.von_mises_mpa, atol=1e-10)
        np.testing.assert_allclose(doubled.reaction_n, -2 * applied_force, atol=1e-8)

    def test_json_round_trip_rejects_curvature_and_incomplete_faces(self):
        mesh = promote_mesh(make_demo("Bracket", 1))
        payload = payload_for(mesh)
        restored = load_tet10_mesh(json.dumps(payload).encode())
        np.testing.assert_array_equal(restored.tetrahedra, mesh.tetrahedra)
        np.testing.assert_array_equal(restored.nodes, mesh.nodes)
        corner_ids = set(mesh.tetrahedra[:, :4].ravel())
        payload["fixed_nodes"] = [index for index in payload["fixed_nodes"] if index in corner_ids]
        with self.assertRaisesRegex(ValueError, "complete exterior triangles"):
            load_tet10_mesh(json.dumps(payload).encode())

        payload = payload_for(mesh)
        payload["nodes"][mesh.tetrahedra[0, 4]][2] += 1.0
        with self.assertRaisesRegex(ValueError, "edge midpoint"):
            load_tet10_mesh(json.dumps(payload).encode())

    def test_negative_input_orientation_is_normalized(self):
        mesh = promote_mesh(make_demo("Cantilever", 1))
        payload = payload_for(mesh)
        first_cell = payload["tetrahedra"][0]
        payload["tetrahedra"][0] = [first_cell[i] for i in (0, 2, 1, 3, 6, 5, 4, 7, 9, 8)]
        restored = load_tet10_mesh(json.dumps(payload).encode())
        np.testing.assert_array_equal(restored.tetrahedra, mesh.tetrahedra)

    def test_promotion_checks_element_limit(self):
        mesh = make_demo("Bracket", 3)
        self.assertGreater(len(mesh.tetrahedra), MAX_TET10_ELEMENTS)
        with self.assertRaisesRegex(ValueError, "before promotion"):
            promote_mesh(mesh)


if __name__ == "__main__":
    unittest.main()

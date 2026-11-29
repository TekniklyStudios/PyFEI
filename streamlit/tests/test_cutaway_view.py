"""Independent area, volume and interpolation checks for browser cutaways."""

import unittest

import numpy as np

from cutaway_view import cutaway
from pyfea_solver import make_demo
from tet10 import promote_mesh


def surface_measure(view):
    vertices = view.points[view.triangles]
    area_vectors = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]) / 2
    area = np.linalg.norm(area_vectors, axis=1)
    volume = np.einsum("ij,ij->", vertices[:, 0], area_vectors) / 3
    return area_vectors, area, volume


class CutawayTests(unittest.TestCase):
    def setUp(self):
        self.linear = make_demo("Cantilever", 1)
        self.quadratic = promote_mesh(self.linear)

    def test_filled_and_unfilled_half_have_same_exterior(self):
        for mesh in (self.linear, self.quadratic):
            for positive in (True, False):
                with self.subTest(order=mesh.tetrahedra.shape[1], positive=positive):
                    filled = cutaway(mesh, 0, 38.0, keep_positive=positive)
                    open_view = cutaway(mesh, 0, 38.0, keep_positive=positive, filled=False)
                    visible = filled.source_face_ids >= 0
                    np.testing.assert_array_equal(filled.triangles[visible], open_view.triangles)
                    np.testing.assert_array_equal(filled.cap_edges, open_view.cap_edges)
                    np.testing.assert_array_equal(filled.triangle_cells[visible],
                                                  mesh.boundary_cells[filled.source_face_ids[visible]])
                    normal, areas, volume = surface_measure(filled)
                    self.assertAlmostEqual(areas[~visible].sum(), 24 * 12)
                    keep_length = 100 - 38 if positive else 38
                    self.assertAlmostEqual(volume, keep_length * 24 * 12)
                    np.testing.assert_allclose(normal.sum(axis=0), 0.0, atol=1e-10)
                    self.assertTrue(np.any(np.ptp(open_view.points[open_view.triangles], axis=1)[:, 0] > 0.0))
                    cap_coordinates = filled.points[filled.triangles[~visible]]
                    np.testing.assert_allclose(cap_coordinates[..., 0], 38.0)

    def test_quadrant_uses_two_exposed_planes_and_preserves_full_context(self):
        for mesh in (self.linear, self.quadratic):
            with self.subTest(order=mesh.tetrahedra.shape[1]):
                view = cutaway(mesh, 0, 40.0, second_axis=1, second_coordinate_mm=12.0)
                normals, areas, volume = surface_measure(view)
                caps = view.source_face_ids < 0
                np.testing.assert_allclose(normals.sum(axis=0), 0.0, atol=1e-10)
                self.assertAlmostEqual(volume, (100 * 24 - 60 * 12) * 12)
                self.assertAlmostEqual(areas[caps].sum(), 12 * 12 + 60 * 12)
                exterior = view.points[view.triangles[~caps]]
                self.assertTrue(np.any(exterior[..., 0] == 100.0))
                self.assertTrue(np.any(exterior[..., 1] == 24.0))
                vertices = view.points[view.triangles[caps]]
                self.assertTrue(np.all((vertices[..., 0] == 40).all(axis=1) | (vertices[..., 1] == 12).all(axis=1)))

    def test_quadratic_interpolation_on_shell_and_cap(self):
        view = cutaway(self.quadratic, 0, 43.0, second_axis=2, second_coordinate_mm=4.25)

        def field(coordinates):
            x, y, z = coordinates.T
            return np.column_stack((0.5 * x**2 + z * y, -x * y + 2 * z, x + z**2))

        np.testing.assert_allclose(view.interpolate(field(self.quadratic.nodes)), field(view.points), atol=1e-11)

    def test_at_model_limits_and_invalid_axes(self):
        for keep in (True, False):
            view = cutaway(self.linear, 0, 0.0, keep_positive=keep)
            self.assertEqual(len(view.cap_edges), 0)
            self.assertEqual(len(view.triangles), len(self.linear.boundary_faces) if keep else 0)
        with self.assertRaisesRegex(ValueError, "different axes"):
            cutaway(self.linear, 0, 0.0, second_axis=0, second_coordinate_mm=10.0)
        with self.assertRaisesRegex(ValueError, "finite coordinate"):
            cutaway(self.linear, 0, 0.0, second_axis=1)

    def test_quadrant_collapses_at_boundary_without_duplicate_surfaces(self):
        for mesh in (self.linear, self.quadratic):
            for flip in (False, True):
                with self.subTest(order=mesh.tetrahedra.shape[1], keep_positive=flip):
                    view = cutaway(mesh, 0, 100.0, keep_positive=flip, second_axis=1, second_coordinate_mm=8.0)
                    normals, areas, volume = surface_measure(view)
                    np.testing.assert_allclose(normals.sum(axis=0), 0.0, atol=1e-10)
                    self.assertAlmostEqual(volume, 100 * (8 if flip else 24) * 12)
                    self.assertAlmostEqual(areas[view.source_face_ids < 0].sum(), 100 * 12 if flip else 0)

    def test_cut_of_reentrant_boundary_preserves_existing_exterior(self):
        mesh = make_demo("Bracket", 1)
        for keep_positive in (False, True):
            with self.subTest(keep_positive=keep_positive):
                view = cutaway(mesh, 2, 12.0, keep_positive=keep_positive)
                normals, areas, volume = surface_measure(view)
                np.testing.assert_allclose(normals.sum(axis=0), 0.0, atol=1e-10)
                self.assertAlmostEqual(volume, (20 * 36 if keep_positive else 100 * 12) * 24)
                self.assertAlmostEqual(areas[view.source_face_ids < 0].sum(), 20 * 24)


if __name__ == "__main__":
    unittest.main()

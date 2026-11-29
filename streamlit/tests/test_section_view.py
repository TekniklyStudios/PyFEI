"""Numerical oracles for reference-space material sections."""

import unittest

import numpy as np

from pyfea_solver import make_demo
from section_view import plane_section
from tet10 import promote_mesh


def triangle_area(section, axis):
    p, q, r = section.points[section.triangles].transpose(1, 0, 2)
    return 0.5 * np.cross(q - p, r - p)[:, axis]


class SectionViewTests(unittest.TestCase):
    def setUp(self):
        self.linear = make_demo("Cantilever", 1)
        self.quadratic = promote_mesh(self.linear)

    def test_areas_and_positive_winding_for_all_view_axes(self):
        for axis, position, expected in ((0, 31.5, 288.0), (1, 4.3, 1200.0), (2, 5.2, 2400.0)):
            for mesh in (self.linear, self.quadratic):
                with self.subTest(axis=axis, order=mesh.tetrahedra.shape[1]):
                    shape = plane_section(mesh, axis, position)
                    np.testing.assert_equal(shape.points[:, axis], position)
                    area = triangle_area(shape, axis)
                    self.assertTrue(np.all(area > 0.0))
                    self.assertAlmostEqual(area.sum(), expected)
                    owners = mesh.nodes[mesh.tetrahedra[shape.triangle_cells, :4], axis]
                    self.assertTrue(np.all((owners.min(axis=1) <= position) & (owners.max(axis=1) >= position)))
                    self.assertEqual(len(shape.edges), len(np.unique(shape.edges, axis=0)))

    def test_coplanar_interior_face_is_counted_only_from_increasing_side(self):
        for mesh in (self.linear, self.quadratic):
            with self.subTest(order=mesh.tetrahedra.shape[1]):
                shape = plane_section(mesh, 0, 40.0)
                np.testing.assert_allclose(triangle_area(shape, 0).sum(), 288.0)
                cell_x = mesh.nodes[mesh.tetrahedra[shape.triangle_cells, :4], 0]
                self.assertTrue(np.all(cell_x >= 40.0))
                self.assertTrue(np.all(np.max(cell_x, axis=1) > 40.0))
                for endpoint in (0.0, 100.0):
                    self.assertAlmostEqual(triangle_area(plane_section(mesh, 0, endpoint), 0).sum(), 288.0)

    def test_affine_and_quadratic_displacement_interpolants(self):
        def vector(points, second_order):
            x, y, z = points.T
            if second_order:
                return np.column_stack((x**2 + 2*y*z, x*y - z**2, 2*x*z + y**2))
            return np.column_stack((x + z, x + y - z, 2*x + y + z))

        linear_cut = plane_section(self.linear, 0, 31.5)
        quadratic_cut = plane_section(self.quadratic, 0, 31.5)
        self.assertEqual(len(quadratic_cut.triangles), 4 * len(linear_cut.triangles))
        self.assertEqual(len(quadratic_cut.edges), 2 * len(linear_cut.edges))
        for mesh, shape, second in ((self.linear, linear_cut, False), (self.quadratic, quadratic_cut, True)):
            fields = vector(mesh.nodes, second)
            np.testing.assert_allclose(shape.interpolate(fields), vector(shape.points, second), atol=1e-11)
            np.testing.assert_allclose(shape.interpolate(np.ones(len(mesh.nodes))), 1.0, atol=1e-14)

    def test_empty_section_and_invalid_coordinates(self):
        shape = plane_section(self.linear, 0, 200.0)
        self.assertEqual(shape.points.shape, (0, 3))
        self.assertEqual(shape.triangles.shape, (0, 3))
        self.assertEqual(shape.interpolate(self.linear.nodes).shape, (0, 3))
        with self.assertRaises(ValueError):
            plane_section(self.linear, 3, 7)
        with self.assertRaises(ValueError):
            plane_section(self.linear, 0, np.nan)

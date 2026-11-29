"""Keep CAD surface selections exact when translating to portable solver meshes."""

from dataclasses import dataclass, replace
import unittest

import numpy as np

from cad_assign import assign_patches, describe_patches
from compute_protocol import make_job, solve_job
from pyfea_solver import make_demo


@dataclass(frozen=True)
class CadFixture:
    nodes: np.ndarray
    tetrahedra: np.ndarray
    triangles: np.ndarray
    patch_ids: np.ndarray


def cantilever_cad() -> CadFixture:
    mesh = make_demo("Cantilever", 1)
    triangles = mesh.boundary_faces[::-1, ::-1].copy()
    centers = mesh.nodes[triangles].mean(axis=1)
    labels = np.full(len(triangles), 30)
    labels[centers[:, 0] == 0] = 10
    labels[centers[:, 0] == 100] = 20
    labels[centers[:, 2] == 0] = 40
    return CadFixture(mesh.nodes, mesh.tetrahedra, triangles, labels)


class CadAssignmentTests(unittest.TestCase):
    def test_patch_labels_include_area_and_center(self):
        labels = describe_patches(cantilever_cad())
        self.assertEqual(list(labels), [10, 20, 30, 40])
        self.assertEqual(labels[10], "Surface 10 · 288 mm² · center (0, 12, 6) mm")

    def test_assign_and_run_both_orders_through_the_compute_protocol(self):
        cad = cantilever_cad()
        for order, nodes_per_element, faces_per_triangle in ((1, 4, 1), (2, 10, 4)):
            with self.subTest(order=order):
                mesh = assign_patches(cad, [10], [20], order, "Imported bracket")
                self.assertEqual(mesh.tetrahedra.shape[1], nodes_per_element)
                self.assertEqual(len(mesh.fixed_faces), faces_per_triangle * np.count_nonzero(cad.patch_ids == 10))
                self.assertEqual(len(mesh.load_faces), faces_per_triangle * np.count_nonzero(cad.patch_ids == 20))
                result = solve_job(make_job(mesh, 69_000.0, 0.33, (0.0, 0.0, -100.0)))
                np.testing.assert_allclose(result["reaction_n"], [0.0, 0.0, 100.0], atol=1e-7)

    def test_missing_unknown_duplicate_and_shared_patches_are_rejected(self):
        cad = cantilever_cad()
        for fixed, loaded, message in (
            ([], [20], "at least one fixed"), ([10], [], "at least one load"),
            ([999], [20], "current CAD mesh"), ([10, 10], [20], "distinct fixed"),
            ([10], [10], "both fixed and loaded"), ([10], [40], "share mesh nodes"),
        ):
            with self.subTest(fixed=fixed, loaded=loaded):
                with self.assertRaisesRegex(ValueError, message):
                    assign_patches(cad, fixed, loaded, 1, "Imported cantilever")

    def test_disagreement_between_volume_and_surface_is_rejected(self):
        cad = cantilever_cad()
        rows = np.flatnonzero(cad.patch_ids == 30)
        triangles = cad.triangles.copy()
        triangles[rows[0]] = triangles[rows[1]]
        with self.assertRaisesRegex(ValueError, "do not match the volume mesh exterior"):
            assign_patches(replace(cad, triangles=triangles), [10], [20], 1, "Imported cantilever")

    def test_unselected_triangle_cannot_be_included_via_shared_nodes(self):
        cad = cantilever_cad()
        fixed_faces = np.flatnonzero(cad.patch_ids == 10)
        fixed_nodes = np.unique(cad.triangles[fixed_faces])
        for face in fixed_faces:
            remaining = fixed_faces[fixed_faces != face]
            if np.array_equal(fixed_nodes, np.unique(cad.triangles[remaining])):
                break
        else:
            self.fail("Expected a fixed triangle whose nodes are shared by other fixed triangles.")
        patch_ids = cad.patch_ids.copy()
        patch_ids[face] = 99
        with self.assertRaisesRegex(ValueError, "unselected surface triangle"):
            assign_patches(replace(cad, patch_ids=patch_ids), [10], [20], 1, "Imported cantilever")


if __name__ == "__main__":
    unittest.main()

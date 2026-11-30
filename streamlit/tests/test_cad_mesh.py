"""Check CAD import from generated solids through the mesh boundary contract."""

from collections import Counter
from itertools import combinations
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import cad_mesh
from cad_assign import assign_patches
from cad_mesh import CadMeshError, _gmsh_command, generate_mesh
from compute_protocol import job_fingerprint, make_job, parse_result, solve_job


_CORNERS = np.array([
    [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
    [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10],
], dtype=float)
_TRIANGLES = (
    (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
    (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
    (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
)


def _cube_stl(*, binary=False, closed=True):
    triangles = _TRIANGLES if closed else _TRIANGLES[:-1]
    if binary:
        records = []
        for face in triangles:
            points = _CORNERS[list(face)]
            normal = np.cross(points[1] - points[0], points[2] - points[0])
            records.append(struct.pack("<12fH", *(normal / np.linalg.norm(normal)), *points.ravel(), 0))
        return b"synthetic verification cube".ljust(80, b"\0") + struct.pack("<I", len(triangles)) + b"".join(records)

    lines = ["solid cube"]
    for face in triangles:
        lines.extend(("facet normal 0 0 0", "outer loop"))
        lines.extend("vertex {:g} {:g} {:g}".format(*_CORNERS[index]) for index in face)
        lines.extend(("endloop", "endfacet"))
    return ("\n".join([*lines, "endsolid cube"]) + "\n").encode("ascii")


class CadMeshTests(unittest.TestCase):
    def _require_gmsh(self):
        try:
            command = _gmsh_command()
        except CadMeshError as error:
            self.skipTest(f"Gmsh is unavailable: {error}")
        if not command:
            self.skipTest("Gmsh is unavailable")
        return list(command)

    def _check_cube(self, mesh, length):
        self.assertGreater(len(mesh.tetrahedra), 0)
        self.assertEqual(mesh.tetrahedra.shape[1], 4)
        np.testing.assert_allclose(mesh.nodes.min(axis=0), [0, 0, 0], atol=1e-7)
        np.testing.assert_allclose(mesh.nodes.max(axis=0), [length] * 3, atol=1e-7)
        points = mesh.nodes[mesh.tetrahedra]
        volume = abs(np.linalg.det(points[:, 1:] - points[:, :1])).sum() / 6
        self.assertAlmostEqual(volume, length**3, delta=length**3 * 1e-6)

        face_uses = Counter(tuple(sorted(face)) for cell in mesh.tetrahedra for face in combinations(cell, 3))
        exterior = {face for face, count in face_uses.items() if count == 1}
        selected = [tuple(sorted(face)) for face in mesh.triangles]
        self.assertEqual(len(selected), len(set(selected)))
        self.assertEqual(set(selected), exterior)
        self.assertEqual(len(mesh.patch_ids), len(mesh.triangles))
        self.assertGreaterEqual(len(np.unique(mesh.patch_ids)), 6)
        # Each CAD group on a cube belongs to a single planar boundary face.
        for patch in np.unique(mesh.patch_ids):
            coordinates = mesh.nodes[mesh.triangles[mesh.patch_ids == patch]].reshape(-1, 3)
            self.assertTrue(np.any(np.ptp(coordinates, axis=0) < 1e-7))

    def test_ascii_and_binary_stl_make_finite_element_meshes(self):
        self._require_gmsh()
        for binary, scale in ((False, 1.0), (True, 2.0)):
            with self.subTest(binary=binary, scale=scale):
                mesh = generate_mesh(_cube_stl(binary=binary), ".stl", 5 * scale, stl_scale=scale)
                self._check_cube(mesh, 10 * scale)
                self.assertEqual(len(mesh.triangles), len(_TRIANGLES))

    def test_stl_size_does_not_retessellate_the_exterior(self):
        self._require_gmsh()
        facets = _CORNERS[np.asarray(_TRIANGLES)]
        a, b, c = np.moveaxis(facets, 1, 0)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        source = np.concatenate((np.stack((a, ab, ca), axis=1), np.stack((ab, b, bc), axis=1),
                                 np.stack((ca, bc, c), axis=1), np.stack((ab, bc, ca), axis=1)))
        records = [struct.pack("<12fH", 0, 0, 0, *face.ravel(), 0) for face in source]
        payload = b"synthetic subdivided cube".ljust(80, b"\0") + struct.pack("<I", len(source)) + b"".join(records)

        def facet_keys(triangles):
            return {tuple(sorted(map(tuple, face))) for face in triangles}

        for size in (2.0, 5555.0):
            with self.subTest(size=size):
                mesh = generate_mesh(payload, ".stl", size)
                self._check_cube(mesh, 10)
                self.assertEqual(facet_keys(mesh.nodes[mesh.triangles]), facet_keys(source))

    def test_stl_recovers_from_missing_mesh_node_with_same_facets(self):
        self._require_gmsh()
        launch = cad_mesh._launch_gmsh
        attempts = []

        def run(directory, timeout):
            script = (directory / "mesh.geo").read_text(encoding="ascii")
            payload = (directory / "part.stl").read_bytes()
            triangles = np.frombuffer(payload, dtype=cad_mesh._STL_RECORD, offset=84)["vertices"]
            attempts.append((directory, timeout, "ClassifySurfaces" in script, triangles))
            path = launch(directory, timeout)
            if len(attempts) == 1:
                lines = path.read_text(encoding="ascii").splitlines()
                start, count = cad_mesh._msh_section(lines, "Elements")
                for index in range(start, start + count):
                    fields = lines[index].split()
                    if fields[1] == "4":
                        lines[index] = " ".join([*fields[:-1], "0"])
                        break
                path.write_text("\n".join(lines) + "\n", encoding="ascii")
            return path

        with patch.object(cad_mesh, "_launch_gmsh", side_effect=run), self.assertLogs("cad_mesh", level="WARNING") as logs:
            mesh = generate_mesh(_cube_stl(binary=True), ".stl", 5)
        self.assertEqual([attempt[2] for attempt in attempts], [True, False])
        self.assertNotEqual(attempts[0][0], attempts[1][0])
        self.assertLess(attempts[1][1], attempts[0][1])
        np.testing.assert_array_equal(attempts[1][3], attempts[0][3][..., (2, 0, 1)])
        self.assertIn("element references a missing node", logs.output[0])
        self._check_cube(mesh, 10)
        self.assertEqual(len(np.unique(mesh.patch_ids)), 6)
        expected = {tuple(sorted(map(tuple, _CORNERS[list(face)]))) for face in _TRIANGLES}
        self.assertEqual({tuple(sorted(map(tuple, face))) for face in mesh.nodes[mesh.triangles]}, expected)

    def test_step_retains_dimensions_and_boundary_patches(self):
        command = self._require_gmsh()
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            recipe = root / "block.geo"
            recipe.write_text('SetFactory("OpenCASCADE");\nBox(1) = {0,0,0,10,10,10};\nSave "block.step";\n',
                              encoding="ascii")
            generation = subprocess.run([*command, str(recipe), "-0", "-v", "2"], cwd=root,
                                        capture_output=True, timeout=30, check=False)
            self.assertEqual(generation.returncode, 0, generation.stderr.decode(errors="replace"))
            source = (root / "block.step").read_bytes()
            mesh = generate_mesh(source, ".STEP", 5)
        self._check_cube(mesh, 10)
        # Select opposite faces by their actual coordinates, then run the same
        # serialized analysis the PC worker consumes. Uniaxial traction gives
        # a constant 1 MPa stress and ux = X/E for a material with nu = 0.
        coordinates = mesh.nodes[mesh.triangles, 0]
        fixed = np.unique(mesh.patch_ids[np.isclose(coordinates, 0).all(axis=1)]).tolist()
        loaded = np.unique(mesh.patch_ids[np.isclose(coordinates, 10).all(axis=1)]).tolist()
        for order in (1, 2):
            with self.subTest(order=order):
                assigned = assign_patches(mesh, fixed, loaded, order, "Generated STEP cube")
                job = make_job(assigned, 1000.0, 0.0, [100.0, 0.0, 0.0])
                result = parse_result(solve_job(job), job_fingerprint(job), assigned)
                np.testing.assert_allclose(result.displacement_mm[:, 0], assigned.nodes[:, 0] / 1000, atol=1e-10)
                np.testing.assert_allclose(result.displacement_mm[:, 1:], 0, atol=1e-10)
                np.testing.assert_allclose(result.von_mises_mpa, 1, atol=1e-9)
                np.testing.assert_allclose(result.reaction_n, [-100, 0, 0], atol=1e-7)

    def test_open_stl_is_rejected(self):
        self._require_gmsh()
        with self.assertRaises(CadMeshError):
            generate_mesh(_cube_stl(closed=False), ".stl", 5)


if __name__ == "__main__":
    unittest.main()

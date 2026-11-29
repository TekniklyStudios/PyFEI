"""Verify exact exterior assignments and independent physical boundary loads."""

from pathlib import Path
import unittest

import numpy as np

from cad_assign import corner_faces, face_assignment_ids, set_mesh_faces
from compute_protocol import job_fingerprint, make_job, parse_result, solve_job
from pyfea_solver import Environment, Temperature, boundary_face_groups, make_demo, solve
from tet10 import promote_mesh, solve_tet10
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class FaceBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.linear = make_demo("Cantilever", 1)
        self.quadratic = promote_mesh(self.linear)

    def test_only_the_selected_pressure_triangle_counts(self):
        for mesh, solver in ((self.linear, solve), (self.quadratic, solve_tet10)):
            with self.subTest(order=mesh.tetrahedra.shape[1]):
                faces = corner_faces(mesh)
                fixed, tip = face_assignment_ids(mesh)
                index = int(np.flatnonzero((mesh.nodes[faces, 2] == 12).all(axis=1))[0])
                example = set_mesh_faces(mesh, fixed, (index,))
                vertices = mesh.nodes[faces[tip[0]]]
                area = np.linalg.norm(np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])) / 2
                environment = Environment(pressure_kpa=100.0, pressure_faces=(tip[0],))
                direct = solver(example, 1000.0, 0.0, [0.0, 20.0, 0.0], environment=environment)
                job = make_job(example, 1000.0, 0.0, [0.0, 20.0, 0.0], environment=environment)
                worker = parse_result(solve_job(job), job_fingerprint(job), example)
                np.testing.assert_allclose(worker.reaction_n, [0.1 * area, -20.0, 0.0], atol=1e-9)
                np.testing.assert_allclose(worker.displacement_mm, direct.displacement_mm, atol=1e-13)
                np.testing.assert_allclose(worker.max_principal_stress_mpa, direct.max_principal_stress_mpa, atol=1e-12)
                self.assertEqual(job["mesh"]["load_face_ids"], [index])
                self.assertTrue(set(example.fixed_nodes).intersection(example.load_nodes))

    def test_face_temperature_correctly_halves_mean_axial_expansion(self):
        for mesh, solver in ((self.linear, solve), (self.quadratic, solve_tet10)):
            with self.subTest(order=mesh.tetrahedra.shape[1]):
                fixed, tip = face_assignment_ids(mesh)
                example = set_mesh_faces(mesh, fixed, ())
                environment = Environment(temperature=Temperature(20.0, 80.0, 23.0, tip, fixed))
                direct = solver(example, 1000.0, 0.0, [0.0, 0.0, 0.0], environment=environment)
                expected = 23e-6 * (80.0 - 20.0) * 100.0 / 2
                probe = boundary_face_groups(example)[list(tip), -1, :]
                self.assertAlmostEqual(direct.displacement_mm[probe, 0].mean(), expected, places=10)
                np.testing.assert_allclose(direct.reaction_n, 0.0, atol=1e-9)
                job = make_job(example, 1000.0, 0.0, [0.0, 0.0, 0.0], environment=environment)
                worker = parse_result(solve_job(job), job_fingerprint(job), example)
                np.testing.assert_allclose(worker.displacement_mm, direct.displacement_mm, atol=1e-13)

    def test_temperature_rejects_ambiguous_or_empty_regions(self):
        fixed, tip = face_assignment_ids(self.linear)
        for specimen, reference, message in (((), fixed, "at least one specimen"),
                                              (tip, (), "at least one reference"),
                                              (fixed, fixed, "share mesh nodes")):
            with self.subTest(specimen=specimen, reference=reference):
                environment = Environment(temperature=Temperature(20.0, 80.0, 23.0, specimen, reference))
                with self.assertRaisesRegex(ValueError, message):
                    solve(self.linear, 1000.0, 0.0, [0.0, 0.0, 0.0], environment=environment)

    def test_exact_face_payload_rejects_wrong_nodes_and_out_of_range_pressure(self):
        fixed, loaded = face_assignment_ids(self.linear)
        example = set_mesh_faces(self.linear, fixed, loaded[:1])
        job = make_job(example, 1000.0, 0.0, [0, 0, 0])
        job["mesh"]["load_nodes"] = []
        with self.assertRaisesRegex(ValueError, "does not agree"):
            solve_job(job)
        environment = Environment(pressure_kpa=100.0, pressure_faces=(len(example.boundary_faces),))
        job = make_job(example, 1000.0, 0.0, [0, 0, 0], environment=environment)
        with self.assertRaisesRegex(ValueError, "outside the current exterior"):
            solve_job(job)


class FaceBoundaryInterfaceTests(unittest.TestCase):
    def test_browser_triangle_force_and_temperature_regions_reach_run(self):
        page = AppTest.from_file(str(APP), default_timeout=30).run()

        def widget(group, label):
            return next(control for control in getattr(page, group) if control.label == label)

        widget("selectbox", "Example geometry").set_value("Cantilever").run()
        widget("checkbox", "Customize fixed and loaded surfaces").check().run()
        self.assertFalse(page.exception)
        loaded = widget("multiselect", "Loaded surfaces")
        old_tip = loaded.value[0]
        old_base = widget("multiselect", "Fixed surfaces").value[0]
        loaded.set_value([])
        widget("checkbox", "Pick individual triangles for force").check().run()
        self.assertTrue(widget("button", "Run analysis").disabled)
        triangles = widget("multiselect", "Force triangles")
        triangles.set_value([0]).run()
        self.assertFalse(widget("button", "Run analysis").disabled)

        page.number_input(key="environment_pressure_kpa").set_value(25.0)
        page.checkbox(key="temperature_enabled").check().run()
        widget("checkbox", "Choose separate pressure surfaces").check()
        widget("radio", "Temperature application").set_value("Selected faces").run()
        widget("multiselect", "Pressure surfaces").set_value([old_tip])
        widget("multiselect", "Specimen temperature surfaces").set_value([old_tip])
        widget("multiselect", "Reference temperature surfaces").set_value([old_base])
        page.number_input(key="temperature_specimen_c").set_value(80.0)
        widget("button", "Run analysis").click().run()
        self.assertFalse(page.exception)
        self.assertFalse(page.error)
        inputs, result = page.session_state["accepted_run"]
        self.assertEqual(inputs.environment.temperature.specimen_c, 80.0)
        self.assertTrue(inputs.environment.temperature.specimen_faces)
        self.assertTrue(inputs.environment.temperature.reference_faces)
        self.assertTrue(inputs.environment.pressure_faces)
        np.testing.assert_allclose(result.reaction_n, [7.2, 0.0, 100.0], atol=1e-8)


if __name__ == "__main__":
    unittest.main()

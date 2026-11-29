"""Exercise the Streamlit analysis workflow without a browser server."""

from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from compute_broker import SqliteBroker
from compute_protocol import solve_job


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class StreamlitInterfaceTests(unittest.TestCase):
    def test_solve_switch_field_and_invalidate_result_on_force_change(self):
        page = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.get("plotly_chart")), 1)
        self.assertEqual(len(page.metric), 0)

        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[2].value, "100 N")
        self.assertEqual(len(page.get("download_button")), 3)

        field = next(widget for widget in page.selectbox if widget.label == "View field")
        field.set_value("von Mises stress").run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.metric), 3)

        force = next(widget for widget in page.number_input if widget.label == "Fz (N)")
        force.set_value(-200.0).run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.metric), 0)
        self.assertEqual(len(page.get("download_button")), 0)

        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[2].value, "200 N")

    def test_upload_mode_requires_a_mesh_before_solving(self):
        page = AppTest.from_file(str(APP), default_timeout=30).run()
        next(widget for widget in page.radio if widget.label == "Mesh source").set_value("Upload mesh JSON").run()
        self.assertFalse(page.exception)
        self.assertTrue(page.button[0].disabled)
        self.assertEqual(len(page.get("file_uploader")), 1)

    def test_cad_upload_requires_explicit_surface_assignments(self):
        from test_cad_assign import cantilever_cad

        page = AppTest.from_file(str(APP), default_timeout=30).run()
        next(widget for widget in page.radio if widget.label == "Mesh source").set_value("Upload CAD").run()
        self.assertFalse(page.exception)
        self.assertTrue(next(w for w in page.button if w.label == "Run analysis").disabled)
        page.file_uploader[0].upload("test.step", b"synthetic STEP upload").run()
        with patch("cad_mesh.generate_mesh", return_value=cantilever_cad()) as convert:
            next(w for w in page.button if w.label == "Generate mesh").click().run()
        convert.assert_called_once_with(b"synthetic STEP upload", ".step", 5.0, stl_scale=1.0)
        self.assertFalse(page.exception)
        self.assertEqual(len(page.get("plotly_chart")), 1)
        self.assertTrue(next(w for w in page.button if w.label == "Run analysis").disabled)

        next(w for w in page.multiselect if w.label == "Fixed surfaces").set_value([10])
        next(w for w in page.multiselect if w.label == "Loaded surfaces").set_value([20]).run()
        self.assertFalse(page.exception)
        run = next(w for w in page.button if w.label == "Run analysis")
        self.assertFalse(run.disabled)
        run.click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[2].value, "100 N")

    def test_tet10_example_runs_on_website(self):
        page = AppTest.from_file(str(APP), default_timeout=30).run()
        page.radio(key="element_order").set_value("Tet10").run()
        self.assertFalse(page.exception)
        self.assertFalse(page.button[0].disabled)
        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[2].value, "100 N")

    def test_environment_updates_the_solve_and_invalidates_a_previous_result(self):
        page = AppTest.from_file(str(APP), default_timeout=30).run()
        next(widget for widget in page.selectbox if widget.label == "Example geometry").select("Cantilever")
        next(widget for widget in page.number_input if widget.label == "Fz (N)").set_value(0.0).run()
        page.number_input(key="environment_pressure_kpa").set_value(100.0).run()
        next(button for button in page.button if button.label == "Run analysis").click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[2].value, "28.8 N")
        self.assertAlmostEqual(page.session_state["accepted_run"][1].reaction_n[0], 28.8)

        page.selectbox(key="gravity_mode").select("Custom").run()
        self.assertFalse(page.exception)
        self.assertFalse(page.metric)
        page.number_input(key="gravity_x").set_value(15.0)
        page.number_input(key="gravity_z").set_value(0.0).run()
        next(button for button in page.button if button.label == "Run analysis").click().run()
        self.assertFalse(page.exception)
        inputs, result = page.session_state["accepted_run"]
        self.assertEqual(inputs.environment.gravity_m_s2, (15.0, 0.0, 0.0))
        self.assertAlmostEqual(result.reaction_n[0], 28.8 - 2700 * 100 * 24 * 12 * 1e-9 * 15)

    def test_temperature_drives_expansion_and_is_tracked_with_the_result(self):
        page = AppTest.from_file(str(APP), default_timeout=30).run()
        next(widget for widget in page.selectbox if widget.label == "Example geometry").select("Cantilever")
        next(widget for widget in page.number_input if widget.label == "Fz (N)").set_value(0.0)
        page.checkbox(key="temperature_enabled").check().run()
        page.number_input(key="temperature_specimen_c").set_value(55.0)
        next(button for button in page.button if button.label == "Run analysis").click().run()
        self.assertFalse(page.exception)
        inputs, result = page.session_state["accepted_run"]
        self.assertEqual(inputs.environment.temperature.specimen_c, 55.0)
        self.assertEqual(inputs.environment.temperature.expansion_um_per_m_c, 23.0)
        self.assertGreater(result.max_displacement_mm, 0.05)
        self.assertGreater(result.max_von_mises_mpa, 0.0)
        self.assertEqual(len(page.get("iframe")), 1)

        page.number_input(key="temperature_reference_c").set_value(25.0).run()
        self.assertFalse(page.exception)
        self.assertFalse(page.metric)
        self.assertFalse(page.get("iframe"))

    def test_local_queue_delivers_verified_results_to_the_viewer(self):
        with TemporaryDirectory() as folder:
            database = Path(folder) / "queue.sqlite3"
            broker = SqliteBroker(database)
            broker.heartbeat()
            with patch.dict(os.environ, {"PYFEI_COMPUTE_DB": str(database)}):
                page = AppTest.from_file(str(APP), default_timeout=30).run()
                self.assertFalse(page.exception)
                self.assertEqual(page.radio(key="compute_target").value, "Your computer")
                run = next(button for button in page.button if button.label == "Run analysis")
                run.click().run()
                self.assertFalse(page.exception)
                self.assertEqual(len(page.metric), 0)
                claimed = broker.claim()
                self.assertIsNotNone(claimed)
                self.assertTrue(broker.complete(claimed["id"], claimed["token"], result=solve_job(claimed["job"])))
                page.run()
                self.assertFalse(page.exception)
                self.assertEqual(page.metric[2].value, "100 N")

    def test_remote_pc_compute_stays_locked_without_the_access_code(self):
        config = {"PYFEI_COMPUTE_URL": "https://exampleproject.supabase.co",
                  "PYFEI_COMPUTE_KEY": "unused-test-key",
                  "PYFEI_COMPUTE_ACCESS_CODE": "private-test-access-12345"}
        with patch.dict(os.environ, config):
            page = AppTest.from_file(str(APP), default_timeout=30).run()
            page.radio(key="compute_target").set_value("Your computer").run()
            self.assertFalse(page.exception)
            self.assertTrue(next(button for button in page.button if button.label == "Run analysis").disabled)
            page.text_input(key="compute_passphrase").set_value("wrong")
            next(button for button in page.button if button.label == "Unlock PC compute").click().run()
            self.assertFalse(page.exception)
            self.assertTrue(next(button for button in page.button if button.label == "Run analysis").disabled)


if __name__ == "__main__":
    unittest.main()

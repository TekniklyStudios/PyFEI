"""Exercise the Streamlit analysis workflow without a browser server."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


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

        field = next(widget for widget in page.radio if widget.label == "View field")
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
        next(widget for widget in page.radio if widget.label == "Mesh source").set_value("Upload Tet4 JSON").run()
        self.assertFalse(page.exception)
        self.assertTrue(page.button[0].disabled)
        self.assertEqual(len(page.get("file_uploader")), 1)


if __name__ == "__main__":
    unittest.main()

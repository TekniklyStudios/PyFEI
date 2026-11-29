"""Check exact rendered face identity and assignment from the browser dropdown."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from boundary_picker import prepare_boundary_pick
from cad_view import MeshSelection, accept_boundary_hit


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class BoundaryPickerTests(unittest.TestCase):
    def test_reordered_color_traces_preserve_tet10_triangle_identity(self):
        faces = np.array([(0, 4, 6), (4, 1, 5), (6, 5, 2), (4, 5, 6),
                          (1, 7, 5), (7, 3, 8), (5, 8, 2), (7, 8, 5)])
        moved = faces[[5, 2, 7, 1]][:, [1, 2, 0]]
        figure = go.Figure(go.Mesh3d(i=moved[:, 0], j=moved[:, 1], k=moved[:, 2], color="#49cfc7"))
        prepare_boundary_pick(figure, faces, 4)
        self.assertEqual(figure.data[0].meta["triangleIds"], [1, 0, 1, 0])
        self.assertEqual(list(figure.data[0].facecolor), ["#49cfc7"] * 4)

    def test_hit_changes_only_the_active_dropdown(self):
        selection = MeshSelection(None, None, "model", "active", np.array([1, 3, 3]), pick_enabled=True)
        widget_values = {}
        with patch("cad_view.st.session_state", widget_values):
            for invalid in (None, {"mesh": "obsolete", "triangle": 1}, {"mesh": "active", "triangle": True},
                            {"mesh": "active", "triangle": 3}, {"mesh": "active", "triangle": -1}):
                self.assertFalse(accept_boundary_hit(selection, invalid))
            self.assertEqual(widget_values, {})
            self.assertTrue(accept_boundary_hit(selection, {"mesh": "active", "triangle": 1}))
            self.assertEqual(widget_values, {"boundary-surface:active": 3})
            widget_values["boundary-by:active"] = "Triangle"
            self.assertTrue(accept_boundary_hit(selection, {"mesh": "active", "triangle": 0}))
            self.assertEqual(widget_values["boundary-triangle:active"], 0)

    def test_dropdown_highlight_can_assign_independent_pressure(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()

        def widget(kind, label):
            return next(value for value in getattr(app, kind) if value.label == label)

        widget("checkbox", "Customize fixed and loaded surfaces").check().run()
        self.assertFalse(app.exception)
        widget("radio", "Select by").set_value("Triangle").run()
        widget("selectbox", "Select triangle").select_index(1).run()
        widget("selectbox", "Assign to").set_value("Pressure").run()
        widget("button", "Assign selection").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(widget("checkbox", "Choose separate pressure surfaces").value)
        self.assertEqual(widget("multiselect", "Pressure triangles").value, [1])

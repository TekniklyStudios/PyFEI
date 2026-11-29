"""Check browser result contours, display units, and the elastic strength check."""

import json
from pathlib import Path
import unittest

import numpy as np
from streamlit.testing.v1 import AppTest

from browser_results import RESULT_FIELDS, UNIT_SYSTEMS, color_limits, contour, maximum_principal
from pyfea_solver import Result
from validation_presets import VALIDATION_PRESETS


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class BrowserResultsTests(unittest.TestCase):
    def test_signed_fields_principal_and_elastic_strain(self):
        np.testing.assert_allclose(maximum_principal(np.array([[0., 0., 0., 10., 0., 0.],
                                                                [-7., -5., -3., 0., 0., 0.]])), [10., -3.])
        units = UNIT_SYSTEMS["Metric (mm, N, MPa)"]
        displacement = np.array([[0., 2., 0.], [-1., 0., -3.]])
        result = Result(displacement, np.array([20.]), np.array([[20., 0., 0., 0., 0., 0.]]), np.zeros(3), 0.)
        values, mode, name, signed = contour("X displacement", result, 1000., units, displacement, [0])
        self.assertEqual((mode, name, signed), ("vertex", "mm", True))
        self.assertEqual(color_limits(values, signed), (-1., 1., -1., 0.))
        values, mode, name, signed = contour("Equivalent elastic strain", result, 1000., units, displacement, [0])
        self.assertEqual((mode, name, signed), ("cell", "µε", False))
        np.testing.assert_allclose(values, [20_000.])

    def test_section_dropdown_units_and_strength_through_browser(self):
        page = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(page.exception)
        self.assertFalse(any("Teal marks fixed surfaces" in caption.value for caption in page.caption))
        next(w for w in page.button if w.label == "Run analysis").click().run()
        fields = next(w for w in page.selectbox if w.label == "View field")
        self.assertEqual(fields.options, ["Setup", *RESULT_FIELDS])
        fields.select("X displacement").run()
        next(w for w in page.selectbox if w.label == "Display units").select("US customary (in, lbf, psi)")
        next(w for w in page.selectbox if w.label == "View geometry").select("Cross-section").run()
        self.assertFalse(page.exception)
        self.assertTrue(page.metric[0].value.endswith(" in"))
        self.assertTrue(page.metric[1].value.endswith(" psi"))
        player, = page.get("iframe")
        settings = player.proto.srcdoc.split("const settings = ", 1)[1]
        coordinates = json.JSONDecoder().raw_decode(settings)[0]["nodes"]
        np.testing.assert_allclose(coordinates[0], 50.0 / 25.4)
        next(w for w in page.selectbox if w.label == "Compare stress with").select("Yield strength (von Mises)").run()
        next(w for w in page.number_input if w.label == "Material limit (psi)").set_value(1.0).run()
        self.assertTrue(any("Stress exceeds yield strength" in error.value for error in page.error))
        next(w for w in page.selectbox if w.label == "Display units").select("Metric (mm, N, MPa)").run()
        limit = next(w for w in page.number_input if w.label == "Material limit (MPa)")
        self.assertAlmostEqual(limit.value, 1 / 145.0377377302092)
        self.assertFalse(page.exception)

    def test_validation_preset_describes_and_solves_the_selected_case(self):
        page = AppTest.from_file(str(APP), default_timeout=30).run()
        page.radio(key="workflow").set_value("Validation presets").run()
        chooser = page.selectbox(key="validation_preset")
        self.assertEqual(chooser.options, list(VALIDATION_PRESETS))
        chooser.select("Fully restrained uniaxial expansion").run()
        self.assertFalse(page.exception)
        self.assertTrue(page.get("popover"))
        self.assertTrue(any(r"-E\alpha" in formula.body for formula in page.get("latex")))
        next(w for w in page.button if w.label == "Run analysis").click().run()
        self.assertFalse(page.exception)
        self.assertTrue(page.table)
        report = page.table[0].value
        self.assertEqual(report["Quantity"].tolist(), ["End extension", "Mean axial stress"])

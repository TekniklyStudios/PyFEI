"""Verify the replay is tied to a completed solve and its selected result field."""

import json
from pathlib import Path
import unittest

import numpy as np
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def player_config(page):
    player, = page.get("iframe")
    assert player.proto.alt == "3D analysis result playback"
    settings = player.proto.srcdoc.split("const settings = ", 1)[1]
    return json.JSONDecoder().raw_decode(settings)[0]


class ResultPlaybackTests(unittest.TestCase):
    def test_new_result_replays_and_field_changes_keep_the_full_result(self):
        page = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(page.get("iframe"))
        next(button for button in page.button if button.label == "Run analysis").click().run()
        self.assertFalse(page.exception)

        config = player_config(page)
        _, result = page.session_state["accepted_run"]
        self.assertTrue(config["autoplay"])
        self.assertTrue(config["edges"])
        scale = next(w.value for w in page.slider if w.label == "Displayed deformation scale")
        np.testing.assert_allclose(np.array(config["offsets"]).T, scale * result.displacement_mm)
        np.testing.assert_allclose(config["intensity"], np.linalg.norm(result.displacement_mm, axis=1))

        next(w for w in page.selectbox if w.label == "View field").set_value("von Mises stress").run()
        self.assertFalse(page.exception)
        stress = player_config(page)
        self.assertFalse(stress["autoplay"])
        self.assertGreater(max(stress["intensity"]), 0.0)

        next(w for w in page.checkbox if w.label == "Show mesh edges").uncheck().run()
        self.assertEqual(player_config(page)["edges"], [])

        next(w for w in page.number_input if w.label == "Fz (N)").set_value(-125.0).run()
        self.assertFalse(page.get("iframe"))


if __name__ == "__main__":
    unittest.main()

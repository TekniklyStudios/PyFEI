"""Cover a browser rerun after deployment has replaced the app's source files."""

from pathlib import Path
import subprocess
import sys
from textwrap import dedent
import unittest


APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class StartupTests(unittest.TestCase):
    def _run_in_subprocess(self, script, *arguments):
        process = subprocess.run(
            [sys.executable, "-c", dedent(script), str(APP), *arguments], capture_output=True, text=True, timeout=45,
        )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    def _check_startup(self, *stale_names):
        # Simulate earlier children of the Streamlit process without altering
        # sys.modules in the process that runs the rest of the test suite.
        self._run_in_subprocess("""\
            import importlib
            from importlib.util import module_from_spec, spec_from_file_location
            from pathlib import Path
            import sys
            from types import ModuleType

            from streamlit.testing.v1 import AppTest

            app_path = Path(sys.argv[1])
            sys.path.insert(0, str(app_path.parent))
            stale_names = sys.argv[2:]
            if "pyfea_solver" not in stale_names:
                importlib.import_module("pyfea_solver")
            unrelated = ModuleType("unrelated")
            unrelated.__file__ = str(app_path.with_name("unrelated.py"))
            sys.modules["unrelated"] = unrelated
            for name in stale_names:
                # The cached import points at the same pathname as the new
                # source, but its exports are from before the new entrypoint.
                spec = spec_from_file_location(name, app_path.with_name(f"{name}.py"))
                sys.modules[name] = module_from_spec(spec)

            app = AppTest.from_file(str(app_path), default_timeout=20).run()
            if app.exception:
                raise RuntimeError(app.exception[0].message)

            app.radio(key="element_order").set_value("Tet10").run()
            next(button for button in app.button if button.label == "Run analysis").click().run()
            if app.exception:
                raise RuntimeError(app.exception[0].message)
            if app.metric[2].value != "100 N" or len(app.get("iframe")) != 1:
                raise RuntimeError("The browser did not solve and display the Tet10 example.")
            if sys.modules.get("unrelated") is not unrelated:
                raise RuntimeError("Startup replaced an unrelated module.")
            """, *stale_names)

    def test_browser_runs_with_earlier_flat_imports_cached(self):
        self._check_startup("pyfea_solver", "tet10", "cad_assign", "cad_view", "compute_protocol")

    def test_browser_runs_with_current_solver_and_earlier_view_cached(self):
        self._check_startup("cad_view", "compute_protocol")

    def test_source_revision_reloads_once_and_keeps_transitive_types_consistent(self):
        self._run_in_subprocess("""\
            from pathlib import Path
            import sys
            from unittest.mock import patch

            sys.path.insert(0, str(Path(sys.argv[1]).parent))
            from pyfei_startup import workbench_imports

            def load_pair():
                with workbench_imports():
                    import cad_assign
                    import pyfea_solver
                assert cad_assign.Mesh is pyfea_solver.Mesh
                return pyfea_solver, cad_assign

            first = load_pair()
            with patch("pyfei_startup._source_revision", return_value=((1, 1),)):
                second = load_pair()
                assert all(old is not new for old, new in zip(first, second))
                assert load_pair() == second
            """)

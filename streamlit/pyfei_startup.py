"""Keep the workbench imports consistent during a hosted source update."""

from contextlib import contextmanager
from importlib import invalidate_caches
from inspect import signature
from pathlib import Path
import sys
from threading import RLock


_APP_DIR = Path(__file__).resolve().parent
_MODULES = (
    "boundary_picker", "browser_results", "cad_assign", "cad_mesh", "cad_view", "compute_broker",
    "compute_protocol", "cutaway_view", "pyfea_solver", "result_playback", "section_view", "tet10",
    "validation_controls", "validation_presets",
)
_SOURCE_FILES = tuple(_APP_DIR / f"{name}.py" for name in _MODULES) + (
    _APP_DIR / "boundary_picker.js", _APP_DIR / "result_playback.js",
)
# A process upgraded from before this guard may already hold the old modules.
_REQUIRED = {
    "pyfea_solver": ("_maximum_principal", "boundary_face_groups"),
    "tet10": ("_temperature_face_factors",),
    "cad_assign": ("set_mesh_faces",),
    "cad_view": ("accept_boundary_hit", "customize_mesh_selection"),
    "compute_protocol": ("_face_indices", "environment_payload", "parse_result"),
    "result_playback": ("playback_html",),
    "validation_presets": ("validation_defaults",),
}
_lock = RLock()
_revision = None


def _source_revision():
    return tuple((stat.st_mtime_ns, stat.st_size) for stat in (path.stat() for path in _SOURCE_FILES))


def _loaded_workbench_modules():
    for name in _MODULES:
        module = sys.modules.get(name)
        filename = getattr(module, "__file__", None)
        if filename and Path(filename).resolve().parent == _APP_DIR:
            yield name, module


def _has_legacy_imports(loaded):
    if any(name in loaded and any(not hasattr(loaded[name], attr) for attr in names)
           for name, names in _REQUIRED.items()):
        return True
    playback = loaded.get("result_playback")
    return playback is not None and "bounds" not in signature(playback.playback_html).parameters


@contextmanager
def workbench_imports():
    """Drop the old app modules together before binding imports from new files."""
    global _revision
    with _lock:
        revision = _source_revision()
        if revision != _revision:
            loaded = dict(_loaded_workbench_modules())
            if _revision is not None or _has_legacy_imports(loaded):
                for name in loaded:
                    sys.modules.pop(name, None)
                invalidate_caches()
        yield
        _revision = revision

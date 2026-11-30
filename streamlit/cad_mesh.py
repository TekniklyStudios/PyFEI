"""Import a closed STL surface or STEP solid using an installed Gmsh executable.

The subprocess receives a fixed script and a geometry file under a fixed name.
The browser never executes an uploaded file as a Gmsh script. The result is a
validated Tet4 mesh with selectable exterior surface patches.
"""

from dataclasses import dataclass, replace
import logging
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from time import monotonic

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from pyfea_solver import MAX_ELEMENTS, MAX_NODES, _boundary


CAD_EXTENSIONS = (".stl", ".step", ".stp")
MAX_CAD_BYTES = 4 * 1024**2
MAX_STL_TRIANGLES = 20_000
CAD_TIMEOUT_SECONDS = 25
MAX_OUTPUT_BYTES = 8 * 1024**2
_MESHER = threading.BoundedSemaphore(1)
_LOG = logging.getLogger(__name__)
_STL_RECORD = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
_VERTEX = re.compile(r"\s*vertex\s+(\S+)\s+(\S+)\s+(\S+)\s*", re.IGNORECASE)


class CadMeshError(ValueError):
    """The uploaded part could not be converted to a solve mesh."""


class _InvalidVolumeMesh(CadMeshError):
    """A validated shell still needs a successful volume fill."""


class _MeshReadError(_InvalidVolumeMesh):
    """Distinguish unreadable output from a valid mesh that exceeds browser limits."""

    def __init__(self, stage: str):
        super().__init__(f"The mesher returned an unreadable volume mesh ({stage}). "
                         "Try a STEP export or upload a mesh JSON.")


@dataclass(frozen=True)
class CadMesh:
    """CAD tetrahedra, exterior triangles, and one surface tag per triangle."""

    nodes: np.ndarray
    tetrahedra: np.ndarray
    triangles: np.ndarray
    patch_ids: np.ndarray
    name: str


def _gmsh_command() -> list[str]:
    """Use an installed executable or the current Python environment's Gmsh entry point."""
    executable = shutil.which("gmsh.exe" if os.name == "nt" else "gmsh")
    if executable:
        return [str(Path(executable).resolve())]
    entrypoint = Path(sys.executable).with_name("gmsh")
    if entrypoint.is_file():
        return [sys.executable, "-I", "-B", str(entrypoint)]
    raise CadMeshError("CAD meshing needs Gmsh installed on the computer running the website.")


def _ascii_stl(payload: bytes) -> np.ndarray:
    try:
        lines = [line.strip() for line in payload.decode("ascii").splitlines() if line.strip()]
    except UnicodeError as error:
        raise CadMeshError("The upload is not a valid ASCII or binary STL file.") from error
    if (not lines or lines[0].split(maxsplit=1)[0].lower() != "solid"
            or lines[-1].split(maxsplit=1)[0].lower() != "endsolid"
            or (len(lines) - 2) % 7):
        raise CadMeshError("STL needs complete triangle facets in ASCII or binary format.")
    if not 4 <= (len(lines) - 2) // 7 <= MAX_STL_TRIANGLES:
        raise CadMeshError(f"Use an STL with 4 to {MAX_STL_TRIANGLES:,} surface triangles.")
    facets = []
    for i in range(1, len(lines) - 1, 7):
        if (lines[i].lower().split()[:2] != ["facet", "normal"] or lines[i + 1].lower().split() != ["outer", "loop"]
                or lines[i + 5].lower() != "endloop" or lines[i + 6].lower() != "endfacet"):
            raise CadMeshError("STL needs complete triangle facets in ASCII or binary format.")
        vertices = [_VERTEX.fullmatch(line) for line in lines[i + 2 : i + 5]]
        if not all(vertices):
            raise CadMeshError("An STL facet has invalid vertex coordinates.")
        try:
            facets.append([[float(value) for value in vertex.groups()] for vertex in vertices])
        except (ValueError, OverflowError) as error:
            raise CadMeshError("An STL facet has invalid vertex coordinates.") from error
    return np.asarray(facets, dtype=np.float64)


def _checked_stl(payload: bytes, scale: float) -> tuple[bytes, float, float]:
    """Validate and scale a single watertight shell, then encode a binary STL."""
    count = struct.unpack_from("<I", payload, 80)[0] if len(payload) >= 84 else 0
    if count and len(payload) == 84 + 50 * count:
        if not 4 <= count <= MAX_STL_TRIANGLES:
            raise CadMeshError(f"Use an STL with 4 to {MAX_STL_TRIANGLES:,} surface triangles.")
        raw = np.frombuffer(payload, dtype=_STL_RECORD, offset=84)["vertices"].astype(np.float64)
    else:
        raw = _ascii_stl(payload)
    with np.errstate(over="ignore", invalid="ignore"):
        raw *= scale
    if not np.isfinite(raw).all() or np.max(np.abs(raw)) > 1.0e7:
        raise CadMeshError("STL vertices must have finite coordinates within ±10,000,000 mm after scaling.")

    # The STL representation used by the mesher has float32 vertices. Verify
    # topology on those stored coordinates so conversion cannot hide collapse.
    raw = raw.astype(np.float32).astype(np.float64)
    points, indices = np.unique(raw.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    normal = np.cross(raw[:, 1] - raw[:, 0], raw[:, 2] - raw[:, 0])
    area = np.linalg.norm(normal, axis=1)
    if np.any(area <= 0):
        raise CadMeshError("STL has collapsed triangle facets. Repair its surface before uploading.")
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, groups, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(counts != 2):
        raise CadMeshError("STL must be watertight. An open seam or nonmanifold edge was found.")
    pairs = np.argsort(groups, kind="stable").reshape(-1, 2)
    winding = edges[:, 0] < edges[:, 1]
    if np.any(winding[pairs[:, 0]] == winding[pairs[:, 1]]):
        raise CadMeshError("STL triangle winding is inconsistent. Reorient it before uploading.")
    owners = np.repeat(np.arange(len(faces)), 3)[pairs]
    graph = sparse.coo_matrix((np.ones(len(owners)), (owners[:, 0], owners[:, 1])),
                              shape=(len(faces), len(faces))).tocsr()
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise CadMeshError("Upload one connected STL shell at a time.")

    extent = float(np.max(np.ptp(points, axis=0)))
    shifted = raw - points.mean(axis=0)
    volume = float(np.sum(np.einsum("ni,ni->n", shifted[:, 0], np.cross(shifted[:, 1], shifted[:, 2]))) / 6)
    if extent < 1e-6 or abs(volume) <= 1e-10 * extent**3:
        raise CadMeshError("The STL shell does not enclose a usable volume.")
    if volume < 0:
        raw = raw[:, (0, 2, 1)]
        normal = -normal
    output = np.zeros(len(raw), dtype=_STL_RECORD)
    output["vertices"] = raw
    output["normal"] = normal / area[:, None]
    return b"PyFEI normalized STL".ljust(80, b"\0") + struct.pack("<I", len(raw)) + output.tobytes(), extent, abs(volume)


def _check_step(payload: bytes) -> None:
    if (not payload.lstrip().startswith(b"ISO-10303-21;")
            or not payload.rstrip().endswith(b"END-ISO-10303-21;")):
        raise CadMeshError("STEP needs a complete ISO-10303-21 file. Export the solid again as STEP.")
    external_section = re.search(rb"(?im)^[ \t]*(?:REFERENCE|ANCHOR|SIGNATURE)[ \t\r\n]*;", payload)
    if external_section:
        raise CadMeshError("Upload a self-contained STEP without reference sections.")


def _geo_script(extension: str, size: float, *, classify_stl: bool = True) -> str:
    mesh_options = f"""
Mesh.CharacteristicLengthMin = {size:.17g};
Mesh.CharacteristicLengthMax = {size:.17g};
Mesh.CharacteristicLengthFromCurvature = 0;
Mesh.Algorithm3D = 1;
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 2.2;
Mesh.Binary = 0;
General.NumThreads = 1;
"""
    if extension == ".stl":
        # We already have the STL's boundary mesh. Classify sharp edges for
        # picking, without splitting patches for a new 2D remesh.
        geometry = 'Merge "part.stl";\n'
        if classify_stl:
            geometry += "ClassifySurfaces {40 * Pi / 180, 1, 0, Pi};\n"
        geometry += """
Surface Loop(1000000) = Surface{:};
Volume(1000000) = {1000000};
Mesh.MeshOnlyEmpty = 1;
"""
    else:
        geometry = """
SetFactory("OpenCASCADE");
Geometry.OCCTargetUnit = "MM";
Geometry.OCCImportLabels = 0;
imported() = ShapeFromFile("part.step");
"""
    mesh_commands = f"""
volumes() = Volume{{:}};
If (#volumes() != 1)
  Error("PYFEI:solid-count");
  Exit;
EndIf
box() = BoundingBox Volume{{volumes()}};
width = Max(Max(box(3) - box(0), box(4) - box(1)), box(5) - box(2));
If (width > 32 * {size:.17g})
  Error("PYFEI:mesh-size");
  Exit;
EndIf
Mesh 3;
Save "part.msh";
Exit;
"""
    return mesh_options + geometry + mesh_commands


def _launch_gmsh(directory: Path, timeout: float) -> Path:
    command = _gmsh_command() + ["mesh.geo", "-0", "-format", "msh2", "-nopopup", "-v", "2", "-nt", "1"]
    if sys.platform.startswith("linux"):
        # Apply Linux resource limits in a fresh process before replacing its
        # image, avoiding fork hooks in the threaded Streamlit process.
        limits = (
            "import os,resource,sys; "
            "resource.setrlimit(resource.RLIMIT_AS,(1342177280,1342177280)); "
            "resource.setrlimit(resource.RLIMIT_CPU,(23,23)); "
            "resource.setrlimit(resource.RLIMIT_FSIZE,(8388608,8388608)); "
            "os.execv(sys.argv[1],sys.argv[1:])"
        )
        command = [sys.executable, "-I", "-B", "-c", limits, *command]
    keys = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TMP", "TEMP", "LD_LIBRARY_PATH"}
    environment = {key: value for key, value in os.environ.items() if key.upper() in keys}
    environment.update(HOME=str(directory), USERPROFILE=str(directory), OMP_NUM_THREADS="1", LC_ALL="C")
    log = directory / "gmsh.log"
    try:
        with log.open("wb") as output:
            completed = subprocess.run(command, cwd=directory, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise CadMeshError("Meshing reached its time limit. Try a larger mesh size or simplify the part.") from error
    except OSError as error:
        raise CadMeshError("Gmsh could not start. Check the website's meshing installation.") from error
    with log.open("rb") as recorded:
        diagnostics = recorded.read(32 * 1024)
    if b"PYFEI:solid-count" in diagnostics:
        raise CadMeshError("The file must contain one closed solid. Export each body separately.")
    if b"PYFEI:mesh-size" in diagnostics:
        raise CadMeshError("Mesh size is too small for these dimensions. Increase it or verify the file's units.")
    path = directory / "part.msh"
    if completed.returncode or not path.is_file() or b"Error" in diagnostics:
        if b"libGLU" in diagnostics or b"shared librar" in diagnostics:
            raise CadMeshError("Gmsh is missing a native dependency on the website's host.")
        if b"overlapping facets" in diagnostics.lower():
            raise CadMeshError("Surface triangles overlap. Try a fresh STEP export or repair the intersecting faces in CAD.")
        if b"Assertion" in diagnostics and b"meshGRegionBoundaryRecovery" in diagnostics:
            raise _InvalidVolumeMesh("Gmsh stopped during volume meshing. Try a STEP export or upload a mesh JSON.")
        raise _InvalidVolumeMesh("Gmsh could not fill this solid. Check for open seams, overlaps, or very small features.")
    if path.stat().st_size > MAX_OUTPUT_BYTES:
        raise CadMeshError("The generated mesh is too large. Increase the mesh size or simplify the part.")
    return path


def _mesh_limit(message: str, *, stl: bool) -> CadMeshError:
    if stl:
        return CadMeshError(f"{message} Try a larger element size for the interior. If the count stays high, "
                            "export a coarser watertight STL or upload a STEP file.")
    return CadMeshError(f"{message} Increase the element size.")


def _msh_section(lines: list[str], name: str) -> tuple[int, int]:
    marker = lines.index(f"${name}")
    count = int(lines[marker + 1])
    start = marker + 2
    if count < 0 or lines[start + count] != f"$End{name}":
        raise ValueError("Incomplete MSH section.")
    return start, count


def _read_msh(path: Path, name: str, *, stl: bool = False) -> CadMesh:
    """Read the bounded ASCII MSH 2.2 output produced by our fixed script."""
    stage = "file encoding"
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        stage = "mesh format header"
        if lines[0] != "$MeshFormat" or lines[1].split() != ["2.2", "0", "8"] or lines[2] != "$EndMeshFormat":
            raise ValueError("Expected ASCII MSH 2.2.")
        stage = "node table"
        start, node_count = _msh_section(lines, "Nodes")
        if node_count < 4:
            raise CadMeshError("Meshing did not produce enough nodes to fill the solid.")
        if node_count > MAX_NODES:
            raise _mesh_limit(f"Generated mesh has {node_count:,} nodes. The limit is {MAX_NODES:,}.", stl=stl)
        records = [line.split() for line in lines[start : start + node_count]]
        node_ids = {int(fields[0]): index for index, fields in enumerate(records)}
        points = np.array([[float(value) for value in fields[1:]] for fields in records], dtype=np.float64)
        if len(node_ids) != node_count or points.shape != (node_count, 3) or not np.isfinite(points).all():
            raise CadMeshError("Meshing returned invalid coordinates.")
        stage = "element table"
        start, element_count = _msh_section(lines, "Elements")
        faces, cells, patch_ids = [], [], []
        for line in lines[start : start + element_count]:
            fields = list(map(int, line.split()))
            kind, tag_count = fields[1:3]
            if kind not in (2, 4):
                continue
            if tag_count < 2 or len(fields) != 3 + tag_count + (3 if kind == 2 else 4):
                raise ValueError("Invalid triangle or tetrahedron record.")
            nodes = [node_ids[tag] for tag in fields[3 + tag_count :]]
            if kind == 2:
                faces.append(nodes)
                patch_ids.append(fields[4])
            else:
                cells.append(nodes)
    except CadMeshError:
        raise
    except KeyError as error:
        raise _MeshReadError("element references a missing node") from error
    except (OSError, ValueError, IndexError, OverflowError) as error:
        raise _MeshReadError(stage) from error

    if len(cells) > MAX_ELEMENTS:
        raise _mesh_limit(f"Generated mesh has {len(cells):,} tetrahedra. The limit is {MAX_ELEMENTS:,}.", stl=stl)
    if not cells or not faces:
        raise _InvalidVolumeMesh("Meshing did not produce tetrahedra and a closed exterior.")
    tetrahedra = np.asarray(cells, dtype=np.int64)
    triangles = np.asarray(faces, dtype=np.int64)
    if tetrahedra.shape != (len(cells), 4) or triangles.shape != (len(faces), 3):
        raise CadMeshError("Meshing returned unsupported element types.")
    used = np.unique(tetrahedra)
    if not np.isin(triangles, used).all():
        raise _InvalidVolumeMesh("Some surface triangles do not belong to the solid volume.")
    points = points[used]
    tetrahedra = np.searchsorted(used, tetrahedra)
    if np.max(np.abs(points)) > 1.0e7 or len(np.unique(points, axis=0)) != len(points):
        raise CadMeshError("Meshing returned duplicate nodes or dimensions outside the supported range.")
    corners = points[tetrahedra]
    edges = corners[:, 1:] - corners[:, :1]
    scales = np.max(np.linalg.norm(edges, axis=2), axis=1)
    if np.any(scales < 1e-8):
        raise CadMeshError("Meshing found tetrahedra below the minimum element size.")
    relative_det = np.linalg.det(edges / scales[:, None, None])
    if np.any(np.abs(relative_det) <= 1e-8) or not np.isfinite(relative_det).all():
        raise _InvalidVolumeMesh("Meshing returned collapsed tetrahedra. Simplify small features before uploading.")
    inverted = relative_det < 0
    tetrahedra[inverted] = tetrahedra[inverted][:, [0, 2, 1, 3]]
    try:
        exterior, _ = _boundary(tetrahedra)
    except ValueError as error:
        raise _InvalidVolumeMesh(str(error)) from error
    labels = {tuple(sorted(face)): tag for face, tag in zip(faces, patch_ids)}
    if len(labels) != len(faces) or len(faces) != len(exterior):
        raise _InvalidVolumeMesh("The CAD surfaces do not match the tetrahedral mesh boundary.")
    try:
        patches = np.array([labels[tuple(sorted(face))] for face in used[exterior]], dtype=np.int64)
    except KeyError as error:
        raise _InvalidVolumeMesh("The CAD surfaces do not match the tetrahedral mesh boundary.") from error
    for array in (points, tetrahedra, exterior, patches):
        array.setflags(write=False)
    return CadMesh(points, tetrahedra, exterior, patches, name)


def _verify_stl_exterior(mesh: CadMesh, payload: bytes) -> None:
    """Require the same STL facets after meshing, independent of winding and order."""
    expected = np.frombuffer(payload, dtype=_STL_RECORD, offset=84)["vertices"]
    actual = mesh.nodes[mesh.triangles].astype(np.float32)
    if len(actual) == len(expected):
        # Compare vertices at the precision of the normalized binary STL.
        _, ids = np.unique(np.concatenate((expected, actual)).reshape(-1, 3), axis=0, return_inverse=True)
        original, meshed = np.sort(ids.reshape(-1, 3), axis=1).reshape(2, len(expected), 3)
        if np.array_equal(original[np.lexsort(original.T)], meshed[np.lexsort(meshed.T)]):
            return
    raise _InvalidVolumeMesh("Meshing could not preserve the STL surface triangles. Try a watertight STL export or STEP.")


def _stl_surface_patches(mesh: CadMesh) -> np.ndarray:
    """Group the verified STL exterior at edges with a dihedral angle up to 40 degrees."""
    faces = mesh.triangles
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    pairs = np.lexsort(edges.T).reshape(-1, 2) // 3
    vertices = mesh.nodes[faces]
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    left, right = pairs.T
    smooth = np.einsum("ij,ij->i", normals[left], normals[right]) >= math.cos(math.radians(40))
    graph = sparse.coo_matrix((np.ones(smooth.sum()), (left[smooth], right[smooth])),
                              shape=(len(faces), len(faces))).tocsr()
    _, labels = connected_components(graph, directed=False)
    patches = labels.astype(np.int64) + 1
    patches.setflags(write=False)
    return patches


def _mesh_with_gmsh(directory: Path, payload: bytes, suffix: str, size: float, deadline: float,
                    *, classify_stl: bool = True) -> CadMesh:
    directory.mkdir()
    stl = suffix == ".stl"
    (directory / ("part.stl" if stl else "part.step")).write_bytes(payload)
    (directory / "mesh.geo").write_text(_geo_script(suffix, size, classify_stl=classify_stl), encoding="ascii")
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise CadMeshError("Meshing reached its time limit. Try a larger mesh size or simplify the part.")
    path = _launch_gmsh(directory, remaining)
    return _read_msh(path, "STL solid" if stl else "STEP solid", stl=stl)


def _rotate_stl_axes(payload: bytes) -> bytes:
    """Cycle x, y, z without rounding coordinates or reversing the facet winding."""
    facets = np.frombuffer(payload, dtype=_STL_RECORD, offset=84).copy()
    facets["vertices"] = facets["vertices"][..., (2, 0, 1)]
    facets["normal"] = facets["normal"][..., (2, 0, 1)]
    return payload[:84] + facets.tobytes()


def _check_stl_volume(mesh: CadMesh, payload: bytes, expected_volume: float) -> None:
    _verify_stl_exterior(mesh, payload)
    vertices = mesh.nodes[mesh.tetrahedra]
    volume = float(np.linalg.det(vertices[:, 1:] - vertices[:, :1]).sum() / 6)
    if not math.isclose(volume, expected_volume, rel_tol=1e-4):
        raise _InvalidVolumeMesh("Meshing changed the STL's enclosed volume. Try a STEP export or upload a mesh JSON.")


def generate_mesh(payload: bytes, extension: str, mesh_size_mm: float, *, stl_scale: float = 1.0) -> CadMesh:
    """Mesh one solid with a target edge length in mm and preserve region labels."""
    suffix = "." + extension.lower().lstrip(".") if isinstance(extension, str) else ""
    if suffix not in CAD_EXTENSIONS:
        raise CadMeshError("Upload an STL, STEP, or STP file.")
    if not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_CAD_BYTES:
        raise CadMeshError(f"Upload a nonempty STL or STEP up to {MAX_CAD_BYTES // 1024**2} MiB.")
    for value, label in ((mesh_size_mm, "Mesh size"), (stl_scale, "STL unit scale")):
        if type(value) not in (float, int) or not math.isfinite(value) or not 1e-6 <= value <= 1e6:
            raise CadMeshError(f"{label} must be a positive value within the supported range.")
    if not _MESHER.acquire(blocking=False):
        raise CadMeshError("The mesher is busy. Try again when the previous mesh is ready.")
    try:
        original_volume = None
        if suffix == ".stl":
            payload, extent, original_volume = _checked_stl(payload, stl_scale)
            if extent > 32 * mesh_size_mm:
                raise CadMeshError("Mesh size is too small for these dimensions. Increase it or verify the STL units.")
        else:
            _check_step(payload)
        with tempfile.TemporaryDirectory(prefix="pyfei-mesh-") as folder:
            directory = Path(folder)
            deadline = monotonic() + CAD_TIMEOUT_SECONDS
            try:
                mesh = _mesh_with_gmsh(directory / "primary", payload, suffix, mesh_size_mm, deadline)
                if original_volume is not None:
                    _check_stl_volume(mesh, payload, original_volume)
                return mesh
            except _InvalidVolumeMesh as error:
                if original_volume is None or monotonic() >= deadline:
                    raise
                # Gmsh's discrete boundary recovery can fail on an axis-aligned
                # shell. Retry with a proper rotation that preserves each facet.
                _LOG.warning("Retrying STL volume meshing after the first mesh failed (%s).", error)
                mesh = _mesh_with_gmsh(directory / "retry", _rotate_stl_axes(payload), suffix, mesh_size_mm,
                                       deadline, classify_stl=False)
                points = mesh.nodes[:, (1, 2, 0)]
                points.setflags(write=False)
                mesh = replace(mesh, nodes=points)
            _check_stl_volume(mesh, payload, original_volume)
            return replace(mesh, patch_ids=_stl_surface_patches(mesh))
    except OSError as error:
        raise CadMeshError("The mesher could not use its temporary working directory.") from error
    finally:
        _MESHER.release()

"""Straight-sided Tet10 elements for linear elastic statics in mm, N and MPa.

The displacement interpolation is quadratic. Each edge has one shared node at
its midpoint, making the geometric map affine. Four-point tetrahedral Gauss
integration is exact for the resulting quadratic stiffness integrand.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from pyfea_solver import (
    Environment,
    MAX_UPLOAD_BYTES,
    Mesh,
    Result,
    _add_environment_loads,
    _add_thermal_loads,
    _array,
    _boundary,
    _elasticity,
    _node_set,
    _readonly,
    _selected_faces,
    _thermal_strain,
)


MAX_TET10_NODES = 5_000
MAX_TET10_ELEMENTS = 2_000

EDGE_ORDER = np.array(((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)))
_ORIENTATION_SWAP = (0, 2, 1, 3, 6, 5, 4, 7, 9, 8)
_SUBTRIANGLES = np.array(((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)))
_GAUSS_HIGH = (5 + 3 * np.sqrt(5.0)) / 20
_GAUSS_LOW = (5 - np.sqrt(5.0)) / 20
_GAUSS_POINTS = _GAUSS_LOW + (_GAUSS_HIGH - _GAUSS_LOW) * np.eye(4)


def _edge_keys(edges: np.ndarray, node_count: int) -> np.ndarray:
    low = np.minimum(edges[..., 0], edges[..., 1])
    high = np.maximum(edges[..., 0], edges[..., 1])
    return low * node_count + high


def _triangulate(faces: np.ndarray) -> np.ndarray:
    return faces[:, _SUBTRIANGLES].reshape(-1, 3)


def _size_check(node_count: int, cell_count: int) -> None:
    if not 10 <= node_count <= MAX_TET10_NODES or not 1 <= cell_count <= MAX_TET10_ELEMENTS:
        raise ValueError(f"Use 10–{MAX_TET10_NODES:,} nodes and 1–{MAX_TET10_ELEMENTS:,} Tet10 elements.")


def _build_tet10(name, coordinates, connectivity, fixed_nodes, load_nodes) -> Mesh:
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise ValueError("Mesh name must be a nonempty string of up to 80 characters.")
    nodes = _array(coordinates, (0, 3), "iuf", "Nodes").astype(np.float64, copy=True)
    cells = _array(connectivity, (0, 10), "iu", "Tet10 elements")
    _size_check(len(nodes), len(cells))
    if not np.isfinite(nodes).all() or np.any(np.abs(nodes) > 1e7):
        raise ValueError("Node coordinates must be finite and within ±10,000,000 mm.")
    if np.any(cells < 0) or np.any(cells >= len(nodes)):
        raise ValueError("Tet10 elements must use zero-based indices into the node array.")
    cells = cells.astype(np.int64, copy=True)
    if np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0):
        raise ValueError("Each Tet10 element must reference ten different nodes.")
    if len(np.unique(cells)) != len(nodes):
        raise ValueError("Remove unused nodes from the mesh.")
    corners = cells[:, :4]
    if len(np.unique(np.sort(corners, axis=1), axis=0)) != len(cells):
        raise ValueError("The mesh contains duplicate corner tetrahedra.")

    points = nodes[corners]
    axes = points[:, 1:] - points[:, :1]
    scale = np.linalg.norm(axes, axis=2).max(axis=1)
    if np.any(scale < 1e-8):
        raise ValueError("The mesh contains a tetrahedron below the minimum length scale.")
    relative_det = np.linalg.det(axes / scale[:, None, None])
    if not np.isfinite(relative_det).all() or np.any(np.abs(relative_det) <= 1e-8):
        raise ValueError("The mesh contains a degenerate or excessively thin tetrahedron.")
    inverted = relative_det < 0
    cells[inverted] = cells[inverted][:, _ORIENTATION_SWAP]

    # Require a one-to-one correspondence between edges and midside node IDs.
    edge_keys = _edge_keys(cells[:, :4][:, EDGE_ORDER], len(nodes)).ravel()
    unique_edges, first, inverse = np.unique(edge_keys, return_index=True, return_inverse=True)
    midsides = cells[:, 4:].ravel()
    edge_midsides = midsides[first]
    if not np.array_equal(midsides, edge_midsides[inverse]):
        raise ValueError("Adjacent tetrahedra must share the same midside node on each edge.")
    if len(np.unique(edge_midsides)) != len(unique_edges) or np.intersect1d(corners, edge_midsides).size:
        raise ValueError("Each mesh edge requires its own midside node, separate from corner nodes.")

    first_points = nodes[unique_edges // len(nodes)]
    second_points = nodes[unique_edges % len(nodes)]
    difference = second_points - first_points
    midpoints = first_points + 0.5 * difference
    tolerance = 1e-9 * np.linalg.norm(difference, axis=1)
    tolerance += 8 * np.spacing(np.abs(midpoints).max(axis=1))
    if np.any(np.linalg.norm(nodes[edge_midsides] - midpoints, axis=1) > tolerance):
        raise ValueError("This solver requires straight-sided Tet10 with each midside node at its edge midpoint.")
    nodes[edge_midsides] = midpoints
    if len(np.unique(nodes, axis=0)) != len(nodes):
        raise ValueError("The mesh contains distinct node IDs at the same coordinates.")

    fixed = _node_set(fixed_nodes, len(nodes), "Fixed node set")
    loaded = _node_set(load_nodes, len(nodes), "Load node set")
    if np.intersect1d(fixed, loaded).size:
        raise ValueError("Fixed and load node sets must be disjoint.")

    exterior, owners = _boundary(cells[:, :4])
    boundary_keys = _edge_keys(exterior[:, [[0, 1], [1, 2], [2, 0]]], len(nodes))
    face_midsides = edge_midsides[np.searchsorted(unique_edges, boundary_keys)]
    faces = np.column_stack((exterior, face_midsides))
    fixed_faces = _selected_faces(faces, fixed, len(nodes), "Fixed node set")
    load_faces = _selected_faces(faces, loaded, len(nodes), "Load node set")
    return Mesh(
        name.strip(), _readonly(nodes), _readonly(cells), _readonly(fixed), _readonly(loaded),
        _readonly(_triangulate(faces)), _readonly(np.repeat(owners, 4)),
        _readonly(_triangulate(fixed_faces)), _readonly(_triangulate(load_faces)),
    )


def promote_mesh(mesh: Mesh) -> Mesh:
    """Raise a validated Tet4 mesh to Tet10 while preserving surface selections."""
    if mesh.tetrahedra.ndim != 2 or mesh.tetrahedra.shape[1] != 4:
        raise ValueError("Only Tet4 meshes can be promoted to Tet10.")
    if len(mesh.tetrahedra) > MAX_TET10_ELEMENTS:
        raise ValueError(f"Use at most {MAX_TET10_ELEMENTS:,} tetrahedra before promotion to Tet10.")
    count = len(mesh.nodes)
    keys = _edge_keys(mesh.tetrahedra[:, EDGE_ORDER], count)
    unique_edges, inverse = np.unique(keys, return_inverse=True)
    _size_check(count + len(unique_edges), len(mesh.tetrahedra))
    first, second = mesh.nodes[unique_edges // count], mesh.nodes[unique_edges % count]
    nodes = np.vstack((mesh.nodes, first + 0.5 * (second - first)))
    cells = np.column_stack((mesh.tetrahedra, count + inverse.reshape(keys.shape)))

    def promote_face_nodes(faces, original_ids):
        edge_ids = _edge_keys(faces[:, [[0, 1], [1, 2], [2, 0]]], count)
        return np.union1d(original_ids, count + np.searchsorted(unique_edges, edge_ids))

    return _build_tet10(
        mesh.name, nodes, cells, promote_face_nodes(mesh.fixed_faces, mesh.fixed_nodes),
        promote_face_nodes(mesh.load_faces, mesh.load_nodes),
    )


def load_tet10_mesh(payload: bytes) -> Mesh:
    """Read mesh JSON using corners 0–3 then edges 01, 12, 20, 03, 13, 23."""
    if not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_UPLOAD_BYTES:
        raise ValueError("Select a nonempty mesh JSON file up to 2 MiB.")
    try:
        data = json.loads(payload.decode("utf-8-sig"))
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ValueError("The file must contain valid UTF-8 mesh JSON.") from error
    required = {"nodes", "tetrahedra", "fixed_nodes", "load_nodes"}
    if not isinstance(data, dict) or not required <= data.keys():
        raise ValueError("Mesh JSON needs nodes, tetrahedra, fixed_nodes and load_nodes.")
    if set(data) - required - {"name", "units", "element_type"}:
        raise ValueError("Mesh JSON contains unsupported fields.")
    if data.get("units", "mm") != "mm" or data.get("element_type", "Tet10") != "Tet10":
        raise ValueError("Tet10 mesh coordinates must use mm and element_type must be Tet10 when supplied.")
    for key, limit in (
        ("nodes", MAX_TET10_NODES), ("tetrahedra", MAX_TET10_ELEMENTS),
        ("fixed_nodes", MAX_TET10_NODES), ("load_nodes", MAX_TET10_NODES),
    ):
        if not isinstance(data[key], list) or len(data[key]) > limit:
            raise ValueError(f"Mesh field {key} must be a list of up to {limit:,} entries.")
    for key, width, types in (("nodes", 3, (int, float)), ("tetrahedra", 10, (int,))):
        if any(not isinstance(row, list) or len(row) != width or any(type(value) not in types for value in row)
               for row in data[key]):
            raise ValueError(f"Mesh field {key} requires {width} numeric values per row.")
    if any(type(index) is not int for key in ("fixed_nodes", "load_nodes") for index in data[key]):
        raise ValueError("Fixed and loaded node sets must contain integer indices.")
    return _build_tet10(data.get("name", "Imported mesh"), data["nodes"], data["tetrahedra"],
                        data["fixed_nodes"], data["load_nodes"])


def _strain_operator(barycentric: np.ndarray, linear_gradients: np.ndarray) -> np.ndarray:
    vertex = (4 * barycentric[:4] - 1)[None, :, None] * linear_gradients
    first, second = EDGE_ORDER.T
    edge = 4 * (barycentric[first][None, :, None] * linear_gradients[:, second]
                + barycentric[second][None, :, None] * linear_gradients[:, first])
    gx, gy, gz = np.concatenate((vertex, edge), axis=1).transpose(2, 0, 1)
    operator = np.zeros((len(linear_gradients), 6, 30))
    operator[:, 0, 0::3], operator[:, 1, 1::3], operator[:, 2, 2::3] = gx, gy, gz
    operator[:, 3, 0::3], operator[:, 3, 1::3] = gy, gx
    operator[:, 4, 1::3], operator[:, 4, 2::3] = gz, gy
    operator[:, 5, 0::3], operator[:, 5, 2::3] = gz, gx
    return operator


def _linear_geometry(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    points = mesh.nodes[mesh.tetrahedra[:, :4]]
    jacobian = points[:, 1:] - points[:, :1]
    determinant = np.linalg.det(jacobian)
    if not np.isfinite(determinant).all() or np.any(determinant <= 0.0):
        raise ValueError("Each Tet10 must have a positive affine Jacobian.")
    remaining = np.linalg.inv(jacobian).transpose(0, 2, 1)
    gradients = np.concatenate((-remaining.sum(axis=1, keepdims=True), remaining), axis=1)
    return gradients, determinant / 6


def _surface_force(mesh: Mesh, force: np.ndarray) -> np.ndarray:
    """Exact nodal equivalent of uniform traction over straight six-node faces."""
    # Each six-node face is emitted as three corner triangles and a center
    # triangle. The center triangle contains the three original edge nodes.
    corner_triangles = mesh.load_faces.reshape(-1, 4, 3)
    corner_ids = corner_triangles[:, [0, 1, 2], [0, 1, 2]]
    points = mesh.nodes[corner_ids]
    area = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1) / 2
    nodal_area = np.zeros(len(mesh.nodes))
    np.add.at(nodal_area, corner_triangles[:, 3].ravel(), np.repeat(area / 3, 3))
    # The integral of each quadratic vertex function on a flat face is zero.
    return (nodal_area[:, None] / area.sum() * force).ravel()


def _von_mises(stress: np.ndarray) -> np.ndarray:
    sx, sy, sz, txy, tyz, txz = stress.T
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                   + 3 * (txy**2 + tyz**2 + txz**2))


def solve_tet10(mesh: Mesh, young_mpa: float, poisson: float, force_n, *,
                environment: Environment = Environment()) -> Result:
    """Solve a validated straight Tet10 mesh and recover each element's peak stress.

    Reported element stress is the tensor at the corner of maximum equivalent
    stress. Von Mises stress is convex in the affine element stress field, so
    its element maximum occurs at a vertex. Displacement maxima are nodal.
    Pressure acts normal to the selected load faces, inward when positive.
    Gravity acts throughout the solid using the supplied uniform mass density.
    A uniform temperature change creates free isotropic expansion strain.
    """
    if mesh.tetrahedra.ndim != 2 or mesh.tetrahedra.shape[1] != 10:
        raise ValueError("Tet10 analysis requires a validated ten-node mesh.")
    _size_check(len(mesh.nodes), len(mesh.tetrahedra))
    try:
        young_mpa, poisson = float(young_mpa), float(poisson)
        total = np.asarray(force_n, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Material properties and the XYZ force must be numeric.") from error
    if not np.isfinite(young_mpa) or not 1e-6 <= young_mpa <= 1e9:
        raise ValueError("Young's modulus must be between 0.000001 and 1,000,000,000 MPa.")
    if not np.isfinite(poisson) or not -0.95 <= poisson <= 0.49:
        raise ValueError("Poisson's ratio must be between −0.95 and 0.49 for this formulation.")
    if total.shape != (3,) or not np.isfinite(total).all() or np.any(np.abs(total) > 1e12):
        raise ValueError("Supply three finite force components within ±1,000,000,000,000 N.")

    gradients, volume = _linear_geometry(mesh)
    elastic = _elasticity(young_mpa, poisson)
    local_stiffness = np.zeros((len(mesh.tetrahedra), 30, 30))
    for point in _GAUSS_POINTS:
        operator = _strain_operator(point, gradients)
        local_stiffness += operator.transpose(0, 2, 1) @ (elastic @ operator)
    local_stiffness *= volume[:, None, None] / 4

    degrees = (3 * mesh.tetrahedra[:, :, None] + np.arange(3)).reshape(-1, 30)
    count = 3 * len(mesh.nodes)
    rows = np.broadcast_to(degrees[:, :, None], local_stiffness.shape).ravel()
    columns = np.broadcast_to(degrees[:, None, :], local_stiffness.shape).ravel()
    matrix = sparse.coo_matrix((local_stiffness.ravel(), (rows, columns)), shape=(count, count)).tocsc()
    del local_stiffness, rows, columns
    free = np.ones(count, dtype=bool)
    free[(3 * mesh.fixed_nodes[:, None] + np.arange(3)).ravel()] = False
    loads = _surface_force(mesh, total)
    resultant, tolerance = _add_environment_loads(mesh, volume, loads, total, environment)
    thermal_strain = _thermal_strain(environment.temperature)
    if thermal_strain.any():
        # With uniform temperature and affine geometry, B varies linearly and its centroid average is exact.
        average_operator = _strain_operator(np.full(4, 0.25), gradients)
        tolerance = max(tolerance, _add_thermal_loads(loads, degrees, average_operator, volume, elastic, thermal_strain))
    displacement = np.zeros(count)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            displacement[free] = spsolve(matrix[free][:, free], loads[free], use_umfpack=False)
    except (MatrixRankWarning, RuntimeError) as error:
        raise ValueError("The stiffness system could not be solved. Check the mesh and supports.") from error
    if not np.isfinite(displacement).all():
        raise ValueError("The stiffness system produced a nonfinite displacement.")
    error = matrix @ displacement - loads
    residual = float(np.max(np.abs(error[free])))
    reactions = error.reshape(-1, 3)[mesh.fixed_nodes].sum(axis=0)
    if residual > tolerance or np.max(np.abs(reactions + resultant)) > tolerance:
        raise ValueError("The solution failed the force balance check. Review mesh quality and supports.")

    local_displacement = displacement[degrees, None]
    peak_stress = np.empty((len(mesh.tetrahedra), 6))
    peak_equivalent = np.full(len(mesh.tetrahedra), -np.inf)
    for corner in np.eye(4):
        strain = (_strain_operator(corner, gradients) @ local_displacement).squeeze(-1)
        stress = (strain - thermal_strain) @ elastic.T
        equivalent = _von_mises(stress)
        if not np.isfinite(equivalent).all():
            raise ValueError("The solution produced a nonfinite stress.")
        hotter = equivalent > peak_equivalent
        peak_stress[hotter], peak_equivalent[hotter] = stress[hotter], equivalent[hotter]
    return Result(_readonly(displacement.reshape(-1, 3)), _readonly(peak_equivalent),
                  _readonly(peak_stress), _readonly(reactions), residual)

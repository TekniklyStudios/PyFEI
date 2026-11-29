"""Bounded small-strain, linear-elastic Tet4 analysis for the browser workspace.

Coordinates are in mm, Young's modulus and stress are in MPa, and force and
reaction are in N. This module supplies the browser preview solver, separately
from the full PyFEA Studio desktop engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
import json
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import MatrixRankWarning, spsolve


MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_NODES = 5_000
MAX_ELEMENTS = 6_000
MAX_REFINEMENT = 3
MAX_DENSITY_KG_M3 = 100_000.0
MAX_GRAVITY_M_S2 = 1_000.0
MAX_PRESSURE_KPA = 10_000.0
MIN_TEMPERATURE_C = -273.15
MAX_TEMPERATURE_C = 2_000.0
MAX_EXPANSION_UM_PER_M_C = 1_000.0
STRESS_COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "xz")

# Face vertices point out of a positive-volume tetrahedron.
_TETRA_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
_PERMUTATIONS = tuple(permutations(np.eye(3, dtype=np.int64)))


@dataclass(frozen=True)
class Mesh:
    name: str
    nodes: np.ndarray
    tetrahedra: np.ndarray
    fixed_nodes: np.ndarray
    load_nodes: np.ndarray
    boundary_faces: np.ndarray
    boundary_cells: np.ndarray
    fixed_faces: np.ndarray
    load_faces: np.ndarray


@dataclass(frozen=True)
class Temperature:
    """Uniform specimen temperature measured from a stress-free reference."""

    reference_c: float
    specimen_c: float
    expansion_um_per_m_c: float


@dataclass(frozen=True)
class Environment:
    """Gravity, pressure on the load faces, and optional uniform thermal expansion."""

    density_kg_m3: float = 0.0
    gravity_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pressure_kpa: float = 0.0
    temperature: Temperature | None = None


@dataclass(frozen=True)
class Result:
    displacement_mm: np.ndarray
    von_mises_mpa: np.ndarray
    stress_mpa: np.ndarray
    reaction_n: np.ndarray
    residual_n: float

    @property
    def max_displacement_mm(self) -> float:
        return float(np.linalg.norm(self.displacement_mm, axis=1).max())

    @property
    def max_von_mises_mpa(self) -> float:
        return float(self.von_mises_mpa.max())


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _array(values, shape: tuple[int, ...], kind: str, label: str) -> np.ndarray:
    try:
        result = np.asarray(values)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be a rectangular numeric array.") from error
    if result.ndim != len(shape) or result.shape[1:] != shape[1:]:
        raise ValueError(f"{label} must contain rows of {shape[-1]} values.")
    if result.dtype.kind not in kind:
        raise ValueError(f"{label} must contain {'integers' if kind == 'iu' else 'numbers'}.")
    return result


def _node_set(values, count: int, label: str) -> np.ndarray:
    indices = np.asarray(values)
    if indices.ndim != 1 or len(indices) < 3 or indices.dtype.kind not in "iu":
        raise ValueError(f"{label} must be a list of at least three integer node indices.")
    if np.any(indices < 0) or np.any(indices >= count):
        raise ValueError(f"{label} contains an index outside the node array.")
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"{label} contains a duplicate index.")
    return indices.astype(np.int64, copy=True)


def _boundary(tetrahedra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    faces = tetrahedra[:, _TETRA_FACES].reshape(-1, 3)
    owners = np.repeat(np.arange(len(tetrahedra)), 4)
    _, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if np.any(counts > 2):
        raise ValueError("A triangular face belongs to more than two tetrahedra.")

    shared_indices = np.flatnonzero(counts[inverse] == 2)
    shared_indices = shared_indices[np.argsort(inverse[shared_indices], kind="stable")]
    pairs = owners[shared_indices].reshape(-1, 2)
    graph = sparse.coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
        shape=(len(tetrahedra), len(tetrahedra)),
    ).tocsr()
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("The tetrahedra must form one solid connected through shared faces.")

    # Two positive tetrahedra occupying opposite sides of a shared face have
    # opposite local winding. Matching winding indicates overlapping neighbors.
    shared_faces = faces[shared_indices]
    ordered = np.roll(shared_faces, -1, axis=1)
    parity = (shared_faces > ordered).sum(axis=1).reshape(-1, 2)
    if np.any(parity[:, 0] == parity[:, 1]):
        raise ValueError("Neighboring tetrahedra overlap on the same side of a shared face.")

    exterior = counts[inverse] == 1
    return faces[exterior], owners[exterior]


def _selected_faces(
    faces: np.ndarray, node_ids: np.ndarray, node_count: int, label: str
) -> np.ndarray:
    marks = np.zeros(node_count, dtype=bool)
    marks[node_ids] = True
    selected = faces[marks[faces].all(axis=1)]
    if not np.array_equal(np.unique(selected), np.sort(node_ids)):
        raise ValueError(f"{label} must contain the nodes of complete exterior triangles.")
    return selected


def _build_mesh(name, nodes, tetrahedra, fixed_nodes, load_nodes) -> Mesh:
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise ValueError("Mesh name must be a nonempty string of up to 80 characters.")
    points = _array(nodes, (0, 3), "iuf", "Nodes")
    cells = _array(tetrahedra, (0, 4), "iu", "Tetrahedra")
    if not 4 <= len(points) <= MAX_NODES or not 1 <= len(cells) <= MAX_ELEMENTS:
        raise ValueError(f"Use 4–{MAX_NODES:,} nodes and 1–{MAX_ELEMENTS:,} tetrahedra.")
    points = points.astype(np.float64, copy=True)
    if not np.isfinite(points).all() or np.any(np.abs(points) > 1e7):
        raise ValueError("Node coordinates must be finite and within ±10,000,000 mm.")
    if np.any(cells < 0) or np.any(cells >= len(points)):
        raise ValueError("Tetrahedra must use zero-based indices into the node array.")
    cells = cells.astype(np.int64, copy=True)
    sorted_cells = np.sort(cells, axis=1)
    if np.any(np.diff(sorted_cells, axis=1) == 0):
        raise ValueError("Each tetrahedron must reference four different nodes.")
    if len(np.unique(sorted_cells, axis=0)) != len(cells):
        raise ValueError("The mesh contains duplicate tetrahedra.")
    if len(np.unique(cells)) != len(points):
        raise ValueError("Remove unused nodes from the mesh.")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("The mesh contains distinct node IDs at the same coordinates.")

    corners = points[cells]
    edges = corners[:, 1:] - corners[:, :1]
    scale = np.linalg.norm(edges, axis=2).max(axis=1)
    if np.any(scale < 1e-8):
        raise ValueError("The mesh contains a tetrahedron below the minimum length scale.")
    relative_det = np.linalg.det(edges / scale[:, None, None])
    if not np.isfinite(relative_det).all() or np.any(np.abs(relative_det) <= 1e-8):
        raise ValueError("The mesh contains a degenerate or excessively thin tetrahedron.")
    inverted = relative_det < 0
    cells[inverted] = cells[inverted][:, [0, 2, 1, 3]]

    fixed = _node_set(fixed_nodes, len(points), "Fixed node set")
    loaded = _node_set(load_nodes, len(points), "Load node set")
    if np.intersect1d(fixed, loaded).size:
        raise ValueError("Fixed and load node sets must be disjoint.")
    faces, owners = _boundary(cells)
    fixed_faces = _selected_faces(faces, fixed, len(points), "Fixed node set")
    load_faces = _selected_faces(faces, loaded, len(points), "Load node set")
    return Mesh(
        name.strip(), _readonly(points), _readonly(cells), _readonly(fixed),
        _readonly(loaded), _readonly(faces), _readonly(owners),
        _readonly(fixed_faces), _readonly(load_faces)
    )


def load_mesh(payload: bytes) -> Mesh:
    """Read a compact JSON mesh with explicit fixed and loaded node sets."""
    if not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_UPLOAD_BYTES:
        raise ValueError("Select a nonempty mesh JSON file up to 2 MiB.")
    try:
        data = json.loads(payload.decode("utf-8-sig"))
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ValueError("The file must contain valid UTF-8 mesh JSON.") from error
    required = {"nodes", "tetrahedra", "fixed_nodes", "load_nodes"}
    if not isinstance(data, dict) or not required <= data.keys():
        raise ValueError("Mesh JSON needs nodes, tetrahedra, fixed_nodes and load_nodes.")
    if set(data) - required - {"name", "units"}:
        raise ValueError("Mesh JSON contains unsupported fields.")
    if data.get("units", "mm") != "mm":
        raise ValueError("Mesh coordinates must use mm.")
    for key, limit in (
        ("nodes", MAX_NODES), ("tetrahedra", MAX_ELEMENTS),
        ("fixed_nodes", MAX_NODES), ("load_nodes", MAX_NODES)
    ):
        if not isinstance(data[key], list) or len(data[key]) > limit:
            raise ValueError(f"Mesh field {key} must be a list of up to {limit:,} entries.")
    for key in ("nodes", "tetrahedra"):
        expected = 3 if key == "nodes" else 4
        allowed = (int, float) if key == "nodes" else (int,)
        if any(
            not isinstance(row, list) or len(row) != expected
            or any(type(item) not in allowed for item in row)
            for row in data[key]
        ):
            raise ValueError(f"Mesh field {key} requires {expected} numeric values per row.")
    for key in ("fixed_nodes", "load_nodes"):
        if any(type(item) is not int for item in data[key]):
            raise ValueError(f"Mesh field {key} must contain integer indices.")
    return _build_mesh(
        data.get("name", "Imported mesh"),
        data["nodes"], data["tetrahedra"], data["fixed_nodes"], data["load_nodes"]
    )


def make_demo(name: str = "Bracket", refinement: int = 2) -> Mesh:
    """Generate a structured cantilever or L-bracket with marked end faces."""
    if name not in ("Bracket", "Cantilever"):
        raise ValueError("Select Bracket or Cantilever.")
    if type(refinement) is not int or not 1 <= refinement <= MAX_REFINEMENT:
        raise ValueError(f"Mesh refinement must be an integer from 1 to {MAX_REFINEMENT}.")
    nx, ny, nz = 5 * refinement, 2 * refinement, 4 * refinement
    if name == "Cantilever":
        nz = refinement
    axes = (np.linspace(0, 100, nx + 1), np.linspace(0, 24, ny + 1),
            np.linspace(0, 12 * nz / refinement, nz + 1))
    vertices = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    ids = np.arange(vertices[..., 0].size).reshape(vertices.shape[:-1])
    cells = []
    for i, j, k in product(range(nx), range(ny), range(nz)):
        if name == "Bracket" and i >= refinement and k >= refinement:
            continue
        origin = np.array((i, j, k))
        for direction in _PERMUTATIONS:
            path = np.vstack((origin, origin + np.cumsum(direction, axis=0)))
            cells.append(ids[tuple(path.T)])
    tetrahedra = np.asarray(cells)
    used = np.unique(tetrahedra)
    nodes = vertices.reshape(-1, 3)[used]
    new_cells = np.searchsorted(used, tetrahedra)
    return _build_mesh(
        name, nodes, new_cells, np.flatnonzero(nodes[:, 0] == 0),
        np.flatnonzero(nodes[:, 0] == 100)
    )


def _elasticity(young_mpa: float, poisson: float) -> np.ndarray:
    shear = young_mpa / (2 * (1 + poisson))
    lame = young_mpa * poisson / ((1 + poisson) * (1 - 2 * poisson))
    matrix = np.zeros((6, 6))
    matrix[:3, :3] = lame
    matrix[np.diag_indices(6)] += [2 * shear] * 3 + [shear] * 3
    return matrix


def _strain_operators(nodes: np.ndarray, tetrahedra: np.ndarray):
    corners = nodes[tetrahedra]
    edges = corners[:, 1:] - corners[:, :1]
    remaining = np.linalg.inv(edges).transpose(0, 2, 1)
    gradients = np.concatenate((-remaining.sum(axis=1, keepdims=True), remaining), axis=1)
    gx, gy, gz = gradients.transpose(2, 0, 1)
    b = np.zeros((len(tetrahedra), 6, 12))
    b[:, 0, 0::3], b[:, 1, 1::3], b[:, 2, 2::3] = gx, gy, gz
    b[:, 3, 0::3], b[:, 3, 1::3] = gy, gx
    b[:, 4, 1::3], b[:, 4, 2::3] = gz, gy
    b[:, 5, 0::3], b[:, 5, 2::3] = gz, gx
    return b, np.linalg.det(edges) / 6


def _surface_force(mesh: Mesh, total: np.ndarray) -> np.ndarray:
    points = mesh.nodes[mesh.load_faces]
    area = np.linalg.norm(
        np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1
    ) / 2
    nodal_area = np.zeros(len(mesh.nodes))
    np.add.at(nodal_area, mesh.load_faces.ravel(), np.repeat(area / 3, 3))
    return ((nodal_area / area.sum())[:, None] * total).ravel()


def _add_environment_loads(
    mesh: Mesh, volumes: np.ndarray, loads: np.ndarray, total: np.ndarray, environment: Environment
) -> tuple[np.ndarray, float]:
    """Assemble consistent loads and return their resultant and balance tolerance."""
    if not isinstance(environment, Environment):
        raise ValueError("Environmental loads require an Environment setting.")
    try:
        density = float(environment.density_kg_m3)
        gravity = np.asarray(environment.gravity_m_s2, dtype=np.float64)
        pressure = float(environment.pressure_kpa)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Density, the XYZ gravity vector and pressure must be numeric.") from error
    if not np.isfinite(density) or not 0.0 <= density <= MAX_DENSITY_KG_M3:
        raise ValueError(f"Density must be between 0 and {MAX_DENSITY_KG_M3:g} kg/m³.")
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or np.any(np.abs(gravity) > MAX_GRAVITY_M_S2):
        raise ValueError(f"Supply three finite gravity components within ±{MAX_GRAVITY_M_S2:g} m/s².")
    if not np.isfinite(pressure) or abs(pressure) > MAX_PRESSURE_KPA:
        raise ValueError(f"Pressure must be within ±{MAX_PRESSURE_KPA:g} kPa.")

    nodal_loads = loads.reshape(-1, 3)
    resultant = total.copy()
    load_scale = float(np.max(np.abs(total)))
    second_order = mesh.tetrahedra.shape[1] == 10
    if np.any(gravity):
        if density == 0.0:
            raise ValueError("Use a positive material density when gravity is enabled.")
        # Exact volume averages of the affine tetrahedron's shape functions.
        weights = np.array([-1 / 20] * 4 + [1 / 5] * 6) if second_order else np.full(4, 1 / 4)
        force_density = (density * 1e-9) * gravity  # kg/mm³ × m/s² = N/mm³
        element_loads = volumes[:, None, None] * weights[None, :, None] * force_density
        np.add.at(nodal_loads, mesh.tetrahedra.ravel(), element_loads.reshape(-1, 3))
        body_resultant = volumes.sum() * force_density
        resultant += body_resultant
        load_scale = max(load_scale, float(np.max(np.abs(body_resultant))))
    if pressure:
        if second_order:
            # Load faces have three corner triangles followed by their center triangle.
            triangles = mesh.load_faces.reshape(-1, 4, 3)
            vertices = triangles[:, [0, 1, 2], [0, 1, 2]]
            # Quadratic vertex functions have zero average on a flat face.
            load_nodes = triangles[:, 3]
        else:
            vertices = load_nodes = mesh.load_faces
        points = mesh.nodes[vertices]
        area_normal = 0.5 * np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        face_loads = -(pressure * 1e-3) * area_normal  # kPa × 1e-3 = N/mm²
        np.add.at(nodal_loads, load_nodes.ravel(), np.repeat(face_loads / 3, 3, axis=0))
        resultant += face_loads.sum(axis=0)
        # Opposed face pressures can cancel in the resultant while producing large local loads.
        load_scale = max(load_scale, float(np.max(np.abs(face_loads).sum(axis=0))))
    return resultant, 1e-6 * max(1.0, load_scale)


def _thermal_strain(temperature: Temperature | None) -> np.ndarray:
    strain = np.zeros(6)
    if temperature is None:
        return strain
    if not isinstance(temperature, Temperature):
        raise ValueError("Use a Temperature setting for thermal expansion.")
    try:
        reference = float(temperature.reference_c)
        specimen = float(temperature.specimen_c)
        coefficient = float(temperature.expansion_um_per_m_c)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Reference temperature, specimen temperature and expansion coefficient must be numeric.") from error
    if not (MIN_TEMPERATURE_C <= reference <= MAX_TEMPERATURE_C
            and MIN_TEMPERATURE_C <= specimen <= MAX_TEMPERATURE_C):
        raise ValueError(f"Temperatures must be between {MIN_TEMPERATURE_C:g} and {MAX_TEMPERATURE_C:g} °C.")
    if not np.isfinite(coefficient) or abs(coefficient) > MAX_EXPANSION_UM_PER_M_C:
        raise ValueError(f"The expansion coefficient must be within ±{MAX_EXPANSION_UM_PER_M_C:g} µm/m·°C.")
    strain[:3] = coefficient * 1e-6 * (specimen - reference)
    return strain


def _add_thermal_loads(loads, degrees, operator, volume, elastic, thermal_strain) -> float:
    """Integrate Bᵀ C εthermal over affine elements and return a force-balance tolerance."""
    element_loads = (operator.transpose(0, 2, 1) @ (elastic @ thermal_strain)) * volume[:, None]
    thermal_loads = np.zeros_like(loads)
    np.add.at(thermal_loads, degrees.ravel(), element_loads.ravel())
    loads += thermal_loads
    # Thermal eigenstrain is internally balanced, even when it produces large local reactions.
    return 1e-6 * float(np.max(np.abs(thermal_loads)))


def solve(mesh: Mesh, young_mpa: float, poisson: float, force_n, *,
          environment: Environment = Environment()) -> Result:
    """Solve static elasticity with fixed translations and area-weighted loading.

    The supplied force is the total global XYZ vector applied uniformly over
    the marked load faces. Signed pressure on those faces is inward when
    positive. Gravity uses the supplied mass density throughout the solid.
    A uniform temperature change creates free isotropic expansion strain.
    Stress is one constant tensor per tetrahedron with components xx, yy, zz,
    xy, yz and xz. The residual is the maximum absolute imbalance among free
    degrees of freedom.
    """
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

    b, volume = _strain_operators(mesh.nodes, mesh.tetrahedra)
    d = _elasticity(young_mpa, poisson)
    local = (b.transpose(0, 2, 1) @ (d @ b)) * volume[:, None, None]
    degrees = (3 * mesh.tetrahedra[:, :, None] + np.arange(3)).reshape(-1, 12)
    count = 3 * len(mesh.nodes)
    matrix = sparse.coo_matrix(
        (local.ravel(), (np.repeat(degrees, 12, axis=1).ravel(), np.tile(degrees, (1, 12)).ravel())),
        shape=(count, count),
    ).tocsc()
    fixed = (3 * mesh.fixed_nodes[:, None] + np.arange(3)).ravel()
    free = np.ones(count, dtype=bool)
    free[fixed] = False
    loads = _surface_force(mesh, total)
    resultant, tolerance = _add_environment_loads(mesh, volume, loads, total, environment)
    thermal_strain = _thermal_strain(environment.temperature)
    if thermal_strain.any():
        tolerance = max(tolerance, _add_thermal_loads(loads, degrees, b, volume, d, thermal_strain))
    displacement = np.zeros(count)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            displacement[free] = spsolve(matrix[free][:, free], loads[free], use_umfpack=False)
    except (MatrixRankWarning, RuntimeError) as error:
        raise ValueError("The stiffness system could not be solved. Check the mesh and supports.") from error
    if not np.isfinite(displacement).all():
        raise ValueError("The stiffness system produced a nonfinite displacement.")
    force_error = matrix @ displacement - loads
    residual = float(np.max(np.abs(force_error[free])))
    reactions = force_error.reshape(-1, 3)[mesh.fixed_nodes].sum(axis=0)
    if residual > tolerance or np.max(np.abs(reactions + resultant)) > tolerance:
        raise ValueError("The solution failed the force balance check. Review mesh quality and supports.")

    strain = (b @ displacement[degrees, None]).squeeze(-1)
    stress = (strain - thermal_strain) @ d.T
    sx, sy, sz, txy, tyz, txz = stress.T
    vm = np.sqrt(
        0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
        + 3 * (txy**2 + tyz**2 + txz**2)
    )
    if not np.isfinite(vm).all():
        raise ValueError("The solution produced a nonfinite stress.")
    return Result(
        _readonly(displacement.reshape(-1, 3)), _readonly(vm),
        _readonly(stress), _readonly(reactions), residual
    )

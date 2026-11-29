"""Describe CAD surface patches and preserve their identities in solver meshes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from pyfea_solver import (MAX_ELEMENTS, MAX_NODES, Mesh, _build_mesh, _face_indices, _readonly,
                          boundary_face_groups)
from tet10 import promote_mesh

if TYPE_CHECKING:
    from cad_mesh import CadMesh


def _surface_arrays(cad: CadMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(cad.nodes)
    faces = np.asarray(cad.triangles)
    patches = np.asarray(cad.patch_ids)
    if (points.ndim != 2 or points.shape[1] != 3 or not 4 <= len(points) <= MAX_NODES
            or points.dtype.kind not in "iuf"):
        raise ValueError("The CAD mesh has invalid coordinates or exceeds the node limit.")
    points = points.astype(np.float64, copy=False)
    if not np.isfinite(points).all() or np.any(np.abs(points) > 1e7):
        raise ValueError("The CAD mesh has invalid coordinates or exceeds the node limit.")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not 1 <= len(faces) <= 4 * MAX_ELEMENTS
            or faces.dtype.kind not in "iu" or np.any(faces < 0) or np.any(faces >= len(points))):
        raise ValueError("The CAD mesh has invalid exterior triangles.")
    if patches.shape != (len(faces),) or patches.dtype.kind not in "iu" or np.any(patches <= 0):
        raise ValueError("The CAD mesh needs a positive surface ID for every exterior triangle.")
    return points, faces, patches


def describe_patches(cad: CadMesh) -> dict[int, str]:
    """Label each surface by its area and area-weighted center in millimeters."""
    points, faces, patches = _surface_arrays(cad)
    return describe_face_groups(points, faces, patches)


def describe_face_groups(points, faces, patches) -> dict[int, str]:
    vertices = points[faces]
    area = 0.5 * np.linalg.norm(
        np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]), axis=1,
    )
    if np.any(area <= 0):
        raise ValueError("The CAD mesh contains a zero-area exterior triangle.")
    centers = vertices.mean(axis=1)
    surface_ids, inverse = np.unique(patches, return_inverse=True)
    totals = np.bincount(inverse, weights=area)
    moments = np.column_stack([
        np.bincount(inverse, weights=area * coordinate) for coordinate in centers.T
    ])
    labels = {}
    for patch, total, center in zip(surface_ids, totals, moments / totals[:, None]):
        position = ", ".join(f"{coordinate:.3g}" for coordinate in center)
        labels[int(patch)] = f"Surface {patch} · {total:.3g} mm² · center ({position}) mm"
    return labels


def _selection(values: Sequence[int], patches: np.ndarray, label: str) -> set[int]:
    if len(values) == 0:
        raise ValueError(f"Select at least one {label} surface.")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) for value in values):
        raise ValueError(f"Select valid {label} surfaces from the current CAD mesh.")
    ids = set(map(int, values))
    if len(ids) != len(values) or not ids.issubset(set(patches.tolist())):
        raise ValueError(f"Select valid and distinct {label} surfaces from the current CAD mesh.")
    return ids


def _triangle_keys(faces: np.ndarray) -> set[tuple[int, int, int]]:
    return {tuple(row) for row in np.sort(faces, axis=1).tolist()}


def corner_faces(mesh: Mesh) -> np.ndarray:
    """Indicate a physical triangle by its three corners at either mesh order."""
    groups = boundary_face_groups(mesh)
    if groups.shape[1] == 1:
        return groups[:, 0, :]
    return groups[:, [0, 1, 2], [0, 1, 2]]


def cad_geometry(cad: CadMesh, order: str, name: str):
    """Create a validated solver geometry and preserve the CAD patch identity of each face."""
    points, faces, patches = _surface_arrays(cad)
    mesh = _build_mesh(name, points, cad.tetrahedra, None, None, face_selection=((), ()))
    tags = {tuple(ids): patch for ids, patch in zip(np.sort(faces, axis=1).tolist(), patches)}
    exterior_keys = [tuple(ids) for ids in np.sort(mesh.boundary_faces, axis=1).tolist()]
    if len(tags) != len(faces) or set(tags) != set(exterior_keys):
        raise ValueError("The CAD surface triangles do not match the volume mesh exterior.")
    if order == "Tet10":
        mesh = promote_mesh(mesh)
    return mesh, _readonly(np.array([tags[key] for key in exterior_keys], dtype=np.int64))


def set_mesh_faces(mesh: Mesh, fixed_ids: tuple[int, ...], load_ids: tuple[int, ...]) -> Mesh:
    """Bind restraints and traction to exact exterior triangles, including on adjacent faces."""
    groups = boundary_face_groups(mesh)
    fixed = _face_indices(fixed_ids, len(groups), "Fixed surfaces")
    loads = _face_indices(load_ids, len(groups), "Force surfaces")
    fixed_faces = groups[list(fixed)].reshape(-1, 3)
    load_faces = groups[list(loads)].reshape(-1, 3)
    return replace(mesh, fixed_nodes=_readonly(np.unique(fixed_faces)), load_nodes=_readonly(np.unique(load_faces)),
                   fixed_faces=_readonly(fixed_faces), load_faces=_readonly(load_faces), face_selection=(fixed, loads))


def face_assignment_ids(mesh: Mesh) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Translate legacy whole exterior face lists to physical triangle IDs."""
    if mesh.face_selection is not None:
        return mesh.face_selection
    groups = boundary_face_groups(mesh)
    base = groups[:, 0]

    def indices(selected):
        keys = _triangle_keys(selected[::groups.shape[1]])
        return tuple(index for index, ids in enumerate(np.sort(base, axis=1).tolist()) if tuple(ids) in keys)

    return indices(mesh.fixed_faces), indices(mesh.load_faces)


def geometric_surface_tags(mesh: Mesh) -> np.ndarray:
    """Group edge-connected coplanar exterior triangles of a built-in or JSON mesh."""
    faces = corner_faces(mesh)
    points = (mesh.nodes - mesh.nodes.min(axis=0)) / np.ptp(mesh.nodes, axis=0).max()
    triangles = points[faces]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    offset = np.einsum("ij,ij->i", normal, triangles[:, 0])
    plane_keys = np.round(np.column_stack((normal, offset)), 7)
    parents = list(range(len(faces)))
    boundary_edges = {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, face in enumerate(faces.tolist()):
        plane = tuple(plane_keys[index])
        for pair in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge_key = plane, tuple(sorted(pair))
            other = boundary_edges.setdefault(edge_key, index)
            parents[root(index)] = root(other)
    _, tags = np.unique([root(index) for index in range(len(faces))], return_inverse=True)
    return tags + 1


def assign_patches(cad: CadMesh, fixed: Sequence[int], loaded: Sequence[int], order: int, name: str) -> Mesh:
    """Assign exactly the selected faces using the solver's portable node-set format.

    Separate fixed and loaded node sets are required by both solvers. A set
    must recreate only the selected faces when sent to a compute worker.
    """
    if type(order) is not int or order not in (1, 2):
        raise ValueError("Choose Tet4 or Tet10.")
    points, faces, patches = _surface_arrays(cad)
    fixed_ids = _selection(fixed, patches, "fixed")
    load_ids = _selection(loaded, patches, "load")
    if fixed_ids & load_ids:
        raise ValueError("A surface cannot be both fixed and loaded.")
    fixed_faces = faces[np.isin(patches, list(fixed_ids))]
    load_faces = faces[np.isin(patches, list(load_ids))]
    fixed_nodes = np.unique(fixed_faces)
    load_nodes = np.unique(load_faces)
    if np.intersect1d(fixed_nodes, load_nodes).size:
        raise ValueError("Fixed and loaded surfaces share mesh nodes. Choose surfaces with no shared edges or vertices.")

    mesh = _build_mesh(name, points, cad.tetrahedra, fixed_nodes, load_nodes)
    face_keys = _triangle_keys(faces)
    if len(face_keys) != len(faces) or face_keys != _triangle_keys(mesh.boundary_faces):
        raise ValueError("The CAD surface triangles do not match the volume mesh exterior.")
    if (_triangle_keys(fixed_faces) != _triangle_keys(mesh.fixed_faces)
            or _triangle_keys(load_faces) != _triangle_keys(mesh.load_faces)):
        raise ValueError("The selected nodes also cover an unselected surface triangle. Change the surface selection or refine the mesh.")
    if order == 1:
        return mesh
    quadratic = promote_mesh(mesh)
    if (len(quadratic.fixed_faces) != 4 * len(fixed_faces)
            or len(quadratic.load_faces) != 4 * len(load_faces)):
        raise ValueError("Tet10 promotion did not preserve the selected exterior surface triangles.")
    return quadratic

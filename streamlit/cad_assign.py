"""Describe CAD surface patches and preserve their identities in solver meshes."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from pyfea_solver import MAX_ELEMENTS, MAX_NODES, Mesh, _build_mesh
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

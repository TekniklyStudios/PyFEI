"""Axis-aligned material sections through a Tet4 or straight-sided Tet10 mesh."""

from dataclasses import dataclass

import numpy as np

from pyfea_solver import Mesh
from tet10 import EDGE_ORDER


@dataclass(frozen=True)
class CrossSection:
    """Reference geometry and interpolants evaluated at the section's vertices."""

    points: np.ndarray
    triangles: np.ndarray
    triangle_cells: np.ndarray
    edges: np.ndarray
    source_nodes: np.ndarray
    weights: np.ndarray

    def interpolate(self, nodal_values: np.ndarray) -> np.ndarray:
        """Evaluate a scalar or vector nodal field on this material section."""
        return np.einsum("ij,ij...->i...", self.weights, nodal_values[self.source_nodes])


def plane_section(mesh: Mesh, axis: int, coordinate_mm: float) -> CrossSection:
    """Intersect the undeformed mesh with a coordinate plane in millimetres.

    The cut is triangulated by original element, keeping element-wise fields
    separate. For coincident faces the cell on the increasing-coordinate side
    supplies the field when present. Tet10 evaluates quadratic displacements
    at the vertices and the edge midpoints of each generated triangle.
    """
    if not isinstance(axis, (int, np.integer)) or axis not in (0, 1, 2) or not np.isfinite(coordinate_mm):
        raise ValueError("Choose an X, Y or Z section and enter a finite position.")
    remaining_axes = [(axis + offset) % 3 for offset in (1, 2)]
    corners = mesh.tetrahedra[:, :4]
    coordinates = mesh.nodes[corners]
    distance = coordinates[:, :, axis] - coordinate_mm
    positive, negative = distance > 0, distance < 0
    candidates = np.flatnonzero(~positive.all(axis=1) & ~negative.all(axis=1))
    # Adjacent cells can have an entire face in the plane. Visit the side with
    # greater coordinate first so either orientation of the mesh gives one cut.
    candidates = candidates[np.argsort(~positive[candidates].any(axis=1), kind="stable")]

    section_points, source_rows, barycentric_rows = [], [], []
    triangles, owners = [], []
    original_points, midpoint_ids, seen_polygons, edges = {}, {}, set(), set()
    basis = np.eye(4)
    second_order = mesh.tetrahedra.shape[1] == 10

    def add_point(cell: int, barycentric: np.ndarray) -> int:
        key = len(section_points)
        vertices = coordinates[cell]
        point = vertices[0] + barycentric @ (vertices - vertices[0])
        point[axis] = coordinate_mm
        section_points.append(point)
        source_rows.append(mesh.tetrahedra[cell])
        barycentric_rows.append(barycentric)
        return key

    def midpoint(cell, a, b, barycentrics):
        edge = tuple(sorted((a, b)))
        if edge not in midpoint_ids:
            midpoint_ids[edge] = add_point(cell, 0.5 * (barycentrics[a] + barycentrics[b]))
        return midpoint_ids[edge]

    for cell in candidates:
        original = {}
        for vertex in np.flatnonzero(distance[cell] == 0):
            node = corners[cell, vertex]
            original[(node, node)] = basis[vertex]
        for a, b in EDGE_ORDER:
            if (positive[cell, a] and negative[cell, b]) or (negative[cell, a] and positive[cell, b]):
                weight = distance[cell, a] / (distance[cell, a] - distance[cell, b])
                key = tuple(sorted((corners[cell, a], corners[cell, b])))
                original[key] = (1.0 - weight) * basis[a] + weight * basis[b]

        if len(original) not in (3, 4):
            continue  # A point or tangent edge alone has no section area.
        identity = tuple(sorted(original))
        if identity in seen_polygons:
            continue
        vertices = coordinates[cell][:, remaining_axes]
        relative = np.array(list(original.values())) @ (vertices - vertices[0])
        delta = relative - relative.mean(axis=0)
        order = np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))
        ring_points = relative[order] - relative[order[0]]
        left, right = ring_points[1:-1], ring_points[2:]
        areas = left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]
        if not np.any(areas > 0):
            continue
        seen_polygons.add(identity)

        labels = list(original)
        ring = []
        barycentrics = {}
        for index in order:
            key = labels[index]
            if key not in original_points:
                original_points[key] = add_point(cell, original[key])
            node = original_points[key]
            ring.append(node)
            barycentrics[node] = original[key]

        for a, b in zip(ring, ring[1:] + ring[:1]):
            if second_order:
                middle = midpoint(cell, a, b, barycentrics)
                edges.update((tuple(sorted((a, middle))), tuple(sorted((middle, b)))))
            else:
                edges.add(tuple(sorted((a, b))))

        a = ring[0]
        for b, c, area in zip(ring[1:-1], ring[2:], areas):
            if area <= 0:
                continue
            if second_order:
                ab = midpoint(cell, a, b, barycentrics)
                bc = midpoint(cell, b, c, barycentrics)
                ca = midpoint(cell, c, a, barycentrics)
                triangles.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
                owners.extend((cell,) * 4)
            else:
                triangles.append((a, b, c))
                owners.append(cell)

    barycentric = np.asarray(barycentric_rows).reshape(-1, 4)
    if second_order:
        a, b = EDGE_ORDER.T
        weights = np.column_stack((barycentric * (2 * barycentric - 1), 4 * barycentric[:, a] * barycentric[:, b]))
    else:
        weights = barycentric
    return CrossSection(
        np.asarray(section_points).reshape(-1, 3), np.asarray(triangles, dtype=int).reshape(-1, 3),
        np.asarray(owners, dtype=int), np.asarray(sorted(edges), dtype=int).reshape(-1, 2),
        np.asarray(source_rows, dtype=int).reshape(-1, mesh.tetrahedra.shape[1]), weights,
    )

"""Three-dimensional cutaways of the browser's reference volume mesh."""

from dataclasses import dataclass

import numpy as np

from section_view import CrossSection
from tet10 import EDGE_ORDER


_CORNER_SHAPES = np.eye(4)
_NODE_SHAPES = np.vstack((_CORNER_SHAPES, _CORNER_SHAPES[EDGE_ORDER].mean(axis=1)))
# Every shared face of these display tetrahedra has the same four-triangle
# subdivision as the original Tet10 exterior. The octahedron diagonal is local.
_SUBTETS = np.array(((0, 4, 6, 7), (1, 4, 5, 8), (2, 5, 6, 9), (3, 7, 8, 9),
                    (4, 9, 6, 7), (4, 9, 7, 8), (4, 9, 8, 5), (4, 9, 5, 6)))


@dataclass(frozen=True)
class Cutaway(CrossSection):
    """Remaining exterior and optional cut faces with original element ownership."""

    source_face_ids: np.ndarray
    cap_edges: np.ndarray


@dataclass(frozen=True)
class _Plane:
    axis: int
    coordinate: float
    keep_positive: bool

    def distances(self, coordinates):
        sign = 1.0 if self.keep_positive else -1.0
        return sign * (coordinates[..., self.axis] - self.coordinate)


def _distance(barycentric, corner_distances):
    value = barycentric @ corner_distances
    near = np.abs(value) <= 16 * np.finfo(float).eps * np.max(np.abs(corner_distances))
    return np.where(near, 0.0, value)


def _clip(polygon, corner_distances):
    if not len(polygon):
        return polygon
    values = _distance(polygon, corner_distances)
    if np.all(values >= 0):
        return polygon
    clipped = []
    for previous in range(-1, len(polygon) - 1):
        current = previous + 1
        first, second = values[previous], values[current]
        if first * second < 0:
            fraction = first / (first - second)
            clipped.append(polygon[previous] + fraction * (polygon[current] - polygon[previous]))
        if second >= 0:
            clipped.append(polygon[current])
    return np.asarray(clipped).reshape(-1, 4)


def _shell_pieces(polygon, distances):
    """Partition the retained union into nonoverlapping convex polygons."""
    if not distances:
        yield polygon
        return
    primary = distances[0]
    sides = _distance(polygon, primary)
    primary_owns_plane = np.any(primary > 0)
    if np.any(sides > 0) or (not np.any(sides < 0) and primary_owns_plane):
        yield _clip(polygon, primary)
    if len(distances) == 2 and (np.any(sides < 0) or not primary_owns_plane):
        remainder = _clip(polygon, -primary)
        secondary = distances[1]
        # An exterior face may lie in the plane while its material lies
        # entirely on the discarded side of that plane.
        if np.any(secondary > 0):
            yield _clip(remainder, secondary)


def _cut_polygon(tetra, corner_distances, corners, plane):
    signed = _distance(tetra, corner_distances)
    if not np.any(signed > 0) or np.all(signed > 0):
        return ()
    points = [tetra[index] for index in np.flatnonzero(signed == 0)]
    for first, second in EDGE_ORDER:
        if signed[first] * signed[second] < 0:
            fraction = signed[first] / (signed[first] - signed[second])
            points.append(tetra[first] + fraction * (tetra[second] - tetra[first]))
    if len(points) < 3:
        return ()
    polygon = np.asarray(points)
    axes = [(plane.axis + offset) % 3 for offset in (1, 2)]
    coordinates = polygon @ (corners[:, axes] - corners[0, axes])
    x, y = (coordinates - coordinates.mean(axis=0)).T
    order = np.argsort(np.arctan2(y, x))
    # The cap faces out toward the removed material.
    return polygon[order[::-1] if plane.keep_positive else order]


class _CutawayBuilder:
    def __init__(self, mesh):
        self.mesh = mesh
        self.corner_nodes = mesh.tetrahedra[:, :4]
        self.corners = mesh.nodes[self.corner_nodes]
        self.origin = mesh.nodes.min(axis=0)
        self.extent = np.ptp(mesh.nodes, axis=0).max()
        self.points = []
        self.parents = []
        self.barycentrics = []
        self.triangles = []
        self.owners = []
        self.source_faces = []
        self.edges = set()
        self.cap_edges = [dict(), dict()]
        self.point_ids = {}
        self.triangle_ids = set()

    def point_id(self, cell, weight):
        corners = self.corners[cell]
        point = corners[0] + weight @ (corners - corners[0])
        key = tuple(np.rint((point - self.origin) * (1e12 / self.extent)).astype(np.int64))
        if key not in self.point_ids:
            self.point_ids[key] = len(self.points)
            self.points.append(point)
            self.parents.append(self.mesh.tetrahedra[cell])
            self.barycentrics.append(weight)
        return self.point_ids[key]

    def append(self, polygon, cell, source_face, *, cap=None, filled=True):
        if len(polygon) < 3:
            return
        identities = list(dict.fromkeys(self.point_id(cell, weight) for weight in polygon))
        if len(identities) < 3:
            return
        new_faces = []
        a = identities[0]
        for b, c in zip(identities[1:-1], identities[2:]):
            key = tuple(sorted((a, b, c)))
            if key in self.triangle_ids:
                continue
            normal = np.cross((self.points[b] - self.points[a]) / self.extent,
                              (self.points[c] - self.points[a]) / self.extent)
            if np.max(np.abs(normal)) > 64 * np.finfo(float).eps:
                self.triangle_ids.add(key)
                new_faces.append((a, b, c))
        if not new_faces:
            return
        ring = [tuple(sorted((first, second))) for first, second in zip(identities, identities[1:] + identities[:1])]
        if filled:
            self.triangles.extend(new_faces)
            self.owners.extend([cell] * len(new_faces))
            self.source_faces.extend([source_face] * len(new_faces))
            self.edges.update(ring)
        if cap is not None:
            edges = self.cap_edges[cap]
            for edge in ring:
                edges[edge] = edges.get(edge, 0) + 1

    def finish(self):
        points = np.asarray(self.points).reshape(-1, 3)
        parents = np.asarray(self.parents, dtype=int).reshape(-1, self.mesh.tetrahedra.shape[1])
        barycentric = np.asarray(self.barycentrics).reshape(-1, 4)
        if self.mesh.tetrahedra.shape[1] == 10:
            a, b = EDGE_ORDER.T
            weights = np.column_stack((barycentric * (2 * barycentric - 1), 4 * barycentric[:, a] * barycentric[:, b]))
        else:
            weights = barycentric
        rims = {edge for cap in self.cap_edges for edge, count in cap.items() if count == 1}
        return Cutaway(points, np.asarray(self.triangles, dtype=int).reshape(-1, 3),
                       np.asarray(self.owners, dtype=int), np.asarray(sorted(self.edges), dtype=int).reshape(-1, 2),
                       parents, weights, np.asarray(self.source_faces, dtype=int),
                       np.asarray(sorted(rims), dtype=int).reshape(-1, 2))


def cutaway(mesh, axis: int, coordinate_mm: float, *, keep_positive=False, filled=True,
            second_axis=None, second_coordinate_mm=None, second_keep_positive=False) -> Cutaway:
    """Clip an exterior at one plane, or remove one two-plane quadrant.

    The retained side is the union of the two chosen half-spaces when there
    are two planes. Displacement is evaluated in each original finite element.
    """
    planes = [_Plane(axis, coordinate_mm, keep_positive)]
    if second_axis is not None or second_coordinate_mm is not None:
        if second_axis == axis:
            raise ValueError("Choose two different axes for a quadrant cutaway.")
        planes.append(_Plane(second_axis, second_coordinate_mm, second_keep_positive))
    if any(plane.axis not in (0, 1, 2) or plane.coordinate is None or not np.isfinite(plane.coordinate)
           for plane in planes):
        raise ValueError("Choose an X, Y or Z plane and a finite coordinate.")

    builder = _CutawayBuilder(mesh)
    node_distances = [plane.distances(mesh.nodes) for plane in planes]
    if any(np.all(values >= 0) for values in node_distances):
        planes = []  # The union retains the entire volume.
    else:
        planes = [plane for plane, values in zip(planes, node_distances) if np.any(values > 0)]
        if not planes:
            return builder.finish()
    corner_distances = [plane.distances(builder.corners) for plane in planes]
    exterior_local_faces = np.zeros((len(mesh.tetrahedra), 4), dtype=bool)
    for face, (nodes, cell) in enumerate(zip(mesh.boundary_faces, mesh.boundary_cells)):
        local = np.argmax(nodes[:, None] == mesh.tetrahedra[cell], axis=1)
        polygon = _NODE_SHAPES[local]
        exterior_local_faces[cell] |= (polygon == 0).all(axis=0)
        distances = [values[cell] for values in corner_distances]
        for piece in _shell_pieces(polygon, distances):
            builder.append(piece, cell, face)

    subtets = _NODE_SHAPES[_SUBTETS] if mesh.tetrahedra.shape[1] == 10 else _CORNER_SHAPES[None]
    for part, (plane, values) in enumerate(zip(planes, corner_distances)):
        candidates = np.flatnonzero((values.max(axis=1) > 0) & (values.min(axis=1) <= 0))
        other = corner_distances[1 - part] if len(planes) == 2 else None
        for cell in candidates:
            for tetra in subtets:
                polygon = _cut_polygon(tetra, values[cell], builder.corners[cell], plane)
                if len(polygon):
                    # Reentrant or boundary faces can lie exactly on the plane.
                    # Their exterior triangles already represent that boundary.
                    if np.any((np.abs(polygon) <= 16 * np.finfo(float).eps).all(axis=0) & exterior_local_faces[cell]):
                        continue
                    if other is not None:
                        polygon = _clip(polygon, -other[cell])
                    builder.append(polygon, cell, -1, cap=part, filled=filled)
    return builder.finish()

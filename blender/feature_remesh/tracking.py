"""Locate grid samples on connected source triangles and retain their provenance."""

import ctypes

import numpy as np
from mathutils import Vector
from mathutils.geometry import closest_point_on_tri

from .guided import values


def _edge_pairs(source, dest):
    low = np.minimum(source, dest).astype(np.uint64)
    keys = (low << 32) | np.maximum(source, dest).astype(np.uint64)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    equal = sorted_keys[:-1] == sorted_keys[1:]
    pair = np.flatnonzero(equal & ~np.r_[False, equal[:-1]] & ~np.r_[equal[1:], False])
    return (
        order[pair],
        order[pair + 1],
        order[~(np.r_[False, equal] | np.r_[equal, False])],
    )


class SourceTriangles:
    def __init__(self, mesh, library, face_shells=None):
        self.xyz = values(mesh.vertices, "co", np.float32, 3)
        mesh.calc_loop_triangles()
        self.tris = values(mesh.loop_triangles, "vertices", np.int32, 3)
        self.polygons = values(mesh.loop_triangles, "polygon_index", np.int32)
        self.first = values(mesh.polygons, "loop_start", np.int32) - 2 * np.arange(
            len(mesh.polygons)
        )
        start = self.tris.ravel()
        end = np.roll(self.tris, -1, axis=1).ravel()
        left, right, boundary = _edge_pairs(start, end)
        adjacency = np.full(len(start), -1, dtype=np.int32)
        if face_shells is not None:
            same = face_shells[self.polygons[left // 3]] == face_shells[self.polygons[right // 3]]
            left, right = left[same], right[same]
        adjacency[left], adjacency[right] = right // 3, left // 3
        if len(boundary):
            vertices = np.unique(np.r_[start[boundary], end[boundary]])
            _, ids = np.unique(self.xyz[vertices], axis=0, return_inverse=True)
            src = ids.reshape(-1)[np.searchsorted(vertices, start[boundary])]
            dst = ids.reshape(-1)[np.searchsorted(vertices, end[boundary])]
            a, b, _ = _edge_pairs(src, dst)
            # UV-split edges can be crossed only when the two sides agree
            # geometrically and have opposite orientation.
            valid = (src[a] == dst[b]) & (dst[a] == src[b]) & (src[a] != dst[a])
            a, b = boundary[a[valid]], boundary[b[valid]]
            if face_shells is not None:
                same = (
                    face_shells[self.polygons[a // 3]]
                    == face_shells[self.polygons[b // 3]]
                )
                a, b = a[same], b[same]
            adjacency[a], adjacency[b] = b // 3, a // 3
        self.adjacency = adjacency
        self.native = library.bremesh_walk_triangles
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.native.argtypes = [
            ptr,
            ptr,
            ptr,
            integer,
            ptr,
            integer,
            ptr,
            integer,
            ptr,
            ptr,
        ]
        self.native.restype = integer

    def locate(self, coordinates, source_hit):
        ids = np.empty(len(coordinates), dtype=np.int32)
        for i, p in enumerate(coordinates):
            hit, _, polygon, _ = source_hit(p, i)
            first = int(self.first[polygon])
            stop = (
                int(self.first[polygon + 1])
                if polygon + 1 < len(self.first)
                else len(self.tris)
            )
            if stop - first == 1:
                ids[i] = first
            else:
                ids[i] = min(
                    range(first, stop),
                    key=lambda f: (
                        (
                            closest_point_on_tri(
                                hit, *(Vector(v) for v in self.xyz[self.tris[f]])
                            )
                            - hit
                        ).length_squared
                    ),
                )
        return ids

    def walk(self, points, parents):
        query = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
        anchors = np.ascontiguousarray(parents, dtype=np.int32).reshape(len(query), -1)
        out = np.empty_like(query)
        faces = np.empty(len(query), dtype=np.int32)
        if not self.native(
            self.xyz.ctypes.data,
            self.tris.ctypes.data,
            self.adjacency.ctypes.data,
            len(self.tris),
            query.ctypes.data,
            len(query),
            anchors.ctypes.data,
            anchors.shape[1],
            out.ctypes.data,
            faces.ctypes.data,
        ):
            raise ValueError("A grid sample lost its source triangle.")
        return out, faces

    def sampler(self, triangles):
        def hit(point, vertex):
            positions, faces = self.walk([point], [triangles[vertex]])
            index = faces[0]
            a, b, c = self.xyz[self.tris[index]]
            normal = Vector(np.cross(b - a, c - a)).normalized()
            result = Vector(positions[0])
            return (
                result,
                normal,
                int(self.polygons[index]),
                (result - Vector(point)).length,
            )

        return hit

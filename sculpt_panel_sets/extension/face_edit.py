"""Scoped Face Set edits on the visible face-adjacency graph."""

import numpy as np

from .surface import components, face_sets, grow_labels, read


class FaceEdit:
    def __init__(self, mesh):
        self.original = face_sets(mesh)
        self.hidden = read(mesh.polygons, "hide", dtype=np.bool_)
        owners = np.repeat(np.arange(len(self.original), dtype=np.int32),
                           read(mesh.polygons, "loop_total", dtype=np.int32))
        edges = read(mesh.loops, "edge_index", dtype=np.int32)
        order = np.argsort(edges, kind="stable")
        sorted_faces = owners[order]
        counts = np.bincount(edges, minlength=len(mesh.edges))
        starts = np.cumsum(counts) - counts
        paired = starts[counts == 2]
        left, right = [sorted_faces[paired]], [sorted_faces[paired + 1]]
        for start, count in zip(starts[counts > 2], counts[counts > 2]):
            i, j = np.triu_indices(count, 1)
            left.append(sorted_faces[start + i])
            right.append(sorted_faces[start + j])
        a, b = np.concatenate(left), np.concatenate(right)
        visible = ~self.hidden[a] & ~self.hidden[b] & (a != b)
        self.manifold_links = np.count_nonzero(visible[:len(paired)])
        self.open_face = np.zeros(len(self.hidden), bool)
        self.open_face[owners[counts[edges] != 2]] = True
        self.open_face[a[self.hidden[b]]] = True
        self.open_face[b[self.hidden[a]]] = True
        self.a, self.b = a[visible], b[visible]
        normals = read(mesh.polygons, "normal", 3)
        self.agreement = np.abs(np.einsum("ij,ij->i", normals[self.a], normals[self.b]))

    def normal_groups(self, eligible, threshold):
        links = (self.agreement > threshold) & eligible[self.a] & eligible[self.b]
        return components(len(eligible), self.a[links], self.b[links])

    def resize(self, member, extend):
        boundary = member[self.a] != member[self.b]
        a, b = self.a[boundary], self.b[boundary]
        member[a] = extend
        member[b] = extend

    def edited_values(self, target, member):
        """Preserve the target ID. Return released faces to touching neighbors."""
        values = self.original.copy()
        values[member & ~self.hidden] = target
        removed = (self.original == target) & ~member & ~self.hidden
        if not removed.any():
            return values
        # Use int64 so the missing sentinel cannot collide with a stored ID.
        missing = np.iinfo(np.int64).max
        owner = np.full(len(values), missing, np.int64)
        for a, b in ((self.a, self.b), (self.b, self.a)):
            touches = removed[a] & ~removed[b] & ~member[b]
            np.minimum.at(owner, a[touches], values[b[touches]])
        interior = removed[self.a] & removed[self.b]
        grow_labels(owner, self.a[interior], self.b[interior], missing)
        isolated = removed & (owner == missing)
        if isolated.any():
            fresh = int(values.max(initial=1)) + 1
            if fresh > np.iinfo(np.int32).max:
                raise ValueError("Face Set IDs exceed the supported integer range")
            owner[isolated] = fresh
        values[removed] = owner[removed]
        return values

"""Face-set interfaces used by Sculpt Panel Sets and the quad cage solver."""
import numpy as np

from . import planner, surface
from .guided import values

MODE = ".sps_border_mode"  # EDGE int: 0 untouched, 1 approved, 2 protected.


class BorderPlan:
    def __init__(self, mesh, target, *, split_normals=False, materials=False,
                 face_set=None, preview=False):
        from .panel_curves import curve_paths, curve_samples

        attr = mesh.attributes.get(".sculpt_face_set")
        if attr is None or not len(mesh.polygons):
            raise ValueError("Paint at least two adjacent Face Sets first")
        self.labels = values(attr.data, "value", np.int32)
        self.xyz = values(mesh.vertices, "co", np.float32, 3)
        self.target = target or max(1, (len(self.labels) + 1) // 2)
        self.pitch = np.sqrt(values(mesh.polygons, "area", np.float32).sum(dtype=float) / self.target)
        self.edges = values(mesh.edges, "vertices", np.int32, 2)
        c = values(mesh.loops, "edge_index", np.int32)
        count = np.bincount(c, minlength=len(self.edges))
        starts = (np.cumsum(count) - count)[count == 2]
        face = np.repeat(np.arange(len(self.labels), dtype=np.int32),
                         values(mesh.polygons, "loop_total", np.int32))
        lr = face[np.argsort(c, kind="stable")[starts[:, None] + [0, 1]]]
        same = self.labels[lr[:, 0]] == self.labels[lr[:, 1]]
        self.patches = surface.connected_faces(len(self.labels), *lr[same].T)
        lr = lr[~same]
        ids = np.flatnonzero(count == 2)[~same]
        sides = np.sort(self.patches[lr], axis=1)
        marks, self.channels, _ = surface.source_edge_marks(mesh, split_normals,
                                     ["material_index"] if materials else ())
        self.fixed_edges = marks
        locked = np.unique(self.edges[marks | (count != 2)])
        layer = mesh.attributes.get(MODE)
        self.modes = values(layer.data, "value", np.int32) if layer else np.zeros(len(self.edges), np.int32)
        hidden = values(mesh.polygons, "hide", np.bool_)
        visible = ~hidden[lr].any(axis=1)
        if face_set is not None:
            visible &= (self.labels[lr] == face_set).any(axis=1)
        # Split exactly where visibility, stored permissions, or explicit marks change.
        state = self.modes[ids].copy()
        eligible = visible if preview else state > 0
        state[(state == 0) & eligible] = 1
        state[~eligible] = 0
        state[marks[ids]] = 3
        lo = np.full(len(self.xyz), 4, np.int8)
        hi = np.full(len(self.xyz), -1, np.int8)
        for col in self.edges[ids].T:
            np.minimum.at(lo, col, state)
            np.maximum.at(hi, col, state)
        locked = np.union1d(locked, np.flatnonzero(lo < hi))
        self.paths = []
        self.keys = []
        self.samples = []
        self.anchors = []
        self.editable = []
        self.protected = []
        self.ids = []
        keys = planner.edge_keys(*self.edges[ids].T)
        order = np.argsort(keys)
        _, paths = curve_paths(self.edges[ids], sides, set(locked))
        for path, first in paths:
            vertices = np.asarray(path, np.int32)
            p = self.xyz[vertices].astype(float)
            # Pin pronounced turns before bounding the deviation on each arc.
            d = planner.unit(np.diff(p, axis=0))
            lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
            corners = np.flatnonzero((np.einsum("ij,ij->i", d[:-1], d[1:]) < .65)
                                     & (np.minimum(lengths[:-1], lengths[1:]) > .5*self.pitch)) + 1
            ends = np.r_[0, corners, len(vertices) - 1]
            self.anchors.append(vertices[ends])
            keep = {0, len(vertices) - 1}
            for a, b in zip(ends[:-1], ends[1:]):
                keep.update(a + j for j in curve_samples(p[a:b+1], path[a] == path[b],
                                                         .25*self.pitch, 4*self.pitch))
            self.samples.append(vertices[sorted(keep)])
            self.paths.append(vertices)
            self.keys.append(tuple(sides[first]))
            self.editable.append(bool(eligible[first] and state[first] != 3))
            self.protected.append(state[first] != 1)
            self.ids.append(ids[order[np.searchsorted(keys[order], planner.edge_keys(vertices[:-1], vertices[1:]))]])
        if preview and not any(self.editable):
            raise ValueError("No visible editable borders in this scope")

    def save(self, mesh, *, clear=False):
        for ids, editable, locked in zip(self.ids, self.editable, self.protected):
            if editable:
                self.modes[ids] = 0 if clear else (2 if locked else 1)
        layer = mesh.attributes.get(MODE)
        if not self.modes.any():
            if layer is not None:
                mesh.attributes.remove(layer)
            mesh.update()
            return
        layer = layer or mesh.attributes.new(MODE, "INT", "EDGE")
        layer.data.foreach_set("value", self.modes)
        mesh.update()

    def guides(self):
        curves = {}
        anchors = []
        fixed = self.fixed_edges.copy()
        for i, path in enumerate(self.paths):
            vertices = path if self.protected[i] else self.samples[i]
            if self.protected[i]:
                fixed[self.ids[i]] = True
            anchors.append(path if self.protected[i] else self.anchors[i])
            pts = self.xyz[vertices]
            curves.setdefault(self.keys[i], []).extend(zip(pts[:-1], pts[1:]))
        return np.unique(np.concatenate(anchors)), curves, fixed

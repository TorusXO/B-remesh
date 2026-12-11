"""Screen-space face brush with visible-surface picking and a cached tile index."""

import math
import numpy as np

from .surface import read


class FaceBrush:
    tile_size = 32

    def __init__(self, mesh, hidden):
        self.centers = read(mesh.polygons, "center", 3)
        self.hidden = hidden
        self.view_key = None

    def prepare(self, matrix, width, height):
        transform = np.asarray(matrix, dtype=np.float64)
        key = (transform.tobytes(), width, height)
        if key == self.view_key:
            return
        self.viewport = (width, height)
        self.inverse = np.linalg.inv(transform)
        clip = self.centers @ transform[:, :3].T + transform[:, 3]
        w = clip[:, 3]
        valid = (~self.hidden & (w > 0) & (np.abs(clip[:, 2]) <= w))
        self.xy = ((clip[:, :2] / np.where(valid, w, 1)[:, None] + 1)
                   * np.array([width * .5, height * .5])).astype(np.float32)
        valid &= (self.xy[:, 0] >= 0) & (self.xy[:, 0] < width)
        valid &= (self.xy[:, 1] >= 0) & (self.xy[:, 1] < height)
        faces = np.flatnonzero(valid)
        tile = (self.xy[faces] // self.tile_size).astype(np.int32)
        self.cols = math.ceil(width / self.tile_size)
        self.rows = math.ceil(height / self.tile_size)
        ids = tile[:, 1] * self.cols + tile[:, 0]
        self.sorted_faces = faces[np.argsort(ids, kind="stable")]
        self.offset = np.r_[0, np.cumsum(np.bincount(ids, minlength=self.cols*self.rows))]
        self.visible = np.full(len(self.centers), -1, dtype=np.int8)
        self.view_key = key

    def dab(self, xy, radius, hit, first_face):
        x, y = xy
        lo = np.maximum(np.floor((np.asarray(xy)-radius) / self.tile_size).astype(int), 0)
        hi = np.minimum(np.floor((np.asarray(xy)+radius) / self.tile_size).astype(int),
                        (self.cols-1, self.rows-1))
        found = []
        for row in range(lo[1], hi[1]+1):
            start = row*self.cols + lo[0]
            end = row*self.cols + hi[0]+1
            faces = self.sorted_faces[self.offset[start]:self.offset[end]]
            delta = self.xy[faces] - (x, y)
            faces = faces[np.einsum("ij,ij->i", delta, delta) <= radius*radius]
            new = faces[self.visible[faces] < 0]
            if len(new):
                # Unproject all near-plane ray origins in one batch. Test each
                # center once per view so repeated brush strokes reuse visibility.
                clip = np.ones((len(new), 4))
                clip[:, :2] = self.xy[new] * (2 / np.asarray(self.viewport)) - 1
                clip[:, 2] = -1
                local = clip @ self.inverse.T
                origins = local[:, :3] / local[:, 3, None]
                directions = self.centers[new] - origins
                directions /= np.maximum(np.linalg.norm(directions, axis=1)[:, None], 1e-30)
                self.visible[new] = [first_face(o, d) == f for f, o, d in zip(new, origins, directions)]
            found.extend(faces[self.visible[faces] == 1])
        # The center ray also handles big polygons whose centers lie outside the dab.
        center, _ = hit(xy)
        if center >= 0:
            found.append(center)
        return np.asarray(found, dtype=np.intp)

"""Area-based cleanup of the connected regions in a normals preview."""

import numpy as np

from .surface import components, read


def surface_areas(obj):
    linear = np.asarray(obj.matrix_world.to_3x3(), dtype=np.float64)
    x, y, z = linear.T
    adjugate = np.stack((np.cross(y, z), np.cross(z, x), np.cross(x, y)))
    normals = read(obj.data.polygons, "normal", 3)
    return read(obj.data.polygons, "area") * np.linalg.norm(normals @ adjugate, axis=1)


class CleanupRegions:
    def __init__(self, edit, areas, labels, scope):
        self.labels = labels
        self.scope = scope
        a, b = edit.a[:edit.manifold_links], edit.b[:edit.manifold_links]
        border = edit.open_face.copy()
        border[a[~scope[b]]] = True
        border[b[~scope[a]]] = True
        inside = scope[a] & scope[b]
        self.a, self.b = a[inside], b[inside]
        same = labels[self.a] == labels[self.b]
        roots = components(len(scope), self.a[same], self.b[same])
        unique, inverse = np.unique(roots[scope], return_inverse=True)
        self.region = np.zeros(len(scope), np.int32)
        self.region[scope] = inverse
        self.area = np.bincount(inverse, weights=areas[scope], minlength=len(unique))
        self.open_region = np.zeros(len(unique), bool)
        self.open_region[self.region[scope & border]] = True
        left, right = self.region[self.a[~same]], self.region[self.b[~same]]
        # Compress repeated face contacts on long panel borders into region edges.
        n = len(unique)
        pairs = np.unique(np.minimum(left, right).astype(np.int64)*n + np.maximum(left, right))
        self.left, self.right = np.divmod(pairs, max(1, n))
        shell = components(n, self.left, self.right)
        largest = np.zeros(n)
        np.maximum.at(largest, shell, self.area)
        self.reference = largest[shell]
        self.region_label = labels[unique]
        self.cached_key = None

    def classify(self, kind, percent):
        limit = self.reference * (percent / 100)
        small = (self.area <= limit) & (self.area < self.reference)
        l, r = self.left, self.right
        joins = small[l] & small[r]
        n = len(small)
        cluster = components(n, l[joins], r[joins])
        mixed = small[l] != small[r]
        local = cluster[np.where(small[l[mixed]], l[mixed], r[mixed])]
        neighbor = np.where(small[l[mixed]], r[mixed], l[mixed])
        low = np.full(n, n, np.int32)
        high = np.full(n, -1, np.int32)
        np.minimum.at(low, local, neighbor)
        np.maximum.at(high, local, neighbor)
        if kind == "MERGE":
            valid = high > low
        else:
            exposed = np.zeros(n, bool)
            exposed[cluster[self.open_region]] = True
            size = np.bincount(cluster, weights=self.area, minlength=n)
            valid = (low == high) & ~exposed & (size <= limit)
        self.eligible = np.zeros(len(self.scope), bool)
        self.eligible[self.scope] = (small & valid[cluster])[self.region[self.scope]]
        self.host = low[cluster]
        self.cached_key = kind, percent

    def apply(self, kind, percent, mask):
        result = self.labels.copy()
        if not mask.any() or not self.area.size:
            return result
        if self.cached_key != (kind, percent):
            self.classify(kind, percent)
        use = mask & self.eligible
        if not use.any():
            return result
        if kind == "CLEAN":
            result[use] = self.region_label[self.host[self.region[use]]]
        else:
            # Separate painted strokes stay independent even in the same channel.
            links = use[self.a] & use[self.b]
            patch = components(len(use), self.a[links], self.b[links])[use]
            region = self.region[use]
            largest = np.zeros(len(use))
            np.maximum.at(largest, patch, self.area[region])
            winners = self.area[region] == largest[patch]
            owner = np.full(len(use), len(self.area), np.int32)
            np.minimum.at(owner, patch[winners], region[winners])
            result[use] = self.region_label[owner[patch]]
        return result

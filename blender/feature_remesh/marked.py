"""Carry marked source edges through decimation, quad pairing, and row subdivision."""

import numpy as np
from mathutils.kdtree import KDTree

from . import planner
from .guided import values

LAYER = ".b_remesh_mark_parent"


def edge_labels(mesh, pairs, labels):
    """Look up exact indexed edges, including boundaries. Zero means unmarked."""
    edges = values(mesh.edges, "vertices", np.int32, 2)
    keys = planner.edge_keys(*edges.T)
    order = np.argsort(keys)
    wanted = planner.edge_keys(*pairs.T)
    ids = order[np.minimum(np.searchsorted(keys[order], wanted), len(order) - 1)]
    if not np.array_equal(keys[ids], wanted):
        raise ValueError("A marked edge disappeared from the working grid.")
    result = np.zeros(len(edges), np.int32)
    result[ids] = labels
    return result


def write_labels(mesh, pairs, labels):
    data = edge_labels(mesh, pairs, labels)
    layer = mesh.attributes.get(LAYER) or mesh.attributes.new(LAYER, "INT", "EDGE")
    layer.data.foreach_set("value", data)


def marked_edges(mesh):
    attr = mesh.attributes.get(LAYER)
    if attr is None:
        return np.empty((0, 2), np.int32), np.empty(0, np.int32)
    edges = values(mesh.edges, "vertices", np.int32, 2)
    labels = values(attr.data, "value", np.int32)
    return edges[labels > 0], labels[labels > 0]


def space_region_triangles(mesh):
    """Improve long triangle fans next to a fixed border before pairing quads."""
    import bmesh
    from math import pi
    from mathutils.bvhtree import BVHTree

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        layer = bm.edges.layers.int[LAYER]
        surface = BVHTree.FromBMesh(bm)
        fixed = {v for e in bm.edges if e[layer] or not e.is_manifold
                 or e.calc_face_angle() >= pi / 4 for v in e.verts}
        movable = [v for v in bm.verts if v not in fixed and v.link_faces]
        for _ in range(6):
            edges = [e for e in bm.edges if not e[layer] and e.is_manifold
                     and e.calc_face_angle() < pi / 4]
            bmesh.ops.beautify_fill(bm, faces=list(bm.faces), edges=edges, method="AREA")
            for vertex in movable:
                rest = vertex.co.copy()
                mean = sum((e.other_vert(vertex).co for e in vertex.link_edges),
                           rest * 0) / len(vertex.link_edges)
                point = surface.find_nearest(rest.lerp(mean, 0.45))[0]
                fan = list(vertex.link_faces)
                normals = [f.normal.copy() for f in fan]
                vertex.co = point
                for face in fan:
                    face.normal_update()
                if any(f.normal.dot(n) < 0.65 for f, n in zip(fan, normals)):
                    vertex.co = rest
                    for face in fan:
                        face.normal_update()
        bm.to_mesh(mesh)
    finally:
        bm.free()


def separate_diagonals(mesh, xyz, triangles, shells):
    return separate_diagonals_with_parents(mesh, xyz, triangles, shells)[:3]


def separate_diagonals_with_parents(mesh, xyz, triangles, shells):
    """Keep tessellation diagonals private when adjacent polygons use the same endpoints."""
    if len(mesh.polygons) == len(triangles):
        return xyz, triangles, shells, None
    keys = planner.edge_keys(triangles, np.roll(triangles, -1, axis=1))
    unique, count = np.unique(keys, return_counts=True)
    bad = np.flatnonzero(np.isin(keys.ravel(), unique[count > 2]))
    if not len(bad):
        return xyz, triangles, shells, None
    face = values(mesh.loop_triangles, "polygon_index", np.int32)
    loops = values(mesh.loop_triangles, "loops", np.int32, 3)
    sizes = values(mesh.polygons, "loop_total", np.int32)
    f, k = bad // 3, bad % 3
    step = np.abs(loops[f, k].astype(np.int64) - loops[f, (k + 1) % 3])
    internal = (step != 1) & (step != sizes[face[f]] - 1)
    f, k = f[internal], k[internal]
    if not len(f):
        return xyz, triangles, shells, None
    # Ownership includes the polygon; unrelated triangles may have the same
    # geometric midpoint but must not share that new vertex.
    _, first, inv = np.unique(
        np.column_stack((face[f].astype(np.uint64), keys[f, k])),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    mids = 0.5 * (
        xyz[triangles[f[first], k[first]]]
        + xyz[triangles[f[first], (k[first] + 1) % 3]]
    )
    split_faces = np.unique(f)
    centers = xyz[triangles[split_faces]].mean(axis=1)
    mid_index = dict(zip(zip(f, k), len(xyz) + inv.ravel()))
    replacements = []
    parents = []
    for i, fi in enumerate(split_faces):
        start = len(replacements)
        center = len(xyz) + len(mids) + i
        for j in range(3):
            a, b = triangles[fi, j], triangles[fi, (j + 1) % 3]
            mid = mid_index.get((fi, j))
            if mid is None:
                replacements.append((a, b, center))
            else:
                replacements.extend(((a, mid, center), (mid, b, center)))
        parents.extend([fi] * (len(replacements) - start))
    keep = np.ones(len(triangles), bool)
    keep[split_faces] = False
    if shells is not None:
        shells = np.r_[
            shells, shells[triangles[f[first], 0]], shells[triangles[split_faces, 0]]
        ]
    return (
        np.vstack((xyz, mids, centers)),
        np.vstack((triangles[keep], replacements)).astype(np.uint32),
        shells,
        np.r_[np.flatnonzero(keep), parents].astype(np.int32),
    )


class EdgeMarks:
    def __init__(self, mesh, ids, channels, *, region_layers=()):
        self.region_layers = region_layers
        self.pairs = values(mesh.edges, "vertices", np.int32, 2)[ids]
        self.labels = np.arange(1, len(ids) + 1, dtype=np.int32)
        self.channels = {
            name: data[ids] for name, data in channels.items() if data is not None
        }
        self.source_xyz = values(mesh.vertices, "co", np.float32, 3)[self.pairs]
        self.partner = np.arange(len(ids) + 1, dtype=np.int32)
        self.side = 1

    def prepare_symmetry(self, mesh, axis, *, copy_one_side=False, source_side=0):
        # Plan the side bearing the marks. If marks occur on both sides,
        # protect corresponding edges before simplifying the chosen half.
        self.axis = axis
        coordinates = self.source_xyz[:, :, axis]
        negative = coordinates.max(axis=1) <= 0
        positive = coordinates.min(axis=1) >= 0
        self.side = source_side or (-1 if negative.sum() > positive.sum() else 1)
        self.copy_one_side = copy_one_side
        if copy_one_side:
            # The other half is replaced. Its triangulation and mark channels
            # need not correspond to the planning side. Keep crossing segments
            # so the bisector can retain their portion up to the symmetry plane.
            signed = self.side * coordinates
            keep = (signed.max(axis=1) > 0) | (signed == 0).all(axis=1)
            self.pairs = self.pairs[keep]
            self.source_xyz = self.source_xyz[keep]
            self.channels = {name: data[keep] for name, data in self.channels.items()}
            self.partner = np.arange(len(self.pairs) + 1, dtype=np.int32)
            self.labels = self.partner[1:].copy()
            return
        other = np.flatnonzero(coordinates.mean(axis=1) * self.side < 0)
        if not len(other):
            return
        edges = values(mesh.edges, "vertices", np.int32, 2)
        keys = planner.edge_keys(*edges.T)
        marked_keys = dict(zip(planner.edge_keys(*self.pairs.T), self.labels))
        # Only query endpoints of marks. Allow import roundoff, then require
        # that the two reflected endpoints are joined by an actual source edge.
        xyz = values(mesh.vertices, "co", np.float32, 3)
        tree = KDTree(len(xyz))
        for i, p in enumerate(xyz):
            tree.insert(p, i)
        tree.balance()
        sorted_keys = np.sort(keys)
        tol = np.ptp(xyz, axis=0).max() * 2e-6
        pairs, labels = [], []
        for row in other:
            pts = self.source_xyz[row].copy()
            pts[:, axis] *= -1
            hits = [tree.find(p) for p in pts]
            key = planner.edge_keys(hits[0][1], hits[1][1])
            where = np.searchsorted(sorted_keys, key)
            present = where < len(sorted_keys) and sorted_keys[where] == key
            if max(h[2] for h in hits) > tol or not present:
                raise ValueError(
                    "Marked edges on opposite sides have no matching mirrored edge. Enable Mirror One Side to copy the more heavily marked half."
                )
            label = self.labels[row]
            opposite = marked_keys.get(key)
            if opposite is None:
                pairs.append([h[1] for h in hits])
                labels.append(label)
            else:
                self.partner[opposite] = label
                self.partner[label] = opposite
        if pairs:
            self.pairs = np.vstack((self.pairs, pairs)).astype(np.int32)
            self.labels = np.r_[self.labels, np.asarray(labels, np.int32)]

    def stitch(self, original, source_ids, compact, child_keys=None, points=None):
        # Follow triangle corners through the importer's welded/split fans.
        # Coincident sheets can have different marks.
        keys = planner.edge_keys(*self.pairs.T)
        order = np.argsort(keys)
        keys = keys[order]
        pairs, labels = [], []
        for start in range(0, len(compact), 131072):
            chunk = slice(start, start + 131072)
            tris = original[source_ids[chunk]]
            k = planner.edge_keys(tris, np.roll(tris, -1, axis=1))
            if child_keys is not None:
                first_child = len(compact) - len(child_keys)
                offset = max(0, first_child - start)
                if offset < len(k):
                    child = start + offset - first_child
                    k[offset:] = child_keys[child : child + len(k) - offset]
            ix = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
            rows, side = np.nonzero(keys[ix] == k)
            if len(rows):
                f = compact[chunk]
                pairs.append(np.column_stack((f[rows, side], f[rows, (side + 1) % 3])))
                labels.append(self.labels[order[ix[rows, side]]])
        if not pairs:
            raise ValueError("The marked edges are absent from the stitched surface.")
        pairs = np.vstack(pairs)
        labels = np.concatenate(labels)
        keys = planner.edge_keys(*pairs.T)
        order = np.argsort(keys, kind="stable")
        same = keys[order[:-1]] == keys[order[1:]]
        left, right = labels[order[:-1][same]], labels[order[1:][same]]
        groups = planner.Sets(len(self.source_xyz) + 1)
        for a, b in zip(left[left != right], right[left != right]):
            groups.join(a, b)
        roots = np.fromiter(
            (groups.root(i) for i in range(len(self.source_xyz) + 1)), dtype=np.int32
        )
        if not np.array_equal(np.unique(roots[labels]), np.unique(roots[1:])):
            raise ValueError("A marked edge is absent from the stitched surface.")
        _, ids = np.unique(keys, return_index=True)
        self.pairs = pairs[ids]
        root, first, compact = np.unique(roots, return_index=True, return_inverse=True)
        compact = compact.ravel()
        # Both sides of an imported UV split become one geometric edge.
        # Union their flags, retaining an unambiguous nonzero numeric weight.
        for name, old in self.channels.items():
            out = np.zeros(len(root), old.dtype)
            dst = compact[1:]
            np.maximum.at(out, dst, old)
            if np.any((old != 0) & (old != out[dst])):
                raise ValueError(
                    f"Coincident imported edges have different {name} weights."
                )
            self.channels[name] = out[1:]
        self.source_xyz = self.source_xyz[first[1:] - 1]
        self.partner = compact[self.partner[first]].astype(np.int32)
        self.labels = compact[labels[ids]].astype(np.int32)

        if points is not None:
            # A repaired branch has a separate, exact midpoint per sheet.
            # Keep the expected multiplicity of each half through decimation.
            self.stitched_segments = self.segment_codes(points[self.pairs], self.labels)

    def segment_codes(self, points, labels):
        # Encode each edge as the full source segment or one of its halves.
        reference = self.source_xyz[labels - 1].copy()
        tolerance = 2e-6 * np.linalg.norm(reference[:, 1] - reference[:, 0], axis=1)
        tolerance = np.asarray(tolerance).reshape(-1, 1, 1)

        def classify(ref):
            mid = ref.mean(axis=1)
            code = np.full(len(points), -1, np.int32)
            for i, segment in enumerate(
                (
                    ref,
                    np.stack((ref[:, 0], mid), axis=1),
                    np.stack((mid, ref[:, 1]), axis=1),
                )
            ):
                same = (abs(points - segment) <= tolerance).all(axis=(1, 2))
                same |= (abs(points[:, ::-1] - segment) <= tolerance).all(axis=(1, 2))
                code[(code < 0) & same] = i
            return code

        code = classify(reference)
        if hasattr(self, "axis"):
            reference[:, :, self.axis] *= -1
            other = classify(reference)
            code = np.where(code >= 0, code, other)
        return np.where(code >= 0, 3 * labels + code, -1)

    def check_proxy(self, mesh):
        pairs, labels = marked_edges(mesh)
        if not len(pairs):
            raise ValueError("Simplification removed the marked edge network.")
        xyz = values(mesh.vertices, "co", np.float32, 3)
        points = xyz[pairs]
        expected = self.source_xyz[labels - 1]
        tolerance = max(float(np.ptp(xyz, axis=0).max()) * 2e-6, 1e-12)

        if hasattr(self, "stitched_segments"):
            codes = self.segment_codes(points, labels)
            required = self.stitched_segments
            valid = (codes >= 0) & np.isin(codes, required)
            if (required < 0).any() or not np.array_equal(
                np.sort(codes[valid]), np.sort(required)
            ):
                raise ValueError("Simplification lost part of a marked source edge.")
            write_labels(mesh, pairs[valid], labels[valid])
            return

        def same(points, reference):
            return (abs(points - reference) <= tolerance).all(axis=(1, 2)) | (
                abs(points - reference[:, ::-1]) <= tolerance
            ).all(axis=(1, 2))

        valid = same(points, expected)
        if hasattr(self, "axis"):
            other = expected.copy()
            other[:, :, self.axis] *= -1
            valid |= same(points, other)
        # Blender can interpolate integer edge data while collapsing nearby
        # edges. Only use the surviving edges with the original endpoints.
        write_labels(mesh, pairs[valid], labels[valid])
        if len(np.unique(labels[valid])) != len(self.source_xyz):
            raise ValueError(
                "Simplification could not retain every marked edge. Increase Quad Count."
            )

    def legacy_features(self):
        from mathutils import Vector

        channels = self.channels

        def value(name, i, default):
            return channels[name][i] if name in channels else default

        return [
            (
                Vector(a),
                Vector(b),
                (
                    bool(value("use_seam", i, False)),
                    bool(value("use_edge_sharp", i, False)),
                    float(value("crease_edge", i, 0)),
                    bool(value("feature_remesh_guide", i, False)),
                    frozenset(),
                    float(value("bevel_weight_edge", i, 0)),
                ),
            )
            for i, (a, b) in enumerate(self.source_xyz)
        ]

    def apply(self, mesh):
        pairs, labels = marked_edges(mesh)
        if not np.array_equal(
            np.unique(labels), np.arange(1, len(self.source_xyz) + 1)
        ):
            raise ValueError("The cage could not retain every marked edge.")
        xyz = values(mesh.vertices, "co", np.float32, 3)
        points = xyz[pairs].astype(np.float64)
        reference = self.source_xyz.astype(np.float64)
        if getattr(self, "copy_one_side", False):
            signed = reference[:, :, self.axis] * self.side
            row, col = np.nonzero(signed < 0)
            if len(row):
                a, b = reference[row, col], reference[row, 1 - col]
                t = signed[row, col] / (signed[row, col] - signed[row, 1 - col])
                reference[row, col] = a + t[:, None] * (b - a)
                reference[row, col, self.axis] = 0
        expected = reference[labels - 1]
        tolerance = max(
            float(np.max(np.abs(xyz))) * 8 * np.finfo(np.float32).eps, 1e-10
        )

        def intervals(reference):
            a = reference[:, 0, None, :]
            d = reference[:, 1] - reference[:, 0]
            den = np.maximum((d * d).sum(axis=1), 1e-30)
            t = ((points - a) * d[:, None]).sum(axis=2) / den[:, None]
            clamped = np.clip(t, 0, 1)
            distance = np.linalg.norm(
                points - a - clamped[:, :, None] * d[:, None], axis=2
            ).max(axis=1)
            return distance, np.sort(clamped, axis=1)

        error, span = intervals(expected)
        if hasattr(self, "axis"):
            reflected = expected.copy()
            reflected[:, :, self.axis] *= -1
            other, alternate = intervals(reflected)
            span[other < error] = alternate[other < error]
            error = np.minimum(error, other)
        if (error > tolerance).any():
            raise ValueError(
                "An output row left a marked edge. Check the symmetry plane or increase Quad Count."
            )
        # Every parent segment must be covered end to end, including paths
        # truncated by a mirror plane. Reflected paths may overlap in t.
        order = np.lexsort((span[:, 0], labels))
        ids = labels[order]
        lo, hi = span[order].T
        end = np.maximum.accumulate(2.0 * ids + hi) - 2.0 * ids
        first = np.r_[True, ids[:-1] != ids[1:]]
        last = np.r_[first[1:], True]
        lengths = np.linalg.norm(reference[:, 1] - reference[:, 0], axis=1)
        allowed = tolerance / np.maximum(lengths[ids - 1], 1e-30)
        if (
            np.any(lo[first] > allowed[first])
            or np.any(1 - end[last] > allowed[last])
            or np.any((lo[1:] - end[:-1] > allowed[1:]) & ~first[1:])
        ):
            raise ValueError(
                "A marked edge has a gap in its output row. Check the symmetry plane or increase Quad Count."
            )
        all_labels = values(mesh.attributes[LAYER].data, "value", np.int32)
        for name, src in self.channels.items():
            data = np.r_[np.zeros(1, src.dtype), src][all_labels]
            if name in ("use_seam", "use_edge_sharp"):
                mesh.edges.foreach_set(name, data)
            else:
                attr = mesh.attributes.get(name) or mesh.attributes.new(
                    name, "BOOLEAN" if src.dtype == np.bool_ else "FLOAT", "EDGE"
                )
                attr.data.foreach_set("value", data)
        mesh.attributes.remove(mesh.attributes[LAYER])
        mesh.update()


def plan(cage, target, lines, sharp, region_rows=False):
    xyz = values(cage.vertices, "co", np.float32, 3)
    cells = values(cage.loops, "vertex_index", np.int32).reshape(-1, 4)
    edges, ids = planner.edge_table(cells)
    pairs, labels = marked_edges(cage)
    if len(cells) > max(target + 1, target * 1.025):
        raise ValueError(
            f"The cage needs at least {len(cells):,} quads to retain its fixed edges at this resolution. Increase Quad Count or mark fewer edges."
        )
    keys = planner.edge_keys(*edges.T)
    fixed_keys = planner.edge_keys(*pairs.T)
    inds = np.searchsorted(keys, fixed_keys)
    owners = np.arange(len(xyz))
    if region_rows and np.all(np.unique(pairs, return_counts=True)[1] == 2):
        # A closed separator gets one continuous row on each side. Its
        # original vertices stay on the centerline and keep their parents.
        coords, faces, lineage, added = planner.collar_cycles(
            xyz, cells, edges, ids, np.isin(keys, fixed_keys), open_paths=True, trim=False
        )
        if added and len(faces) <= target:
            sides = np.roll(coords[faces], -1, axis=1) - coords[faces]
            turns = np.cross(np.roll(sides, 1, axis=1), sides)
            if np.all((turns * turns.sum(axis=1, keepdims=True)).sum(axis=2) > 0):
                xyz, cells, owners = coords, faces, lineage
                edges, ids = planner.edge_table(cells)
                keys = planner.edge_keys(*edges.T)
                inds = np.searchsorted(keys, fixed_keys)
    rails, _ = planner.feature_rails(xyz, cells, edges, ids, lines, sharp and not region_rows)
    rails[inds] = True
    contour = cage.attributes.get(".b_remesh_outline")
    outlines = np.empty(0, np.uint64)
    if contour:
        ends = values(cage.edges, "vertices", np.int32, 2)[
            values(contour.data, "value", np.bool_)
        ]
        outlines = planner.edge_keys(*ends.T)
        rails |= np.isin(keys, outlines)
    counts = planner.intervals(xyz, cells, edges, ids, target, rebalance=True)
    grid = planner.tessellate(xyz, cells, edges, ids, counts, keys[rails], outlines)
    # tessellate packs interior edge samples in edge-index order.
    starts = np.r_[len(xyz), len(xyz) + np.cumsum(counts - 1)]
    n = counts[inds]
    owner = np.repeat(np.arange(len(inds)), n)
    offset = np.arange(len(owner)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
    e = inds[owner]
    a = np.where(offset == 0, edges[e, 0], starts[e] + offset - 1)
    b = np.where(offset == n[owner] - 1, edges[e, 1], starts[e] + offset)
    return grid, (np.column_stack((a, b)).astype(np.int32), labels[owner]), owners

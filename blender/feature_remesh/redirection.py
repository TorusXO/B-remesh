"""Redirect short quad rows with a fixed-boundary patch and a movable three- or five-edge pole."""

from functools import lru_cache

import numpy as np

from .detail import unit
from .planner import edge_keys, edge_table


def _sides(q):
    return np.roll(q, -1, axis=1) - q


def _quality(q):
    edges = _sides(q)
    lengths = np.linalg.norm(edges, axis=2)
    return lengths.max(axis=1) / np.maximum(lengths.min(axis=1), 1e-30)


def _strip_jump(faces, p):
    """Largest transverse width change between two faces of a patch."""
    _, ids = edge_table(faces)
    area2 = np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)
    length = np.linalg.norm(_sides(p), axis=2)
    width = (
        area2[:, None] / np.maximum(length + np.roll(length, 2, axis=1), 1e-30)
    ).ravel()
    order = np.argsort(ids.ravel(), kind="stable")
    pair = ids.ravel()[order[:-1]] == ids.ravel()[order[1:]]
    a, b = width[order[:-1][pair]], width[order[1:][pair]]
    return np.max(np.maximum(a, b) / np.maximum(np.minimum(a, b), 1e-30), initial=1)


def _ring(faces, center):
    """Return the oriented simple disk boundary if only its center is interior."""
    pairs = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
    _, inverse, count = np.unique(
        edge_keys(*pairs.T), return_inverse=True, return_counts=True
    )
    border = pairs[count[inverse.reshape(-1)] == 1]
    next_vertex = dict(border)
    if (
        len(next_vertex) != len(border)
        or len(set(faces.ravel()) - next_vertex.keys()) not in (1, 2)
        or center in next_vertex
    ):
        return ()
    loop = [border[0, 0]]
    while len(loop) < len(border):
        nxt = next_vertex.get(loop[-1])
        if nxt is None or nxt in loop:
            return ()
        loop.append(nxt)
    return tuple(loop) if next_vertex.get(loop[-1]) == loop[0] else ()


def _patterns(rim, center, xyz, n):
    """Clip boundary quads, then connect alternating rim vertices to the pole."""

    def ears(loop, count, tiles):
        if not count:
            for parity in range(2):
                cycle = loop[parity:] + loop[:parity]
                fan = [
                    (center, cycle[i], cycle[i + 1], cycle[(i + 2) % len(cycle)])
                    for i in range(0, len(cycle), 2)
                ]
                yield tiles + fan, cycle[::2]
            return
        for k in range(len(loop)):
            seq = loop[k:] + loop[:k]
            face = seq[:4]
            pts = xyz[list(face)]
            sides = np.roll(pts, -1, axis=0) - pts
            if (np.cross(np.roll(sides, 1, axis=0), sides) @ n > 0).all():
                yield from ears((seq[0],) + seq[3:], count - 1, tiles + [face])

    # Removing one crowded interior sample lets a strip end directly on a
    # three-/five-valence transition at the panel side of the patch.
    @lru_cache(None)
    def fill(loop):
        if len(loop) == 2:
            return [()]
        choices = []
        for a in range(1, len(loop) - 2, 2):
            for b in range(a + 1, len(loop) - 1, 2):
                face = (loop[0], loop[a], loop[b], loop[-1])
                pts = xyz[list(face)]
                e = np.roll(pts, -1, axis=0) - pts
                if (np.cross(np.roll(e, 1, axis=0), e) @ n <= 0).any():
                    continue
                for left in fill(loop[: a + 1]):
                    for mid in fill(loop[a : b + 1]):
                        for right in fill(loop[b:]):
                            choices.append((face,) + left + mid + right)
        return choices

    if len(rim) <= 12:
        for tiles in fill(rim):
            yield list(tiles), ()
    for degree in (3, 5):
        count = len(rim) // 2 - degree
        if 0 <= count <= 2:
            yield from ears(rim, count, [])


def _candidates(xyz, cells, center, patch, degree, pinned, existing, tracker, seeds):
    old = cells[patch]
    rim = _ring(old, center)
    if not rim or len(rim) > 14:
        return []
    basep = xyz[old]
    normals = np.cross(basep[:, 2] - basep[:, 0], basep[:, 3] - basep[:, 1])
    n = unit(normals.sum(axis=0))
    if (unit(normals) @ n).min() < 0.45:
        return []
    old_edges = np.unique(edge_keys(old, np.roll(old, -1, axis=1)))
    verts = np.unique(old)
    interior = ~np.isin(verts, rim)
    if pinned[verts[interior]].any() or len(verts) - len(old_edges) + len(old) != 1:
        return []
    old_degrees = np.array([np.count_nonzero(old == v) for v in verts])
    old_worst = _quality(basep).max()
    old_sides = unit(_sides(basep))
    corner_floor = np.clip(
        (np.cross(np.roll(old_sides, 1, axis=1), old_sides) @ n).min() * 0.75,
        0.0005,
        0.025,
    )
    removals = []
    positions, templates, initial_seeds = [], [], []
    seen = set()
    for faces, spokes in _patterns(rim, center, xyz, n):
        q = np.asarray(faces)
        keys = np.unique(edge_keys(q, np.roll(q, -1, axis=1)))
        signature = tuple(keys)
        if signature in seen or np.array_equal(keys, old_edges):
            continue
        seen.add(signature)
        new_edges = np.setdiff1d(keys, old_edges, assume_unique=True)
        where = np.searchsorted(existing, new_edges)
        if (existing[np.minimum(where, len(existing) - 1)] == new_edges).any():
            continue
        delta = np.array([np.count_nonzero(q == v) for v in verts]) - old_degrees
        valence = degree[verts] + delta
        if (
            ((valence < 3) & (~interior | (valence != 0)))
            | (valence > np.maximum(5, degree[verts]))
        ).any():
            continue
        if (pinned[verts] & (abs(valence - 4) > abs(degree[verts] - 4))).any():
            continue
        # The pole is free to leave the crowded lip. Try positions inside the
        # fan, then fit them back to the source from the pole's own triangle.
        if not spokes:
            sides = _sides(xyz[q])
            corners = np.cross(np.roll(sides, 1, axis=1), sides)
            if ((corners * corners.sum(axis=1, keepdims=True)).sum(axis=2) <= 0).any():
                continue
            quality = _quality(xyz[q]).max()
            if quality < 0.9 * old_worst:
                removals.append((quality, q, None, None))
            continue
        mid = xyz[list(spokes)].mean(axis=0)
        for t in (1.0, 0.65, 0.3):
            positions.append(xyz[center] + t * (mid - xyz[center]))
            templates.append(q)
            initial_seeds.append(seeds[center])
    if not positions:
        return removals
    points, triangles = tracker.walk(positions, initial_seeds)
    q = np.asarray(templates)
    p = xyz[q].copy()
    p[q == center] = np.broadcast_to(points[:, None, None, :], p.shape)[q == center]
    sides = np.roll(p, -1, axis=2) - p
    turns = np.cross(np.roll(sides, 1, axis=2), sides)
    lens = np.linalg.norm(sides, axis=3)
    sine = (turns @ n) / np.maximum(lens * np.roll(lens, 1, axis=2), 1e-30)
    worst = (lens.max(axis=2) / np.maximum(lens.min(axis=2), 1e-30)).max(axis=1)
    ok = (
        (sine.min(axis=(1, 2)) > corner_floor)
        & (worst < old_worst * 0.9)
        & ((turns * turns.sum(axis=2, keepdims=True)).sum(axis=3) > 0).all(axis=(1, 2))
    )
    return removals + [
        (worst[i], q[i], points[i], triangles[i])
        for i in np.flatnonzero(ok)[np.argsort(worst[ok])[:12]]
    ]


def _incident(faces, order, starts):
    vertices = np.unique(faces)
    return np.unique(
        np.concatenate([order[starts[v] : starts[v + 1]] for v in vertices]) // 4
    )


def _subdivision_error(faces, count, xyz, seeds, tracker):
    """Sample one Catmull-Clark step; the surrounding ring supplies full vertex stars."""
    vertices, inverse = np.unique(faces, return_inverse=True)
    f = inverse.reshape(faces.shape)
    p = xyz[vertices].astype(float)
    edges, ids = edge_table(f)
    valence = np.bincount(edges.ravel(), minlength=len(p))
    mid = p[edges].mean(axis=1)
    centers = p[f].mean(axis=1)
    uses = np.bincount(ids.ravel())
    edge_sum = np.zeros_like(mid)
    np.add.at(edge_sum, ids.ravel(), np.repeat(centers, 4, axis=0))
    edgepoints = mid.copy()
    interior = uses == 2
    edgepoints[interior] = (2 * mid[interior] + edge_sum[interior]) / 4
    vertex_sum = np.zeros_like(p)
    np.add.at(vertex_sum, edges.ravel(), np.repeat(2 * mid, 2, axis=0))
    np.add.at(vertex_sum, f.ravel(), np.repeat(centers, 4, axis=0))
    newverts = ((valence - 3)[:, None] * p + vertex_sum / valence[:, None]) / valence[
        :, None
    ]
    borders = edges[uses == 1]
    if len(borders):
        total = np.zeros_like(p)
        np.add.at(total, borders.ravel(), p[borders[:, ::-1].ravel()])
        rim = np.unique(borders)
        newverts[rim] = (6 * p[rim] + total[rim]) / 8
    original = p[f[:count]]
    grid = np.stack(
        (
            newverts[f[:count]],
            edgepoints[ids[:count]],
            np.repeat(centers[:count, None], 4, axis=1),
            edgepoints[np.roll(ids[:count], 1, axis=1)],
        ),
        axis=2,
    )
    normals = np.cross(original[:, 2] - original[:, 0], original[:, 3] - original[:, 1])
    child = grid.reshape(-1, 4, 3)
    sides = _sides(child)
    corners = np.cross(np.roll(sides, 1, axis=1), sides)
    inverted = (
        ((corners * np.repeat(normals, 4, axis=0)[:, None]).sum(axis=2) <= 0)
        .any(axis=1)
        .sum()
    )
    # Child centers, face points and smoothed corners capture both shrink and dents.
    samples = np.concatenate(
        (grid.mean(axis=2), newverts[f[:count]], centers[:count, None]), axis=1
    )
    samples = samples.reshape(-1, 3)
    fit, _ = tracker.walk(samples, np.repeat(seeds[faces[:count]], 9, axis=0))
    error = np.linalg.norm(fit - samples, axis=1)
    return np.percentile(error, [95, 100]), inverted


def _intersects(patch, nearby):
    from mathutils.bvhtree import BVHTree

    def tree(points):
        tris = points[:, (0, 1, 2, 0, 2, 3)].reshape(-1, 3, 3).astype(float)
        # Inset triangles slightly, so touching along a common edge is allowed.
        tris += 1e-5 * (tris.mean(axis=1, keepdims=True) - tris)
        return BVHTree.FromPolygons(
            tris.reshape(-1, 3).tolist(),
            np.arange(tris.shape[0] * 3).reshape(-1, 3).tolist(),
            all_triangles=True,
        )

    return bool(len(nearby) and tree(patch).overlap(tree(nearby)))


def _safe_patch(
    xyz,
    cells,
    seeds,
    tracker,
    spacing,
    patch,
    new,
    center,
    pos,
    tri,
    order,
    starts,
    low,
    high,
    alive,
):
    adjacent = np.setdiff1d(_incident(cells[patch], order, starts), patch)
    affected = np.r_[patch, adjacent]
    halo = np.setdiff1d(_incident(cells[affected], order, starts), affected)
    original = cells[np.r_[affected, halo]]
    before, folds = _subdivision_error(original, len(affected), xyz, seeds, tracker)
    old, parent = xyz[center].copy(), seeds[center]
    try:
        if pos is not None:
            xyz[center], seeds[center] = pos, tri
        moved = xyz[new]
        nearby = alive & (
            (low <= moved.max(axis=(0, 1))) & (high >= moved.min(axis=(0, 1)))
        ).all(axis=1)
        nearby[patch] = False
        if _intersects(moved, xyz[cells[nearby]]):
            return False
        after, changed_folds = _subdivision_error(
            np.vstack((new, cells[adjacent], cells[halo])),
            len(new) + len(adjacent),
            xyz,
            seeds,
            tracker,
        )
        return changed_folds <= folds and np.all(
            after <= before + spacing * np.array([0.025, 0.05])
        )
    finally:
        xyz[center], seeds[center] = old, parent


def repair(mesh, tracker, triangles, spacing, target):
    import bpy

    from .surface import indexed_mesh, mesh_values

    xyz = mesh_values(mesh.vertices, "co", np.float32, 3)
    cells = mesh_values(mesh.loops, "vertex_index", np.int32).reshape(-1, 4)
    edges = mesh_values(mesh.edges, "vertices", np.int32, 2)
    names = ("b_remesh_feature_rail", "b_remesh_contour")
    marked = [
        edges[mesh_values(mesh.attributes[name].data, "value", np.bool_)]
        if mesh.attributes.get(name)
        else edges[:0]
        for name in names
    ]
    xyz, cells, triangles, changed = redirect_rows(
        xyz, cells, *marked, tracker, triangles, spacing
    )
    if not changed or abs(len(cells) - target) > max(1, 0.025 * target):
        return mesh, mesh_values(
            mesh.attributes["b_remesh_source_triangle"].data, "value", np.int32
        )
    used, mapping = np.unique(cells, return_inverse=True)
    result = indexed_mesh(
        "Source-tracked redirected grid", xyz[used], mapping.reshape(cells.shape)
    )
    try:
        result_keys = edge_keys(
            *used[mesh_values(result.edges, "vertices", np.int32, 2)].T
        )
        for name, rail in zip(names, marked):
            if mesh.attributes.get(name):
                result.attributes.new(name, "BOOLEAN", "EDGE").data.foreach_set(
                    "value", np.isin(result_keys, edge_keys(*rail.T))
                )
        triangles = triangles[used]
        result.attributes.new(
            "b_remesh_source_triangle", "INT", "POINT"
        ).data.foreach_set("value", triangles)
        return result, triangles
    except Exception:
        bpy.data.meshes.remove(result)
        raise


def redirect_rows(xyz, cells, rails, outlines, tracker, seeds, spacing):
    """Return edited copies. The face and vertex indices outside each disk are stable."""
    aspect = _quality(xyz[cells])
    needles = np.flatnonzero(aspect > 40)
    if not len(needles):
        return xyz, cells, seeds, 0
    xyz, cells, seeds = xyz.copy(), cells.copy(), seeds.copy()
    edges, ids = edge_table(cells)
    existing = edge_keys(*edges.T)
    uses = np.bincount(ids.ravel())
    hard = np.isin(existing, edge_keys(*np.vstack((rails, outlines)).T)) | (uses != 2)
    pinned = np.zeros(len(xyz), bool)
    pinned[edges[hard]] = True
    degree = np.bincount(edges.ravel(), minlength=len(xyz))
    order = np.argsort(cells.ravel(), kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(cells.ravel(), minlength=len(xyz)))]
    ordered = np.argsort(ids.ravel(), kind="stable")
    pair = np.flatnonzero(ids.ravel()[ordered[:-1]] == ids.ravel()[ordered[1:]])
    adjacent = np.full(ids.size, -1)
    a, b = ordered[pair], ordered[pair + 1]
    adjacent[a], adjacent[b] = b // 4, a // 4
    adjacent = adjacent.reshape(cells.shape)
    touched = np.zeros(len(xyz), bool)
    alive = np.ones(len(cells), bool)
    changes = 0
    low, high = xyz[cells].min(axis=1), xyz[cells].max(axis=1)
    for fi in needles[np.argsort(-aspect[needles], kind="stable")[:32]]:
        if touched[cells[fi]].any():
            continue
        face = cells[fi]
        short = int(
            np.argmin(np.linalg.norm(xyz[face] - xyz[np.roll(face, -1)], axis=1))
        )
        options = []
        for center in face[(short + np.arange(4)) % 4]:
            if pinned[center] or not 3 <= degree[center] <= 6:
                continue
            star = np.unique(order[starts[center] : starts[center + 1]] // 4)
            if touched[cells[star]].any():
                continue
            # Grow into the adjacent panel across an unprotected edge. Compare
            # the disk with each one-face extension to give the pole more room.
            extra = adjacent[star][~hard[ids[star]]]
            extras = np.setdiff1d(extra[extra >= 0], star)
            patches = [star] + [np.r_[star, add] for add in extras]
            around = np.unique(cells[star])
            for other in around[
                (around != center) & ~pinned[around] & (degree[around] <= 5)
            ]:
                other_star = order[starts[other] : starts[other + 1]] // 4
                if np.intersect1d(star, other_star).size >= 2:
                    patches.append(np.union1d(star, other_star))
            for patch in patches:
                if touched[cells[patch]].any():
                    continue
                for score, new, pos, tri in _candidates(
                    xyz, cells, center, patch, degree, pinned, existing, tracker, seeds
                ):
                    options.append((score, new, pos, tri, patch, center))
        for _, new, pos, tri, patch, center in sorted(options, key=lambda opt: opt[0]):
            before = cells[patch]
            # A shared rail can also run through the extended disk.
            if not np.isin(
                existing[np.unique(ids[patch][hard[ids[patch]]])],
                edge_keys(new, np.roll(new, -1, axis=1)),
            ).all():
                continue
            p = xyz[new].copy()
            if pos is not None:
                p[new == center] = pos
            near = np.setdiff1d(_incident(before, order, starts), patch)
            if (
                _strip_jump(
                    np.vstack((new, cells[near])), np.vstack((p, xyz[cells[near]]))
                )
                > _strip_jump(
                    np.vstack((before, cells[near])),
                    xyz[np.vstack((before, cells[near]))],
                )
                + 1e-5
            ):
                continue
            if not _safe_patch(
                xyz,
                cells,
                seeds,
                tracker,
                spacing,
                patch,
                new,
                center,
                pos,
                tri,
                order,
                starts,
                low,
                high,
                alive,
            ):
                continue
            touched[
                cells[_incident(cells[near], order, starts) if len(near) else patch]
            ] = True
            cells[patch[: len(new)]] = new
            alive[patch[len(new) :]] = False
            if pos is not None:
                xyz[center], seeds[center] = pos, tri
            low[patch[: len(new)]], high[patch[: len(new)]] = (
                p.min(axis=1),
                p.max(axis=1),
            )
            changes += 1
            break
    print(
        f"B-remesh redirected {changes} local rows at {len(needles)} pinched faces",
        flush=True,
    )
    return xyz, cells[alive], seeds, changes

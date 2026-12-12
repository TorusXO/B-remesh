"""Fit quad patches inside painted regions and stitch their surrounding loops."""

import itertools
from math import sqrt

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import guided, planner, progress
from .charts import UnsupportedChart, harmonic_core, sample_surface
from .patch_layout import disk_embedding
from .surface import connected_faces, edge_marks, indexed_mesh, mesh_values, topology


def check_options(mesh, options):
    layer = mesh.attributes.get(".sculpt_face_set")
    if (
        layer is None
        or not len(layer.data)
        or not np.ptp(mesh_values(layer.data, "value", np.int32))
    ):
        raise UnsupportedChart("Paint two or more sculpt face sets to guide loops")
    if mesh.shape_keys:
        raise UnsupportedChart("The input has shape keys")
    if (
        options.vertex_color
        or options.flow_lines
        or guided.has_flow_guides(mesh)
        or any(getattr(options, "symmetry_" + axis) for axis in "xyz")
        or edge_marks(mesh, options.normals) is not None
    ):
        raise UnsupportedChart(
            "Using the solver for the active symmetry, density, or edge constraints"
        )


def merge_unresolvable_sets(mesh, target, *, over_budget=False):
    """Merge dense face-set speckles into adjacent regions at the target spacing."""
    layer = mesh.attributes[".sculpt_face_set"]
    labels = mesh_values(layer.data, "value", np.int32)
    _, sizes = np.unique(labels, return_counts=True)
    if not over_budget and len(sizes) <= max(32, target // 16):
        return None, 0

    corner_edges = mesh_values(mesh.loops, "edge_index", np.int32)
    counts = np.bincount(corner_edges, minlength=len(mesh.edges))
    offsets = np.cumsum(counts) - counts
    corners = np.argsort(corner_edges, kind="stable")
    face_index = np.repeat(
        np.arange(len(labels), dtype=np.int32),
        mesh_values(mesh.polygons, "loop_total", np.int32),
    )
    left, right = face_index[corners[offsets[counts == 2, None] + [0, 1]]].T
    regions, merged = merged_regions(mesh, target, labels, left, right, over_budget=over_budget)
    if not merged:
        return None, 0
    work = mesh.copy()
    work.attributes[layer.name].data.foreach_set("value", regions)
    return work, merged


def merged_regions(mesh, target, labels, left, right, *, over_budget):
    """Return labels for the panel solve without copying the rest of the mesh."""
    same = labels[left] == labels[right]
    roots = connected_faces(len(labels), left[same], right[same])
    owners, patch = np.unique(roots, return_inverse=True)
    area = np.bincount(patch, weights=mesh_values(mesh.polygons, "area", np.float32))
    small = area < (1 if over_budget else 8) * area.sum() / target
    if not small.any():
        return labels, 0

    # Flood from resolvable patches, favoring larger neighboring patches
    # when fronts meet.
    a, b = patch[left[~same]], patch[right[~same]]
    order = np.argsort(area, kind="stable")
    priority = np.empty(len(area), dtype=np.int32)
    priority[order] = np.arange(len(area), dtype=np.int32)
    assignment = np.where(small, -1, priority)
    for _ in range(32):
        pending = assignment < 0
        wait_a, wait_b = pending[a], pending[b]
        to_a, to_b = wait_a & ~wait_b, wait_b & ~wait_a
        if not (to_a.any() or to_b.any()):
            break
        np.maximum.at(assignment, a[to_a], assignment[b[to_a]])
        np.maximum.at(assignment, b[to_b], assignment[a[to_b]])
    # A disconnected shell may consist entirely of tiny patches. Give any
    # remaining cluster an adjacent label, or its own largest label if isolated.
    pending = assignment < 0
    if pending.any():
        wait_a, wait_b = pending[a], pending[b]
        inside = wait_a & wait_b
        clusters = connected_faces(len(area), a[inside], b[inside])
        preferred = np.full(len(area), -1, dtype=np.int32)
        to_a, to_b = wait_a & ~wait_b, wait_b & ~wait_a
        np.maximum.at(preferred, clusters[a[to_a]], assignment[b[to_a]])
        np.maximum.at(preferred, clusters[b[to_b]], assignment[a[to_b]])
        unresolved = pending & (preferred[clusters] < 0)
        np.maximum.at(preferred, clusters[unresolved], priority[unresolved])
        assignment[pending] = preferred[clusters[pending]]
    merged = assignment != priority
    if not merged.any():
        return labels, 0
    mapped = labels[owners].copy()
    mapped[merged] = mapped[order[assignment[merged]]]
    return mapped[patch], int(merged.sum())


def rims(faces, *, tessellated=False):
    """Ordered boundary cycles in face winding, including holes."""
    end = np.roll(faces, -1, axis=1)
    keys = planner.edge_keys(faces, end)
    _, inv, count = np.unique(keys, return_inverse=True, return_counts=True)
    if not tessellated and count.max() > 2:
        raise UnsupportedChart("A face-set patch has a non-manifold edge")
    single = count[inv.reshape(faces.shape)] == 1
    a, b = faces[single], end[single]
    following = dict(zip(a.tolist(), b.tolist()))
    if len(following) != len(a) or len(set(b)) != len(b):
        raise UnsupportedChart("The inset has a branched boundary")
    loops = []
    while following:
        first = next(iter(following))
        loop = [first]
        v = following.pop(first)
        while v in following:
            loop.append(v)
            v = following.pop(v)
        if v != first or len(loop) < 3:
            raise UnsupportedChart("The inset boundary is open")
        loops.append(np.asarray(loop, np.int32))
    return loops


def arc(points):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1))]


def resample(points, fractions, lengths=None):
    lengths = arc(points) if lengths is None else lengths
    t = (fractions % 1) * lengths[-1]
    idx = np.minimum(np.searchsorted(lengths, t, side="right") - 1, len(points) - 1)
    w = (t - lengths[idx]) / np.maximum(1e-30, np.diff(lengths)[idx])
    return points[idx] + w[..., None] * (points[(idx + 1) % len(points)] - points[idx])


def phase(reference, path):
    """Match the winding start by comparing equal arclength probes around both rims."""
    probes = np.arange(24) / 24
    lengths = arc(path)
    offsets = lengths[:-1] / lengths[-1]
    distances = resample(path, offsets[:, None] + probes, lengths) - resample(reference, probes)
    scores = np.mean(np.sum(distances**2, axis=2), axis=1)
    best = np.argmin(scores)
    return scores[best], best


def sample_border(points, pitch):
    lengths = np.diff(arc(points))
    n = max(8, 2 * round(lengths.sum() / (2 * pitch)))
    if n >= len(points):
        # Use both the corners and edge midpoints of the coarse loop to
        # retain painted vertices when the final resolution permits it.
        pieces = np.maximum(1, np.floor(n * lengths / lengths.sum()).astype(int))
        while pieces.sum() < n:
            pieces[np.argmax(lengths / pieces)] += 1
        if pieces.sum() % 2:
            pieces[np.argmax(lengths / pieces)] += 1
        parents = np.repeat(np.arange(len(points)), pieces)
        first = np.repeat(np.cumsum(pieces) - pieces, pieces)
        t = ((np.arange(len(parents)) - first) / pieces[parents])[:, None]
        return points[parents] + t * (np.roll(points, -1, axis=0) - points)[parents]
    return resample(points, np.arange(n) / n)


def solve_core(context, xyz, polygons, target, seed):
    work = bpy.data.meshes.new("Face-set patch")
    work.from_pydata(xyz, [], polygons)
    work.update()
    obj = bpy.data.objects.new("Face-set patch", work)
    try:
        context.collection.objects.link(obj)
        with context.temp_override(object=obj, active_object=obj):
            status = bpy.ops.object.quadriflow_remesh(
                target_faces=target,
                use_mesh_symmetry=False,
                use_preserve_sharp=False,
                use_preserve_boundary=True,
                smooth_normals=True,
                seed=seed,
            )
        result = obj.data
        if status != {"FINISHED"} or not len(result.polygons):
            raise UnsupportedChart("Could not extract a quad patch inside a face set")
        if len(result.loops) != 4 * len(result.polygons):
            raise UnsupportedChart("The face-set core needs a different layout")
        return (
            mesh_values(result.vertices, "co", np.float32, 3),
            mesh_values(result.loops, "vertex_index", np.int32).reshape(-1, 4),
        )
    finally:
        result = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if result != work:
            bpy.data.meshes.remove(result)
        if not work.users:
            bpy.data.meshes.remove(work)


def inset_core(xyz, cells, loop_count, surface):
    original = cells
    best = None
    for depth in range(2):
        rings = rims(cells)
        boundary = np.concatenate(rings) if rings else []
        inner = cells[~np.isin(cells, boundary).any(axis=1)]
        if len(inner) < 2:
            break
        try:
            inner_rims = rims(inner)
        except UnsupportedChart:
            break
        if len(inner_rims) != loop_count:
            break
        best = inner, inner_rims
        cells = inner
    if best is None:
        # Narrow bridges between eye or muzzle loops can disappear when a
        # whole layer is peeled. Contract the intact patch on its own sheet.
        rings = rims(original)
        if len(rings) != loop_count:
            raise UnsupportedChart("The core changed the number of painted loops")
        visits = np.bincount(original.ravel(), minlength=len(xyz))
        for _ in range(7):
            centers = xyz[original].mean(axis=1)
            sums = np.zeros_like(xyz)
            for corner in original.T:
                np.add.at(sums, corner, centers)
            target = 0.25 * xyz + 0.75 * sums / np.maximum(1, visits[:, None])
            xyz = planner.bounded_move(xyz, nearest_points(surface, target), original)
        return xyz, original, rings
    return xyz, *best


def join_rings(outer, inner, points):
    """Join ordered loops, placing triangle transitions where counts differ."""
    a = np.array([points[v] for v in outer])
    b = np.array([points[v] for v in inner])
    al, bl = arc(a), arc(b)
    al, bl = al / al[-1], bl / bl[-1]
    n, m = len(outer), len(inner)
    cells = []
    i = j = 0
    while i < n or j < m:
        u, v = outer[i % n], inner[j % m]
        un, vn = outer[(i + 1) % n], inner[(j + 1) % m]
        if j == m or (i < n and al[i + 1] < (bl[j] + bl[j + 1]) / 2):
            cells.append((u, un, v))
            i += 1
        elif i == n or (j < m and bl[j + 1] < (al[i] + al[i + 1]) / 2):
            cells.append((u, vn, v))
            j += 1
        else:
            cells.append((u, un, vn, v))
            i += 1
            j += 1
    return cells


def nearest_points(tree, points):
    return np.asarray([tree.find_nearest(p)[0] for p in points])


def balance_quads(points, cells, surface, fixed):
    """Redistribute thin quads on the surface without moving a painted edge."""

    def shape(rings):
        edges = np.roll(rings, -1, axis=-2) - rings
        lengths = np.linalg.norm(edges, axis=-1).clip(1e-20)
        turns = np.cross(np.roll(edges, 1, axis=-2), edges)
        normal = planner.unit(turns.sum(axis=-2))
        sine = (turns * normal[..., None, :]).sum(axis=-1) / (
            lengths * np.roll(lengths, 1, axis=-1)
        )
        return lengths, sine.min(axis=-1), normal

    fans = [[] for _ in points]
    colors = np.full(len(points), -1, int)
    for i, face in enumerate(cells):
        for v in face:
            fans[v].append(i)
    groups = {}
    for v, faces in enumerate(fans):
        if v in fixed or not faces:
            continue
        used = set(colors[cells[faces]].ravel())
        color = next(i for i in itertools.count() if i not in used)
        colors[v] = color
        groups.setdefault((color, len(faces)), []).append(v)
    batches = []
    for vertices in groups.values():
        vs = np.array(vertices)
        rings = cells[np.array([fans[v] for v in vs])]
        batches.append((vs, rings, rings == vs[:, None, None]))
    for _ in range(30):
        moved = False
        for vs, ids, mask in batches:
            p = points[ids]
            lengths, angles, normals = shape(p)
            aspect = lengths.max(axis=2) / lengths.min(axis=2)
            take = aspect.max(axis=1) > 2.8
            if not take.any():
                continue
            p, lengths, angles, normals, aspect = (
                a[take] for a in (p, lengths, angles, normals, aspect)
            )
            local, vs = mask[take], vs[take]
            # The gradient of log(longest/shortest) pulls the longest
            # edge in and pushes the shortest apart, including both ends.
            edges = np.roll(p, -1, axis=2) - p
            edge_grad = (
                (np.roll(local, -1, axis=2).astype(float) - local)[:, :, :, None]
                * edges
                / lengths[..., None] ** 2
            )
            extreme = np.eye(4)[lengths.argmin(axis=2)] - np.eye(4)[lengths.argmax(axis=2)]
            gradient = (edge_grad * extreme[..., None]).sum(axis=2)
            weight = np.maximum(0.0, np.log(aspect / 2.0))
            direction = planner.unit((gradient * weight[..., None]).sum(axis=1))
            size = np.median(lengths, axis=(1, 2))
            best = (weight**2).sum(axis=1)
            original = points[vs].copy()
            across = planner.unit(np.cross(normals.mean(axis=1), direction))
            # At a crease the straight descent direction can invert a
            # neighboring quad. Try oblique steps on its tangent plane.
            directions = (
                direction,
                planner.unit(direction + across),
                planner.unit(direction - across),
            )
            for move, step in itertools.product(directions, (0.25, 0.10, 0.035)):
                trial = nearest_points(surface, original + move * (step * size[:, None]))
                rings = np.where(local[..., None], trial[:, None, None, :], p)
                sides, sine, normal = shape(rings)
                ratio = sides.max(axis=2) / sides.min(axis=2)
                cost = (np.maximum(0.0, np.log(ratio / 2.0)) ** 2).sum(axis=1)
                valid = (
                    (sine >= np.minimum(angles, 0.35) - 1e-7)
                    & ((normals * normal).sum(axis=2) > 0.7)
                ).all(axis=1)
                accept = valid & (cost < best - 1e-5) & (ratio.max(axis=1) <= aspect.max(axis=1))
                points[vs[accept]] = trial[accept]
                best[accept] = cost[accept]
                moved |= accept.any()
        if not moved:
            break


def wedge_grid(sides, points, pitch, surface, append):
    """Connect two rails through a taper, dropping columns as its width shrinks."""
    lengths = [np.linalg.norm(np.diff([points[v] for v in s], axis=0), axis=1).sum() for s in sides]
    base = int(np.argmin(lengths))
    left = sides[(base - 1) % 3]
    right = sides[(base + 1) % 3][::-1]
    steps = max(len(left), len(right)) - 1
    cells = []
    previous = [left[0]]
    for step in range(1, steps + 1):
        a = left[round(step * (len(left) - 1) / steps)]
        b = right[round(step * (len(right) - 1) / steps)]
        if step == steps:
            row = sides[base]
        else:
            pa, pb = np.asarray(points[a]), np.asarray(points[b])
            width = max(1, round(np.linalg.norm(pb - pa) / (2 * pitch)))
            interior = np.linspace(pa, pb, width + 1)[1:-1]
            row = [a, *append(nearest_points(surface, interior)), b]
        # Match transverse samples monotonically. A change of column count
        # creates a triangle here, which becomes three quads at subdivision.
        n = max(len(previous), len(row)) - 1
        for k in range(n):
            i, j = round(k * (len(previous) - 1) / n), round(k * (len(row) - 1) / n)
            ii, jj = round((k + 1) * (len(previous) - 1) / n), round((k + 1) * (len(row) - 1) / n)
            face = tuple(dict.fromkeys((previous[i], row[j], row[jj], previous[ii])))
            if len(face) >= 3:
                cells.append(face)
        previous = row
    return cells


def annulus(outside, inside, points, area, pitch, surface, append):
    """Run concentric rows through an eyelid, lip, or other painted band."""
    a = np.asarray([points[v] for v in outside])
    b = np.asarray([points[v] for v in inside])
    _, offset = phase(a, b)
    b, inside = np.roll(b, -offset, axis=0), np.roll(inside, -offset)
    al, bl = arc(a), arc(b)
    along_a = resample(b, al[:-1] / al[-1], bl)
    along_b = resample(a, bl[:-1] / bl[-1], al)
    rows = max(3, round(area / ((al[-1] + bl[-1]) * pitch)))
    rings = [outside]
    for j in range(1, rows):
        t = j / rows
        row = (1 - t) * a + t * along_a if j <= rows // 2 else (1 - t) * along_b + t * b
        rings.append(append(nearest_points(surface, row)))
    rings.append(inside)
    cells = []
    for i, (left, right) in enumerate(itertools.pairwise(rings)):
        if i == rows // 2:
            cells.extend(join_rings(left, right, points))
        else:
            cells.extend(zip(left, np.roll(left, -1), np.roll(right, -1), right))
    return cells


def fair_painted_steps(xyz, separator, surface, pitch):
    """Round repeated stair steps at the output resolution on the source surface."""
    neighbors = {}
    for a, b in separator:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    # Keep junctions and their incident arcs on the painted source. Only
    # isolated closed loops are eligible for this cyclic smoothing pass.
    pending = set(neighbors)
    branches = [v for v in pending if len(neighbors[v]) != 2]
    while branches:
        v = branches.pop()
        if v in pending:
            pending.remove(v)
            branches.extend(neighbors[v])
    fitted = xyz.copy()
    while pending:
        start = min(pending)
        ring = [start]
        prev, v = start, neighbors[start][0]
        while v != start:
            ring.append(v)
            a, b = neighbors[v]
            prev, v = v, b if a == prev else a
        pending.difference_update(ring)
        rest = xyz[ring]
        edge = np.roll(rest, -1, axis=0) - rest
        directions = planner.unit(edge)
        sharp = (directions * np.roll(directions, 1, axis=0)).sum(axis=1) < 0.65
        if len(ring) < 8 or sharp.sum() < max(4, 0.15 * len(ring)):
            continue
        points = rest.copy()
        limit = np.minimum(0.7 * pitch, 0.65 * np.linalg.norm(edge, axis=1))
        for _ in range(8):
            neighbors_mean = 0.5 * (np.roll(points, 1, axis=0) + np.roll(points, -1, axis=0))
            delta = 0.5 * (points + neighbors_mean) - rest
            scale = np.minimum(1.0, limit / np.maximum(1e-30, np.linalg.norm(delta, axis=1)))
            points = nearest_points(surface, rest + scale[:, None] * delta)
        fitted[ring] = points
    return fitted


def fit_corners(points, cells, surface, fixed):
    """Untangle the small transition fans that fall across a concave crease."""

    def quality(rings):
        edge = np.roll(rings, -1, axis=1) - rings
        lengths = np.linalg.norm(edge, axis=2)
        turns = np.cross(np.roll(edge, 1, axis=1), edge)
        normals = planner.unit(turns.sum(axis=1))
        sine = (turns * normals[:, None]).sum(axis=2) / np.maximum(
            1e-30, lengths * np.roll(lengths, 1, axis=1)
        )
        reference = np.array([surface.find_nearest(c)[1] for c in rings.mean(axis=1)])
        return np.minimum(sine.min(axis=1), (normals * reference).sum(axis=1))

    scores = quality(points[cells])
    if scores.min() > 0:
        return
    # Enforce positive signed area at all four corners together. Adjacent
    # transition quads may have to move in concert to escape a pinched fan.
    free = np.ones(len(points), dtype=bool)
    free[list(fixed)] = False
    lens = np.linalg.norm(points[np.roll(cells, -1, axis=1)] - points[cells], axis=2)
    scale = np.median(lens)
    min_area = 0.12 * np.maximum(lens.mean(axis=1), 0.2 * scale) ** 2
    normals = np.asarray([surface.find_nearest(p)[1] for p in points[cells].mean(axis=1)])
    for _ in range(240):
        ring = points[cells]
        edge = np.roll(ring, -1, axis=1) - ring
        signed = (np.cross(np.roll(edge, 1, axis=1), edge) * normals[:, None]).sum(axis=2)
        if signed.min() > 0 and quality(ring).min() > 0:
            return
        row, corner = np.nonzero(signed < min_area[:, None])
        a, b, c = (cells[row, (corner + k) % 4] for k in (-1, 0, 1))
        verts = np.stack((a, b, c), axis=1)
        grad = np.cross(
            points[verts[:, [1, 2, 0]]] - points[verts[:, [2, 0, 1]]], normals[row, None]
        )
        grad *= free[verts, None]
        weight = (min_area[row] - signed[row, corner]) / np.maximum(
            1e-30, (grad**2).sum(axis=(1, 2))
        )
        move = np.zeros_like(points)
        np.add.at(move, verts.ravel(), (weight[:, None, None] * grad).reshape(-1, 3))
        count = np.bincount(verts.ravel(), minlength=len(points))
        changed = np.flatnonzero(free & (count > 0))
        move[changed] /= count[changed, None]
        move[changed] *= np.minimum(
            1.0, 0.3 * scale / np.maximum(1e-30, np.linalg.norm(move[changed], axis=1))
        )[:, None]
        if not len(changed):
            break
        points[changed] = nearest_points(surface, points[changed] + move[changed])
    scores = quality(points[cells])
    fans = [[] for _ in points]
    for i, face in enumerate(cells):
        for v in face:
            fans[v].append(i)
    for _ in range(20):
        bad = np.unique(cells[scores <= 0])
        if not len(bad):
            return
        nearby = np.unique(cells[np.unique(np.concatenate([fans[v] for v in bad]))])
        changed = False
        for v in np.r_[bad, np.setdiff1d(nearby, bad)]:
            if v in fixed:
                continue
            faces = fans[v]
            ring = cells[faces]
            corner = np.argmax(ring == v, axis=1)
            rows = np.arange(len(faces))
            adj = np.unique(np.r_[ring[rows, (corner + 1) % 4], ring[rows, (corner - 1) % 4]])
            current = points[v].copy()
            # A constrained minimum over the one-ring allows a vertex to
            # cross its old, inverted position without flipping healthy cells.
            candidates = np.vstack(
                (
                    points[adj].mean(axis=0),
                    points[adj],
                    2 * current - points[adj],
                    points[ring].mean(axis=1),
                )
            )
            best = np.minimum(scores[faces], 0.35).sum()
            for step in (0.1, 0.3, 0.7):
                trials = nearest_points(surface, current + step * (candidates - current))
                for trial in trials:
                    rings = points[ring].copy()
                    rings[rows, corner] = trial
                    new = quality(rings)
                    merit = np.minimum(new, 0.35).sum()
                    if merit > best + 1e-5 and np.all(new[scores[faces] > 0] > 0):
                        best = merit
                        points[v] = trial
                        scores[faces] = new
                        changed = True
        if not changed:
            break
    if scores.min() <= 0:
        raise UnsupportedChart(
            f"{(scores <= 0).sum()} transition quads could not fit their painted sheet"
        )


def disk_core(coords, tri, rim, pitch, area):
    """Map a rectangular core into an inset disk, leaving room for its loops."""
    uv = disk_embedding(coords, tri, rim.tolist())
    tree = BVHTree.FromPolygons(np.column_stack((uv, np.zeros(len(uv)))), tri, all_triangles=True)
    perimeter = arc(coords[rim])[-1]
    radius = np.clip(1 - 2 * pitch * perimeter / area, 0.42, 0.85)
    width = max(2, round(radius * sqrt(area) / (2 * pitch)))
    angle = np.arange(4 * width) * (2 * np.pi / (4 * width))
    boundary = radius * np.column_stack((np.cos(angle), np.sin(angle), np.zeros(len(angle))))
    query = harmonic_core(boundary, width, width).reshape(-1, 3)
    from mathutils import Vector
    from mathutils.geometry import barycentric_transform

    flat = [Vector((u, v, 0)) for u, v in uv]
    points = []
    for q in query:
        hit, _, face, _ = tree.find_nearest(q)
        a, b, c = tri[face]
        points.append(
            barycentric_transform(
                hit,
                flat[a],
                flat[b],
                flat[c],
                Vector(coords[a]),
                Vector(coords[b]),
                Vector(coords[c]),
            )
        )
    grid = np.arange(len(points)).reshape(width + 1, width + 1)
    cells = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=-1).reshape(
        -1, 4
    )
    return np.asarray(points), cells, rims(cells)


def patch_grid(context, source, xyz, triangles, parents, sheets, pitch, junctions):
    points, quads, owners, surfaces = [], [], [], []
    # Only the seam is shared between patches. Its samples are constructed
    # once, including the intermediate points used by final subdivision.
    shared, edge_mids, nodes = {}, {}, {}
    fixed = set()
    full_core = None

    def append(coords):
        start = len(points)
        points.extend(coords)
        return np.arange(start, len(points), dtype=np.int32)

    def shared_arc(order):
        key = min(tuple(order), tuple(order[::-1]))
        if key not in shared:
            path = xyz[list(key)]
            lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            count = max(3 if key[0] == key[-1] else 1, round(lengths[-1] / (2 * pitch)))
            ends = []
            for endpoint in (key[0], key[-1]):
                if endpoint not in nodes:
                    nodes[endpoint] = append([xyz[endpoint]])[0]
                ends.append(nodes[endpoint])
            # Distinct arcs can connect the same two junctions. They must
            # have separate interiors even at a very low requested density.
            if count == 1 and tuple(sorted(ends)) in edge_mids:
                count = 2
            samples = np.linspace(0, lengths[-1], 2 * count + 1)
            coords = np.column_stack([np.interp(samples, lengths, axis) for axis in path.T])
            verts = np.r_[ends[0], append(coords[2:-1:2]), ends[1]].astype(np.int32)
            mids = append(coords[1::2])
            fixed.update(verts)
            fixed.update(mids)
            for a, b, mid in zip(verts, verts[1:], mids):
                edge_mids[tuple(sorted((a, b)))] = mid
            shared[key] = verts
        return shared[key] if tuple(order) == key else shared[key][::-1]

    def shared_rim(order):
        cuts = [i for i, v in enumerate(order) if v in junctions]
        if cuts:
            cycle = np.r_[order, order]
            return np.concatenate(
                [
                    shared_arc(cycle[start : end + 1])[:-1]
                    for start, end in zip(cuts, cuts[1:] + [cuts[0] + len(order)])
                ]
            )
        start = np.argmin(order)
        order = np.roll(order, -start)
        # Both incident patches enumerate the same source edges in reverse.
        reverse = order[1] > order[-1]
        canonical = np.r_[order[:1], order[:0:-1]] if reverse else order
        key = tuple(canonical)
        if key not in shared:
            sample = sample_border(xyz[canonical], pitch)
            outer = append(sample[::2])
            fixed.update(outer)
            for a, b, mid in zip(outer, np.roll(outer, -1), sample[1::2]):
                k = tuple(sorted((a, b)))
                edge_mids[k] = len(points)
                points.append(mid)
                fixed.add(edge_mids[k])
            shared[key] = outer
        outer = shared[key]
        if reverse:
            outer = np.r_[outer[:1], outer[:0:-1]]
        return outer

    for patch, faces in enumerate(sheets):
        ids, local = np.unique(triangles[faces], return_inverse=True)
        local = local.reshape(-1, 3).astype(np.int32)
        coords = xyz[ids]
        input_rims = rims(local, tessellated=True)
        if not input_rims:
            raise UnsupportedChart("A component has no surrounding face-set boundary")
        surface = BVHTree.FromPolygons(coords, local, all_triangles=True)
        surfaces.append(surface)
        p = coords[local]
        area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2
        rim = ids[input_rims[0]]
        cuts = [i for i, v in enumerate(rim) if v in junctions]
        if len(input_rims) == 1 and len(cuts) == 3:
            cycle = np.r_[rim, rim]
            sides = [
                shared_arc(cycle[a : b + 1]) for a, b in zip(cuts, cuts[1:] + [cuts[0] + len(rim)])
            ]
            coarse_faces = wedge_grid(sides, points, pitch, surface, append)
        elif len(input_rims) == 2:
            outside, inside = (shared_rim(ids[rim]) for rim in input_rims)
            coarse_faces = annulus(outside, inside[::-1], points, area, pitch, surface, append)
        else:
            polygons = [
                np.searchsorted(ids, source.polygons[int(i)].vertices[:]).tolist()
                for i in np.unique(parents[faces])
            ]
            requested = max(8, round(area / (4 * pitch**2)))
            if len(input_rims) == 1 and area < 0.15 * arc(coords[input_rims[0]])[-1] ** 2:
                coarse, cells, inner_rims = disk_core(coords, local, input_rims[0], pitch, area)
            else:
                for run in range(3):
                    try:
                        coarse, cells = solve_core(
                            context, coords, polygons, round(requested * (1, 1.08, 0.92)[run]), run
                        )
                        coarse, cells, inner_rims = inset_core(
                            coarse, cells, len(input_rims), surface
                        )
                        break
                    except (RuntimeError, UnsupportedChart):
                        if run == 2:
                            # QuadriFlow can close small holes when solving an
                            # open patch. Cut those cores from a closed solution
                            # before replacing the cut rows with fitted bands.
                            if full_core is None:
                                area_total = sum(p.area for p in source.polygons)
                                full_xyz, full_cells = solve_core(
                                    context,
                                    xyz,
                                    [p.vertices[:] for p in source.polygons],
                                    max(8, round(area_total / (4 * pitch**2))),
                                    0,
                                )
                                tree = BVHTree.FromPolygons(xyz, triangles, all_triangles=True)
                                closest = [
                                    tree.find_nearest(p)[2]
                                    for p in full_xyz[full_cells].mean(axis=1)
                                ]
                                labels = np.empty(len(triangles), np.int32)
                                for i, group in enumerate(sheets):
                                    labels[group] = i
                                full_core = full_xyz, full_cells, labels[closest]
                            full_xyz, full_cells, labels = full_core
                            selected = full_cells[labels == patch]
                            if not len(selected):
                                raise UnsupportedChart("The coarse grid missed a painted region")
                            retained, inv = np.unique(selected, return_inverse=True)
                            coarse, cells, inner_rims = inset_core(
                                full_xyz[retained], inv.reshape(-1, 4), len(input_rims), surface
                            )
            used = np.unique(cells)
            core = append(nearest_points(surface, coarse[used]))
            mapping = dict(zip(used, core))
            coarse_faces = core[np.searchsorted(used, cells)].tolist()
            for rim in input_rims:
                outer = shared_rim(ids[rim])
                rim_xyz = np.array([points[v] for v in outer])
                (_, k), j = min(
                    (phase(rim_xyz, coarse[ring]), j) for j, ring in enumerate(inner_rims)
                )
                ring = np.roll(inner_rims.pop(j), -k)
                inner = np.array([mapping[v] for v in ring])
                rim_arc = arc(rim_xyz)
                opposite = resample(coarse[ring], rim_arc[:-1] / rim_arc[-1])
                middle = append(nearest_points(surface, 0.5 * (rim_xyz + opposite)))
                coarse_faces.extend(zip(outer, np.roll(outer, -1), np.roll(middle, -1), middle))
                coarse_faces.extend(join_rings(middle, inner, points))

        for face in coarse_faces:
            ring = np.asarray(face)
            positions = np.asarray([points[v] for v in ring])
            center = len(points)
            points.append(surface.find_nearest(positions.mean(axis=0))[0])
            mids = []
            for i, (a, b) in enumerate(zip(ring, np.roll(ring, -1))):
                key = tuple(sorted((a, b)))
                if key not in edge_mids:
                    edge_mids[key] = len(points)
                    points.append(
                        surface.find_nearest((positions[i] + positions[(i + 1) % len(ring)]) / 2)[0]
                    )
                mids.append(edge_mids[key])
            quads.extend((a, mids[i], center, mids[i - 1]) for i, a in enumerate(ring))
            owners.extend([patch] * len(ring))

    points = np.array(points, np.float32)
    quads = np.array(quads, np.int32)
    owners = np.array(owners, np.int32)
    edges, _ = planner.edge_table(quads)
    degree = np.bincount(edges.ravel(), minlength=len(points))
    vertex_patch = np.zeros(len(points), np.int32)
    vertex_patch[quads] = owners[:, None]
    movable = np.ones(len(points), dtype=bool)
    movable[list(fixed)] = False
    groups = [np.flatnonzero(movable & (vertex_patch == i)) for i in range(len(sheets))]
    # Uniform relaxation pulls the first row across a concave painted border.
    # Give that row a target on the inward tangent plane of its own patch.
    side_rows = []
    for i, surface in enumerate(surfaces):
        local = quads[owners == i]
        seam = ~movable[local] & ~movable[np.roll(local, -1, axis=1)]
        face, side = np.nonzero(seam)
        boundary = local[face, side]
        end = local[face, (side + 1) % 4]
        first = local[face, (side - 1) % 4]
        second = local[face, (side + 2) % 4]
        tangent = planner.unit(points[end] - points[boundary])
        normals = np.array(
            [surface.find_nearest(p)[1] for p in (points[end] + points[boundary]) / 2]
        )
        inward = np.cross(normals, tangent)
        verts, index = np.unique(np.r_[first, second], return_inverse=True)
        dirs = np.zeros((len(verts), 3))
        np.add.at(dirs, index, np.tile(inward, (2, 1)))
        anchors = np.r_[boundary, end]
        root_ids = np.zeros(len(verts), dtype=np.int32)
        root_ids[index] = anchors
        roots = points[root_ids]
        distance = np.linalg.norm(points[verts] - roots, axis=1).clip(0.12 * pitch, 0.85 * pitch)
        goals = nearest_points(surface, roots + planner.unit(dirs) * distance[:, None])
        active = movable[verts]
        # At a taper the same interior vertex can touch two different
        # borders. Let both neighbors position it instead of pinning it
        # against whichever border happened to be enumerated last.
        active[index[root_ids[index] != anchors]] = False
        side_rows.append((verts[active], goals[active]))
    for iteration in range(28):
        sums = np.zeros_like(points)
        np.add.at(sums, edges[:, 0], points[edges[:, 1]])
        np.add.at(sums, edges[:, 1], points[edges[:, 0]])
        trial = points.copy()
        for tree, vertices in zip(surfaces, groups):
            trial[vertices] = nearest_points(
                tree, 0.5 * (points[vertices] + sums[vertices] / degree[vertices, None])
            )
        for verts, goals in side_rows:
            trial[verts] = 0.6 * trial[verts] + 0.4 * goals
        points = trial if iteration < 18 else planner.bounded_move(points, trial, quads)
    return points, quads, owners, surfaces, fixed


def build(context, owner, source, target, options):
    source.calc_loop_triangles()
    triangles = mesh_values(source.loop_triangles, "vertices", np.int32, 3)
    parents = mesh_values(source.loop_triangles, "polygon_index", np.int32)
    xyz = mesh_values(source.vertices, "co", np.float32, 3)
    fields = [".sculpt_face_set"]
    if options.materials and source.attributes.get("material_index"):
        fields.append("material_index")
    values = np.column_stack(
        [mesh_values(source.attributes[name].data, "value", np.int32) for name in fields]
    )
    _, regions = np.unique(values, axis=0, return_inverse=True)
    edge_ids = mesh_values(source.loops, "edge_index", np.int32)
    counts = np.bincount(edge_ids, minlength=len(source.edges))
    if np.any(counts != 2):
        raise UnsupportedChart("Face-set loops require a closed manifold surface")
    corner_faces = np.repeat(
        np.arange(len(regions)), mesh_values(source.polygons, "loop_total", np.int32)
    )
    left, right = corner_faces[np.argsort(edge_ids, kind="stable").reshape(-1, 2)].T
    same = regions[left] == regions[right]
    edges = mesh_values(source.edges, "vertices", np.int32, 2)
    degrees = np.bincount(edges[~same].ravel(), minlength=len(xyz))
    junctions = set(np.flatnonzero(degrees > 2))
    components = connected_faces(len(regions), left[same], right[same])[parents]
    order = np.argsort(components, kind="stable")
    sheets = np.split(order, np.flatnonzero(np.diff(components[order])) + 1)
    if len(sheets) < 2:
        raise UnsupportedChart("Paint at least two face sets")
    expected = topology(source)
    if any(borders for _, borders in expected):
        raise UnsupportedChart("Face-set loops require a closed surface")
    area = sum(p.area for p in source.polygons)
    pitch = 1.07 * sqrt(area / target)
    original_tree = BVHTree.FromPolygons(xyz, triangles, all_triangles=True)
    xyz = fair_painted_steps(xyz, edges[~same], original_tree, pitch)
    passes = 8
    for attempt in range(passes):
        progress.report(0.2 + 0.5 * attempt / passes, "Fitting loops around face sets")
        points, cells, patch_ids, surfaces, fixed = patch_grid(
            context, source, xyz, triangles, parents, sheets, pitch, junctions
        )
        count = len(cells)
        print(f"B-remesh face-set patches: {count:,} quads at spacing {pitch:.5g}", flush=True)
        if 0.72 * target <= count < target:
            edges, ids = planner.edge_table(cells)
            if np.any(np.bincount(ids.ravel(), minlength=len(edges)) != 2):
                raise UnsupportedChart("A face-set patch has an unstitched edge")
            counts = planner.intervals(points, cells, edges, ids, target, rebalance=True)
            incident = np.argsort(ids.ravel(), kind="stable").reshape(-1, 2) // 4
            seams = edges[np.ptp(patch_ids[incident], axis=1) != 0]
            previous_count = len(points)
            points, cells, _, rails, _, patch_ids = planner.tessellate(
                points,
                cells,
                edges,
                ids,
                counts,
                planner.edge_keys(*seams.T),
                [],
                face_values=patch_ids,
            )
            fixed = set(rails.ravel())
            vertex_patch = np.zeros(len(points), np.int32)
            vertex_patch[cells] = patch_ids[:, None]
            new = np.arange(len(points)) >= previous_count
            new[list(fixed)] = False
            for i, surface in enumerate(surfaces):
                vertices = np.flatnonzero(new & (vertex_patch == i))
                if len(vertices):
                    points[vertices] = nearest_points(surface, points[vertices])
            count = len(cells)
        if abs(count - target) <= max(2, target * 0.04):
            points = nearest_points(original_tree, points).astype(np.float32)
            try:
                fit_corners(points, cells, original_tree, fixed)
            except UnsupportedChart:
                if attempt == passes - 1:
                    raise
                pitch *= 0.97
                continue
            break
        pitch *= sqrt(count / target)
    else:
        raise UnsupportedChart("Face-set patches did not fit the requested quad count")
    balance_quads(points, cells, original_tree, fixed)
    fit_corners(points, cells, original_tree, fixed)
    mesh = indexed_mesh("Face-set loops", points, cells)
    try:
        if topology(mesh) != expected:
            raise UnsupportedChart("Face-set loops changed the source topology")
        centers = points[cells].mean(axis=1)
        parent_ids = np.empty(len(cells), np.int32)
        for i, group in enumerate(sheets):
            members = np.flatnonzero(patch_ids == i)
            closest = [surfaces[i].find_nearest(centers[j])[2] for j in members]
            parent_ids[members] = parents[group[closest]]
        for material in source.materials:
            mesh.materials.append(material)
        transfer = list(fields)
        if "material_index" not in fields and source.attributes.get("material_index"):
            transfer.append("material_index")
        for name in transfer:
            layer = mesh.attributes.get(name) or mesh.attributes.new(name, "INT", "FACE")
            layer.data.foreach_set(
                "value", mesh_values(source.attributes[name].data, "value", np.int32)[parent_ids]
            )
        for uv in source.uv_layers:
            layer = mesh.uv_layers.new(name=uv.name, do_init=False)
            layer.active_render = uv.active_render
            if uv == source.uv_layers.active:
                mesh.uv_layers.active = layer
        for color in source.color_attributes:
            layer = mesh.color_attributes.new(color.name, color.data_type, color.domain)
            if color == source.color_attributes.active_color:
                mesh.color_attributes.active_color = layer
        if source.attributes.get(".sculpt_mask"):
            mesh.attributes.new(".sculpt_mask", "FLOAT", "POINT")
        sample_surface(source, mesh, has_groups=bool(owner.vertex_groups))
        mesh.polygons.foreach_set(
            "use_smooth", mesh_values(source.polygons, "use_smooth", np.bool_)[parent_ids]
        )
        mesh["b_remesh_loop_result"] = "Face Set Loops"
        mesh.update()
        return mesh
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise

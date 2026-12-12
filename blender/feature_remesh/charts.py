"""Recover four-sided surface charts and lay quad rings along a painted island."""

from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import ceil, exp, floor, sqrt
from statistics import median

import ctypes
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import closest_point_on_tri
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree

from .bridge import GUIDE, edge_key

FACE_SET = ".sculpt_face_set"


class UnsupportedChart(ValueError):
    """The selected topology needs a general surface solver."""


def components(faces, neighbors):
    remaining = set(faces)
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        group = {start}
        stack = [start]
        while stack:
            for other in neighbors[stack.pop()]:
                if other in remaining:
                    group.add(other)
                    remaining.remove(other)
                    stack.append(other)
        yield group


def region_labels(mesh):
    sets = mesh.attributes.get(FACE_SET)
    if sets:
        labels = [v.value for v in sets.data]
        if len(set(labels)) > 1:
            return labels
    mask = mesh.attributes.get(".sculpt_mask")
    if mask:
        return [
            int(sum(mask.data[i].value for i in f.vertices) / len(f.vertices) >= 0.5)
            for f in mesh.polygons
        ]
    return [sets.data[0].value if sets and len(sets.data) else 0] * len(mesh.polygons)


def cycle(edges):
    following = {}
    for a, b in edges:
        if a in following:
            raise UnsupportedChart("The region has a branched boundary")
        following[a] = b
    if not following:
        raise UnsupportedChart("The region has no boundary")
    start = next(iter(following))
    result = []
    v = start
    while v in following:
        result.append(v)
        v = following.pop(v)
    if v != start or following:
        raise UnsupportedChart("The region has multiple boundary loops")
    return result


def get_charts(mesh, options, *, soft_materials=False, sculpt=False):
    points = [v.co.copy() for v in mesh.vertices]
    faces = list(mesh.polygons)
    edges = defaultdict(list)
    for f in faces:
        indices = list(f.loop_indices)
        for l, r in zip(indices, indices[1:] + indices[:1]):
            a, b = mesh.loops[l].vertex_index, mesh.loops[r].vertex_index
            edges[edge_key(a, b)].append((f.index, l, r))
    bevel=mesh.attributes.get("bevel_weight_edge")
    crease, guide = mesh.attributes.get("crease_edge"), mesh.attributes.get(GUIDE)
    adjacency = [[] for _ in faces]
    continuous_edges = set()
    flags = {}
    for edge in mesh.edges:
        key = edge_key(*edge.vertices)
        use = edges[key]
        weight = crease.data[edge.index].value if crease else 0.0
        marked = bool(guide and guide.data[edge.index].value)
        flags[key] = (edge.use_seam, edge.use_edge_sharp, weight, marked, bevel.data[edge.index].value if bevel else 0.0)
        if len(use) != 2 or any(flags[key]):
            continue
        (a, l, r), (b, s, t) = use
        alignment = faces[a].normal.dot(faces[b].normal)
        if not sculpt and alignment < 1 - 1e-6:
            continue
        if (
            options.materials
            and not soft_materials
            and faces[a].material_index != faces[b].material_index
        ):
            continue
        if mesh.loops[l].vertex_index != mesh.loops[t].vertex_index:
            raise UnsupportedChart("Inconsistent surface winding")
        if any(
            (uv.uv[l].vector - uv.uv[t].vector).length_squared > 1e-10
            or (uv.uv[r].vector - uv.uv[s].vector).length_squared > 1e-10
            for uv in mesh.uv_layers
        ):
            continue
        if options.normals and any(
            (
                mesh.corner_normals[i].vector - mesh.corner_normals[j].vector
            ).length_squared
            > 1e-8
            for i, j in ((l, t), (r, s))
        ):
            continue
        # Dihedral cuts separate chart components. On a relief patch, a cut
        # whose two faces reconnect around its end is an interior sculpt ridge.
        # Explicit marks and discontinuous corner data never enter this set.
        continuous_edges.add(key)
        if sculpt and alignment < 0.26:
            continue
        adjacency[a].append(b)
        adjacency[b].append(a)

    labels = [
        (label, face.material_index if options.materials else None)
        for label, face in zip(region_labels(mesh), faces)
    ]
    remaining = set(range(len(faces)))
    charts = []
    while remaining:
        group = {remaining.pop()}
        stack = list(group)
        while stack:
            for neighbor in adjacency[stack.pop()]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    group.add(neighbor)
                    stack.append(neighbor)
        border = []
        interfaces = defaultdict(list)
        for i in group:
            ring = list(faces[i].vertices)
            for a, b in zip(ring, ring[1:] + ring[:1]):
                uses = edges[edge_key(a, b)]
                other = next((f for f, _, _ in uses if f != i), None)
                if other not in group:
                    border.append((a, b))
                elif edge_key(a, b) not in continuous_edges:
                    raise UnsupportedChart(
                        "An interior guide or crease must be retained"
                    )
                elif labels[other] != labels[i]:
                    interfaces[labels[i]].append((a, b))
        boundary = cycle(border)
        corners = []
        for i, v in enumerate(boundary):
            a, b = boundary[i - 1], boundary[(i + 1) % len(boundary)]
            incoming = (points[v] - points[a]).normalized()
            outgoing = (points[b] - points[v]).normalized()
            if (
                incoming.dot(outgoing) < 0.99999
                or flags[edge_key(a, v)] != flags[edge_key(v, b)]
            ):
                corners.append(i)
        if len(corners) != 4:
            raise UnsupportedChart(
                "The patch has more or fewer than four feature corners"
            )
        sides = []
        for i, k in enumerate(corners):
            end = corners[(i + 1) % 4]
            sides.append(
                boundary[k : end + 1] if end > k else boundary[k:] + boundary[: end + 1]
            )
        # Use a face on this side of the chart boundary to identify its background.
        outer = next(labels[i] for i, _, _ in edges[edge_key(*border[0])] if i in group)
        islands = set(interfaces) - {outer}
        contour = []
        inner = outer
        if islands:
            if len(islands) != 1:
                raise UnsupportedChart("The patch contains several painted regions")
            inner = islands.pop()
            contour = cycle(interfaces[inner])
            if set(contour).intersection(boundary):
                raise UnsupportedChart("The painted region touches a feature boundary")
        charts.append((sorted(group), sides, contour, outer, inner))
    return points, charts


def arc_samples(points, count):
    lengths = [0.0]
    for a, b in zip(points, points[1:] + points[:1]):
        lengths.append(lengths[-1] + (a - b).length)
    result = []
    for i in range(count):
        s = lengths[-1] * i / count
        j = min(len(points) - 1, bisect_right(lengths, s) - 1)
        result.append(
            points[j].lerp(
                points[(j + 1) % len(points)],
                (s - lengths[j]) / (lengths[j + 1] - lengths[j]),
            )
        )
    return result


def chart_coordinates(point, corners):
    """Invert the bilinear map on a planar quadrilateral."""
    a, b, c, d = corners
    u = v = 0.5
    for _ in range(8):
        dx = (b - a).lerp(c - d, v)
        dy = (d - a).lerp(c - b, u)
        error = point - a.lerp(b, u).lerp(d.lerp(c, u), v)
        normal = dx.cross(dy)
        det = normal.length_squared
        if det < 1e-30:
            raise UnsupportedChart("The patch has a degenerate parameterization")
        du = error.cross(dy).dot(normal) / det
        dv = dx.cross(error).dot(normal) / det
        u += du
        v += dv
        if abs(du) + abs(dv) < 1e-7:
            break
    return u, v


def paint_window(bounds, nx, ny):
    # Fit a local frame around the region. Its perimeter determines the
    # number of samples on the guide; distant chart corners do not.
    def extent(low, high, steps):
        if steps <= 8:
            return 0, steps
        start = max(0, floor(low * steps) - 1)
        stop = min(steps, ceil(high * steps) + 1)
        return start, stop

    u, v = zip(*bounds)
    return (*extent(min(u), max(u), nx), *extent(min(v), max(v), ny))


def smooth_guide(raw, normal):
    """Low-pass filter in source-mesh units and restore projected area."""
    lengths = [(p - raw[i - 1]).length for i, p in enumerate(raw)]
    perimeter = sum(lengths)
    if min(lengths) <= 0:
        raise UnsupportedChart("The painted boundary contains a zero-length edge")
    count = max(48, len(raw) * 3)
    samples = arc_samples(raw, count)
    center = sum(samples, Vector()) / count
    sigma = min(median(lengths) * 1.25, perimeter * 0.04) * count / perimeter
    radius = ceil(3 * sigma)
    kernel = [exp(-0.5 * (k / sigma) ** 2) for k in range(-radius, radius + 1)]
    mass = sum(kernel)
    curve = [
        sum(
            (samples[(i + k - radius) % count] * w for k, w in enumerate(kernel)),
            Vector(),
        )
        / mass
        for i in range(count)
    ]

    def area(loop):
        return sum(
            (p - center).cross(loop[(i + 1) % len(loop)] - center).dot(normal)
            for i, p in enumerate(loop)
        )

    original, filtered = area(raw), area(curve)
    if original <= 0 or filtered <= 0:
        raise UnsupportedChart("The painted boundary has inconsistent winding")
    scale = sqrt(original / filtered)
    return center, [center + (p - center) * scale for p in curve]


def band_counts(bounds, nx, ny):
    if max(nx, ny) <= 8:
        return 2, 1
    x0, x1, y0, y1 = paint_window(bounds, nx, ny)
    w, h = x1 - x0, y1 - y0
    frame_area = w * h
    segments = 2 * (w + h)
    # Convert the measured painted area and perimeter to grid-cell units.
    area = (
        abs(
            sum(
                u * b - v * a for (u, v), (a, b) in zip(bounds, bounds[1:] + bounds[:1])
            )
        )
        * nx
        * ny
        / 2
    )
    perimeter = sum(
        (((a - u) * nx) ** 2 + ((b - v) * ny) ** 2) ** 0.5
        for (u, v), (a, b) in zip(bounds, bounds[1:] + bounds[:1])
    )
    outer = max(
        2, round((frame_area - area) * segments / ((segments + perimeter) * 0.5) ** 2)
    )
    inner = max(2, round(0.48 * area * segments / (perimeter * 0.86) ** 2))
    # Allow a transition row where the circular flow meets the straight grid.
    return min(outer + 1, 16), min(inner, 16)


def harmonic_core(boundary, w, h):
    """Solve the discrete Laplace equation with the four guide sides fixed."""
    grid = np.zeros((h + 1, w + 1, 3))
    edge = list(map(tuple, boundary))
    grid[0, :] = edge[: w + 1]
    grid[1:, -1] = edge[w + 1 : w + h + 1]
    grid[-1, :-1] = edge[w + h + 1 : 2 * w + h + 1][::-1]
    grid[1:-1, 0] = edge[2 * w + h + 1 :][::-1]

    # Eigenvectors of the 1-D Dirichlet Laplacian form a sine basis.
    # Apply that basis on each axis for an exact, small rectangular solve.
    def sine_basis(n):
        k = np.arange(1, n)
        return np.sin(np.pi * np.outer(k, k) / n) * np.sqrt(2 / n), 2 - 2 * np.cos(
            np.pi * k / n
        )

    sx, ex = sine_basis(w)
    sy, ey = sine_basis(h)
    for axis in range(3):
        rhs = np.zeros((h - 1, w - 1))
        rhs[0] += grid[0, 1:-1, axis]
        rhs[-1] += grid[-1, 1:-1, axis]
        rhs[:, 0] += grid[1:-1, 0, axis]
        rhs[:, -1] += grid[1:-1, -1, axis]
        grid[1:-1, 1:-1, axis] = (
            sy @ ((sy.T @ rhs @ sx) / (ey[:, None] + ex[None, :])) @ sx.T
        )
    return grid


def positive_quad(ring, normal):
    return all(
        (p - ring[i - 1]).cross(ring[(i + 1) % 4] - p).dot(normal) > 0
        for i, p in enumerate(ring)
    )


def guide_bands(frame, raw, normal, w, h, rows):
    center, curve = smooth_guide(raw, normal)
    offsets = [p - center for p in frame]
    fractions = []
    for direction in offsets:
        hits = []
        for i, a in enumerate(curve):
            edge = curve[(i + 1) % len(curve)] - a
            denom = direction.cross(edge).dot(normal)
            if abs(denom) <= 1e-10 * direction.length * edge.length:
                continue
            delta = a - center
            t = delta.cross(edge).dot(normal) / denom
            u = delta.cross(direction).dot(normal) / denom
            if t > 0 and -1e-6 <= u <= 1 + 1e-6:
                hits.append(t)
        if not hits or max(hits) >= 1 or max(hits) - min(hits) > 0.02:
            raise UnsupportedChart("The smoothed guide needs a different chart split")
        fractions.append(sum(hits) / len(hits))
    fitted = [center + d * t for d, t in zip(offsets, fractions)]
    # Equal arc lengths on the guide prevent radial spokes at the four frame
    # corners from bunching up. Keep radial ordering on concave outlines.
    even = arc_samples(curve, len(frame))
    shift = min(
        range(len(even)),
        key=lambda k: sum(
            (a - even[(i + k) % len(even)]).length_squared for i, a in enumerate(fitted)
        ),
    )
    even = even[shift:] + even[:shift]
    for mix in (1.0, 0.75, 0.5, 0.25):
        candidate = [a.lerp(b, mix) for a, b in zip(fitted, even)]
        if all(
            positive_quad(
                [frame[i - 1], frame[i], candidate[i], candidate[i - 1]], normal
            )
            for i in range(len(frame))
        ):
            fitted = candidate
            break
    # Preserve angular ordering from frame to guide and from guide to core.
    # Ease the square core towards the guide, backing off only if a corner
    # of the interior parameterization changes orientation.
    scale = 0.76 * min(fractions)
    for blend in (0.82, 0.5, 0.0):
        core = [
            center + d * scale * (1 - blend) + (q - center) * (0.80 * blend)
            for d, q in zip(offsets, fitted)
        ]
        grid = harmonic_core(core, w, h)
        corners = (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1])
        if all(
            np.all(
                np.cross(p - corners[i - 1], corners[(i + 1) % 4] - p)
                @ np.asarray(normal)
                > 0
            )
            for i, p in enumerate(corners)
        ):
            break
    else:
        raise UnsupportedChart("The inner guide has no positive-area parameterization")

    def annulus(a, b, count):
        # The unrelaxed spokes give an injective starting map. Smooth the
        # free rows while holding both boundary curves fixed and verify the
        # signed corner areas before accepting the relaxation.
        a, b = np.asarray(a), np.asarray(b)
        t = np.linspace(0, 1, count + 1)[:, None, None]
        straight = a * (1 - t) + b * t
        rings = straight.copy()
        tangent = (
            np.linalg.norm(
                np.roll(rings, 1, axis=1) - np.roll(rings, -1, axis=1), axis=2
            )
            * 0.5
        )
        radial = np.linalg.norm(b - a, axis=1) / count
        weight = np.minimum(2.0, (radial / np.maximum(1e-12, tangent[1:-1])) ** 2)[
            :, :, None
        ]
        for _ in range(12):
            free = rings[1:-1]
            rings[1:-1] = (
                rings[:-2]
                + rings[2:]
                + weight * (np.roll(free, 1, axis=1) + np.roll(free, -1, axis=1))
            ) / (2 + 2 * weight)
        cells = (
            rings[:-1],
            np.roll(rings[:-1], -1, axis=1),
            np.roll(rings[1:], -1, axis=1),
            rings[1:],
        )
        if not all(
            np.all(
                np.cross(p - cells[i - 1], cells[(i + 1) % 4] - p) @ np.asarray(normal)
                > 0
            )
            for i, p in enumerate(cells)
        ):
            rings = straight
        return rings[1:]

    return annulus(frame, fitted, rows[0]), annulus(fitted, core, rows[1]), grid


def chart_grid_sizes(charts, footprints, target, adapt_count):
    if not footprints:
        return [(1, 1)] * len(charts)
    # Opposite sides have equal counts. Unify their families across the mesh
    # so an integer budget adjustment cannot open cracks at a chart seam.
    parents = {}

    def root(e):
        parents.setdefault(e, e)
        while parents[e] != e:
            parents[e] = parents[parents[e]]
            e = parents[e]
        return e

    chart_edges = []
    for _, sides, *_ in charts:
        edges = [edge_key(s[0], s[-1]) for s in sides]
        parents[root(edges[2])] = root(edges[0])
        parents[root(edges[3])] = root(edges[1])
        chart_edges.append(edges[:2])
    roots = sorted({root(e) for e in parents})
    indices = {e: i for i, e in enumerate(roots)}
    axes = [(indices[root(a)], indices[root(b)]) for a, b in chart_edges]

    @lru_cache(maxsize=4096)
    def extra_faces(chart_id, nx, ny):
        bounds = footprints.get(chart_id)
        if not bounds:
            return 0
        x0, x1, y0, y1 = paint_window(bounds, nx, ny)
        return 2 * sum(band_counts(bounds, nx, ny)) * (x1 - x0 + y1 - y0)

    def total(cuts):
        count = 0
        for chart, (a, b) in zip(charts, axes):
            nx, ny = cuts[a], cuts[b]
            count += nx * ny + extra_faces(chart[0][0], nx, ny)
        return count

    ceiling = target * (1.08 if adapt_count else 1.0)
    candidates = [(n, total([n] * len(roots))) for n in range(2, 33)]
    n, _ = min(
        (c for c in candidates if c[1] <= ceiling),
        key=lambda c: abs(c[1] - target),
        default=(2, 0),
    )
    cuts = [n] * len(roots)
    if len(roots) <= 4:
        # Search neighboring grids, favoring square cells for equal counts.
        def score(c):
            faces = total(c)
            return (faces > ceiling, abs(faces - target), sum((x - n) ** 2 for x in c))

        cuts = min(
            product(range(max(2, n - 4), min(32, n + 4) + 1), repeat=len(roots)),
            key=score,
        )
    return [(cuts[a], cuts[b]) for a, b in axes]


def anchor_relief(faces, locked, feature_points, origin, normal):
    """Place nearby free grid vertices on peaks, valleys and geometric crests."""
    verts = list(dict.fromkeys(v for f in faces for v in f.verts))
    tree = KDTree(len(verts))
    for i, v in enumerate(verts):
        tree.insert(v.co, i)
    tree.balance()
    for point in feature_points:
        projected = point - normal * (point - origin).dot(normal)
        _, index, distance = tree.find(projected)
        vert = verts[index]
        if vert in locked:
            continue
        # A coarse cell cannot resolve every sample on a finely sampled crest.
        if distance > 0.75 * min(e.calc_length() for e in vert.link_edges):
            continue
        before = vert.co.copy()
        vert.co = projected
        if all(positive_quad([v.co for v in f.verts], normal) for f in vert.link_faces):
            locked.add(vert)
        else:
            vert.co = before


@lru_cache(maxsize=2)
def native_field_solver(engine):
    library = ctypes.CDLL(str(Path(engine).with_name("BRemeshField.dll")))
    solve = library.bremesh_solve_field
    array = np.ctypeslib.ndpointer
    solve.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        array(np.int32, flags="C_CONTIGUOUS"),
        array(np.float64, flags="C_CONTIGUOUS"),
        array(np.uint8, flags="C_CONTIGUOUS"),
        array(np.float64, flags="C_CONTIGUOUS"),
    ]
    solve.restype = ctypes.c_int
    return solve


def curvature_spacing(surface, centers, radius, adaptive):
    """Relative edge length from surface bending over a few target edges."""
    if adaptive <= 0 or radius <= 0:
        return np.ones(len(centers))
    factors = np.ones(len(centers))
    for i, center in enumerate(centers):
        point, normal, _, _ = surface.find_nearest(center)
        if point is None or normal.length_squared < 0.5:
            continue
        tangent = normal.orthogonal().normalized()
        across = normal.cross(tangent)
        normals = normal.copy()
        samples = 1
        bend = 0.0
        for direction in (
            tangent,
            across,
            (tangent + across) * 0.70710678,
            (tangent - across) * 0.70710678,
        ):
            offset = direction * radius
            left, left_normal, _, _ = surface.find_nearest(point - offset)
            right, right_normal, _, _ = surface.find_nearest(point + offset)
            normals += left_normal + right_normal
            samples += 2
            # The second difference cancels slope. Its magnitude also detects
            # saddles and concavities, whose signed curvatures can cancel.
            bend = max(bend, abs(normal.dot((left - point) + (right - point))) / radius)
        spread = sqrt(max(0.0, 1.0 - normals.length_squared / samples**2))
        bend = max(bend, spread)
        factors[i] = exp(-1.65 * (adaptive / 100.0) * min(1.0, bend / 0.5))
    return factors


def relax_chart(
    faces, fixed, guides, rim_weights, origin, axis, across, engine, spacing=None
):
    """Fit neighboring squares across the grid, outer bands and inner core together."""
    verts = list(dict.fromkeys(v for face in faces for v in face.verts))
    index = {v: i for i, v in enumerate(verts)}
    cells = np.array([[index[v] for v in face.verts] for face in faces])
    coords = np.array(
        [complex((v.co - origin).dot(axis), (v.co - origin).dot(across)) for v in verts]
    )
    free = np.array([v not in fixed for v in verts])
    if not free.any():
        return
    rest = coords.copy()
    rim = np.array([rim_weights.get(v, 0.0) for v in verts])
    counts = np.bincount(cells.ravel())
    square = np.array([-0.5 - 0.5j, 0.5 - 0.5j, 0.5 + 0.5j, -0.5 + 0.5j])
    unit = square.conj() / 2
    edges = defaultdict(list)
    for i, ring in enumerate(cells):
        for a, b in zip(ring, np.roll(ring, -1)):
            edges[edge_key(a, b)].append(i)
    neighbors = np.array([pair for pair in edges.values() if len(pair) == 2])
    # Each chart uses one tangent frame, so transport within it is zero.
    # Fix the orientation at real paint and frame edges before solving the
    # coupled directions over the entire patch.
    angles = np.angle(coords[cells] @ unit)
    anchors = np.zeros(len(cells), dtype=complex)
    for a, b in guides:
        i, j = index[a], index[b]
        tangent = coords[j] - coords[i]
        for f in edges[edge_key(i, j)]:
            anchors[f] += abs(tangent) * np.exp(4j * np.angle(tangent))
    pinned = abs(anchors) > 1e-14
    guide_angles = np.angle(anchors[pinned]) / 4
    angles[pinned] += (guide_angles - angles[pinned] + np.pi / 4) % (
        np.pi / 2
    ) - np.pi / 4
    status = native_field_solver(engine)(
        len(cells),
        len(neighbors),
        np.ascontiguousarray(neighbors, dtype=np.int32),
        np.zeros(len(neighbors)),
        pinned.astype(np.uint8),
        angles,
    )
    if status:
        raise ValueError(
            f"Direction field solve failed on the painted patch (status {status})."
        )
    src, dst = np.concatenate((neighbors, neighbors[:, ::-1])).T
    degree = np.bincount(dst, minlength=len(cells))

    def scatter(indices, values, size):
        return np.bincount(
            indices, weights=values.real, minlength=size
        ) + 1j * np.bincount(indices, weights=values.imag, minlength=size)

    for _ in range(120):
        corners = coords[cells]
        rot = corners @ unit
        length = abs(rot)
        direction = rot / np.maximum(length, 1e-30)
        angle = (angles - np.angle(rot) + np.pi / 4) % (np.pi / 2) - np.pi / 4
        size = (
            2 * length + np.bincount(dst, weights=length[src], minlength=len(cells))
        ) / (2 + degree)
        if spacing is not None:
            size = 0.30 * size + 0.70 * spacing
        target = (
            corners.mean(axis=1)[:, None]
            + (size * direction * np.exp(1j * angle))[:, None] * square
        )
        step = (
            scatter(cells.ravel(), target.ravel(), len(verts)) / counts - coords
        ) * free
        step = (step + rim * (rest - coords)) / (1 + rim)
        for factor in (0.9, 0.45, 0.225, 0.1125, 0.05625):
            proposed = coords + factor * step
            sides = np.roll(proposed[cells], -1, axis=1) - proposed[cells]
            if np.all((np.roll(sides, 1, axis=1).conj() * sides).imag > 0):
                coords = proposed
                break
        else:
            break
        if np.max(abs(step)) < np.median(length) * 0.0002:
            break
    for i in np.flatnonzero(free):
        verts[i].co = (
            origin + axis * float(coords[i].real) + across * float(coords[i].imag)
        )


def build_cage(source, options, target, engine):
    material_regions = (
        options.materials and len({p.material_index for p in source.polygons}) > 1
    )
    has_region = material_regions or len(set(region_labels(source))) > 1
    chart_modes = (False, True) if has_region else (False,)
    for sculpt in chart_modes:
        for soft in (True, False) if material_regions else (False,):
            try:
                points, charts = get_charts(
                    source, options, soft_materials=soft, sculpt=sculpt
                )
                break
            except UnsupportedChart as issue:
                last_issue = issue
        else:
            continue
        break
    else:
        raise last_issue
    footprints = {}
    for group, sides, contour, _, _ in charts:
        if contour:
            corners = [points[s[0]] for s in sides]
            footprints[group[0]] = [
                chart_coordinates(points[i], corners) for i in contour
            ]
    if len(charts) == len(source.polygons) and not footprints:
        raise UnsupportedChart("No planar grid to coarsen")
    if not footprints and target == len(source.polygons):
        return None
    sizes = chart_grid_sizes(charts, footprints, target, options.adapt_count)

    source.calc_loop_triangles()
    triangles = defaultdict(list)
    for triangle in source.loop_triangles:
        triangles[triangle.polygon_index].append(tuple(triangle.vertices))
    cage = source.copy()
    bm = bmesh.new()
    try:
        bm.from_mesh(cage)
        face_layer = bm.faces.layers.int.get(FACE_SET)
        original_faces = list(bm.faces)
        original_edges = {edge_key(*(v.index for v in e.verts)): e for e in bm.edges}
        corners = {}
        samples = {}
        boundaries = {}

        def endpoint(index):
            if index not in corners:
                corners[index] = bm.verts.new(points[index])
            return corners[index]

        for (group, sides, contour, outside, inside), (nx, ny) in zip(charts, sizes):
            polygons = [list(source.polygons[i].vertices) for i in group]
            # Each tree needs only this patch's positions, even on a mesh with
            # many disconnected components.
            local_ids = sorted({i for ring in polygons for i in ring})
            local_index = {v: i for i, v in enumerate(local_ids)}
            tree = BVHTree.FromPolygons(
                [points[i] for i in local_ids],
                [[local_index[v] for v in ring] for ring in polygons],
            )
            origin, u_end, _, v_end = [points[side[0]] for side in sides]
            axis = (u_end - origin).normalized()
            reference = axis.cross(v_end - origin).normalized()
            across = reference.cross(axis)
            scale = max((points[i] - origin).length for i in local_ids)
            depths = [(points[i] - origin).dot(reference) for i in local_ids]
            curved = max(map(abs, depths)) > scale * 1e-5
            if curved:
                if not contour or any(
                    abs((points[v] - origin).dot(reference)) > scale * 1e-5
                    for side in sides
                    for v in side
                ):
                    raise UnsupportedChart(
                        "The sculpt needs a four-sided frame in one plane"
                    )
                facets = [tri for i in group for tri in triangles[i]]
                if any(
                    (points[b] - points[a]).cross(points[c] - points[a]).dot(reference)
                    <= 0
                    for a, b, c in facets
                ):
                    raise UnsupportedChart("The sculpt folds back across its patch")
                surface = BVHTree.FromPolygons(
                    [points[i] for i in local_ids],
                    [[local_index[v] for v in tri] for tri in facets],
                    all_triangles=True,
                )
                ray_height = max(depths) + scale * 0.01
            chart_faces = []

            def nearest(co):
                return original_faces[group[tree.find_nearest(co)[2]]]

            def quad(ring, label):
                positions = [v.co for v in ring]
                if not positive_quad(positions, reference):
                    raise UnsupportedChart("The painted contour would fold a quad")
                center = sum(positions, Vector()) * 0.25
                f = bm.faces.new(ring, nearest(center))
                chart_faces.append(f)
                if face_layer:
                    f[face_layer] = label[0]
                if label[1] is not None:
                    f.material_index = label[1]
                for loop in f.loops:
                    loop.copy_from_face_interp(nearest(loop.vert.co), True)

            sides_v = []
            for side, steps in zip(sides, (nx, ny, nx, ny)):
                a, b = side[0], side[-1]
                key = edge_key(a, b)
                if key not in samples:
                    chain = (
                        [endpoint(a)]
                        + [
                            bm.verts.new(points[a].lerp(points[b], i / steps))
                            for i in range(1, steps)
                        ]
                        + [endpoint(b)]
                    )
                    samples[key] = chain if a < b else chain[::-1]
                    boundaries[key] = original_edges[edge_key(side[0], side[1])]
                chain = samples[key] if a < b else samples[key][::-1]
                sides_v.append(chain)

            # Shared chart borders come from the common edge samples above.
            bottom, right, top, left = sides_v

            def grid_point(x, y):
                if y == 0:
                    return bottom[x]
                if y == ny:
                    return top[nx - x]
                if x == 0:
                    return left[ny - y]
                if x == nx:
                    return right[y]
                u, t = x / nx, y / ny
                return bm.verts.new(
                    bottom[0]
                    .co.lerp(bottom[-1].co, u)
                    .lerp(top[-1].co.lerp(top[0].co, u), t)
                )

            window = paint_window(footprints[group[0]], nx, ny) if contour else None
            grid = {}
            for y in range(ny + 1):
                for x in range(nx + 1):
                    if window:
                        x0, x1, y0, y1 = window
                        if x0 < x < x1 and y0 < y < y1:
                            continue
                    grid[x, y] = grid_point(x, y)
                    if x and y and not (window and x0 < x <= x1 and y0 < y <= y1):
                        quad(
                            [
                                grid[x - 1, y - 1],
                                grid[x, y - 1],
                                grid[x, y],
                                grid[x - 1, y],
                            ],
                            outside,
                        )
            if not window:
                continue
            x0, x1, y0, y1 = window
            w, h = x1 - x0, y1 - y0
            boundary = (
                [(x, y0) for x in range(x0, x1)]
                + [(x1, y) for y in range(y0, y1)]
                + [(x, y1) for x in range(x1, x0, -1)]
                + [(x0, y) for y in range(y1, y0, -1)]
            )
            previous = [grid[key] for key in boundary]
            rows = band_counts(footprints[group[0]], nx, ny)
            outer_band, inner_band, core_coords = guide_bands(
                [v.co.copy() for v in previous],
                [
                    points[i] - reference * (points[i] - origin).dot(reference)
                    for i in contour
                ],
                reference,
                w,
                h,
                rows,
            )
            for band, label in ((outer_band, outside), (inner_band, inside)):
                for coordinates in band:
                    ring = [bm.verts.new(p) for p in coordinates]
                    for i in range(len(ring)):
                        quad(
                            [previous[i - 1], previous[i], ring[i], ring[i - 1]], label
                        )
                    previous = ring
                if band is outer_band:
                    paint_loop = list(previous)
            core = dict(zip(boundary, previous))
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    if (x, y) not in core:
                        core[x, y] = bm.verts.new(core_coords[y - y0, x - x0])
                    if x > x0 and y > y0:
                        quad(
                            [
                                core[x - 1, y - 1],
                                core[x, y - 1],
                                core[x, y],
                                core[x - 1, y],
                            ],
                            inside,
                        )

            border_verts = {v for chain in sides_v for v in chain}
            locked = border_verts.union(paint_loop)
            if curved:
                relief = {v: d for v, d in zip(local_ids, depths)}
                features = {min(relief, key=relief.get), max(relief, key=relief.get)}
                if options.hard_edges:
                    patch_edges = {
                        edge_key(a, b)
                        for ring in polygons
                        for a, b in zip(ring, ring[1:] + ring[:1])
                    }
                    for key in patch_edges:
                        edge = original_edges[key]
                        if edge.is_manifold and edge.calc_face_angle() > np.pi / 4:
                            features.update(key)
                frame_ids = {i for side in sides for i in side}
                ordered = sorted(
                    features - frame_ids, key=lambda v: (-abs(relief[v]), v)
                )
                anchor_relief(
                    chart_faces,
                    locked,
                    [points[v] for v in ordered if abs(relief[v]) > scale * 1e-5],
                    origin,
                    reference,
                )
            # Fade the straight border grid into the direction field over several rows.
            rim_weights = {
                v: 0.08 / max(1, min(x, y, nx - x, ny - y)) ** 2
                for (x, y), v in grid.items()
            }
            guides = [(a, b) for chain in sides_v for a, b in zip(chain, chain[1:])]
            guides.extend(zip(paint_loop, paint_loop[1:] + paint_loop[:1]))
            spacing = None
            if curved and options.adaptive > 0:
                centers = [face.calc_center_median() for face in chart_faces]
                hits = [
                    surface.ray_cast(co + ray_height * reference, -reference)[0]
                    for co in centers
                ]
                if any(hit is None for hit in hits):
                    raise UnsupportedChart(
                        "The sculpt does not cover the projected grid"
                    )
                planar_area = sum(face.calc_area() for face in chart_faces)
                base_pitch = sqrt(planar_area / len(chart_faces))
                factors = curvature_spacing(
                    surface, hits, 2 * base_pitch, options.adaptive
                )
                if np.ptp(factors) > 1e-5:
                    spacing = base_pitch * factors / np.sqrt(np.mean(factors**2))
            relax_chart(
                chart_faces,
                locked,
                guides,
                rim_weights,
                origin,
                axis,
                across,
                engine,
                spacing,
            )
            if curved:
                for v in {v for f in chart_faces for v in f.verts} - border_verts:
                    hit = surface.ray_cast(v.co + ray_height * reference, -reference)[0]
                    if hit is None:
                        raise UnsupportedChart(
                            "The sculpt does not cover the projected grid"
                        )
                    v.co = hit

        for key, chain in samples.items():
            src = boundaries[key]
            for a, b in zip(chain, chain[1:]):
                edge = bm.edges.get((a, b))
                edge.copy_from(src)
                edge = bm.edges.get((a, b))
                edge.seam, edge.smooth = src.seam, src.smooth
        bmesh.ops.delete(bm, geom=original_faces, context="FACES")
        bm.normal_update()
        bm.to_mesh(cage)
        cage.update()
        if len(cage.polygons) > target and not options.adapt_count:
            raise ValueError("Increase Quad Count to fit the protected patch layout")
        return cage
    except BaseException:
        bpy.data.meshes.remove(cage)
        raise
    finally:
        bm.free()


def group_indices(source, result):
    """Deform data uses numeric indices. Resolve their names on each mesh."""
    src = bpy.data.objects.new("B-remesh source groups", source)
    dst = bpy.data.objects.new("B-remesh result groups", result)
    try:
        direct = {}
        reflected = {}
        for group in src.vertex_groups:
            target = dst.vertex_groups.get(group.name)
            if target is None:
                target = dst.vertex_groups.new(name=group.name)
                target.lock_weight = group.lock_weight
            direct[group.index] = target.index
        for group in src.vertex_groups:
            other = src.vertex_groups.get(bpy.utils.flip_name(group.name))
            reflected[group.index] = direct[other.index if other else group.index]
        return direct, reflected
    finally:
        bpy.data.objects.remove(dst)
        bpy.data.objects.remove(src)


def tracked_weights(tracker, ids, points):
    """Match locate() for known source triangles, including degenerate samples."""
    weights = np.empty((len(ids), 3), np.float64)
    # mathutils multiplies float32 vector components and accumulates dot
    # products in double precision. Preserve that order at seams and slivers.
    def dot(a, b):
        return (a * b).sum(axis=1, dtype=np.float64)

    for start in range(0, len(ids), 65536):
        block = slice(start, start + 65536)
        a, b, c = tracker.xyz[tracker.tris[ids[block]]].transpose(1, 0, 2)
        u, v, d = b - a, c - a, points[block] - a
        n = np.cross(u, v)
        denom = dot(n, n)
        valid = denom >= 1e-30
        y = np.zeros_like(denom)
        z = np.zeros_like(denom)
        np.divide(dot(np.cross(d, v), n), denom, out=y, where=valid)
        np.clip(y, 0, 1, out=y)
        np.divide(dot(np.cross(u, d), n), denom, out=z, where=valid)
        np.clip(z, 0, 1 - y, out=z)
        weights[block] = np.column_stack((1 - y - z, y, z))
    return weights


def sample_paint(indices, weights, colors, mask=None):
    """Blend linear RGBA and mask values with the scalar path's double precision."""
    from .guided import values

    def apply(old, new, prop, width):
        data = values(old.data, prop, np.float32, width).reshape(-1, width)
        out = np.empty((len(indices), width), np.float32)
        for start in range(0, len(indices), 65536):
            block = slice(start, start + 65536)
            ids, w = indices[block], weights[block]
            total = data[ids[:, 0]] * w[:, 0, None]
            for k in (1, 2):
                total += data[ids[:, k]] * w[:, k, None]
            out[block] = total
        new.data.foreach_set(prop, out.ravel())

    if mask:
        apply(*mask, "value", 1)
    for old, new in colors:
        apply(old, new, "color", 4)


def sample_tracked_corners(source, result, tracker, ids, points, uv, custom_normals,
                           colors, mirror_source):
    """Reuse one set of corner samples for every layer, including UV seams."""
    from .guided import values

    corners = values(source.loop_triangles, "loops", np.int32, 3)[ids]
    weights = tracked_weights(tracker, ids, points)
    if colors:
        sample_paint(corners, weights, colors)
    # mathutils.Vector casts each weight to float before multiplication.
    weights = weights.astype(np.float32)

    def interpolate(data, width):
        src = values(data, "vector", np.float32, width)
        out = src[corners[:, 0]] * weights[:, 0, None]
        for i in (1, 2):
            out += src[corners[:, i]] * weights[:, i, None]
        return out

    for old, new in uv:
        new.uv.foreach_set("vector", interpolate(old.uv, 2).ravel())
    if custom_normals:
        normals = interpolate(source.corner_normals, 3)
        if mirror_source is not None:
            axis, side = mirror_source
            centers = values(result.polygons, "center", np.float32, 3)
            normals.reshape(-1, 4, 3)[centers[:, axis] * side < 0, :, axis] *= -1
        result.normals_split_custom_set([Vector(row).normalized() for row in normals])
    result.update()


def sample_surface(source, result, *, face_tree=None, has_groups=None, source_hit=None,
                   tracked=None, mirror_source=None, transfer=None, to_source=None):
    """Sample the final grid from the detailed mesh, including UV seams and paint."""
    source.calc_loop_triangles()
    if face_tree is None and tracked is None:
        triangles = list(source.loop_triangles)
        points = [v.co.copy() for v in source.vertices]
        tree = BVHTree.FromPolygons(
            points, [t.vertices[:] for t in triangles], all_triangles=True
        )

        def triangle_at(query, vertex):
            return triangles[tree.find_nearest(query)[2]]

    else:
        # Blender's native BVH returns a polygon index. Its loop triangles
        # are grouped in polygon order, with loop_total - 2 per polygon.
        # Keep the collections in Blender and visit only the sampled faces.
        def triangle_at(query, vertex):
            hit, _, index, _ = source_hit(query, vertex) if source_hit else face_tree.find_nearest(query)
            polygon = source.polygons[index]
            first = polygon.loop_start - 2 * index
            if polygon.loop_total == 3:
                return source.loop_triangles[first]
            return min(
                (source.loop_triangles[i] for i in range(first, first + polygon.loop_total - 2)),
                key=lambda tri: (
                    hit - closest_point_on_tri(
                        hit, *(source.vertices[v].co for v in tri.vertices)
                    )
                ).length_squared,
            )

    if tracked is not None:
        tracker, vertex_triangles = tracked
        corner_triangles = None

    def locate(co, query, vertex, corner=None):
        if to_source is not None:
            co, query = to_source @ co, to_source @ query
        if mirror_source is not None:
            axis, side = mirror_source
            if co[axis] * side < 0:
                co = co.copy()
                co[axis] *= -1
                query = query.copy()
                query[axis] *= -1
        if tracked is None:
            triangle = triangle_at(query, vertex)
        else:
            index = vertex_triangles[vertex] if corner is None else corner_triangles[corner]
            triangle = source.loop_triangles[int(index)]
        a, b, c = (source.vertices[j].co for j in triangle.vertices)
        u, v = b - a, c - a
        n = u.cross(v)
        denom = n.length_squared
        if denom < 1e-30:
            return triangle, (1.0, 0.0, 0.0)
        d = co - a
        y = min(1.0, max(0.0, d.cross(v).dot(n) / denom))
        z = min(1.0 - y, max(0.0, u.cross(d).dot(n) / denom))
        return triangle, (1 - y - z, y, z)

    # BMesh stores deform weights on vertices. Populate the final samples before
    # obtaining RNA handles for UV/color layers, which to_mesh can invalidate.
    if has_groups is None:
        has_groups = any(v.groups for v in source.vertices)
    if has_groups and transfer != "TEXTURES":
        direct, reflected = group_indices(source, result)
        transferred = set(direct.values())
        bm = bmesh.new()
        try:
            bm.from_mesh(result)
            deform = bm.verts.layers.deform.verify()
            for vert in bm.verts:
                f, weights = locate(vert.co, vert.co, vert.index)
                values = defaultdict(float)
                mapping = direct
                if mirror_source and mirror_source[0] == 0 and vert.co.x * mirror_source[1] < 0:
                    mapping = reflected
                for i, w in zip(f.vertices, weights):
                    for group in source.vertices[i].groups:
                        if group.group in mapping:
                            values[mapping[group.group]] += w * group.weight
                data = vert[deform]
                for index in list(data.keys()):
                    if transfer is None or index in transferred:
                        del data[index]
                for group, value in values.items():
                    if value > 0:
                        data[group] = value
            bm.to_mesh(result)
        finally:
            bm.free()
    if transfer == "WEIGHTS":
        result.update()
        return
    if transfer == "TEXTURES":
        for layer in source.uv_layers:
            if layer.name not in result.uv_layers:
                added = result.uv_layers.new(name=layer.name, do_init=False)
                if added is None or added.name != layer.name:
                    raise ValueError(f"Could not add UV map {layer.name}")
        if source.uv_layers.active:
            result.uv_layers.active = result.uv_layers[source.uv_layers.active.name]
        for layer in source.uv_layers:
            if layer.active_render:
                result.uv_layers[layer.name].active_render = True
    mask = source.attributes.get(".sculpt_mask") if transfer is None else None
    projected_mask = result.attributes.get(".sculpt_mask")
    colors = [(c, result.color_attributes.get(c.name)) for c in source.color_attributes if transfer is None]
    point_colors = [(a, b) for a, b in colors if b and a.domain == "POINT"]
    corner_colors = [(a, b) for a, b in colors if b and a.domain == "CORNER"]
    point_mask = (mask, projected_mask) if mask and projected_mask else None
    uv = [(layer, result.uv_layers[layer.name]) for layer in source.uv_layers]
    use_normals = source.has_custom_normals and transfer is None
    need_corners = uv or corner_colors or use_normals or transfer == "TEXTURES"

    def color_value(layer, indices, weights):
        return tuple(
            sum(layer.data[i].color[k] * w for i, w in zip(indices, weights))
            for k in range(4)
        )

    bulk = (tracked is not None and transfer is None
            and to_source is None and len(result.loops) >= max(4096, len(source.loops) // 64))
    if tracked is not None and (need_corners or (bulk and (point_mask or point_colors))):
        from .guided import values
        positions = values(result.vertices, "co", np.float32, 3)
        if mirror_source is not None:
            axis, side = mirror_source
            positions[:, axis] = side * np.abs(positions[:, axis])
    if bulk and (point_mask or point_colors):
        sample_paint(tracker.tris[vertex_triangles],
                     tracked_weights(tracker, vertex_triangles, positions), point_colors,
                     point_mask)
    elif point_mask or point_colors:
        for vert in result.vertices:
            f, weights = locate(vert.co, vert.co, vert.index)
            if point_mask:
                projected_mask.data[vert.index].value = sum(
                    mask.data[i].value * w for i, w in zip(f.vertices, weights)
                )
            for a, b in point_colors:
                b.data[vert.index].color = color_value(a, f.vertices, weights)
    adjusted_faces = 0
    if need_corners:
        if tracked is not None:
            vertices = values(result.loops, "vertex_index", np.int32).reshape(-1, 4)
            points = positions[vertices]
            queries = points + .0001 * (points.mean(axis=1, keepdims=True) - points)
            _, corner_triangles = tracker.walk(queries, vertex_triangles[vertices].ravel())
            if bulk:
                sample_tracked_corners(source, result, tracker, corner_triangles,
                                       points.reshape(-1, 3), uv, use_normals,
                                       corner_colors, mirror_source)
                return
        custom_normals = [None] * len(result.loops) if use_normals else None
        for face in result.polygons:
            center = face.center
            if transfer == "TEXTURES":
                # Each result face has one material and one continuous UV patch.
                # Use its center to choose a source patch before sampling corners.
                anchor, weights = locate(center, center, 0)
                adjusted = False
                face.material_index = source.polygons[anchor.polygon_index].material_index
                if not uv:
                    continue
                p, q, r = (source.vertices[i].co for i in anchor.vertices)
                ab, ac = q - p, r - p
                normal = ab.cross(ac)
                normal /= max(normal.length_squared, 1e-30)
                charts = []
                for layer, _ in uv:
                    a, b, c = (layer.uv[i].vector.copy() for i in anchor.loops)
                    charts.append((a, b - a, c - a, a * weights[0] + b * weights[1] + c * weights[2]))
            for j in face.loop_indices:
                co = result.vertices[result.loops[j].vertex_index].co
                triangle, weights = locate(co, co.lerp(center, 0.0001), result.loops[j].vertex_index, j)
                if transfer == "TEXTURES":
                    delta = (to_source @ co if to_source is not None else co) - p
                    s, t = delta.cross(ac).dot(normal), ab.cross(delta).dot(normal)
                for index, (a, b) in enumerate(uv):
                    value = sum(
                        (a.uv[i].vector * w for i, w in zip(triangle.loops, weights)),
                        Vector((0.0, 0.0)),
                    )
                    if transfer == "TEXTURES":
                        origin, du, dv, middle = charts[index]
                        expected = origin + du * s + dv * t
                        # A jump larger than the local footprint often lands on
                        # another island. Extend the chosen face's mapping there.
                        if (value - expected).length > max(1e-6, .4 * (expected - middle).length):
                            value = expected
                            adjusted = True
                    b.uv[j].vector = value
                for a, b in corner_colors:
                    b.data[j].color = color_value(a, triangle.loops, weights)
                if custom_normals:
                    custom_normals[j] = sum(
                        (
                            source.corner_normals[i].vector * w
                            for i, w in zip(triangle.loops, weights)
                        ),
                        Vector(),
                    ).normalized()
                    if mirror_source is not None and center[axis] * side < 0:
                        custom_normals[j][axis] *= -1
            if transfer == "TEXTURES" and adjusted:
                adjusted_faces += 1
        if custom_normals:
            result.normals_split_custom_set(custom_normals)
    result.update()
    if transfer == "TEXTURES":
        return adjusted_faces
